# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm: the fused SDPA kernels take a head dim of 512 (the VAE's single-head attention) and compute it wrong,
so such calls must go to the exact math path, in inference and in the LoRA trainer's latent encode."""

import sys
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_vae_attn_chunked as C  # noqa: E402


def _cuda_q(head_dim):
    return types.SimpleNamespace(
        device = types.SimpleNamespace(type = "cuda"),
        dtype = torch.float32,
        shape = (1, 1, 4096, head_dim),
        requires_grad = False,
    )


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.14.0", raising = False)


@pytest.mark.parametrize("head_dim", [384, 512])
def test_windows_rocm_wide_head_is_not_a_fused_call(monkeypatch, rocm, head_dim):
    monkeypatch.setattr(sys, "platform", "win32")
    q = _cuda_q(head_dim)
    assert C.fused_sdpa_available(q, q, q) is False


@pytest.mark.parametrize("platform, head_dim", [("win32", 128), ("win32", 256), ("linux", 512)])
def test_other_heads_and_platforms_keep_the_kernel_query(monkeypatch, rocm, platform, head_dim):
    # A fake query makes torch's own SDPAParams query raise, which counts as "a fused kernel takes it".
    monkeypatch.setattr(sys, "platform", platform)
    q = _cuda_q(head_dim)
    assert C.fused_sdpa_available(q, q, q) is True


def test_windows_cuda_is_unaffected(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    monkeypatch.setattr(sys, "platform", "win32")
    q = _cuda_q(512)
    assert C.fused_sdpa_available(q, q, q) is True


class _UNet2DConditionModel:
    pass


@pytest.mark.parametrize("platform, allowed", [("win32", False), ("linux", True)])
def test_vae_decode_compile_stays_eager_on_windows_rocm(monkeypatch, rocm, platform, allowed):
    # A compiled decode bypasses the eager routing; a U-Net pipe otherwise always compiles its VAE decode.
    from core.inference import diffusion_speed as S

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(S, "_fused_vae_planned", lambda pipe: False)
    monkeypatch.setattr(S, "_UNET_WHOLE_COMPILE", frozenset({"_UNet2DConditionModel"}))
    pipe = types.SimpleNamespace(unet = _UNet2DConditionModel(), vae = object())
    assert S._vae_decode_compile_allowed(pipe, "default") is allowed


def _tiny_vae(top_channels, mid_attention = True):
    diffusers = pytest.importorskip("diffusers")
    return diffusers.AutoencoderKL(
        down_block_types = ("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types = ("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels = (32, top_channels),
        norm_num_groups = 8,
        mid_block_add_attention = mid_attention,
    )


@pytest.mark.parametrize(
    "top_channels, mid_attention, env, allowed",
    [
        (64, True, "", True),  # head 64: fused kernels are right, decode compiles as on Linux
        (32, False, "", True),  # no attention at all
        (512, True, "", False),  # head 512: routing must stay eager
        (512, True, "1", False),  # even when the env forces a compile
    ],
)
def test_windows_rocm_keeps_decode_compile_unless_the_vae_has_a_wide_head(
    monkeypatch, rocm, top_channels, mid_attention, env, allowed
):
    from core.inference import diffusion_speed as S

    # Built before faking win32: diffusers' lazy imports pull in Windows-only torch modules under it.
    pipe = types.SimpleNamespace(
        unet = _UNet2DConditionModel(), vae = _tiny_vae(top_channels, mid_attention)
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(S, "_fused_vae_planned", lambda pipe: False)
    monkeypatch.setattr(S, "_UNET_WHOLE_COMPILE", frozenset({"_UNet2DConditionModel"}))
    monkeypatch.setenv(S.COMPILE_VAE_ENV, env)
    assert S._vae_decode_compile_allowed(pipe, "default") is allowed
    # A DiT pipe forced on by the env follows the same head rule.
    monkeypatch.setenv(S.COMPILE_VAE_ENV, "1")
    assert S._vae_decode_compile_allowed(types.SimpleNamespace(vae = pipe.vae), "default") is allowed


@pytest.mark.parametrize("budget", [2**30, 2**16])
def test_windows_rocm_fp32_wide_head_never_reaches_the_stock_kernel(monkeypatch, rocm, budget):
    # fp32 (every trainer VAE, and fp32 inference VAEs) is no half-math call, and Windows ROCm's stock dispatch still
    # picks the fused kernels that miscompute head 512 in fp32 too: the routed call must compute the math itself.
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode

    monkeypatch.setattr(sys, "platform", "win32")
    # CPU tensors answer "fused" before the device check: stand in for the cuda branch's head guard.
    monkeypatch.setattr(
        C, "fused_sdpa_available", lambda q, k, v: not C._windows_rocm_untrusted_head(q, torch)
    )
    stock = []

    class _Spy(TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            if func is F.scaled_dot_product_attention:
                stock.append(1)
            return func(*args, **(kwargs or {}))

    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 256, 512) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v)
    with _Spy():
        with C.chunked_attention_mode(budget):
            out = F.scaled_dot_product_attention(q, k, v)
    assert stock == []
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("budget", [2**30, 16])
def test_windows_rocm_fp64_wide_head_keeps_fp64_precision(monkeypatch, rocm, budget):
    # Only half dtypes upcast: fp64 scores of 1e20 operands (~2e41) are finite in fp64 and inf in fp32, so an fp64 call
    # squeezed through fp32 turns finite stock output into NaN.
    import torch.nn.functional as F

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        C, "fused_sdpa_available", lambda q, k, v: not C._windows_rocm_untrusted_head(q, torch)
    )
    q, k, v = (torch.full((1, 1, 3, 512), 1e20, dtype = torch.float64) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v)
    assert torch.isfinite(ref).all()
    with C.chunked_attention_mode(budget) as mode:
        out = F.scaled_dot_product_attention(q, k, v)
    assert mode.chunked == (1 if budget < 2**30 else 0)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("half_math_env", ["", "0"])
def test_a_rejected_fp32_head_runs_explicit_math_not_the_default_dispatch(
    monkeypatch, half_math_env
):
    # The trainer's VAE is fp32, which the half-precision math route skips: a rejected Windows ROCm head must still
    # leave the default dispatch (which picks the broken fused kernels), also with half math turned off.
    monkeypatch.setenv(C.VAE_ATTN_HALF_MATH_ENV, half_math_env)
    monkeypatch.setattr(C, "fused_sdpa_available", lambda q, k, v: False)
    monkeypatch.setattr(C, "_windows_rocm_untrusted_head", lambda q, torch: True)
    calls = []
    real = C.half_math_sdpa
    monkeypatch.setattr(C, "half_math_sdpa", lambda *a, **k: calls.append(1) or real(*a, **k))
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 64, 512) for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    with C.chunked_attention_mode(budget = 1 << 30):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert calls and torch.allclose(out, ref, atol = 1e-5)
    calls.clear()
    with C.chunked_attention_mode(budget = 64 * 1024):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert calls and torch.allclose(out, ref, atol = 1e-5)


@pytest.mark.parametrize("half_math_env, fp32_math", [("", 0), ("0", 1)])
def test_a_rejected_half_head_honours_the_half_math_switch(monkeypatch, half_math_env, fp32_math):
    # UNSLOTH_VAE_ATTN_HALF_MATH=0 promises the fp32 upcast; a rejected Windows ROCm head must keep that promise
    # instead of falling back to the default dispatch (broken there) or to half-precision math.
    monkeypatch.setenv(C.VAE_ATTN_HALF_MATH_ENV, half_math_env)
    monkeypatch.setattr(C, "fused_sdpa_available", lambda q, k, v: False)
    monkeypatch.setattr(C, "_windows_rocm_untrusted_head", lambda q, torch: True)
    # CPU tensors are never a half-math call: stand in for the cuda + ROCm part of the check.
    monkeypatch.setattr(
        C, "_half_math_call", lambda q: q.dtype == torch.bfloat16 and C.half_math_enabled()
    )
    calls = []
    real = C.fp32_math_sdpa
    monkeypatch.setattr(C, "fp32_math_sdpa", lambda *a, **k: calls.append(1) or real(*a, **k))
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 64, 512).to(torch.bfloat16) for _ in range(3))
    with C.chunked_attention_mode(budget = 1 << 30):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert len(calls) == fp32_math
    assert out.dtype == torch.bfloat16
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    torch.testing.assert_close(out.float(), ref, atol = 2e-2, rtol = 2e-2)
