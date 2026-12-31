# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# OpenAI-compatible Chat Completions (/chat/completions), with its media, tool-loop and container helpers.
#
# A part of routes/inference.py, not a module (its folder has no __init__.py on purpose):
# routes.inference runs this file with its own globals (see _run_part there), so every name used here
# is defined or imported in routes/inference.py or an earlier part. Never import it;
# scripts/inference_split/check_names.py checks that the names resolve.

# =====================================================================

# OpenAI-Compatible Chat Completions  (/chat/completions)
# =====================================================================


def _audio_decoder_is_available() -> bool:
    """Whether _decode_audio_base64 can run here; it needs torchaudio, which a
    GGUF-only install does not ship. find_spec keeps this off the import path."""
    try:
        from importlib.util import find_spec
        return find_spec("torchaudio") is not None
    except Exception:
        return False


def _decode_audio_base64(b64: str) -> "np.ndarray":
    """Decode base64 audio (any format) → float32 numpy array at 16kHz."""
    import torchaudio
    import tempfile
    import os
    from utils.media_playlist import refuse_playlist
    from utils.paths import ensure_dir, tmp_root

    raw = base64.b64decode(b64)
    # torchaudio and torchcodec open the file through FFmpeg, which follows playlist entries.
    refuse_playlist(raw)
    # torchaudio.load needs a path or file-like with a format hint; write a
    # temp file so it can auto-detect the format.
    with tempfile.NamedTemporaryFile(
        suffix = ".audio",
        delete = False,
        dir = str(ensure_dir(tmp_root())),
    ) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        # Compressed audio can hold hours of PCM; bound the decode rather than check after.
        try:
            probe = torchaudio.info(tmp_path)
            rate = int(getattr(probe, "sample_rate", 0) or 0)
            frames = int(getattr(probe, "num_frames", 0) or 0)
            channels = max(1, int(getattr(probe, "num_channels", 1) or 1))
        except Exception:  # noqa: BLE001 - a container info cannot read is still loadable
            rate, frames, channels = 0, 0, 1
        limit = rate * _audio_seconds_cap()
        if limit and frames > limit:
            raise _DecodedAudioTooLongError(
                f"decoded audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
            )
        # load() materializes all channels; only safe when length is known and fits the cap.
        if limit and frames and frames * channels <= _decoded_samples_cap():
            # Cap with both limits: info() may understate num_frames.
            read_frames = min(limit, _decoded_samples_cap() // channels)
            waveform, sr = torchaudio.load(tmp_path, num_frames = read_frames + 1)
        else:
            import torch
            try:
                samples, sr = _decode_audio_mono(raw)
            except RuntimeError:
                # torchaudio 2.9 load() decodes the whole file before slicing; bound via torchcodec instead.
                waveform, sr = _decode_audio_with_torchcodec(tmp_path)
            else:
                waveform = torch.from_numpy(samples).unsqueeze(0)
    finally:
        os.unlink(tmp_path)

    # Backstop for a container that reported neither rate nor length.
    if (sr > 0 and waveform.shape[-1] > sr * _audio_seconds_cap()) or (
        waveform.shape[-1] * waveform.shape[0] > _decoded_samples_cap()
    ):
        raise _DecodedAudioTooLongError(
            f"decoded audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
        )

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim = 0, keepdim = True)

    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq = sr, new_freq = 16000)
        waveform = resampler(waveform)

    return waveform.squeeze(0).numpy()


# base64 inflates ~4/3; _MAX_AUDIO_SECONDS bounds decoded length of compressed files.
_MAX_AUDIO_RAW_BYTES = STT_AUDIO_RAW_MAX_BYTES
_MAX_AUDIO_B64_CHARS = STT_AUDIO_B64_MAX_CHARS
# Padded base64 of the composer's 256 MB, rounded up (flooring refused exact-size files).
_MAX_VIDEO_BYTES = 256 * 1024 * 1024
# llama-server's HTTP layer refuses bodies over 100 MB, so a clip larger than this is transcoded first.
_LLAMA_VIDEO_FORWARD_BYTES = 64 * 1024 * 1024
_LLAMA_VIDEO_FORWARD_B64_CHARS = 4 * math.ceil(_LLAMA_VIDEO_FORWARD_BYTES / 3)
_VIDEO_OVER_FORWARD_BUDGET = (
    "Video is too large to send to the model even after compressing it. "
    "Trim it to a shorter clip and try again."
)
_MAX_VIDEO_B64_CHARS = 4 * math.ceil(_MAX_VIDEO_BYTES / 3)
# Longest scheme named back to the caller; bounds the scan over a megabytes-long clip.
_MAX_VIDEO_SCHEME_CHARS = 16
# llama-server's fetch follows redirects, so remote clips are refused entirely (SSRF).
# Each clip spawns ffprobe+ffmpeg; 4 bounds process launches per request.
_MAX_VIDEO_CLIPS_PER_REQUEST = 4
_REMOTE_VIDEO_REFUSAL = (
    400,
    "Remote video URLs are not supported. Send the clip as a data URI instead.",
)
_MAX_AUDIO_SECONDS = 30 * 60
# Byte and duration caps cover all clips together; the count bounds per-clip decode cost.
_MAX_AUDIO_CLIPS_PER_REQUEST = 8
_AUDIO_CLIP_B64_SLACK_CHARS = 64
# Duration cap is rate-relative; this bounds memory for high-rate containers.
_MAX_DECODED_SAMPLES = 48_000 * _MAX_AUDIO_SECONDS
# One streamed block across all channels; 4 MB float32, held twice.
_MAX_DECODE_BLOCK_SAMPLES = 1 << 20
# Resample slice, counted on the side with most samples: a few MB of float64 at any length.
_RESAMPLE_SLICE_SAMPLES = 1 << 18
_WAV_HEADER_BYTES = 44
_MIN_TRANSCODE_AUDIO_SAMPLE_RATE = 8000
# llama-server aborts (mtmd GGML_ASSERT) on audio that resamples to one sample.
_MIN_AUDIO_SECONDS = 0.001


class _DecodedAudioTooLongError(ValueError):
    """Decoded audio crossed the duration cap before it could be buffered."""


class _AudioTooShortError(ValueError):
    """A clip too short for llama-server to decode without aborting."""


_AUDIO_TOO_SHORT_DETAIL = "Audio is too short (min 1 ms)."


# (seconds, samples) the current decode may use: what earlier clips in the request left over.
_AUDIO_BUDGET_LEFT: "contextvars.ContextVar[Optional[tuple[int, int]]]" = contextvars.ContextVar(
    "_AUDIO_BUDGET_LEFT", default = None
)


def _audio_seconds_cap() -> int:
    left = _AUDIO_BUDGET_LEFT.get()
    return _MAX_AUDIO_SECONDS if left is None else min(left[0], _MAX_AUDIO_SECONDS)


def _decoded_samples_cap() -> int:
    left = _AUDIO_BUDGET_LEFT.get()
    if left is None or _MAX_AUDIO_SECONDS <= 0:
        return _MAX_DECODED_SAMPLES
    scaled = _MAX_DECODED_SAMPLES * _audio_seconds_cap() // _MAX_AUDIO_SECONDS
    return min(scaled, left[1])


def _decode_within(
    seconds_used: float,
    decode,
    *args,
    samples_used: int = 0,
):
    """Run ``decode`` capped to the duration and samples the earlier clips left."""
    seconds_left = math.ceil(_MAX_AUDIO_SECONDS - seconds_used)
    samples_left = _MAX_DECODED_SAMPLES - samples_used
    if seconds_left <= 0 or samples_left <= 0:
        raise _DecodedAudioTooLongError("combined audio exceeds the duration cap")
    token = _AUDIO_BUDGET_LEFT.set((seconds_left, samples_left))
    try:
        return decode(*args)
    finally:
        _AUDIO_BUDGET_LEFT.reset(token)


def _request_audio_clips(payload) -> list[str]:
    """Every recording the request carries, ``audio_base64`` first."""
    first = getattr(payload, "audio_base64", None)
    if not first:
        return []
    return [first, *(getattr(payload, "extra_audio_base64", None) or [])]


def _audio_too_large_detail(clip_count: int) -> str:
    if clip_count > 1:
        return "Audio files are too large (max ~25 MB per message, all files together)."
    return "Audio file is too large (max ~25 MB)."


def _request_audio_rejection(payload) -> Optional[tuple[int, str]]:
    """Refuse too many clips or too many combined bytes."""
    clips = _request_audio_clips(payload)
    if len(clips) > _MAX_AUDIO_CLIPS_PER_REQUEST:
        return (
            400,
            f"Too many audio files in one message (max {_MAX_AUDIO_CLIPS_PER_REQUEST}).",
        )
    # Slack for per-clip base64 padding and data: headers.
    budget = _MAX_AUDIO_B64_CHARS + _AUDIO_CLIP_B64_SLACK_CHARS * (len(clips) - 1)
    if sum(len(clip) for clip in clips) > budget:
        return (413, _audio_too_large_detail(len(clips)))
    return None


def _check_decoded_audio_budget(arrays: list) -> None:
    """Apply the duration cap to all decoded 16 kHz clips together."""
    if sum(len(array) for array in arrays) > 16000 * _MAX_AUDIO_SECONDS:
        raise _DecodedAudioTooLongError("combined audio exceeds the duration cap")


def _decode_audio_clips(clips: list[str]) -> list:
    """Decode clips in order, each capped to the duration the earlier ones left."""
    arrays: list = [_decode_audio_base64(clips[0])]
    for clip in clips[1:]:
        used = sum(len(array) for array in arrays) / 16000
        arrays.append(_decode_within(used, _decode_audio_base64, clip))
        _check_decoded_audio_budget(arrays)
    return arrays


def _audio_too_long_detail() -> str:
    """The one answer an overlong upload gets, whichever path found it out."""
    return f"Audio is too long (max {_MAX_AUDIO_SECONDS // 60} minutes)."


def _id3_tag_length(raw: bytes) -> int:
    """Bytes an ID3v2 tag takes before the first MPEG frame; its size bytes are synchsafe, top bit clear."""
    if len(raw) < 10 or raw[:3] != b"ID3" or any(byte & 0x80 for byte in raw[6:10]):
        return 0
    tag_size = 0
    for byte in raw[6:10]:
        tag_size = (tag_size << 7) | byte
    length = 10 + tag_size
    # ID3v2.4's optional footer is not included in the stored tag size.
    if raw[3] == 4 and raw[5] & 0x10:
        length += 10
    return length


def _sniff_audio_container(raw: bytes) -> Optional[str]:
    """Return 'wav' or 'mp3' if the bytes are a container llama-server accepts
    directly (so we can forward them untouched), else None (needs transcoding)."""
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "wav"

    frame_offset = _id3_tag_length(raw)

    # Only Layer III (01) is mp3; Layer II is 10 and ADTS AAC uses 00.
    if len(raw) >= frame_offset + 2:
        first, second = raw[frame_offset : frame_offset + 2]
        version = (second >> 3) & 0x03
        layer = (second >> 1) & 0x03
        is_mpeg_sync = first == 0xFF and (second & 0xE0) == 0xE0
        if is_mpeg_sync and version != 0x01 and layer == 0x01:
            return "mp3"

    # ID3-only or malformed data must be decoded; trusting the tag reintroduces MP2/AAC collision.
    return None


# Index 0 is "free" and 15 invalid; both read as 0.
_MPEG_LAYER3_BITRATES = {
    3: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0),
    2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0),
    0: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0),
}
_MPEG_SAMPLE_RATES = {
    3: (44_100, 48_000, 32_000, 0),
    2: (22_050, 24_000, 16_000, 0),
    0: (11_025, 12_000, 8_000, 0),
}


def _decode_audio_with_torchcodec(path: str) -> "tuple[Any, int]":
    """Last-resort bounded reader for torchaudio-only installs: reads a bounded range via torchcodec, or refuses."""
    try:
        from torchcodec.decoders import AudioDecoder
    except Exception as e:  # noqa: BLE001 - no bounded reader, so no read
        raise RuntimeError(
            "this audio format could not be decoded; run `unsloth studio update` "
            "to install PyAV or convert it to wav, mp3, ogg or flac"
        ) from e

    decoder = AudioDecoder(path)
    metadata = decoder.metadata
    rate = int(getattr(metadata, "sample_rate", 0) or 0)
    if rate <= 0:
        raise RuntimeError(
            "this audio file does not report a sample rate, so it cannot be "
            "decoded within the size limit; convert it to wav or mp3"
        )
    duration = float(getattr(metadata, "duration_seconds", 0.0) or 0.0)
    if duration > _audio_seconds_cap():
        raise _DecodedAudioTooLongError(
            f"decoded audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
        )
    # A second past the clock, so a container understating its duration is still cut.
    channels = max(1, int(getattr(metadata, "num_channels", 1) or 1))
    seconds = min(_audio_seconds_cap() + 1, _decoded_samples_cap() / (rate * channels) + 1)
    samples = decoder.get_samples_played_in_range(0.0, seconds)
    return samples.data, rate


_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE


def _wav_format_is_pcm(raw: bytes, body: int, size: int, format_tag: int) -> bool:
    """WAVE_FORMAT_EXTENSIBLE is PCM only via its SubFormat GUID, so the extension must be present."""
    if format_tag in (_WAVE_FORMAT_PCM, _WAVE_FORMAT_IEEE_FLOAT):
        return True
    if format_tag != _WAVE_FORMAT_EXTENSIBLE or size < 40 or body + 26 > len(raw):
        return False
    sub_format = int.from_bytes(raw[body + 24 : body + 26], "little")
    return sub_format in (_WAVE_FORMAT_PCM, _WAVE_FORMAT_IEEE_FLOAT)


def _wav_seconds(raw: bytes) -> Optional[float]:
    """Header arithmetic only, so a file forwarded without decoding can still be bounded."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    byte_rate = 0
    offset = 12
    while offset + 8 <= len(raw):
        chunk = raw[offset : offset + 4]
        size = int.from_bytes(raw[offset + 4 : offset + 8], "little")
        body = offset + 8
        if chunk == b"fmt " and size >= 16 and body + 16 <= len(raw):
            format_tag = int.from_bytes(raw[body : body + 2], "little")
            channels = int.from_bytes(raw[body + 2 : body + 4], "little")
            sample_rate = int.from_bytes(raw[body + 4 : body + 8], "little")
            declared_rate = int.from_bytes(raw[body + 8 : body + 12], "little")
            block_align = int.from_bytes(raw[body + 12 : body + 14], "little")
            bits = int.from_bytes(raw[body + 14 : body + 16], "little")
            if not _wav_format_is_pcm(raw, body, size, format_tag):
                # Only WAVE_FORMAT_PCM fixes blockAlign and byte rate; PCM math on other codecs understates length.
                return None
            # Measure frames as miniaudio does; trusting rate fields let inflated values hide length.
            frame_bytes = channels * bits // 8 if bits % 8 == 0 else block_align
            computed = sample_rate * frame_bytes
            byte_rate = computed or declared_rate
        elif chunk == b"data":
            if byte_rate <= 0:
                return None
            # Streaming writers may declare a size the file lacks; use the smaller.
            carried = len(raw) - body
            return (min(size, carried) if size else carried) / byte_rate
        # Chunks are padded to an even length, and the padding is not counted.
        offset = body + size + (size & 1)
    return None


def _mp3_trailer_length(raw: bytes, offset: int) -> int:
    """Counts only trailers with a stated length; matching TAG alone misread concatenated MP3 durations."""
    tail = raw[offset:]
    if tail[:3] == b"TAG":
        # ID3v1 and ID3v1.1 are both exactly 128 bytes.
        return 128 if len(tail) >= 128 else 0
    if tail[:3] == b"ID3":
        return _id3_tag_length(tail)
    if tail[:8] == b"APETAGEX" and len(tail) >= 32:
        # Size covers items + 32-byte footer, never the header.
        return int.from_bytes(tail[12:16], "little") + 32
    return 0


def _mp3_seconds(raw: bytes, cap: float) -> Optional[float]:
    """None when the walk cannot establish a length, such as unreadable bytes; the caller must bound it."""
    offset = _id3_tag_length(raw)
    seconds = 0.0
    frames = 0
    while offset + 4 <= len(raw):
        first, second, third = raw[offset], raw[offset + 1], raw[offset + 2]
        if first != 0xFF or (second & 0xE0) != 0xE0:
            break
        version = (second >> 3) & 0x03
        layer = (second >> 1) & 0x03
        if version == 0x01 or layer != 0x01:
            break
        bitrate = _MPEG_LAYER3_BITRATES[version][(third >> 4) & 0x0F] * 1000
        rate = _MPEG_SAMPLE_RATES[version][(third >> 2) & 0x03]
        if bitrate <= 0 or rate <= 0:
            break
        # MPEG-1 Layer III carries 1152 samples per frame, MPEG-2 and 2.5 half that.
        samples = 1152 if version == 0x03 else 576
        length = (samples // 8) * bitrate // rate + ((third >> 1) & 0x01)
        if length <= 4:
            break
        seconds += samples / rate
        frames += 1
        if seconds > cap:
            return seconds
        offset += length
    if not frames:
        return None
    # Longer tails must account for themselves to EOF, or unread bytes follow.
    while offset < len(raw):
        if len(raw) - offset < 4:
            return seconds
        length = _mp3_trailer_length(raw, offset)
        if length <= 0:
            return None
        offset += length
    return seconds


def _passthrough_audio_seconds(raw: bytes, container: str, cap: float) -> Optional[float]:
    """How long a container forwarded untouched runs, or None if unreadable."""
    if container == "wav":
        return _wav_seconds(raw)
    if container == "mp3":
        return _mp3_seconds(raw, cap)
    return None


def _mono_f32_to_wav_bytes(arr: "np.ndarray", sample_rate: int) -> bytes:
    """Stays torch-free for GGUF-only installs; the shared audio_codecs helper pulls torch in on import."""
    import io
    import numpy as np
    import wave

    if np.asarray(arr).size == 0:
        raise ValueError("decoded audio is empty")
    # One copy, then every stage in place to avoid whole-recording allocations.
    scratch = np.nan_to_num(np.asarray(arr, dtype = np.float32).ravel(), posinf = 0.0, neginf = 0.0)
    # Values are finite after the scrub, so min and max give the peak without an absolute-value copy.
    peak = max(abs(float(scratch.min())), abs(float(scratch.max())))
    if peak > 1.0:
        np.divide(scratch, peak, out = scratch)
    np.multiply(scratch, 32767.0, out = scratch)
    pcm = scratch.astype(np.int16)
    del scratch

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        # The array itself, not a bytes copy of it: wave casts the buffer.
        wf.writeframes(pcm)
    return buf.getvalue()


def _resample_mono_linear(arr: "np.ndarray", source_rate: int, target_rate: int) -> "np.ndarray":
    """Small numpy-only resampler for upload size limiting."""
    import numpy as np

    if source_rate <= 0 or target_rate <= 0 or source_rate == target_rate:
        return arr
    count = len(arr)
    if count == 0:
        return arr
    duration = count / float(source_rate)
    target_len = max(1, int(round(duration * target_rate)))
    if target_len == count:
        return arr
    # Build grid slices as index * step; full float64 grids were the largest transient.
    source_step = duration / count
    target_step = duration / target_len
    out = np.empty(target_len, dtype = np.float32)
    # Sized from the source window: np.interp widens that window to float64.
    ratio = max(1.0, count / target_len)
    slice_len = max(1, int(_RESAMPLE_SLICE_SAMPLES / ratio))
    for start in range(0, target_len, slice_len):
        stop = min(start + slice_len, target_len)
        target_x = np.arange(start, stop, dtype = np.float64) * target_step
        # Widened a sample each side so results match the whole-array pass.
        first = max(0, int(target_x[0] / source_step) - 1)
        last = min(count, int(target_x[-1] / source_step) + 3)
        source_x = np.arange(first, last, dtype = np.float64) * source_step
        out[start:stop] = np.interp(target_x, source_x, arr[first:last])
    return out


def _fit_transcoded_audio_to_wav_cap(
    arr: "np.ndarray",
    sample_rate: int,
    cap: Optional[int] = None,
) -> "tuple[np.ndarray, int]":
    """Downsample only when needed so transcoded WAV fits ``cap`` (default: the upload cap)."""
    cap = _MAX_AUDIO_RAW_BYTES if cap is None else cap
    if sample_rate <= 0:
        raise ValueError("decoded audio has an invalid sample rate")
    wav_bytes = _WAV_HEADER_BYTES + len(arr) * 2
    if wav_bytes <= cap:
        return arr, sample_rate

    duration = len(arr) / float(sample_rate)
    max_samples = max(1, (cap - _WAV_HEADER_BYTES) // 2)
    target_rate = int(max_samples // duration)
    if target_rate < _MIN_TRANSCODE_AUDIO_SAMPLE_RATE:
        raise ValueError("decoded audio exceeds the transcoded WAV size limit")
    target_rate = min(sample_rate, target_rate)
    fitted = _resample_mono_linear(arr, sample_rate, target_rate)
    if _WAV_HEADER_BYTES + len(fitted) * 2 > cap:
        raise ValueError("decoded audio exceeds the transcoded WAV size limit")
    return fitted, target_rate


def _decode_audio_mono_with_soundfile(raw: bytes) -> "tuple[np.ndarray, int]":
    """Decode libsndfile-supported audio in bounded blocks."""
    import io

    import numpy as np
    import soundfile as sf

    sample_count = 0
    joined = None
    with sf.SoundFile(io.BytesIO(raw)) as source:
        sample_rate = int(source.samplerate)
        if sample_rate <= 0:
            raise ValueError("decoded audio has an invalid sample rate")
        # Bound the block by channels too: blocks() allocates frames * channels.
        channels = max(1, int(getattr(source, "channels", 1) or 1))
        block_frames = max(1, min(sample_rate, 65_536, _MAX_DECODE_BLOCK_SAMPLES // channels))
        ceiling = _decoded_sample_ceiling(sample_rate)
        # Declared length is only a sizing hint, never trusted.
        declared = int(getattr(source, "frames", 0) or 0)
        if declared > ceiling:
            declared = 0
        for block in source.blocks(
            blocksize = block_frames,
            dtype = "float32",
            always_2d = False,
        ):
            sample_count += len(block)
            if sample_count > ceiling:
                raise _DecodedAudioTooLongError(
                    f"decoded audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
                )
            if block.ndim > 1:
                block = block.mean(axis = 1)
            if joined is None:
                joined = np.empty(min(max(len(block), 1), ceiling), dtype = np.float32)
            if sample_count > len(joined):
                # Double for amortised growth; adopt the declared length only after half is decoded, since an unread header can force a large allocation.
                target = max(sample_count, 2 * len(joined))
                if declared > target and sample_count * 2 >= declared:
                    target = declared
                grown = np.empty(min(target, ceiling), dtype = np.float32)
                grown[: sample_count - len(block)] = joined[: sample_count - len(block)]
                joined = grown
            # One append-only buffer keeps decode order (separate overflow lists reordered audio).
            joined[sample_count - len(block) : sample_count] = block
    if not sample_count:
        raise ValueError("audio container decoded to no samples")
    # A slice keeps the whole allocation alive; copy when the buffer was oversized.
    if sample_count * 2 < len(joined):
        return joined[:sample_count].copy(), sample_rate
    return joined[:sample_count], sample_rate


def _decoded_sample_ceiling(sample_rate: int) -> int:
    """Caps decoded samples at the smaller of the duration limit and a rate-independent sample count."""
    return min(sample_rate * _audio_seconds_cap(), _decoded_samples_cap())


def _av_expected_samples(container, sample_rate: int, ceiling: int) -> int:
    """The container duration is only a hint for the first allocation, clamped to the ceiling."""
    import av

    micros = getattr(container, "duration", None) or 0
    seconds = float(micros) / float(av.time_base) if micros > 0 else 0.0
    if seconds <= 0.0:
        stream = container.streams.audio[0]
        if stream.duration and stream.time_base:
            seconds = float(stream.duration * stream.time_base)
    if not (seconds > 0.0):
        # Nothing declared, so start at a minute and grow.
        seconds = 60.0
    return min(int(seconds * sample_rate) + 1, ceiling)


# An upload probed as a concat playlist would otherwise decode the files it names.
NO_PROTOCOLS = {"protocol_whitelist": "none"}


def _av_open(av, source, **extra):
    """Open ``source`` for reading with undecodable metadata ignored. PyAV 19 removed ``metadata_errors`` from ``av.open``, so passing it there raises TypeError before anything is read; retry without it."""
    try:
        return av.open(source, mode = "r", metadata_errors = "ignore", **extra)
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        # format = None is PyAV's own default (probe the container); spelling it keeps this call
        # distinguishable from Path.open for the text-encoding lint.
        return av.open(source, mode = "r", format = None, **extra)


def _decode_audio_mono_with_av(raw: bytes) -> "tuple[np.ndarray, int]":
    """Decode an audio container with PyAV's bundled FFmpeg libraries."""
    import io

    import av
    import numpy as np

    # Write blocks into one buffer: collecting then joining kept two copies resident.
    joined = None
    sample_rate = 0
    sample_count = 0
    ceiling = 0
    resampler = None

    def append_resampled(resampled) -> None:
        nonlocal joined, sample_count
        block = resampled.to_ndarray().reshape(-1)
        sample_count += len(block)
        if sample_count > ceiling:
            raise _DecodedAudioTooLongError(
                f"decoded audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
            )
        if sample_count > len(joined):
            # Doubling amortises growth; clamp it to the ceiling too.
            grown = np.empty(min(max(sample_count, 2 * len(joined)), ceiling), dtype = np.float32)
            grown[: sample_count - len(block)] = joined[: sample_count - len(block)]
            joined = grown
        joined[sample_count - len(block) : sample_count] = block

    with _av_open(av, io.BytesIO(raw), options = NO_PROTOCOLS) as container:
        if not container.streams.audio:
            raise ValueError("audio container has no audio stream")
        for frame in container.decode(audio = 0):
            if resampler is None:
                sample_rate = int(frame.sample_rate or 0)
                if sample_rate <= 0:
                    raise ValueError("decoded audio has an invalid sample rate")
                resampler = av.AudioResampler(
                    format = "flt",
                    layout = "mono",
                    rate = sample_rate,
                )
                ceiling = _decoded_sample_ceiling(sample_rate)
                joined = np.empty(
                    _av_expected_samples(container, sample_rate, ceiling), dtype = np.float32
                )
            for resampled in resampler.resample(frame):
                append_resampled(resampled)
        if resampler is not None:
            for resampled in resampler.resample(None):
                append_resampled(resampled)
    if not sample_count:
        raise ValueError("audio container decoded to no samples")
    # A slice pins the whole buffer, so copy when the declared duration overstated it (under half used).
    if sample_count * 2 < len(joined):
        return joined[:sample_count].copy(), sample_rate
    return joined[:sample_count], sample_rate


def _decode_audio_mono(raw: bytes) -> "tuple[np.ndarray, int]":
    """Decode audio bytes to (mono float32 array, native sample_rate).

    soundfile (libsndfile) reads wav/mp3/ogg/flac in bounded blocks. PyAV is
    installed in every Studio environment and uses its bundled FFmpeg libraries
    for containers including m4a/webm/WMA/AMR. librosa remains the final fallback
    in full ML environments, but is absent from no-torch GGUF-only installs.
    """
    from utils.media_playlist import refuse_playlist

    # Checked once up front so no decoder below, the librosa fallback included, sees a playlist.
    refuse_playlist(raw)
    try:
        arr, sr = _decode_audio_mono_with_soundfile(raw)
    except _DecodedAudioTooLongError:
        raise
    except Exception:
        try:
            arr, sr = _decode_audio_mono_with_av(raw)
        except _DecodedAudioTooLongError:
            raise
        except Exception as av_error:
            try:
                import librosa
            except ModuleNotFoundError:
                raise RuntimeError(
                    "this audio format could not be decoded; run `unsloth studio update` "
                    "to install PyAV or convert it to wav, mp3, ogg or flac"
                ) from av_error
            import os
            import tempfile
            from utils.paths import ensure_dir, tmp_root

            with tempfile.NamedTemporaryFile(
                suffix = ".audio",
                delete = False,
                dir = str(ensure_dir(tmp_root())),
            ) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            try:
                # Native rate first so the window bounds samples as well as seconds.
                try:
                    probe_rate = int(librosa.get_samplerate(tmp_path) or 0)
                except Exception:  # noqa: BLE001 - handled below
                    probe_rate = 0
                if probe_rate <= 0:
                    # Without the rate no window bounds the read; this is the last fallback.
                    raise RuntimeError(
                        "this audio file does not report a sample rate, so it cannot "
                        "be decoded within the size limit; convert it to wav or mp3"
                    )
                window = min(
                    float(_audio_seconds_cap() + 1), _decoded_samples_cap() / probe_rate + 1
                )
                arr, sr = librosa.load(tmp_path, sr = None, mono = True, duration = window)
            finally:
                os.unlink(tmp_path)
    if arr.ndim > 1:
        arr = arr.mean(axis = 1)
    if (sr > 0 and len(arr) > sr * _audio_seconds_cap()) or len(arr) > _decoded_samples_cap():
        raise _DecodedAudioTooLongError(
            f"decoded audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
        )
    return arr, sr


def _prepare_audio_for_llama(b64: str) -> tuple[str, str]:
    """Passes wav and mp3 through untouched, since llama-server takes only those; others become mono WAV. Blocking: call via a thread from async paths."""
    return _prepare_audio_clips_for_llama([b64])[0]


def _prepare_audio_clips_for_llama(clips: list[str]) -> list[tuple[str, str]]:
    """Clips share one byte and duration budget, so the result ignores attachment order. Blocking: call via a thread from async paths."""
    stripped = [_strip_audio_data_uri(clip) for clip in clips]
    raws = [base64.b64decode(clip) for clip in stripped]
    passthrough = [_llama_passthrough_audio(raw) for raw in raws]
    wav_budget = _MAX_AUDIO_RAW_BYTES - sum(
        len(raw) for raw, kept in zip(raws, passthrough) if kept is not None
    )
    total_seconds = 0.0
    samples_held = 0
    decoded: dict[int, tuple] = {}
    for index, (raw, kept) in enumerate(zip(raws, passthrough)):
        if kept is not None:
            seconds = kept[1]
        else:
            arr, sr = (
                _decode_within(total_seconds, _decode_audio_mono, raw, samples_used = samples_held)
                if index
                else _decode_audio_mono(raw)
            )
            decoded[index] = (arr, sr)
            samples_held += len(arr)
            seconds = len(arr) / float(sr) if sr else 0.0
        if seconds < _MIN_AUDIO_SECONDS:
            raise _AudioTooShortError(_AUDIO_TOO_SHORT_DETAIL)
        total_seconds += seconds
        if total_seconds > _MAX_AUDIO_SECONDS:
            raise _DecodedAudioTooLongError(
                f"audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
            )
    shared_rate = (
        _shared_wav_rate([(len(a), sr) for a, sr in decoded.values()], wav_budget)
        if len(decoded) > 1
        else None
    )
    prepared: list[tuple[str, str]] = []
    for index, (clip, kept) in enumerate(zip(stripped, passthrough)):
        if kept is not None:
            prepared.append((clip, kept[0]))
            continue
        arr, sr = decoded.pop(index)
        if shared_rate is None:
            arr, sr = _fit_transcoded_audio_to_wav_cap(arr, sr, cap = wav_budget)
        elif shared_rate < sr:
            if shared_rate < _MIN_TRANSCODE_AUDIO_SAMPLE_RATE:
                raise ValueError("decoded audio exceeds the transcoded WAV size limit")
            arr, sr = _resample_mono_linear(arr, sr, shared_rate), shared_rate
        prepared.append((base64.b64encode(_mono_f32_to_wav_bytes(arr, sr)).decode("ascii"), "wav"))
    return prepared


def _shared_wav_rate(clips: list[tuple[int, int]], budget: int) -> int:
    """Highest rate at which every (samples, rate) clip, capped to it, fits ``budget`` as WAV."""

    def samples_at(n: int, sr: int, rate: int) -> int:
        # _resample_mono_linear's own output length, so the budget holds exactly.
        return n if rate >= sr or sr <= 0 else max(1, int(round(n / float(sr) * rate)))

    def total(rate: int) -> int:
        return sum(_WAV_HEADER_BYTES + 2 * samples_at(n, sr, rate) for n, sr in clips)

    low, high = 0, max(sr for _, sr in clips)
    if total(high) <= budget:
        return high
    while low < high:
        mid = (low + high + 1) // 2
        if total(mid) <= budget:
            low = mid
        else:
            high = mid - 1
    return low


def _strip_audio_data_uri(b64: str) -> str:
    if b64.startswith("data:"):
        return b64.split(",", 1)[1] if "," in b64 else ""
    return b64


def _llama_passthrough_audio(raw: bytes) -> Optional[tuple[str, float]]:
    """(container, seconds) if the upload can be forwarded as is, else None."""
    passthrough = _sniff_audio_container(raw)
    if passthrough is None:
        return None
    # Forwarding skips the bounded decoders: cap duration from headers (16 kbps MP3 = hours).
    seconds = _passthrough_audio_seconds(raw, passthrough, _MAX_AUDIO_SECONDS)
    if seconds is not None and seconds > _MAX_AUDIO_SECONDS:
        raise _DecodedAudioTooLongError(
            f"audio exceeds the {_MAX_AUDIO_SECONDS // 60}-minute limit"
        )
    # No stated length (junk MPEG bytes, WAV without data chunk) means decode, not forward.
    if seconds is None:
        return None
    return passthrough, seconds


_VIDEO_INPUT_REFUSAL = (
    "Video input is only supported on a local GGUF or MLX model with video support, "
    "or a custom OpenAI-compatible connection."
)
_VIDEO_NEEDS_FFMPEG_DETAIL = (
    "This model takes video, but ffmpeg and ffprobe were not found in llama-server's search path. "
    "Install FFmpeg so both are on PATH, or correct --video-ffmpeg-dir / "
    "LLAMA_ARG_VIDEO_FFMPEG_DIR if configured. Then restart Ganjalf and reload the model."
)


def _local_video_clips(payload, model_info) -> list[str]:
    """Serves video_url parts the same as the legacy field, in request order; refuses a model with
    no video input."""
    if not model_info.get("has_video_input"):
        raise HTTPException(status_code = 400, detail = _VIDEO_INPUT_REFUSAL)
    clips = _request_video_clips(payload)
    if not clips:
        raise HTTPException(status_code = 400, detail = "Could not read the provided video file.")
    # MLX would move an older-turn clip onto the newest turn.
    if _video_is_on_an_older_turn(payload):
        raise HTTPException(
            status_code = 400,
            detail = "A video must be attached to the latest message on this model.",
        )
    # The pre-switch validation may not have run; count, scheme and size are refused here too.
    rejection = _request_video_rejection(payload)
    if rejection is not None:
        raise HTTPException(status_code = rejection[0], detail = rejection[1])
    served = []
    for clip in clips:
        video_b64, rejection = _video_b64_rejection(clip)
        if rejection is not None:
            raise HTTPException(status_code = rejection[0], detail = rejection[1])
        served.append(video_b64)
    return served


def _video_payload_chars(clip: str) -> int:
    """Base64 length without the data URI header, measured rather than sliced."""
    if clip[:5].lower() != "data:":
        return len(clip)
    comma = clip.find(",")
    return len(clip) - comma - 1 if comma != -1 else 0


def _video_size_rejection(clip: str) -> Optional[tuple[int, str]]:
    """Measures the payload length without slicing, which copied the whole clip on every validation pass."""
    payload_len = _video_payload_chars(clip)
    if not payload_len:
        return (400, "Could not read the provided video file.")
    if payload_len > _MAX_VIDEO_B64_CHARS:
        return (413, "Video file is too large (max 256 MB).")
    return None


def _video_b64_rejection(video_b64: str) -> tuple[str, Optional[tuple[int, str]]]:
    """Strips the data URI header before the size check, so the header does not count against the limit."""
    if video_b64[:5].lower() == "data:":
        video_b64 = video_b64.split(",", 1)[1] if "," in video_b64 else ""
    if not video_b64:
        return "", (400, "Could not read the provided video file.")
    if len(video_b64) > _MAX_VIDEO_B64_CHARS:
        return video_b64, (413, "Video file is too large (max 256 MB).")
    return video_b64, None


def _inject_video_part(messages: list[dict], video_b64: str) -> None:
    """Attaches the container, not frames: llama-server samples the clip into frames itself via mtmd."""
    part = {"type": "input_video", "input_video": {"data": video_b64}}
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, list):
                content.append(part)
            else:
                msg["content"] = [{"type": "text", "text": content or ""}, part]
            return


def _reject_unsupported_content_parts(payload) -> None:
    """Refuses unknown content parts here, since the external proxy would drop them silently."""
    for msg in payload.messages:
        if not isinstance(msg.content, list):
            continue
        for part in msg.content:
            if isinstance(part, UnknownContentPart):
                _raise_unsupported_openai_parameter(
                    "messages",
                    f"Message content parts of type '{part.type}' are not supported.",
                )
    _reject_misplaced_audio_parts(payload)


def _reject_misplaced_audio_parts(payload) -> None:
    """Checks audio placement before routing, so a doomed request cannot evict the resident model first."""
    last_user = None
    for index, msg in enumerate(payload.messages):
        if msg.role == "user":
            last_user = index
    # Only user turns can carry a recording; the lift also clears assistant-history clips, and says so.
    for msg in payload.messages:
        if msg.role == "user" or not isinstance(msg.content, list):
            continue
        if any(isinstance(part, InputAudioContentPart) for part in msg.content):
            _raise_unsupported_openai_parameter(
                "messages",
                f"Audio input is supported on a user message, not on a '{msg.role}' one.",
            )
    parts = [
        (index, part)
        for index, msg in enumerate(payload.messages)
        if isinstance(msg.content, list) and msg.role == "user"
        for part in msg.content
        if isinstance(part, InputAudioContentPart)
    ]
    if len(parts) > _MAX_AUDIO_CLIPS_PER_REQUEST:
        _raise_unsupported_openai_parameter(
            "messages",
            f"At most {_MAX_AUDIO_CLIPS_PER_REQUEST} audio recordings per request are supported, "
            f"and this one carries {len(parts)}.",
        )
    if any(index != last_user for index, _ in parts):
        _raise_unsupported_openai_parameter(
            "messages",
            "Audio input is supported on the latest user message, and this one carries it on an "
            "earlier turn. Re-send the recording on the current turn.",
        )


def _messages_have_input_audio(messages) -> bool:
    return any(
        isinstance(getattr(msg, "content", None), list)
        and any(isinstance(part, InputAudioContentPart) for part in msg.content)
        for msg in messages
    )


def _messages_have_embedded_image(messages) -> bool:
    """True only for inline base64 image data URLs."""
    for msg in messages:
        content = getattr(msg, "content", None)
        if not isinstance(content, list):
            continue
        for part in content:
            if getattr(part, "type", None) != "image_url":
                continue
            url = getattr(getattr(part, "image_url", None), "url", None)
            if isinstance(url, str) and url.startswith("data:"):
                return True
    return False


def _normalise_chat_content_parts(payload) -> None:
    """Lifts input_audio parts onto the audio fields the safety checks read; an explicit field still
    wins."""
    lifted: list[str] = []
    for msg in payload.messages:
        if not isinstance(msg.content, list):
            continue
        kept = []
        for part in msg.content:
            if isinstance(part, InputAudioContentPart):
                if msg.role == "user" and part.input_audio.data:
                    lifted.append(part.input_audio.data)
                continue
            kept.append(part)
        if len(kept) != len(msg.content):
            msg.content = kept
    if lifted and not getattr(payload, "audio_base64", None):
        payload.audio_base64 = lifted[0]
        payload.extra_audio_base64 = lifted[1:] or None


def _message_video_urls(messages) -> list[str]:
    urls: list[str] = []
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, VideoContentPart):
                urls.append(part.video_url.url)
            elif isinstance(part, dict) and part.get("type") == "video_url":
                video_url = part.get("video_url")
                url = video_url.get("url") if isinstance(video_url, dict) else video_url
                urls.append(url if isinstance(url, str) else "")
    return urls


def _video_is_on_an_older_turn(payload) -> bool:
    """True if a video part sits on an older turn, which non-GGUF moves to the newest turn."""
    messages = getattr(payload, "messages", None) or []
    roles = [m.get("role") if isinstance(m, dict) else getattr(m, "role", None) for m in messages]
    if "user" not in roles:
        return False
    return bool(_message_video_urls(messages[: len(roles) - 1 - roles[::-1].index("user")]))


def _request_video_clips(payload) -> list[str]:
    legacy = getattr(payload, "video_base64", None)
    return ([legacy] if legacy else []) + _message_video_urls(getattr(payload, "messages", None))


def _request_has_video(payload) -> bool:
    return bool(_request_video_clips(payload))


def _is_remote_video(url: str) -> bool:
    # Schemes are case-insensitive and a clip is megabytes: read the prefix, not a copy.
    return url[:8].lower().startswith(("http://", "https://"))


def _video_scheme_rejection(clip: str) -> Optional[tuple[int, str]]:
    """Refuse a clip whose URL names a scheme neither we nor llama-server should honour.

    ``handle_media`` reads ``input_video`` as ``data`` else ``url`` and treats the one string it
    finds the same way, honouring ``file://`` under ``--media-path``. Forwarding such a clip as
    opaque payload is therefore still a local file read, so refuse it by name instead.
    """
    if not clip or _is_remote_video(clip):
        return None
    if clip[:5].lower() == "data:":
        # Skip every data: header (bounded) and judge what follows like any other clip.
        pos = 0
        while clip[pos : pos + 5].lower() == "data:":
            comma = clip.find(",", pos, pos + 256)
            if comma < 0:
                # No payload separator within a real header's length: never forward it as data.
                return (400, "Unsupported video payload in data URI. Send the clip as base64 data.")
            pos = comma + 1
        rest = clip[pos : pos + _MAX_VIDEO_SCHEME_CHARS + 1]
        if ":" not in rest:
            return None
        return (
            _REMOTE_VIDEO_REFUSAL
            if _is_remote_video(rest)
            else (
                400,
                "Unsupported video payload in data URI. Send the clip as base64 data.",
            )
        )
    # ':' is not in the base64 alphabet, so an early colon marks a URL, not payload.
    head = clip[: _MAX_VIDEO_SCHEME_CHARS + 1]
    if ":" not in head:
        return None
    return (
        400,
        f"Unsupported video URL scheme ('{head.split(':', 1)[0]}:'). Send the clip as a data URI.",
    )


def _request_video_rejection(payload) -> Optional[tuple[int, str]]:
    clips = _request_video_clips(payload)
    # Count bounds ffprobe/ffmpeg launches; tiny clips stay under the byte cap.
    if len(clips) > _MAX_VIDEO_CLIPS_PER_REQUEST:
        return (
            400,
            f"Too many videos in one request (max {_MAX_VIDEO_CLIPS_PER_REQUEST}).",
        )
    total = 0
    for clip in clips:
        if _is_remote_video(clip):
            return _REMOTE_VIDEO_REFUSAL
        rejection = _video_scheme_rejection(clip)
        if rejection is not None:
            return rejection
        rejection = _video_size_rejection(clip)
        if rejection is not None:
            return rejection
        total += _video_payload_chars(clip)
        # And bytes bound the per-clip transcode cost the count cannot see.
        if total > _MAX_VIDEO_B64_CHARS:
            return (413, "Videos are too large (max 256 MB per request).")
    return None


async def _shrink_clip_for_llama(video_b64: str, llama_backend) -> str:
    """Transcodes before llama-server samples frames, so the explicit rate must reach the transcode."""
    process_env = getattr(llama_backend, "_process_env", None)
    child_env = (
        process_env[1]
        if process_env is not None and process_env[0] is getattr(llama_backend, "_process", None)
        else None
    )
    try:
        shrunk = await asyncio.to_thread(
            shrink_video_for_llama,
            video_b64,
            _LLAMA_VIDEO_FORWARD_BYTES,
            sampled_fps = requested_video_fps(getattr(llama_backend, "extra_args", None)),
            ffmpeg_dir = getattr(llama_backend, "_video_ffmpeg_dir", None),
            env = child_env,
        )
    except Exception as e:
        # The helper absorbs ffmpeg errors, so a raw 500 would leak the monitor row; reject with a 400.
        logger.warning("Video preprocessing failed: %s", e, exc_info = True)
        raise HTTPException(
            status_code = 400, detail = "Could not process the provided video file."
        ) from None
    return shrunk


def _forwarded_video_chars(messages: list[dict]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_video":
                data = (part.get("input_video") or {}).get("data")
                total += len(data) if isinstance(data, str) else 0
    return total


async def _shrink_video_parts(messages: list[dict], llama_backend) -> None:
    """Transcodes video_url parts in place, before translation renames them, so a part matches the legacy field's resolution."""
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "video_url":
                continue
            video_url = part.get("video_url")
            url = video_url.get("url") if isinstance(video_url, dict) else video_url
            url = url if isinstance(url, str) else ""
            if _is_remote_video(url) or _video_scheme_rejection(url) is not None:
                continue  # _translate_video_parts refuses these by name a moment later.
            clip, rejection = _video_b64_rejection(url)
            if rejection is not None:
                continue
            part["video_url"] = {"url": await _shrink_clip_for_llama(clip, llama_backend)}


_VIDEO_URL_PROVIDER_TYPES = frozenset({"custom", "vllm", "llama_cpp", "ollama"})


async def _external_video_url(clip: str) -> str:
    bare = _video_b64_rejection(clip)[0]
    shrunk = await _shrink_clip_for_llama(bare, None)
    if shrunk != bare:
        return f"data:video/x-matroska;base64,{shrunk}"
    return clip if clip[:5].lower() == "data:" else f"data:video/mp4;base64,{bare}"


async def _forward_external_video(messages: list[dict], legacy_clip: Optional[str]) -> None:
    if legacy_clip:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content")
                if not isinstance(content, list):
                    content = msg["content"] = [{"type": "text", "text": content or ""}]
                content.append({"type": "video_url", "video_url": {"url": legacy_clip}})
                break
    for msg in messages:
        for part in msg.get("content") if isinstance(msg.get("content"), list) else []:
            if isinstance(part, dict) and part.get("type") == "video_url":
                part["video_url"] = {"url": await _external_video_url(part["video_url"]["url"])}


def _translate_video_parts(messages: list[dict]) -> None:
    """Rewrite ``video_url`` parts in place as llama-server's ``input_video``, always as bytes."""
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "video_url":
                continue
            video_url = part.get("video_url")
            url = video_url.get("url") if isinstance(video_url, dict) else video_url
            url = url if isinstance(url, str) else ""
            # Restated because the rejection above runs only on pre-switch validation; no other route may hand llama-server a URL to dial.
            if _is_remote_video(url):
                raise HTTPException(
                    status_code = _REMOTE_VIDEO_REFUSAL[0], detail = _REMOTE_VIDEO_REFUSAL[1]
                )
            scheme_rejection = _video_scheme_rejection(url)
            if scheme_rejection is not None:
                raise HTTPException(status_code = scheme_rejection[0], detail = scheme_rejection[1])
            part.clear()
            part.update(
                {"type": "input_video", "input_video": {"data": _video_b64_rejection(url)[0]}}
            )


def _inject_audio_part(messages: list[dict], audio_b64: str, audio_format: str) -> None:
    """Audio rides in the message list like image_url, so plain and tool-calling paths both receive it."""
    part = {
        "type": "input_audio",
        "input_audio": {"data": audio_b64, "format": audio_format},
    }
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, list):
                content.append(part)
            else:
                msg["content"] = [{"type": "text", "text": content or ""}, part]
            return


def _extract_content_parts(
    messages: list,
    structured: bool = False,
    *,
    keep_tool_images: bool = False,
) -> tuple[str, list[dict], "Union[Optional[str], list[str]]"]:
    """Splits messages into system text, chat turns and images: newest image base64, or every served image in document order when structured."""
    system_parts: list[str] = []
    chat_messages: list[dict] = []
    latest_image_b64: Optional[str] = None
    latest_user_image_b64: Optional[str] = None
    served_images: list[str] = []

    _resolved_tool_names = _mcp_resolve_tool_names(messages)
    for _msg_index, msg in enumerate(messages):
        # ── System / developer messages → extract as system_prompt ────────
        if msg.role in ("system", "developer"):
            if isinstance(msg.content, str):
                system_parts.append(msg.content)
            elif isinstance(msg.content, list):
                # Unlikely but handle: join text parts
                system_parts.append("\n".join(p.text for p in msg.content if p.type == "text"))
            continue

        # ── User / assistant messages ─────────────────────────
        if structured and isinstance(msg.content, list):
            parts, payloads = _conversation_with_image_markers([msg])
            served_images.extend(payloads)
            chat_messages.append(dict(parts[0]))
            continue

        combined_text: Optional[str] = None
        if isinstance(msg.content, str):
            # Plain string content - pass through
            combined_text = msg.content
        elif isinstance(msg.content, list):
            # Multimodal content parts
            text_parts: list[str] = []
            message_image_b64: Optional[str] = None
            for part in msg.content:
                if part.type == "text":
                    text_parts.append(part.text)
                elif part.type == "image_url":
                    url = part.image_url.url
                    if url.startswith("data:"):
                        # A payloadless data URL must not displace a real image from an earlier turn.
                        part_b64 = url.partition(",")[2]
                        if part_b64:
                            # First within a message, matching findLatestUserImageBase64 (chat-adapter.ts).
                            if message_image_b64 is None:
                                message_image_b64 = part_b64
                        else:
                            logger.warning(
                                f"Ignoring image URL with no base64 payload: {url[:80]}..."
                            )
                    else:
                        logger.warning(
                            f"Dropping a remote image URL while flattening to text: {url[:80]}..."
                        )
            # Latest message wins: send the image just attached, not the thread's first.
            if message_image_b64 is not None:
                latest_image_b64 = message_image_b64
                if msg.role == "user":
                    latest_user_image_b64 = message_image_b64
            combined_text = "\n".join(text_parts) if text_parts else ""
        elif msg.role == "assistant" and msg.reasoning_content:
            # Reasoning-only turns still need a message for templates using reasoning_content.
            combined_text = ""
        elif msg.role == "assistant" and msg.tool_calls:
            combined_text = ""

        if combined_text is None:
            continue
        if msg.role == "tool" and not keep_tool_images:
            # Exact split: tool text may contain the marker line without an envelope.
            combined_text = split_mcp_images(combined_text)[0]
        chat_message = {"role": msg.role, "content": combined_text}
        # Keep the name: promote_history reads it to verify an MCP envelope's origin, and an unnamed tool message bypasses that check.
        if msg.name:
            chat_message["name"] = msg.name
        if msg.role == "tool":
            _tool_name = getattr(msg, "name", None) or _resolved_tool_names.get(_msg_index)
            if isinstance(_tool_name, str) and _tool_name:
                chat_message["name"] = _tool_name
        if msg.role == "assistant" and msg.reasoning_content:
            chat_message["reasoning_content"] = msg.reasoning_content
        if msg.tool_calls:
            chat_message["tool_calls"] = msg.tool_calls
        if msg.tool_call_id:
            chat_message["tool_call_id"] = msg.tool_call_id
        chat_messages.append(chat_message)

    # Gated so a history without tool calls renders exactly as before.
    if any(m.get("tool_calls") for m in chat_messages):
        chat_messages = _strip_provider_synthetic_tool_history(chat_messages)

    # A user's attachment outranks an assistant-generated one.
    return (
        "\n\n".join(p for p in system_parts if p),
        # Mappings, not JSON strings: Qwen3.5's template renders string arguments as nothing.
        _structured_tool_history_for_local_template(chat_messages),
        served_images if structured else (latest_user_image_b64 or latest_image_b64),
    )


async def _extract_content_parts_async(messages: list, **kwargs):
    """The same, off the shared loop when a tool result carries the envelope marker:
    stripping it is the exact split, a json-load of a permitted 12 MB array, and the
    awaited audio, count and safetensors callers must not do that on the loop."""
    if _messages_mention_mcp_images(messages):
        return await asyncio.to_thread(_extract_content_parts, messages, **kwargs)
    return _extract_content_parts(messages, **kwargs)


def _user_ordinal_supplying_the_image(messages: list) -> Optional[int]:
    """Ordinal among user turns, not message index (passthrough folds system turns), of the turn that supplied the image; may predate the newest."""
    ordinal = None
    seen = 0
    for msg in messages:
        if msg.role != "user":
            continue
        if isinstance(msg.content, list):
            for part in msg.content:
                if part.type != "image_url":
                    continue
                url = getattr(getattr(part, "image_url", None), "url", "") or ""
                if url.startswith("data:") and url.partition(",")[2]:
                    ordinal = seen
                    break
        seen += 1
    return ordinal


def _mark_image_owner_turn(
    messages: list,
    ordinal: int,
    marked_at: "list | None" = None,
) -> list:
    """Puts the image part ahead of its owning user turn, since positional processors bind in order."""
    marked = list(messages)
    seen = 0
    for index, message in enumerate(marked):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        if seen == ordinal:
            if marked_at is not None:
                marked_at.append(index)
            body = message.get("content")
            if isinstance(body, str):
                marked[index] = {
                    **message,
                    "content": [{"type": "image"}, {"type": "text", "text": body}],
                }
            break
        seen += 1
    return marked


def _images_in_last_user_message(messages: list) -> int:
    """Counts images on the newest user turn only; only the answered turn decides multi-image calls."""
    for msg in reversed(messages):
        if msg.role != "user":
            continue
        if not isinstance(msg.content, list):
            return 0
        return sum(1 for part in msg.content if part.type == "image_url")
    return 0


def _legacy_image_is_distinct(payload) -> bool:
    """True if image_base64 is not Studio's echo of the latest user image; other images do not match."""
    image = getattr(payload, "image_base64", None)
    if not image:
        return False
    return _latest_user_image_payload(getattr(payload, "messages", None)) != image


def _latest_user_image_payload(messages) -> "Optional[str]":
    """Newest user turn first; an empty image part does not end the scan, matching the frontend's walk."""
    for msg in reversed(list(messages or ())):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        if role != "user" or not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict):
                if part.get("type") != "image_url":
                    continue
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
            else:
                if getattr(part, "type", None) != "image_url":
                    continue
                url = getattr(getattr(part, "image_url", None), "url", None)
            if not isinstance(url, str):
                continue
            encoded = url.partition(",")[2] if url.startswith("data:") else url
            if encoded:
                return encoded
    return None


def _part_attr(part, name):
    return part.get(name) if isinstance(part, dict) else getattr(part, name, None)


def _image_part_payload(part) -> "Optional[str]":
    """Shared, so extraction, the tool rebuild and the preflight agree on what is servable."""
    if _part_attr(part, "type") != "image_url":
        return None
    image_url = _part_attr(part, "image_url")
    url = image_url.get("url") if isinstance(image_url, dict) else getattr(image_url, "url", None)
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    return url.partition(",")[2] or None


def _conversation_with_image_markers(messages) -> tuple[list[dict], list[str]]:
    """Markers stay where they stood: the backend binds pixel values to image tokens by position."""
    rebuilt: list[dict] = []
    payloads: list[str] = []
    for message in messages or ():
        plain = message if isinstance(message, dict) else message.model_dump(exclude_none = True)
        content = plain.get("content")
        if not isinstance(content, list):
            rebuilt.append(plain)
            continue
        parts = []
        for part in content:
            if _part_attr(part, "type") == "image_url":
                # User turns only: several templates leave an assistant's own image unmarked.
                served = _image_part_payload(part) if plain.get("role") == "user" else None
                if served is not None:
                    payloads.append(served)
                    parts.append({"type": "image"})
                # Otherwise dropped: a part left here claims a marker nothing can bind.
                continue
            if _part_attr(part, "type") != "text":
                # Text and image only: local templates (e.g. mistral3) raise on other part types.
                continue
            parts.append(part)
        rebuilt.append({**plain, "content": parts})
    return rebuilt, payloads


def _serves_several_images(backend) -> bool:
    entry = (getattr(backend, "models", None) or {}).get(
        getattr(backend, "active_model_name", None), {}
    )
    return bool((entry.get("chat_template_info") or {}).get("accepts_multiple_images"))


def _serve_legacy_image_on_the_newest_turn(
    messages: list[dict], payloads: list[str], encoded: str
) -> list[str]:
    newest = len(messages)
    for position in range(len(messages) - 1, -1, -1):
        if messages[position].get("role") == "user":
            newest = position
            break

    marker = {"type": "image"}
    if newest == len(messages):
        messages.append({"role": "user", "content": [marker]})
    else:
        content = messages[newest].get("content")
        messages[newest] = {
            **messages[newest],
            "content": (
                [*content, marker]
                if isinstance(content, list)
                else [{"type": "text", "text": content or ""}, marker]
            ),
        }
    return [*payloads, encoded]


def _newest_turn_shows_more_images_than_it_sends(messages, legacy_is_distinct: bool) -> bool:
    """The shape the one-image-per-message refusal answers, rather than answering about the rest."""
    for message in reversed(messages or ()):
        role = message.get("role") if isinstance(message, dict) else message.role
        if role != "user":
            continue
        content = message.get("content") if isinstance(message, dict) else message.content
        if not isinstance(content, list):
            return False
        parts = [part for part in content if _part_attr(part, "type") == "image_url"]
        if len(parts) + int(legacy_is_distinct) < 2:
            return False
        return any(_image_part_payload(part) is None for part in parts)
    return False


def _local_image_payloads_from_messages(messages) -> list[str]:
    """All data-URL image payloads in OpenAI-format messages."""
    encoded_images = []
    for message in messages or ():
        content = message.get("content") if isinstance(message, dict) else message.content
        if not isinstance(content, list):
            continue
        for part in content:
            part_type = part.get("type") if isinstance(part, dict) else part.type
            if part_type != "image_url":
                continue
            image_url = part.get("image_url") if isinstance(part, dict) else part.image_url
            url = image_url.get("url") if isinstance(image_url, dict) else image_url.url
            if isinstance(url, str) and url.startswith("data:"):
                encoded_images.append(url.partition(",")[2])
    return encoded_images


def _request_local_image_payloads(payload) -> list[str]:
    """All data-URL and distinct legacy image payloads forwarded locally."""
    encoded_images = _local_image_payloads_from_messages(getattr(payload, "messages", None) or ())
    if _legacy_image_is_distinct(payload):
        encoded_images.append(payload.image_base64)
    return encoded_images


# ── External provider proxy ──────────────────────────────────────
# Only these helpers translate input_document; generic passthroughs would 400 on it.
_INPUT_DOCUMENT_PROVIDERS = frozenset({"anthropic", "openai"})

# Frontend ids "<provider id>:<uuid4>" are 66 chars; OpenAI caps call ids at 64.
_MINTED_TOOL_CALL_ID_SUFFIX = _re.compile(
    r":[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

# Mistral requires replayed tool-call ids to match ^[a-zA-Z0-9]{9}$.
_MISTRAL_TOOL_CALL_ID = _re.compile(r"[a-zA-Z0-9]{9}")

# Anthropic requires ^[a-zA-Z0-9_-]+$ (charset only); colon ids under 64 chars hit this.
_ANTHROPIC_TOOL_CALL_ID = _re.compile(r"[a-zA-Z0-9_-]+")
_ANTHROPIC_TOOL_CALL_ID_ILLEGAL = _re.compile(r"[^a-zA-Z0-9_-]")


def _replay_tool_call_id_map(
    originals: "set[str]", provider_type: Optional[str] = None
) -> dict[str, str]:
    """Maps tool-call ids per provider; hashes the whole value so ids sharing a prefix stay distinct, and is idempotent on replay."""
    bases = {v: _MINTED_TOOL_CALL_ID_SUFFIX.sub("", v) for v in originals}
    claims: dict[str, int] = {}
    for base in bases.values():
        claims[base] = claims.get(base, 0) + 1
    out = {}
    for value, base in bases.items():
        replay = base if claims[base] == 1 else value
        if provider_type == "mistral":
            if not _MISTRAL_TOOL_CALL_ID.fullmatch(replay):
                replay = _hashlib.sha256(replay.encode("utf-8")).hexdigest()[:9]
        elif provider_type == "anthropic" and not _ANTHROPIC_TOOL_CALL_ID.fullmatch(replay):
            # sha256 of the unsanitized value keeps the mapping injective; 31 + 1 + 32 = 64.
            digest = _hashlib.sha256(replay.encode("utf-8")).hexdigest()[:32]
            sanitized = _ANTHROPIC_TOOL_CALL_ID_ILLEGAL.sub("_", replay)[:31]
            replay = f"{sanitized}_{digest}"
        elif len(replay) > 64:
            digest = _hashlib.sha256(replay.encode("utf-8")).hexdigest()[:32]
            replay = f"{replay[:31]}_{digest}"
        out[value] = replay
    return out


def _replay_tool_call_ids(tool_calls: Any, replay_ids: dict[str, str]) -> Any:
    if not isinstance(tool_calls, list):
        return tool_calls
    out = []
    for tc in tool_calls:
        if isinstance(tc, dict) and isinstance(tc.get("id"), str):
            fixed = replay_ids.get(tc["id"], tc["id"])
            if fixed != tc["id"]:
                tc = {**tc, "id": fixed}
        out.append(tc)
    return out


def _live_tool_call_ids(messages: list[dict]) -> list[dict]:
    """GGUF history with each tool-call id as the model generated it: the client suffixes every card id
    with a minted uuid, which templates that render ids (Kimi, Mistral) would otherwise show, and Mistral
    rejects outright. Calls and results lose the same suffix, so they stay paired."""
    out = []
    for message in messages:
        calls = message.get("tool_calls")
        call_id = message.get("tool_call_id")
        if isinstance(calls, list):
            calls = [
                {**call, "id": _MINTED_TOOL_CALL_ID_SUFFIX.sub("", call["id"]) or call["id"]}
                if isinstance(call, dict) and isinstance(call.get("id"), str)
                else call
                for call in calls
            ]
            message = {**message, "tool_calls": calls}
        if isinstance(call_id, str):
            message = {
                **message,
                "tool_call_id": _MINTED_TOOL_CALL_ID_SUFFIX.sub("", call_id) or call_id,
            }
        out.append(message)
    return out


def _build_external_messages(
    messages: list,
    supports_vision: bool,
    provider_type: Optional[str] = None,
    base_url: Optional[str] = None,
    api_type: Optional[str] = None,
    promoted_out: "Optional[list]" = None,
    promote_mcp_images: "Optional[bool]" = None,
    model: Optional[str] = None,
    preserve_thinking: Optional[bool] = None,
) -> list[dict]:
    """Strips input_document unless the provider translates it, and image_url unless vision; promote_mcp_images must not be passed as the vision flag."""
    document_provider = provider_type in _INPUT_DOCUMENT_PROVIDERS or (
        provider_type == "custom" and api_type == "responses"
    )
    anthropic = provider_type == "anthropic"
    responses_native_parts = provider_type == "openai" or (
        provider_type == "custom" and api_type == "responses"
    )
    # emit `extra_content` only to endpoints that understand Gemini `thoughtSignature` metadata.
    _native_gemini = False
    if provider_type == "gemini" and base_url:
        try:
            from core.inference.providers import speaks_native_gemini
            _native_gemini = speaks_native_gemini(base_url)
        except Exception:
            _native_gemini = False
    emit_extra_content = _native_gemini or provider_type == "openai_codex"
    emit_message_extra_content = emit_extra_content or (
        provider_type == "custom" and api_type == "responses"
    )

    _SERVER_BUILTIN_TOOL_NAMES = frozenset(
        {"web_search", "web_fetch", "code_execution", "image_generation"}
    )

    def _is_marked_server_builtin_tool_call(tc: Any) -> bool:
        """True for synthetic provider cards marked by args._server_tool or a Gemini native_part payload."""
        if not isinstance(tc, dict):
            return False
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False
        name = (fn.get("name") or "").lower()
        if name not in _SERVER_BUILTIN_TOOL_NAMES:
            return False
        raw_args = fn.get("arguments") or ""
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            return False
        if not isinstance(args, dict):
            return False
        if args.get("_server_tool") is True:
            return True
        google = args.get("google")
        return isinstance(google, dict) and isinstance(google.get("native_part"), dict)

    # Drop matching role=tool follow-ups too; orphan tool_call_ids are rejected upstream.
    dropped_server_builtin_tool_call_ids: set[str] = set()

    def _filter_tool_calls(tool_calls: Any) -> Optional[list]:
        """Strips extra_content and marked server cards for non-native providers; native Gemini
        keeps them."""
        if not tool_calls:
            return None
        if not isinstance(tool_calls, list):
            return tool_calls
        if emit_extra_content:
            return tool_calls
        cleaned: list = []
        for _tc in tool_calls:
            if _is_marked_server_builtin_tool_call(_tc):
                _tc_id = _tc.get("id") if isinstance(_tc, dict) else None
                if isinstance(_tc_id, str) and _tc_id:
                    dropped_server_builtin_tool_call_ids.add(_tc_id)
                continue
            if not isinstance(_tc, dict):
                cleaned.append(_tc)
                continue
            if "extra_content" not in _tc:
                cleaned.append(_tc)
                continue
            _stripped = {k: v for k, v in _tc.items() if k != "extra_content"}
            cleaned.append(_stripped)
        return cleaned

    def _openai_responses_part(item: Any) -> Optional[dict[str, Any]]:
        """rebuild replayable OpenAI Responses assistant parts."""
        if item.type == "reasoning":
            reasoning: dict[str, Any] = {
                "type": "reasoning",
                "id": item.id,
                "summary": item.summary,
            }
            if item.status:
                reasoning["status"] = item.status
            return reasoning
        if item.type == "image_generation_call":
            image_ref: dict[str, Any] = {"type": "image_generation_call", "id": item.id}
            if getattr(item, "response_id", None):
                image_ref["response_id"] = item.response_id
            return image_ref
        if item.type == "compaction" and item.encrypted_content:
            return {"type": "compaction", "encrypted_content": item.encrypted_content}
        return None

    replays_reasoning = (
        provider_type == "llama_cpp"
        or (provider_type == "vllm" and preserve_thinking is True)
        or _is_kimi_k3(provider_type, model)
        # Thinking mode with tools answers 400 without it, and ignores it elsewhere
        # (api-docs.deepseek.com/guides/thinking_mode).
        or provider_type == "deepseek"
        # Tool turns need the thinking back (platform.minimax.io/docs/api-reference/text-openai-api).
        or provider_type == "minimax"
    )
    result = []
    for msg in messages:
        replay = (
            {"reasoning_content": msg.reasoning_content}
            if replays_reasoning and msg.role == "assistant" and msg.reasoning_content
            else {}
        )
        has_message_extra_content = bool(
            emit_message_extra_content and msg.role == "assistant" and msg.extra_content
        )
        if anthropic and msg.role == "assistant" and isinstance(msg.extra_content, dict):
            native = msg.extra_content.get("anthropic")
            if (
                isinstance(native, dict)
                and isinstance(native.get("content"), list)
                and native["content"]
            ):
                replay["extra_content"] = {"anthropic": {"content": native["content"]}}
        if (
            provider_type == "openai"
            and not emit_message_extra_content
            and msg.role == "assistant"
            and isinstance(msg.extra_content, dict)
            and msg.extra_content.get("openai_responses_reasoning")
        ):
            # OpenAI wants a tool call's reasoning items back with its outputs; only that key.
            replay["extra_content"] = {
                "openai_responses_reasoning": msg.extra_content["openai_responses_reasoning"]
            }
        # Drop role=tool messages whose matching server-builtin tool_call was
        # filtered above. An orphan tool_result with no matching tool_call is
        # rejected by OpenAI Responses and Anthropic.
        if (
            msg.role == "tool"
            and isinstance(msg.tool_call_id, str)
            and msg.tool_call_id in dropped_server_builtin_tool_call_ids
        ):
            continue
        if isinstance(msg.content, str) or (
            msg.content is None and (replay or has_message_extra_content)
        ):
            # Drops bare empty assistant turns (some providers reject them); keeps tool_calls-only
            # turns.
            if (
                msg.role == "assistant"
                and not (msg.content or "").strip()
                and not msg.tool_calls
                and not replay
                and not has_message_extra_content
            ):
                continue
            out: dict[str, Any] = {"role": msg.role, "content": msg.content or "", **replay}
            if msg.role == "assistant" and msg.tool_calls:
                _tcs = _filter_tool_calls(msg.tool_calls)
                if _tcs:
                    out["tool_calls"] = _tcs
                elif (
                    not (msg.content or "").strip() and not replay and not has_message_extra_content
                ):
                    # Turns emptied by dropped synthetic cards are skipped, since some providers
                    # reject empty turns.
                    continue
            if msg.role == "tool":
                if msg.tool_call_id:
                    out["tool_call_id"] = msg.tool_call_id
                if msg.name:
                    out["name"] = msg.name
            if emit_message_extra_content and msg.role == "assistant" and msg.extra_content:
                out["extra_content"] = msg.extra_content

            result.append(out)
            continue
        # content=None with tool_calls is a valid post-tool turn; forward it so functionCall can be rebuilt.
        if msg.content is None and msg.role == "assistant" and msg.tool_calls:
            _filtered_tcs = _filter_tool_calls(msg.tool_calls)
            if not _filtered_tcs:
                # Skip the whole message when every tool_call was provider-side synthetic, avoiding an empty turn.
                continue
            _assistant_only: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": _filtered_tcs,
            }
            if emit_message_extra_content and msg.extra_content:
                _assistant_only["extra_content"] = msg.extra_content
            result.append(_assistant_only)
            continue
        if isinstance(msg.content, list):
            if supports_vision:
                parts = []
                for part in msg.content:
                    if part.type == "text":
                        parts.append({"type": "text", "text": part.text})
                    elif part.type == "image_url":
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": part.image_url.url},
                            }
                        )
                    elif part.type == "video_url":
                        parts.append(
                            {"type": "video_url", "video_url": {"url": part.video_url.url}}
                        )
                    elif (
                        responses_native_parts
                        and msg.role == "assistant"
                        and (_rp := _openai_responses_part(part)) is not None
                    ):
                        # ExternalProviderClient maps image_generation_call after the user prompt, or to previous_response_id.
                        parts.append(_rp)
                    elif part.type == "input_document" and document_provider:
                        # input_document becomes Anthropic's document or OpenAI's input_file; other providers would 400.
                        doc: dict[str, Any] = {"type": "input_document"}
                        if part.file_data:
                            doc["file_data"] = part.file_data
                        if part.file_url:
                            doc["file_url"] = part.file_url
                        if part.filename:
                            doc["filename"] = part.filename
                        if part.media_type:
                            doc["media_type"] = part.media_type
                        parts.append(doc)
                    elif part.type == "compaction" and anthropic:
                        # Anthropic stream helper forwards this as a native
                        # `compaction` block; every other provider would 400 on
                        # the unknown part, so gate by provider_type.
                        compaction = {"type": "compaction", "content": part.content}
                        if part.content and part.encrypted_content:
                            compaction["encrypted_content"] = part.encrypted_content
                        parts.append(compaction)
                entry: dict[str, Any] = {"role": msg.role, "content": parts, **replay}
                if msg.role == "assistant" and msg.tool_calls:
                    _tcs = _filter_tool_calls(msg.tool_calls)
                    if _tcs:
                        entry["tool_calls"] = _tcs
                    elif not parts and not replay and not has_message_extra_content:
                        # All tool_calls were synthetic and dropped, and no
                        # content parts survived. Skip rather than forward an
                        # empty assistant turn that downstream providers reject.
                        continue
                elif (
                    msg.role == "assistant"
                    and not parts
                    and not replay
                    and not has_message_extra_content
                ):
                    continue
                if msg.role == "tool":
                    if msg.tool_call_id:
                        entry["tool_call_id"] = msg.tool_call_id
                    if msg.name:
                        entry["name"] = msg.name
                if emit_message_extra_content and msg.role == "assistant" and msg.extra_content:
                    entry["extra_content"] = msg.extra_content
                result.append(entry)
            else:
                # Non-vision providers drop images and documents; compaction is kept for Anthropic only, as a guard.
                preserved = []
                for p in msg.content:
                    if p.type == "text":
                        preserved.append({"type": "text", "text": p.text})
                    elif (
                        responses_native_parts
                        and msg.role == "assistant"
                        and (_rp := _openai_responses_part(p)) is not None
                    ):
                        preserved.append(_rp)
                    elif p.type == "compaction" and anthropic:
                        compaction = {"type": "compaction", "content": p.content}
                        if p.content and p.encrypted_content:
                            compaction["encrypted_content"] = p.encrypted_content
                        preserved.append(compaction)
                if (
                    msg.role == "assistant"
                    and not preserved
                    and not replay
                    and not has_message_extra_content
                ):
                    continue
                if len(preserved) == 1 and preserved[0]["type"] == "text":
                    # A lone text part collapses to a plain string for providers that reject content arrays.
                    entry = {"role": msg.role, "content": preserved[0]["text"], **replay}
                else:
                    entry = {"role": msg.role, "content": preserved, **replay}
                if msg.role == "assistant" and msg.tool_calls:
                    _tcs = _filter_tool_calls(msg.tool_calls)
                    if _tcs:
                        entry["tool_calls"] = _tcs
                    else:
                        # If every tool_call was synthetic and dropped, skip the entry unless some content survived.
                        _entry_content = entry.get("content")
                        _has_text = (
                            isinstance(_entry_content, str) and _entry_content.strip()
                        ) or (isinstance(_entry_content, list) and len(_entry_content) > 0)
                        if not _has_text and not replay and not has_message_extra_content:
                            continue
                if msg.role == "tool":
                    if msg.tool_call_id:
                        entry["tool_call_id"] = msg.tool_call_id
                    if msg.name:
                        entry["name"] = msg.name
                if emit_message_extra_content and msg.role == "assistant" and msg.extra_content:
                    entry["extra_content"] = msg.extra_content
                result.append(entry)
    originals = {
        tc["id"]
        for entry in result
        if isinstance(entry.get("tool_calls"), list)
        for tc in entry["tool_calls"]
        if isinstance(tc, dict) and isinstance(tc.get("id"), str)
    } | {entry["tool_call_id"] for entry in result if isinstance(entry.get("tool_call_id"), str)}
    if originals:
        replay_ids = _replay_tool_call_id_map(originals, provider_type)
        for entry in result:
            if entry.get("tool_calls"):
                entry["tool_calls"] = _replay_tool_call_ids(entry["tool_calls"], replay_ids)
            if isinstance(entry.get("tool_call_id"), str):
                entry["tool_call_id"] = replay_ids.get(entry["tool_call_id"], entry["tool_call_id"])
    promote = supports_vision if promote_mcp_images is None else promote_mcp_images
    # Providers cap images in document order, so the replay leaves room for the caller's.
    return promote_mcp_history_images(
        result, vision = promote, promoted_out = promoted_out, reserve_for_caller = True
    )


async def _promote_mcp_history_images_async(
    messages,
    *,
    vision: bool,
    promoted_out = None,
):
    """Off the event loop when an MCP envelope is present, since stripping it json-loads a large array."""
    if _messages_mention_mcp_images(messages):
        return await asyncio.to_thread(
            promote_mcp_history_images, messages, vision = vision, promoted_out = promoted_out
        )
    return promote_mcp_history_images(messages, vision = vision, promoted_out = promoted_out)


async def _promote_local_mcp_images_async(
    messages,
    *,
    vision: bool,
    decode_cache = None,
    caller_images = (),
):
    """Re-encoding replayed MCP images is slow, so it runs off the loop whenever a marker is present."""
    if _messages_mention_mcp_images(messages):
        return await asyncio.to_thread(
            promote_mcp_history_images_local,
            messages,
            vision = vision,
            decode_cache = decode_cache,
            caller_images = caller_images,
        )
    return promote_mcp_history_images_local(
        messages, vision = vision, decode_cache = decode_cache, caller_images = caller_images
    )


async def _build_external_messages_async(messages, supports_vision, **kwargs) -> list[dict]:
    """Also collects what promotion created when the caller passes promoted_out."""
    """Promoting a replayed envelope decodes and re-encodes every picture in it,
    which is PIL work on the shared loop. Hop to a thread only when there is an
    envelope to promote, so an ordinary text turn keeps its direct call."""
    # On marker presence alone: a text-only target still needs the envelope stripped.
    if _messages_mention_mcp_images(messages):
        return await asyncio.to_thread(
            _build_external_messages, messages, supports_vision, **kwargs
        )
    return _build_external_messages(messages, supports_vision, **kwargs)


def _safe_retry_after_header(value: Any) -> Optional[str]:
    """Validates provider Retry-After so only delay-seconds or a GMT date reach a response header."""
    if not isinstance(value, str):
        return None
    if (
        len(value) > 128
        or not value.isascii()
        or any(ord(char) < 0x20 or ord(char) > 0x7E for char in value)
    ):
        return None
    candidate = value.strip()
    if not candidate:
        return None
    if candidate.isdecimal():
        return candidate

    from datetime import timedelta
    from email.utils import parsedate_to_datetime

    try:
        parsed = parsedate_to_datetime(candidate)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        parsed is None
        or parsed.tzinfo is None
        or parsed.utcoffset() != timedelta(0)
        or not candidate.endswith(" GMT")
    ):
        return None
    return candidate


def _sse_line_finishes(line: str) -> bool:
    """Whether an OpenAI stream line carries a choice's finish_reason."""
    raw = line[len("data:") :].strip() if line.startswith("data:") else line
    try:
        chunk = json.loads(raw)
    except ValueError:
        return False
    return isinstance(chunk, dict) and any(
        isinstance(choice, dict) and choice.get("finish_reason")
        for choice in chunk.get("choices") or ()
    )


class _TurnFinish:
    """Whether a stream's last provider turn carried a finish_reason (the tool loop relays intermediate ones)."""

    def __init__(self) -> None:
        self.turn = False
        self.last: bool | None = None

    def see(self, line: str) -> None:
        if not self.turn:
            self.turn = _sse_line_finishes(line)

    def end_turn(self) -> None:
        self.last, self.turn = self.turn, False

    @property
    def finished(self) -> bool:
        return self.turn or bool(self.last)


async def _stop_on_cancel(agen, cancel_event: threading.Event):
    """Stops on cancel even while awaiting a frame, since a runtime can prefill for seconds without one."""

    def _retrieve_exception(task: asyncio.Task) -> None:
        try:
            task.exception()
        except asyncio.CancelledError:
            pass

    async def _cancelled() -> None:
        while not cancel_event.is_set():
            await asyncio.sleep(0.1)

    waiter = asyncio.ensure_future(_cancelled())
    step = None
    try:
        while True:
            step = asyncio.ensure_future(agen.__anext__())
            done, _ = await asyncio.wait({step, waiter}, return_when = asyncio.FIRST_COMPLETED)
            if step not in done:
                return
            try:
                line = step.result()
            except StopAsyncIteration:
                return
            yield line
    finally:
        pending = [task for task in (step, waiter) if task is not None and not task.done()]
        for task in pending:
            task.add_done_callback(_retrieve_exception)
            task.cancel()
        if pending:
            # asyncio.wait leaves cancellation cleanup running when the relay is cancelled.
            await asyncio.wait(pending)
        try:
            await agen.aclose()
        except RuntimeError:
            pass


# keep these limits aligned with auto-compaction.ts, which derives catalogued-window thresholds.
_EXTERNAL_COMPACTION_HEADROOM = 0.25
# /compact on Anthropic lowers the native trigger to its 50K floor, which only fires on a prompt
# past it; the margin covers the estimate running high. Shorter threads get Unsloth's summary.
_ANTHROPIC_NATIVE_COMPACT_NOW_TOKENS = 60_000
_EXTERNAL_COMPACTION_THRESHOLD_MAX = 2_000_000


def _compaction_share(payload) -> float:
    percent = getattr(payload, "compaction_percent", None)
    return percent / 100 if percent else 1 - _EXTERNAL_COMPACTION_HEADROOM


# Max fills what the window leaves after the prompt: unbounded, Ollama context-shifts past num_ctx.
# Not OpenRouter: a router id or an unloaded catalog overstates the routed endpoint's window.
_WINDOW_ROOM_REPLY_PROVIDERS = frozenset({"ollama", "custom"})
_UNKNOWN_WINDOW_MAX_TOKENS = 32_768
_MIN_WINDOW_ROOM_TOKENS = 256


def _window_room_max_tokens(window: int, prompt_tokens: int, compaction_threshold) -> int:
    # A fit shrinks the prompt to the threshold first.
    if compaction_threshold:
        prompt_tokens = min(prompt_tokens, compaction_threshold)
    if prompt_tokens >= window:
        # Only a replayed summary or compaction epoch (applied later) can make this fit: guess.
        return window // 4
    room = window - prompt_tokens
    # The floor never passes the room itself: a strict server refuses prompt + reply > window.
    return min(room, max(_MIN_WINDOW_ROOM_TOKENS, room - window // 32))


def _extends_turn(old: Any, new: Any) -> bool:
    """``new`` is ``old`` with text or parts appended, as the loop's ``_append_user_turn`` merges."""
    if isinstance(old, str) and isinstance(new, str):
        return new.startswith(old)
    return isinstance(old, list) and isinstance(new, list) and new[: len(old)] == old


def _active_turn_anchors(messages: list[dict], branch: Optional[list[dict]]) -> Optional[set[int]]:
    """The user's own turn and the loop's latest exchange: a controller re-prompt after them reads
    as the newest turn, and a reset would otherwise drop the evidence the final answer needs."""
    asked = next((m for m in reversed(branch or ()) if m.get("role") == "user"), None)
    # Only the active copy: pinning every repeat of "continue" would pin their whole groups.
    start = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if asked
            and messages[i].get("role") == "user"
            and _extends_turn(asked.get("content"), messages[i].get("content"))
        ),
        None,
    )
    if start is None:
        return None
    latest = next(
        (i for i in range(len(messages) - 1, start, -1) if messages[i].get("role") == "assistant"),
        len(messages),
    )
    return {id(messages[start])} | {id(m) for m in messages[latest:]}


def _extend_checkpoint_fit(state: dict, messages: list[dict]) -> Optional[list[dict]]:
    """The cached checkpoint fit plus the loop's new turns, or None when ``messages`` diverged.

    The loop may also replace the trailing user turn (a re-prompt merged into it); that edit is
    carried onto the fitted copy, whose text may lead with an inline recall block."""
    seen, fitted = state.get("input"), state.get("fitted")
    if seen is None:
        return None
    n = len(seen)
    if messages[:n] == seen:
        return fitted + messages[n:]
    if not (
        n
        and len(messages) >= n
        and messages[: n - 1] == seen[:-1]
        and seen[-1].get("role") == messages[n - 1].get("role") == "user"
        and fitted
        and fitted[-1].get("role") == "user"
    ):
        return None
    old, new, kept = (
        seen[-1].get("content"),
        messages[n - 1].get("content"),
        fitted[-1].get("content"),
    )
    if (
        all(isinstance(x, str) for x in (old, new, kept))
        and kept.endswith(old)
        and new.startswith(old)
    ):
        last = {**fitted[-1], "content": kept + new[len(old) :]}
    elif isinstance(old, list) and isinstance(new, list) and new[: len(old)] == old:
        parts = kept if isinstance(kept, list) else [{"type": "text", "text": kept or ""}]
        last = {**fitted[-1], "content": parts + new[len(old) :]}
    else:
        last = messages[n - 1]
    return fitted[:-1] + [last] + messages[n:]


def _external_token_counter(payload, tools: Optional[list[dict]]):
    from core.inference.context_window import (
        estimate_messages_tokens_conservative,
        messages_without_unpriced_media,
    )

    tool_tokens = _openai_llama_admission_injected_tool_tokens(tools)

    def _count(fitted):
        estimate_messages, image_parts = _openai_llama_admission_messages_for_estimate(fitted)
        media_tokens = _openai_llama_admission_media_tokens(
            payload,
            message_image_parts = image_parts,
            message_video_clips = _conversation_video_clips(fitted),
        )
        return (
            estimate_messages_tokens_conservative(
                messages_without_unpriced_media(estimate_messages)
            )
            + media_tokens
            + tool_tokens
        )

    return _count


def _external_fit_limits(payload, prompt_tokens: int) -> tuple[int, Optional[int]]:
    """The context length to fit a prompt of ``prompt_tokens`` into, and the reply cap to send."""
    context_length = payload.compaction_threshold
    max_tokens = _effective_max_tokens(payload)
    window = payload.context_window
    if window and max_tokens:
        # reserve the full reply cap while leaving at least half the window for the prompt.
        margin = window // 32
        if prompt_tokens + max_tokens + margin > window:
            room = max(window - max_tokens, window // 2) - margin
            max_tokens = min(max_tokens, window - room - margin)
            # The largest context whose prompt_budget stays within room.
            context_length = min(context_length, room + max_tokens, room * 4 // 3)
    return context_length, max_tokens


def _overflow_retry_thresholds(refused_tokens: int, max_tokens: Optional[int]) -> list[int]:
    """Half the refused prompt, then looser, then the trigger whose prompt budget is one token
    under the refused prompt: a dominant latest turn still gets the older turns dropped."""
    from core.inference.context_window import prompt_budget

    low, high = 1, max(2, 2 * refused_tokens + (max_tokens or 0))
    while low < high:
        mid = (low + high) // 2
        if prompt_budget(mid, max_tokens) >= refused_tokens - 1:
            high = mid
        else:
            low = mid + 1
    return [max(1, refused_tokens * eighths // 8) for eighths in (4, 5, 6, 7)] + [low]


def _fit_external_context(
    messages: list[dict],
    payload,
    *,
    tools: Optional[list[dict]] = None,
    branch: Optional[list[dict]] = None,
    tool_loop: bool = False,
    can_reset: bool = False,
    first_pass: bool = True,
    replays_manual: bool = False,
    keep_ids: Optional[set[int]] = None,
) -> tuple[list[dict], Optional[dict], Optional[int]]:
    """``branch`` is the client's request when ``messages`` is a tool loop's conversation: recall
    queries the user's turn, not a controller re-prompt, and still filters on the loop's turns.
    ``can_reset`` lets the fit start a checkpoint epoch, which /compact needs; ``replays_manual``
    replays a /compact epoch on a request that may not start one."""
    from core.inference.context_window import (
        estimate_message_tokens_without_unpriced_media,
        prompt_budget,
        retrieval_budget,
    )
    from core.inference.llama_cpp import (
        _archive_and_recall,
        _boundary_metadata,
        _can_reset_epoch,
        _compaction_fit_kwargs,
        _conversation_recall_reserve,
        _fit_with_instruction_pins,
        _keeps_compaction_boundary,
        _records_boundary,
        _sticky_compaction_details,
        _sticky_compaction_state,
    )

    _count = _external_token_counter(payload, tools)
    prompt_tokens = _count(messages)
    context_length, max_tokens = _external_fit_limits(payload, prompt_tokens)
    policy = _request_context_policy(payload)
    ratio = _request_compaction_headroom_ratio(payload)
    thread_id = payload.thread_id
    # The caller vouches the model can receive search_conversation on a later turn, as GGUF does.
    can_reset = can_reset and _can_reset_epoch(thread_id, True)
    # A later tool-loop pass refits the first pass's result, so the boundary and /compact apply once.
    force_reset = first_pass and can_reset and getattr(payload, "compact_context", None) is True
    sticky, sticky_is_checkpoint = (None, None) if first_pass else (0, True)
    sticky_manual = False
    if (can_reset or replays_manual) and first_pass:
        # Read before the fits check: a /compact epoch replays while the chat still fits.
        sticky, sticky_is_checkpoint, sticky_manual = _sticky_compaction_details(
            thread_id,
            messages,
            context_policy = policy,
            can_reset = can_reset,
            compaction_headroom_ratio = ratio,
        )
    if (
        prompt_tokens <= prompt_budget(context_length, max_tokens)
        and not force_reset
        and not sticky_manual
    ):
        return messages, None, max_tokens
    if not (can_reset or replays_manual) and first_pass:
        # Recall below is inline and rolling (every evicting fit), so a checkpoint reset may not start.
        sticky, sticky_is_checkpoint = _sticky_compaction_state(
            thread_id,
            messages,
            context_policy = policy,
            can_reset = False,
            compaction_headroom_ratio = ratio,
        )
    # A replay recalls inline only when search_conversation cannot reach the epoch this turn.
    recall_offered = can_reset and "search_conversation" in _catalog_names(tools)
    fitted, truncation = _fit_with_instruction_pins(
        messages,
        anchor_ids = (
            (_active_turn_anchors(messages, branch) or set())
            if can_reset or replays_manual
            else set()
        )
        | (keep_ids or set())
        or None,
        context_length = context_length,
        max_tokens = max_tokens,
        count_tokens = _count,
        keeps_boundary = _keeps_compaction_boundary(thread_id),
        recall_offered = recall_offered,
        reserve_tokens = _conversation_recall_reserve(thread_id),
        sticky_dropped = sticky,
        sticky_is_checkpoint = sticky_is_checkpoint,
        sticky_manual = sticky_manual,
        force_reset = force_reset,
        can_reset = can_reset,
        estimate_message = estimate_message_tokens_without_unpriced_media,
        **_compaction_fit_kwargs(policy, ratio),
    )
    if truncation and _records_boundary(truncation):
        # From the fit, not the recalled list: inline recall swaps the latest user dict and the
        # anchor is matched by identity.
        truncation = {**truncation, **_boundary_metadata(fitted, messages, ratio)}
    if truncation:
        # The catalogue is chosen before this fit, so the turn that first evicts has no
        # search_conversation: recall inline, as the local plain path does, or a question about
        # an evicted attachment on that turn gets "I have no record of it".
        recall = _archive_and_recall(
            fitted,
            messages,
            # The loop's own conversation filters, or tool results this turn evicted are unrecallable.
            branch_messages = messages,
            query_messages = branch,
            thread_id = str(thread_id) if thread_id else None,
            style = "inline",
            force_recall = not recall_offered or bool(truncation.get("checkpoint_started", True)),
            recall_done = not truncation.get("fits", True),
            recall_budget_tokens = retrieval_budget(
                context_length,
                max_tokens,
                truncation.get("prompt_tokens_after") or 0,
                reply_returns = tool_loop,
            ),
            count_tokens = _count,
        )
        fitted = recall["conversation"]
        truncation = {**truncation, **recall["counts"]}
    return fitted, truncation, max_tokens


class _ExternalCompactionPlan:
    """What a cloud request's fit found before any summary call: ``to_summarise`` is non-empty
    when the same connection has to be asked for a summary first."""

    __slots__ = (
        "messages",
        "body",
        "current",
        "covered",
        "summary",
        "pins",
        "budget",
        "context_length",
        "max_tokens",
        "prompt_tokens",
        "to_summarise",
        "cut",
        "auto",
        "force",
        "summarise",
        "summary_failed",
        "summary_error",
    )


def _plan_external_compaction(
    messages: list[dict],
    payload,
    *,
    tools: Optional[list[dict]] = None,
    auto: bool = True,
    force: Optional[str] = None,
    summarise: bool = True,
) -> _ExternalCompactionPlan:
    """``auto`` fits to the request's compaction_threshold; without it only a saved summary is
    replayed. ``force`` summarises everything before the newest user turn whether or not the
    prompt fits: "manual" for /compact, "overflow" after the provider refused the prompt."""
    from core.inference import cloud_compaction
    from core.inference.context_window import (
        estimate_message_tokens_without_unpriced_media,
        prompt_budget,
    )

    plan = _ExternalCompactionPlan()
    plan.messages = messages
    plan.auto = bool(auto and payload.compaction_threshold)
    plan.force = force
    plan.summarise = summarise
    plan.summary_failed = None
    plan.summary_error = None
    plan.to_summarise = []
    plan.body = cloud_compaction.body_messages(messages)
    count = _external_token_counter(payload, tools)
    plan.prompt_tokens = count(messages)
    if plan.auto:
        plan.context_length, plan.max_tokens = _external_fit_limits(payload, plan.prompt_tokens)
        plan.budget = prompt_budget(plan.context_length, plan.max_tokens)
    else:
        plan.context_length, plan.max_tokens = None, _effective_max_tokens(payload)
        plan.budget = None
    try:
        from core.inference import instruction_pin
        plan.pins = instruction_pin.pinned_instruction_ids(messages, prompt_target = plan.budget or 0)
    except Exception:  # noqa: BLE001 -- a protection heuristic must never break a chat
        plan.pins = set()

    thread_id = str(payload.thread_id) if payload.thread_id else None
    record = cloud_compaction.stored_summary(thread_id, plan.body) if summarise else None
    plan.covered = int(record["covered_messages"]) if record else 0
    plan.summary = record["summary"] if record else None
    plan.current = (
        cloud_compaction.apply_summary(messages, plan.summary, plan.covered, keep_ids = plan.pins)
        if record
        else messages
    )
    plan.cut = plan.covered
    over = plan.budget is not None and count(plan.current) > plan.budget
    cut_off = force != "manual" and cloud_compaction.summary_was_cut_off(
        thread_id, payload.external_model or payload.model
    )
    # Ganjalf anti-thrash: automatic summaries that come back every turn stop for a while.
    thrashing = force != "manual" and cloud_compaction.summarising_thrashes(thread_id)
    if summarise and (force or over) and (cut_off or thrashing):
        plan.summary_failed = True
    elif summarise and (force or over):
        tail_tokens = 0 if force else cloud_compaction.tail_token_budget(plan.budget)
        cut = cloud_compaction.tail_start(
            plan.body, estimate_message_tokens_without_unpriced_media, tail_tokens
        )
        if cut <= plan.covered and tail_tokens:
            # The tail is within its share and the prompt still does not fit (a large tool
            # catalogue, a long system prompt): summarise up to the newest turn before evicting.
            cut = cloud_compaction.tail_start(
                plan.body, estimate_message_tokens_without_unpriced_media, 0
            )
        if cut > plan.covered:
            plan.cut = cut
            plan.to_summarise = plan.body[plan.covered : cut]
        elif over:
            # Nothing older than the newest turn is left to summarise.
            plan.summary_failed = False
    return plan


async def _finish_external_compaction(
    plan: _ExternalCompactionPlan,
    payload,
    *,
    client,
    model: str,
    tools: Optional[list[dict]] = None,
    branch: Optional[list[dict]] = None,
    tool_loop: bool = False,
) -> tuple[list[dict], Optional[dict], Optional[int]]:
    """Summarise what the plan asked for (falling back to eviction when the call fails), then
    let the evicting fit catch whatever still does not fit."""
    from core.inference import cloud_compaction
    from core.inference.context_window import (
        estimate_message_tokens_without_unpriced_media,
        retrieval_budget,
    )
    from core.inference.llama_cpp import _archive_and_recall

    thread_id = str(payload.thread_id) if payload.thread_id else None
    count = _external_token_counter(payload, tools)
    current = plan.current
    summary_failed = plan.summary_failed
    summarised_now = False
    if plan.to_summarise:
        reply_tokens = cloud_compaction.summary_max_tokens(plan.budget)
        # The whole window when it is known: the threshold only says when to compact.
        room = payload.context_window or plan.context_length
        # A saved summary written by a retry can be up to twice the reply.
        carried = (
            estimate_message_tokens_without_unpriced_media(
                {"role": "user", "content": plan.summary}
            )
            if plan.summary
            else 0
        )
        chunks = cloud_compaction.summary_chunks(
            plan.to_summarise,
            estimate_message_tokens_without_unpriced_media,
            # Room for the instructions, the summary so far and the reply.
            max(1_000, room - 2 * reply_tokens - max(0, carried - reply_tokens) - 1_000)
            if room
            else None,
        )
        summary = plan.summary
        # Ganjalf: `/compact <focus>` and PreCompact hooks shape the summary.
        _focus = getattr(payload, "compact_focus", None)
        _hook_text, _hook_blocked = "", False
        try:
            from core.plugins import hooks as _plugin_hooks
            _hook_text, _hook_blocked = await asyncio.to_thread(
                _plugin_hooks.pre_compact_instructions,
                str(payload.thread_id) if payload.thread_id else None,
                "manual" if plan.force == "manual" else "auto",
                _focus or "",
            )
        except Exception:  # noqa: BLE001 -- a hook must never break compaction
            _hook_text, _hook_blocked = "", False

        async def _summarise(request: list[dict], limit: int, first_line_timeout: float) -> str:
            return await cloud_compaction.collect_summary(
                client.stream_chat_completion(
                    messages = request,
                    model = model,
                    temperature = None,
                    top_p = None,
                    max_tokens = limit,
                    tool_choice = "none",
                    enable_prompt_caching = False,
                    enable_thinking = cloud_compaction.summary_thinking(
                        getattr(client, "provider_type", None),
                        getattr(client, "api_type", None),
                    ),
                    thread_id = payload.thread_id,
                    # Past collect_summary's own timers, so a stall reads as timed out.
                    read_timeout = first_line_timeout + cloud_compaction.SUMMARY_IDLE_TIMEOUT_S,
                ),
                first_line_timeout = first_line_timeout,
                total_timeout = cloud_compaction.summary_total_timeout(limit),
            )

        try:
            if _hook_blocked and plan.force != "manual":
                raise cloud_compaction.SummaryFailed("a PreCompact hook blocked the summary")
            for index, chunk in enumerate(chunks):
                request = cloud_compaction.summary_request_messages(
                    summary, chunk, focus = _focus, extra_instructions = _hook_text
                )
                request_tokens = sum(
                    estimate_message_tokens_without_unpriced_media(m) for m in request
                )
                first_line_timeout = cloud_compaction.summary_first_line_timeout(request_tokens)
                try:
                    summary = await _summarise(request, reply_tokens, first_line_timeout)
                except cloud_compaction.SummaryCutOff:
                    # One retry with twice the room, on the last call only: an earlier one would carry
                    # the longer summary into a chunk sized for a reply-length one.
                    if index < len(chunks) - 1:
                        raise
                    retry_tokens = 2 * reply_tokens
                    if room:
                        retry_tokens = min(retry_tokens, room - request_tokens - 1_000)
                    if retry_tokens <= reply_tokens:
                        raise
                    summary = await _summarise(request, retry_tokens, first_line_timeout)
        except cloud_compaction.SummaryFailed as exc:
            logger.warning("external_provider.summary_failed", error = str(exc), model = model)
            summary_failed = True
            plan.summary_error = cloud_compaction.failure_reason(exc)
            if isinstance(exc, (cloud_compaction.SummaryCutOff, cloud_compaction.SummaryTimedOut)):
                cloud_compaction.remember_cut_off(thread_id, model)
        else:
            await asyncio.to_thread(
                cloud_compaction.save_summary,
                thread_id,
                covered = plan.body[: plan.cut],
                summary = summary,
                model = model,
                manual = plan.force == "manual",
            )
            plan.summary, plan.covered = summary, plan.cut
            current = cloud_compaction.apply_summary(
                plan.messages, summary, plan.covered, keep_ids = plan.pins
            )
            summarised_now = True

    truncation = None
    refusal = None
    max_tokens = plan.max_tokens
    fit_payload = payload if plan.auto else None
    if plan.force == "overflow" and not summarised_now:
        # The provider counted more than the estimate allowed for: evict down to half of it.
        fit_payload = payload.model_copy(
            update = {"compaction_threshold": max(1, count(current) // 2), "context_window": None}
        )
    if fit_payload is not None:
        fitted, evicted, max_tokens = await asyncio.to_thread(
            _fit_external_context,
            current,
            fit_payload,
            tools = tools,
            branch = branch,
            tool_loop = tool_loop,
            keep_ids = cloud_compaction.summary_turn_ids(current),
        )
        current = fitted
        if evicted and not plan.summarise:
            truncation = evicted
        elif evicted and evicted.get("dropped_messages"):
            truncation = {**evicted, "summary_failed": bool(summary_failed)}
            if plan.covered and plan.summary is not None:
                # Counted on the summarised prompt: the boundary is past the summary's own.
                truncation["boundary_messages"] = plan.covered + int(
                    evicted.get("boundary_messages") or evicted["dropped_messages"]
                )
                # The fit archived only what it cut from the summarised prompt.
                archived = await asyncio.to_thread(
                    _archive_and_recall,
                    current,
                    plan.messages,
                    branch_messages = plan.messages,
                    thread_id = thread_id,
                    style = "inline",
                    recall_done = True,
                )
                truncation.update(archived["counts"])
        elif evicted:
            # Nothing could be dropped: the prompt is still too long, and any summary still stands.
            refusal = evicted
    if truncation is None and plan.summary is not None and plan.covered > 0:
        kept = sum(1 for message in plan.body[: plan.covered] if id(message) in plan.pins)
        truncation = {
            "dropped_messages": plan.covered - kept,
            "boundary_messages": plan.covered,
            "fits": True,
            "summarized": True,
            "summary_source": "unsloth",
            "prompt_tokens_before": plan.prompt_tokens,
            "prompt_tokens_after": count(current),
        }
        if plan.context_length:
            truncation["context_length"] = plan.context_length
        if refusal is not None:
            truncation = {**refusal, **truncation, "fits": bool(refusal.get("fits"))}
        if summarised_now:
            truncation["checkpoint_started"] = True
            if plan.force == "manual":
                truncation["manual"] = True
        # The summary carries continuity; recall adds the exact wording of summarised turns the
        # newest one asks about, within the prompt room left, as the evicting fit does.
        room_for = plan.context_length or payload.context_window
        recalled = await asyncio.to_thread(
            _archive_and_recall,
            current,
            plan.messages,
            branch_messages = plan.messages,
            query_messages = branch,
            thread_id = thread_id,
            style = "inline",
            recall_done = refusal is not None,
            recall_budget_tokens = (
                retrieval_budget(
                    room_for,
                    max_tokens,
                    truncation["prompt_tokens_after"],
                    reply_returns = tool_loop,
                )
                if room_for
                else 0
            ),
            count_tokens = count,
        )
        current = recalled["conversation"]
        truncation.update(recalled["counts"])
    if truncation is None and refusal is not None:
        truncation = {**refusal, "summary_failed": bool(summary_failed)}
    return current, truncation, max_tokens


def _is_compaction_block_sse(line: str) -> bool:
    if '"compaction_block"' not in line:
        return False
    event = (_sse_payload(line) or {}).get("_toolEvent")
    return isinstance(event, dict) and event.get("type") == "compaction_block"


def _provider_compaction_truncation(messages: list[dict]) -> dict:
    latest_user = max(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        default = 0,
    )
    summarized = sum(
        1
        for message in messages[:latest_user]
        if message.get("role") not in ("system", "developer")
    )
    return {
        "dropped_messages": summarized,
        "boundary_messages": summarized,
        "fits": True,
        "summarized": True,
    }


async def _proxy_to_external_provider(
    payload: ChatCompletionRequest,
    request: Request,
    current_subject: Optional[str] = None,
    *,
    managed = None,
    early_close_status = None,
) -> Response:
    """Managed upstream streams are tracked for swap cancel; early_close_status defaults to cancelled."""
    provider_type = payload.provider_type
    base_url = payload.provider_base_url
    api_type = payload.provider_api_type
    reasoning_config = normalize_provider_reasoning_config(payload.provider_reasoning_config)
    extra_headers: Optional[dict] = None
    saved_provider_snapshot: Optional[dict] = None

    if managed is not None:
        provider_type = managed.provider_type
        base_url = managed.base_url
        api_type = "chat_completions"
        reasoning_config = None
    elif payload.provider_id and (
        not payload.encrypted_api_key or payload.provider_reasoning_config is not None
    ):
        # Legacy explicit-key requests retain editable routing; reasoning opt-ins use the saved contract.
        config = await asyncio.to_thread(providers_db.get_provider, payload.provider_id)
        if config is None:
            raise HTTPException(
                status_code = 404,
                detail = f"Provider config not found: {payload.provider_id}",
            )
        if not config["is_enabled"]:
            raise HTTPException(
                status_code = 400,
                detail = f"Provider '{config['display_name']}' is disabled.",
            )
        # A saved credential is scoped to its provider; never pair it with request routing.
        saved_provider_snapshot = config
        account_access.require_connection_model_allowed(
            config, payload.external_model or payload.model
        )
        provider_type = config["provider_type"]
        base_url = config["base_url"]
        api_type = config.get("api_type", "chat_completions")
        reasoning_config = normalize_provider_reasoning_config(config.get("reasoning_config"))
        extra_headers = config.get("extra_headers")

    # An explicit key keeps the edited target: headers come from the request, not the saved row.
    if managed is None and payload.encrypted_api_key:
        extra_headers = payload.extra_headers

    if not provider_type:
        raise HTTPException(
            status_code = 400,
            detail = "Either provider_id or provider_type is required for external provider routing.",
        )
    _refuse_decision_connection(provider_type, api_type)
    if _request_has_video(payload):
        if provider_type not in _VIDEO_URL_PROVIDER_TYPES or (
            provider_type == "custom" and api_type == "responses"
        ):
            raise HTTPException(status_code = 400, detail = _VIDEO_INPUT_REFUSAL)
        rejection = _request_video_rejection(payload)
        if rejection is not None:
            raise HTTPException(status_code = rejection[0], detail = rejection[1])
    if provider_type == "custom":
        try:
            validate_provider_reasoning_contract(provider_type, api_type, reasoning_config)
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc)) from None
    else:
        reasoning_config = None

    # Loop requires streaming: approvals ride SSE, so non-streaming must be refused below.
    studio_tool_loop = (
        # Gemini image models drop the function catalog, so don't enter the loop for them.
        provider_model_runs_local_tools(provider_type, payload.external_model or payload.model)
        and (managed is None or managed.supports_tools)
        and payload.stream is True
        and _explicit_studio_tool_loop_requested(payload)
        # Hosted-only selections proxy through unchanged. Last, to avoid scanning skill roots.
        and not _selects_only_provider_hosted_tools(payload, provider_type, _enabled_agent_skills())
    )
    codex_studio_tool_loop = studio_tool_loop and provider_type == "openai_codex"
    # The loop relays the same control frames the local routes gate (see UI_STREAM_EVENTS_HEADER).
    _ui_events = _ui_stream_events_enabled(request)
    _mcp_image = await _request_mcp_image(payload, _ui_events)
    if not studio_tool_loop:
        _refuse_unused_mcp_image(_mcp_image)
    _drop_keepalive = _DroppedFrameKeepalive()
    # One per request: carries the withheld-call state across the lines of a turn.
    _tool_call_stripper = ServerToolCallStripper()
    # Derive the gate from permission_mode as the local guard does, or a non-stream ask runs unconfirmed.
    _external_confirm_gate = bool(payload.confirm_tool_calls) or (
        not payload.stream and _confirm_gate_needs_stream(payload)
    )
    if (
        _external_confirm_gate
        and not payload.bypass_permissions
        and not studio_tool_loop
        and (
            payload.enable_tools is True
            or bool(payload.enabled_tools)
            or bool(payload.tools)
            or bool(payload.openai_code_exec_container_id)
            or bool(payload.anthropic_code_exec_container_id)
        )
    ):
        raise HTTPException(
            status_code = 400,
            detail = openai_error_body(
                "confirm_tool_calls is only supported for local streaming tools.",
                status = 400,
                code = "invalid_request_error",
                param = "confirm_tool_calls",
            ),
        )
    _provider_info_entry = get_provider_info(provider_type)
    if _provider_info_entry is None or (managed is None and _provider_info_entry.get("managed")):
        raise HTTPException(
            status_code = 400,
            detail = f"Unknown provider type: {provider_type}",
        )
    if not base_url:
        base_url = get_base_url(provider_type)
    if not base_url:
        raise HTTPException(
            status_code = 400,
            detail = f"Base URL is required for provider type: {provider_type}",
        )
    # Validate the proxy destination before the API key is decrypted, so a
    # refused target never sees a credential. A managed upstream is Unsloth's own loopback.
    if managed is None:
        try:
            base_url = await asyncio.to_thread(validate_provider_base_url, base_url)
        except ValueError as exc:
            raise HTTPException(status_code = 400, detail = str(exc)) from None

    if provider_type == "openai_codex":
        from core.inference.openai_codex_auth import (
            OPENAI_CODEX_API_BASE,
            CodexAuthError,
            load_oauth_bundle,
            resolve_access,
        )
        from core.inference.openai_codex_client import (
            OpenAICodexClient,
            CodexTransportError,
            CodexQuotaError,
            CodexReauthorizationError,
            ensure_subscription_models,
            offered_subscription_model,
            offered_subscription_model_ids,
            forget_subscription_models,
            mark_subscription_catalog_stale,
            restore_subscription_catalog,
            subscription_catalog_known,
            saved_models_proven_for,
            subscription_catalog_matches_account,
            subscription_catalog_stale,
        )

        # Use the shared helper: a raising probe must withhold the credential, not 500.
        if _request_has_api_key(request) and not _request_is_saved_credential_workflow(request):
            raise HTTPException(
                status_code = 403,
                detail = "ChatGPT subscriptions are available only to Ganjalf UI and internal workflows.",
            )
        if not payload.provider_id or payload.encrypted_api_key:
            raise HTTPException(
                status_code = 400, detail = "A saved ChatGPT subscription connection is required."
            )
        if base_url != OPENAI_CODEX_API_BASE:
            raise HTTPException(status_code = 400, detail = "ChatGPT subscription routing is fixed.")
        if payload.stream is not True:
            raise HTTPException(
                status_code = 400, detail = "ChatGPT subscription chat requires stream=true."
            )
        model = payload.external_model or payload.model
        current_bundle = load_oauth_bundle(payload.provider_id)
        current_account = current_bundle.get("account_id") if current_bundle else None
        if current_account and not subscription_catalog_matches_account(
            payload.provider_id, current_account
        ):
            forget_subscription_models(payload.provider_id)
            mark_subscription_catalog_stale(payload.provider_id)
        restore_subscription_catalog(payload.provider_id, current_bundle)

        def _allowed_codex_models() -> set[str]:
            """Once read, the plan catalog is the authority; a saved slug survives hide, not a plan dropping it."""
            saved = set(config.get("models") or [])
            if subscription_catalog_known(payload.provider_id):
                return offered_subscription_model_ids(payload.provider_id) | {
                    slug
                    for slug in saved
                    if offered_subscription_model(payload.provider_id, slug) is not None
                }
            if subscription_catalog_stale(payload.provider_id):
                return set()
            if not saved_models_proven_for(payload.provider_id, current_account):
                # Saved models unproven for this account: a rebind before restart or on another worker leaves this.
                return set()
            return saved

        allowed_models = _allowed_codex_models()
        if model not in allowed_models:
            # Catalog is process-local; refresh once before refusing a saved slug.
            try:
                await ensure_subscription_models(payload.provider_id)
            except (CodexAuthError, CodexReauthorizationError) as exc:
                # Say reconnect: the connection, not the model, is the problem.
                raise HTTPException(status_code = 401, detail = str(exc)) from exc
            allowed_models = _allowed_codex_models()
        if model not in allowed_models:
            raise HTTPException(status_code = 400, detail = "Choose a curated Codex model.")

        image_requested = any(
            isinstance(message.content, list)
            and any(part.type == "image_url" for part in message.content)
            for message in payload.messages
        )
        listed_model = offered_subscription_model(payload.provider_id, model)
        # Vision flag is fixed for the run; an MCP tool may return a picture later.
        _may_receive_image = (
            image_requested
            or (
                _effective_enable_tools(payload) is True
                and (payload.enabled_tools is None or "view_image" in payload.enabled_tools)
            )
            # A tool can hand this loop a picture on a later turn...
            or bool(getattr(payload, "mcp_enabled", False))
            # A conversation already carrying an image needs the capability even with MCP off, or it is stripped.
            or _request_has_promotable_mcp_images(payload, exact = False)
        )
        if _may_receive_image and listed_model is None:
            # No catalog read this process; fetch modalities only when an image may be sent.
            try:
                await ensure_subscription_models(payload.provider_id)
            except (CodexAuthError, CodexReauthorizationError) as exc:
                # A dead connection is not a text-only model; this runs before resolve_access, so do not swallow it.
                raise HTTPException(status_code = 401, detail = str(exc)) from exc
            except Exception:
                pass
            listed_model = offered_subscription_model(payload.provider_id, model)
        model_supports_vision = listed_model.get("vision") if listed_model else None
        if model_supports_vision is None:
            from routes.providers import cached_catalog_model_inputs
            model_supports_vision = "image" in (cached_catalog_model_inputs("openai", model) or ())
        if not model_supports_vision:
            for message in payload.messages:
                if isinstance(message.content, list) and any(
                    part.type == "image_url" for part in message.content
                ):
                    raise HTTPException(
                        status_code = 400,
                        detail = f"{model} does not accept image input.",
                    )
        try:
            access_token, account_id = await resolve_access(payload.provider_id)
        except CodexAuthError as exc:
            raise HTTPException(status_code = 401, detail = str(exc)) from exc
        if (current_account and account_id != current_account) or (
            not subscription_catalog_matches_account(payload.provider_id, account_id)
        ):
            # Another worker rebound the connection; drop and re-judge before sending credentials.
            forget_subscription_models(payload.provider_id)
            mark_subscription_catalog_stale(payload.provider_id)
            if model not in _allowed_codex_models():
                raise HTTPException(status_code = 400, detail = "Choose a curated Codex model.")
        _codex_promoted_parts: list = []
        chat_messages = await _build_external_messages_async(
            payload.messages,
            model_supports_vision,
            provider_type = provider_type,
            base_url = base_url,
            promoted_out = _codex_promoted_parts,
        )
        tool_payloads = [
            tool.model_dump(exclude_none = True) if hasattr(tool, "model_dump") else tool
            for tool in (payload.tools or [])
        ]

        studio_tool_payloads: list[dict] = []
        if _explicit_studio_tool_loop_requested(payload):
            studio_tool_payloads = await _select_request_tools(
                payload,
                supports_vision = model_supports_vision,
                tools_on = _effective_enable_tools(payload) is True,
                mcp_allowed = bool(payload.mcp_enabled),
                ui_events = _ui_events,
            )
            if studio_tool_payloads:
                # The tool loop runs only when the catalog is non-empty; its approval handshake rides control frames.
                _reject_confirm_gate_without_channel(
                    payload, _ui_events, selected_names = _catalog_names(studio_tool_payloads)
                )
            # The loop owns its schemas; a caller catalog would yield calls we may not run.
            tool_payloads = studio_tool_payloads
            # Runs python/terminal locally: only the Full access sentence and skill catalog, no general nudge.
            _codex_nudge = _build_tool_action_nudge(
                tools = studio_tool_payloads,
                model_name = model,
                full_access = bool(payload.bypass_permissions),
                user_folder = await _tools_run_in_user_folder(payload, studio_tool_payloads),
                full_access_only = True,
            )
            chat_messages = _append_to_codex_instructions(chat_messages, _codex_nudge)
        _refuse_unused_mcp_image(_mcp_image, _catalog_names(studio_tool_payloads))
        chat_messages = _prepend_current_date_to_messages(
            chat_messages,
            request,
            include_api_key = bool(studio_tool_payloads),
        )
        cancel_event = _external_cancel_event(request)
        cancel_keys = tuple(
            _account_cancel_key(key) for key in (payload.cancel_id, payload.session_id) if key
        )

        async def _codex_stream():
            current_access_token = access_token

            async def _refresh_codex_access() -> tuple[str, str]:
                nonlocal current_access_token
                current_access_token, refreshed_account_id = await resolve_access(
                    payload.provider_id,
                    force_refresh = True,
                    expected_access_token = current_access_token,
                )
                if (current_account and refreshed_account_id != current_account) or (
                    not subscription_catalog_matches_account(
                        payload.provider_id, refreshed_account_id
                    )
                ):
                    # Mid-stream rebind: retrying would send under an unauthorized account.
                    forget_subscription_models(payload.provider_id)
                    mark_subscription_catalog_stale(payload.provider_id)
                    raise CodexAuthError(
                        "This ChatGPT connection changed accounts. Send the message again."
                    )
                return current_access_token, refreshed_account_id

            from core.inference.openai_codex_tool_loop import (
                CodexRunContext,
                CodexToolPolicy,
                stream_codex_with_studio_tools,
            )

            run = CodexRunContext(
                provider_id = payload.provider_id,
                thread_id = payload.thread_id,
                session_id = payload.session_id,
                messages = chat_messages,
                model = model,
                reasoning_effort = payload.reasoning_effort,
                response_format = _extract_response_format(payload),
                tool_choice = payload.tool_choice,
                continue_final_message = _continue_final_message(payload),
                supports_vision = model_supports_vision,
                promoted_image_parts = tuple(_codex_promoted_parts),
                max_tokens = _effective_max_tokens(payload),
            )
            policy = (
                CodexToolPolicy(
                    tools = studio_tool_payloads,
                    max_calls = (
                        payload.max_tool_calls_per_message
                        if payload.max_tool_calls_per_message is not None
                        else DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
                    ),
                    timeout = payload.tool_call_timeout or 300,
                    permission_mode = payload.permission_mode or "auto",
                    sandbox_level = payload.sandbox_level,
                    confirm_calls = _permission_mode_confirm(payload)
                    or _off_mode_sandbox_gate(payload, _ui_events),
                    bypass_permissions = bool(payload.bypass_permissions),
                    rag_scope = payload.rag_scope,
                    nudge_tool_calls = payload.nudge_tool_calls,
                    deduplicate_tool_calls = payload.deduplicate_tool_calls,
                )
                if studio_tool_payloads
                else None
            )
            should_cancel = False
            with _CANCEL_LOCK:
                now = time.monotonic()
                _prune_pending(now)
                for key in cancel_keys:
                    _CANCEL_REGISTRY.setdefault(key, set()).add(cancel_event)
                if (
                    payload.cancel_id
                    and _PENDING_CANCELS.pop(_account_cancel_key(payload.cancel_id), None)
                    is not None
                ):
                    should_cancel = True
            if should_cancel:
                cancel_event.set()

            async def _watch_disconnect() -> None:
                while not cancel_event.is_set():
                    if await request.is_disconnected():
                        mark_client_gone(cancel_event)
                        cancel_event.set()
                        return
                    await asyncio.sleep(0.1)

            disconnect_task = asyncio.create_task(_watch_disconnect())

            client = OpenAICodexClient(
                access_token,
                account_id,
                refresh_access = _refresh_codex_access,
            )
            try:
                # Closing upstream from the watcher makes cancel immediate even while no SSE line arrives.
                generator = (
                    stream_codex_with_studio_tools(
                        client,
                        run = run,
                        policy = policy,
                        cancel_event = cancel_event,
                        mcp_image = _mcp_image,
                    )
                    if policy
                    else client.stream(
                        provider_id = run.provider_id,
                        thread_id = run.thread_id,
                        messages = run.messages,
                        model = run.model,
                        max_tokens = _effective_max_tokens(payload),
                        reasoning_effort = run.reasoning_effort,
                        response_format = run.response_format,
                        tools = tool_payloads,
                        tool_choice = payload.tool_choice,
                        cancel_event = cancel_event,
                        continue_final_message = run.continue_final_message,
                    )
                )
                async for line in generator:
                    if cancel_event.is_set() or await request.is_disconnected():
                        await generator.aclose()
                        break
                    if not _ui_events and is_ui_control_sse_line(line):
                        if _drop_keepalive.due():
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue
                    if not _ui_events and policy is not None:
                        # Policy is set only when the loop owns the catalogue, so a call here is one this server runs.
                        line = _tool_call_stripper.strip(line)
                        if line is None:
                            # Withheld tool-call fragments are dropped here, and like gated frames they hold off the stall timer.
                            if _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            continue
                    yield f"{line}\n\n"
                # The loop can end without opening the turn a withheld call promised; flush the owed terminal chunk.
                _owed = _tool_call_stripper.owed_terminal_chunk()
                if _owed is not None:
                    yield f"{_owed}\n\n"
                yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                raise
            except CodexReauthorizationError as exc:
                from core.inference.openai_codex_auth import (
                    mark_reauthorization_required,
                    provider_oauth_write_guard,
                )

                async with provider_oauth_write_guard(payload.provider_id):
                    mark_reauthorization_required(
                        payload.provider_id,
                        expected_access_token = exc.metadata.get("access_token"),
                    )
                yield (
                    "data: "
                    + json.dumps({"error": {"message": str(exc), "type": "authentication_error"}})
                    + "\n\n"
                )
                yield "data: [DONE]\n\n"
            except CodexQuotaError as exc:
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "error": {
                                "message": str(exc),
                                "type": "rate_limit_error",
                                "metadata": exc.metadata,
                            }
                        }
                    )
                    + "\n\n"
                )
                yield "data: [DONE]\n\n"

            except CodexTransportError as exc:
                logger.warning(
                    "openai_codex.stream_failed",
                    error_type = type(exc).__name__,
                    status = exc.status,
                    error = str(exc),
                )
                yield (
                    "data: "
                    + json.dumps({"error": {"message": str(exc), "type": "upstream_error"}})
                    + "\n\n"
                )
                yield "data: [DONE]\n\n"

            except Exception as exc:
                logger.warning(
                    "openai_codex.stream_failed",
                    error_type = type(exc).__name__,
                    status = getattr(exc, "status", None),
                    error = str(exc),
                )
                yield (
                    "data: "
                    + json.dumps(
                        {"error": {"message": _friendly_error(exc), "type": "server_error"}}
                    )
                    + "\n\n"
                )
                yield "data: [DONE]\n\n"
            finally:
                await client.close()
                await _stop_local_disconnect_cancel_watcher(disconnect_task)

                with _CANCEL_LOCK:
                    for key in cancel_keys:
                        bucket = _CANCEL_REGISTRY.get(key)
                        if bucket:
                            bucket.discard(cancel_event)
                            if not bucket:
                                _CANCEL_REGISTRY.pop(key, None)

        return StreamingResponse(
            _codex_stream(),
            media_type = "text/event-stream",
            headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    api_key: Optional[str] = None
    if managed is not None:
        api_key = managed.api_key
    elif saved_provider_snapshot is not None:
        async with provider_config_guard(
            payload.provider_id,
            shared_by_owner = bool(saved_provider_snapshot.get("shared_by_owner")),
        ):
            current = await asyncio.to_thread(providers_db.get_provider, payload.provider_id)
            routing_fields = (
                "provider_type",
                "base_url",
                "api_type",
                "is_enabled",
                "reasoning_config",
            )
            if current is None or any(
                current.get(field) != saved_provider_snapshot.get(field) for field in routing_fields
            ):
                raise HTTPException(
                    status_code = 409,
                    detail = "Provider changed while the request was starting; retry.",
                )
            account_access.require_connection_model_allowed(
                current, payload.external_model or payload.model
            )
            may_use_saved = _request_may_use_saved_provider_key(request)
            api_key = await asyncio.to_thread(
                resolve_provider_api_key_or_400,
                payload.provider_id,
                payload.encrypted_api_key,
                allow_saved_key = may_use_saved,
            )
            if not payload.encrypted_api_key:
                # Saved headers can carry credentials: same gate as the saved key.
                extra_headers = current.get("extra_headers") if may_use_saved else None
    else:
        api_key = resolve_provider_api_key_or_400(
            payload.provider_id,
            payload.encrypted_api_key,
            # Scoped to the Deep Research workflow key: other internal keys belong to user recipes.
            allow_saved_key = (
                not _request_has_api_key(request) or _request_is_saved_credential_workflow(request)
            ),
        )

    model = managed.model if managed is not None else (payload.external_model or payload.model)
    if model == "default":
        raise HTTPException(
            status_code = 400,
            detail = "external_model is required when using an external provider.",
        )

    # Build messages, preserving multimodal content for vision providers
    from core.inference.providers import get_provider_info as _get_provider_info

    _pinfo = _get_provider_info(provider_type) or {}
    _supports_vision = (
        managed.supports_vision if managed is not None else _pinfo.get("supports_vision", False)
    )
    client = await asyncio.to_thread(
        ExternalProviderClient,
        provider_type = provider_type,
        base_url = base_url,
        api_key = api_key,
        api_type = api_type,
        **({"reasoning_config": reasoning_config} if reasoning_config is not None else {}),
        **({"extra_headers": extra_headers} if extra_headers else {}),
        **({"managed_loopback": True} if managed is not None else {}),
    )
    # Metadata preflights (served context window, template) run before streaming starts.
    if extra_headers:
        client.set_header_context(payload.thread_id, model)
    _takes_tool_images = _external_takes_mcp_images(provider_type, _supports_vision, model, _pinfo)
    if (
        _takes_tool_images
        and provider_type in ("ollama", "llama_cpp")
        and (studio_tool_loop or _messages_mention_mcp_images(payload.messages))
    ):
        # An unread flag keeps the image: a vision model must not lose it to a silent server.
        _takes_tool_images = await client.served_model_reads_images(model) is not False
    _external_promoted_parts: list = []
    chat_messages = await _build_external_messages_async(
        payload.messages,
        # Provider-wide flag for caller images; model-level answer gates MCP promotion only.
        _supports_vision,
        provider_type = provider_type,
        base_url = base_url,
        api_type = api_type,
        promoted_out = _external_promoted_parts,
        promote_mcp_images = _takes_tool_images,
        model = model,
        preserve_thinking = payload.preserve_thinking,
    )
    if _request_has_video(payload):
        await _forward_external_video(chat_messages, payload.video_base64)
    monitor_id = None
    if not getattr(request.state, "skip_api_monitor", False):
        monitor_id = api_monitor.start(
            endpoint = request.url.path,
            via_api_key = _request_used_api_key(request),
            method = request.method,
            model = managed.public_model if managed is not None else model,
            prompt = _monitor_prompt_from_messages(payload.messages),
            context_length = managed.context_length if managed is not None else None,
            subject = current_subject,
        )

    _non_stream_custom_responses = (
        provider_type == "custom" and api_type == "responses" and payload.stream is False
    )

    # Always send defaults to FastFlowLM, which otherwise reuses the previous request's values.
    _always_send = managed is not None
    _top_p_explicit = payload.top_p if _always_send or "top_p" in payload.model_fields_set else None
    _top_k_explicit = payload.top_k if _always_send or "top_k" in payload.model_fields_set else None
    _min_p_explicit = payload.min_p if "min_p" in payload.model_fields_set else None
    _repetition_penalty_explicit = (
        payload.repetition_penalty
        if _always_send or "repetition_penalty" in payload.model_fields_set
        else None
    )

    # Same selector as local/Codex: omitted enabled_tools means all allowed built-ins; [] stays empty.
    external_studio_tools: list[dict] = []
    if studio_tool_loop:
        external_studio_tools = await _select_request_tools(
            payload,
            supports_vision = _takes_tool_images,
            tools_on = _effective_enable_tools(payload) is True,
            mcp_allowed = bool(payload.mcp_enabled),
            ui_events = _ui_events,
        )
    run_studio_tool_loop = bool(external_studio_tools)
    _external_fit_tools = external_studio_tools if run_studio_tool_loop else payload.tools
    _refuse_unused_mcp_image(_mcp_image, _catalog_names(external_studio_tools))
    if run_studio_tool_loop:
        # Only once the catalog is known: mcp_enabled with no MCP tools skips the loop and needs no channel.
        _reject_confirm_gate_without_channel(
            payload, _ui_events, monitor_id, _catalog_names(external_studio_tools)
        )
    # Built before the date, because whether a nudge exists decides whether the server prompt
    # exemption is worth claiming: _append_to_system_message below displaces that prompt anyway.
    # Full access disables the sandbox, so the schemas say so; the general nudge stays off this path.
    _external_nudge = ""
    if run_studio_tool_loop:
        _external_nudge = _build_tool_action_nudge(
            tools = external_studio_tools,
            model_name = model,
            full_access = bool(payload.bypass_permissions),
            user_folder = await _tools_run_in_user_folder(payload, external_studio_tools),
            full_access_only = True,
        )
        # The compaction nudge is not part of the general nudge: once the thread has an archive
        # the catalogue carries search_conversation, and without this the model is never told
        # that turns it cannot see exist, so it answers that it has no record of them. Not when
        # no call can happen: the loop withdraws the catalogue and inline recall still runs.
        if not _tool_calls_are_disabled(payload):
            _external_nudge = _apply_compaction_nudge(
                _external_nudge, external_studio_tools, payload = payload
            )
    _served_template = None
    if (
        provider_type == "llama_cpp"
        and not _external_nudge
        and not _date_gate_blocks(request, run_studio_tool_loop)
        and current_date_prompt_line(request = request)
        and not any(m.get("role") in ("system", "developer") for m in chat_messages)
    ):
        _served_template = await client.served_chat_template(model)
    chat_messages = _prepend_current_date_to_messages(
        chat_messages,
        request,
        include_api_key = run_studio_tool_loop,
        provider_type = None if _external_nudge else provider_type,
        served_template = _served_template,
        tools = bool(external_studio_tools or payload.tools),
        controls = llama_cpp_template_controls(
            payload.enable_thinking, payload.reasoning_effort, payload.preserve_thinking
        ),
    )
    if _external_nudge:
        chat_messages = _append_to_system_message(chat_messages, _external_nudge)
    _provider_compacts = compacts_server_side(provider_type, base_url, api_type, model)
    # UNSLOTH_CONTEXT_OVERFLOW must not bypass Studio's auto-compact switch.
    if (
        managed is None
        and payload.context_overflow == "truncate_oldest"
        and (provider_type == "ollama" or not payload.compaction_threshold)
        and not _provider_compacts
    ):
        # a self-hosted server reports its startup window when the catalog has none.
        _loaded_window = None
        if provider_type == "ollama" or not payload.context_window:
            # Ollama loads its own num_ctx, usually far below the catalogued window.
            _loaded_window = await client.served_context_window(model)
        _served_window = min(filter(None, (payload.context_window, _loaded_window)), default = None)
        if _served_window and (_loaded_window or not payload.compaction_threshold):
            _threshold = min(
                _EXTERNAL_COMPACTION_THRESHOLD_MAX,
                int(_served_window * _compaction_share(payload)),
            )
            payload = payload.model_copy(
                update = {
                    "context_window": _served_window,
                    "compaction_threshold": min(
                        payload.compaction_threshold or _threshold, _threshold
                    ),
                }
            )

    async def _tool_result_window() -> Optional[int]:
        served = await client.served_context_window(model)
        return min(served, payload.context_window or served) if served else None

    _reply_room = None
    if (
        managed is None
        and provider_type in _WINDOW_ROOM_REPLY_PROVIDERS
        and _effective_max_tokens(payload) is None
    ):
        from routes.providers import cached_catalog_model_context

        _reply_window = None
        # Responses endpoints are hosted gateways with their own output caps.
        if api_type != "responses":
            # Ollama's loaded num_ctx is often far below the catalogued window.
            _reply_window = min(
                filter(None, (payload.context_window, await client.served_context_window(model))),
                default = None,
            ) or cached_catalog_model_context(provider_type, model)
        if _reply_window:
            _room_threshold = (
                payload.compaction_threshold
                if payload.context_overflow == "truncate_oldest"
                else None
            )
            _room_payload = payload

            def _reply_room(
                messages,
                tools = _external_fit_tools,
                threshold = None,
            ) -> int:
                # Fitted prompts are counted as sent: an irreducible turn can stay above the threshold.
                return _window_room_max_tokens(
                    _reply_window,
                    _external_token_counter(_room_payload, tools)(messages),
                    threshold,
                )

            payload = payload.model_copy(
                update = {"max_tokens": _reply_room(chat_messages, threshold = _room_threshold)}
            )
        elif _ui_stream_events_enabled(request):
            # Studio's Max with no window to read; an API caller keeps the provider's default.
            payload = payload.model_copy(update = {"max_tokens": _UNKNOWN_WINDOW_MAX_TOKENS})

    _external_truncation = None
    _external_max_tokens = _effective_max_tokens(payload)
    _compaction_fallback = None
    _request_branch = chat_messages
    _rolling = _rolling_context_policy(payload) is not None
    # The connection's "Auto-compact after" may pass the 200K default, never the model's window.
    _compaction_uncapped = bool(payload.compaction_uncapped and payload.compaction_threshold)
    if _compaction_uncapped and payload.context_window:
        payload = payload.model_copy(
            update = {
                "compaction_threshold": min(payload.compaction_threshold, payload.context_window)
            }
        )
    # No summary call; dropped turns go to the archive. "rolling" is the pre-summary cloud fit.
    _evict_only = (
        managed is None
        and payload.compaction_mode in ("rolling", "checkpoint")
        and not _provider_compacts
    )
    _rolling_only = _evict_only and payload.compaction_mode == "rolling"
    # Eviction's replacement: providers that compact server-side keep doing so themselves.
    _auto_summary = (
        bool(payload.compaction_threshold)
        and _rolling
        and not _provider_compacts
        and not _evict_only
    )
    # /compact. A saved thread only, so the summary outlives this request.
    _compact_now = (
        managed is None
        and not _evict_only
        and payload.compact_context is True
        and bool(payload.thread_id)
    )
    _first_turn_overrides: dict = {}
    if _compact_now and _provider_compacts:
        _native_trigger = None
        if provider_type != "anthropic":
            _native_trigger = _OPENAI_COMPACTION_MIN
        elif (
            await asyncio.to_thread(
                _external_token_counter(payload, _external_fit_tools), chat_messages
            )
            >= _ANTHROPIC_NATIVE_COMPACT_NOW_TOKENS
        ):
            _native_trigger = _ANTHROPIC_COMPACTION_MIN
        if _native_trigger is not None:
            # The provider compacts on this request because its trigger is already behind us.
            _first_turn_overrides = {"compaction_threshold": _native_trigger}
    _manual_summary_pending = _compact_now and not _first_turn_overrides
    _has_saved_summary = False
    if (
        managed is None
        and not _evict_only
        and payload.thread_id
        and not _auto_summary
        and not _manual_summary_pending
    ):
        from core.inference import cloud_compaction as _cloud_compaction
        _has_saved_summary = await asyncio.to_thread(
            _cloud_compaction.thread_has_summaries, str(payload.thread_id)
        )
    # A managed local engine keeps the evicting fit it always had.
    _fit_active = _auto_summary or (
        managed is None and (_manual_summary_pending or _has_saved_summary)
    )
    if _evict_only:
        # An earlier summary is not replayed: the turns it covered are evicted like any others.
        _fit_active = (bool(payload.compaction_threshold) and _rolling) or (
            not _rolling_only and payload.compact_context is True and bool(payload.thread_id)
        )
        if not _fit_active and not _rolling_only and payload.thread_id:
            # A /compact epoch stays in force with auto-compact off, as a saved summary does.
            from storage import studio_db as _studio_db
            _fit_active = bool(
                await asyncio.to_thread(
                    _studio_db.chat_thread_has_context_truncation, str(payload.thread_id)
                )
            )
    _evicting_fit = managed is not None or _evict_only
    # The mode names its context policy, over the process default and a checkpoint saved under the other mode.
    _evicting_payload = (
        payload.model_copy(update = {"context_policy": payload.compaction_mode})
        if _evict_only
        else payload
    )
    if _evict_only and _fit_active and not (payload.compaction_threshold and _rolling):
        # /compact or its epoch, auto-compact off or the error policy: nothing past it is evicted.
        _evicting_payload = _evicting_payload.model_copy(
            update = {
                "compaction_threshold": payload.context_window or _EXTERNAL_COMPACTION_THRESHOLD_MAX
            }
        )

    # Managed local engines keep the evicting fit, with its /compact checkpoint epochs.
    _checkpoint_pass: dict = {}
    _first_payload = _evicting_payload
    # The prompt last sent, so an overflow refit evicts below what the provider refused.
    _last_fit = None

    # As the plain fit decides it: a cloud model that never gets Studio tools cannot search an epoch.
    _model_can_reset = managed is not None or provider_model_runs_local_tools(
        provider_type, payload.external_model or payload.model
    )

    async def _managed_context_fitter(messages, tools):
        nonlocal _first_payload
        # After a checkpoint fit, later passes extend its result, as the GGUF loop does.
        candidate = _extend_checkpoint_fit(_checkpoint_pass, messages)
        later = candidate is not None

        def fit(conversation, fit_payload, first_pass):
            return _fit_external_context(
                conversation,
                fit_payload,
                tools = tools,
                branch = _request_branch,
                tool_loop = run_studio_tool_loop and not _tool_calls_are_disabled(payload),
                # The NPU has no compaction of its own, so /compact resets here as on GGUF.
                can_reset = (
                    not _rolling_only and not _tool_calls_are_disabled(payload) and _model_can_reset
                ),
                first_pass = first_pass,
                replays_manual = not _rolling_only,
            )

        refit = not later
        if later:
            fitted, truncation, fallback_max_tokens = await asyncio.to_thread(
                fit, candidate, _evicting_payload, False
            )
            refit = bool(
                truncation and (truncation.get("dropped_messages") or not truncation.get("fits"))
            )
            if refit:
                # Boundaries must count the full branch, so an overflow refits it without /compact.
                fitted, truncation, fallback_max_tokens = await asyncio.to_thread(
                    fit,
                    messages,
                    _evicting_payload.model_copy(update = {"compact_context": None}),
                    True,
                )
        else:
            # /compact applies to the loop's first fit only, whether or not it evicted anything.
            fitted, truncation, fallback_max_tokens = await asyncio.to_thread(
                fit, messages, _first_payload, True
            )
            _first_payload = _evicting_payload.model_copy(update = {"compact_context": None})
        # A refit moves the boundary, so the next pass extends this result, not the stale one.
        if (later and not refit) or (refit and truncation and truncation.get("checkpoint") is True):
            _checkpoint_pass.update(input = list(messages), fitted = fitted)
        return fitted, truncation, fallback_max_tokens

    # The loop passes this turn's catalogue: a withdrawn one (tool_choice "none", spent budget) costs nothing.
    async def _external_fit_steps(
        messages,
        tools = _external_fit_tools,
        *,
        force = None,
        auto = None,
        plan = None,
    ):
        """Yields a progress line when a summary has to be written first, then
        ``(messages, max_tokens, truncation_line)``."""
        nonlocal _external_truncation, _manual_summary_pending
        nonlocal _evicting_payload, _first_payload, _last_fit
        from core.inference import cloud_compaction

        if force is None and _manual_summary_pending:
            force = "manual"
        _manual_summary_pending = False
        if _evict_only and force == "overflow":
            # Half the refused prompt first, looser only when what the fit keeps is larger; kept for
            # the loop's later passes. The window stays: the fit clamps the reply cap against it.
            refused = _last_fit if _last_fit is not None else messages
            refused_tokens = _external_token_counter(payload, tools)(refused)
            unbounded, first_unbounded = _evicting_payload, _first_payload
            for threshold in _overflow_retry_thresholds(
                refused_tokens, _effective_max_tokens(unbounded)
            ):
                bound = {"compaction_threshold": threshold}
                _evicting_payload = unbounded.model_copy(update = bound)
                _first_payload = first_unbounded.model_copy(update = bound)
                _checkpoint_pass.clear()
                # A copy per probe: the fit shortens oversized attachments in place.
                fitted, truncation, fallback_max_tokens = await _managed_context_fitter(
                    copy.deepcopy(messages), tools
                )
                if truncation and truncation.get("dropped_messages") and truncation.get("fits"):
                    break
        elif _evicting_fit:
            fitted, truncation, fallback_max_tokens = await _managed_context_fitter(messages, tools)
        else:
            if plan is None:
                plan = await asyncio.to_thread(
                    _plan_external_compaction,
                    messages,
                    payload,
                    tools = tools,
                    auto = _auto_summary if auto is None else auto,
                    force = force,
                )
            if plan.to_summarise and not _non_stream_custom_responses:
                yield cloud_compaction.COMPACTING_SSE_LINE
            fitted, truncation, fallback_max_tokens = await _finish_external_compaction(
                plan,
                payload,
                client = client,
                model = model,
                tools = tools,
                branch = _request_branch,
                tool_loop = run_studio_tool_loop and not _tool_calls_are_disabled(payload),
            )
            if plan.force == "manual" and plan.summary_error and not _non_stream_custom_responses:
                yield cloud_compaction.compaction_failed_sse_line(plan.summary_error)
        _refuse_what_ollama_would_cut(provider_type, truncation, payload.context_window)
        fitted = _date_a_fitted_system_turn(fitted, request, run_studio_tool_loop)
        _last_fit = fitted
        if truncation and truncation.get("dropped_messages"):
            _external_truncation = truncation
        truncation_line = None
        if truncation and truncation.get("dropped_messages") and not _non_stream_custom_responses:
            truncation_line = _context_truncated_sse_chunk(
                f"chatcmpl-{uuid.uuid4().hex}", model, truncation
            ).rstrip("\n")
        yield fitted, fallback_max_tokens, truncation_line

    async def _external_context_fitter(
        messages,
        tools = _external_fit_tools,
        **options,
    ):
        fit = None
        async for step in _external_fit_steps(messages, tools, **options):
            if not isinstance(step, str):
                fit = step
        return fit

    async def _external_overflow_refit(messages, tools = _external_fit_tools):
        """The provider refused the prompt as too long: summarise everything before the newest
        turn. ``(None, None, None)`` when that changes nothing, so the refusal stands."""
        nonlocal _external_truncation
        earlier, _external_truncation = _external_truncation, None
        async for step in _external_fit_steps(messages, tools, force = "overflow"):
            if isinstance(step, str):
                yield step
                continue
            truncation = _external_truncation or {}
            changed = truncation.get("checkpoint_started") or (
                truncation.get("dropped_messages") and not truncation.get("summarized")
            )
            if not changed:
                _external_truncation = earlier
            yield step if changed else (None, None, None)

    # Only with auto-compact on: a user who switched it off gets the provider's refusal as is.
    _overflow_recovery = managed is None and _rolling

    if (
        payload.compaction_threshold
        and _rolling
        and _provider_compacts
        and (provider_type == "openai" or api_type == "responses")
    ):

        async def _compaction_fallback(messages):
            return await _external_context_fitter(messages, auto = True)

    _deferred_fit_plan = None
    # An overflow refit starts from the transcript, not from a prompt that already holds a summary.
    _unfitted_messages = chat_messages
    if _fit_active and not run_studio_tool_loop and _evicting_fit:
        chat_messages, _external_truncation, _external_max_tokens = await asyncio.to_thread(
            _fit_external_context,
            chat_messages,
            _evicting_payload,
            tools = _external_fit_tools,
            # Tools switched off this turn: /compact still resets, recalled inline, as on GGUF.
            can_reset = (bool(managed.supports_tools) if managed is not None else _model_can_reset)
            and not _tool_calls_are_disabled(payload)
            and not _rolling_only,
            replays_manual = not _rolling_only,
        )
        try:
            _refuse_what_ollama_would_cut(
                provider_type, _external_truncation, payload.context_window
            )
        except context_refusal.ContextBudgetExceeded as exc:
            raise _context_budget_http_error(exc)
        chat_messages = _date_a_fitted_system_turn(chat_messages, request, run_studio_tool_loop)
        _last_fit = chat_messages
    elif _fit_active and not run_studio_tool_loop:
        _prefit_plan = await asyncio.to_thread(
            _plan_external_compaction,
            chat_messages,
            payload,
            tools = _external_fit_tools,
            auto = _auto_summary,
            force = "manual" if _manual_summary_pending else None,
        )
        _manual_summary_pending = False
        if _prefit_plan.to_summarise and payload.stream and not _non_stream_custom_responses:
            # The summary call takes seconds: run it inside the stream, behind a progress frame.
            _deferred_fit_plan = _prefit_plan
        else:
            try:
                chat_messages, _external_max_tokens, _ = await _external_context_fitter(
                    chat_messages, plan = _prefit_plan
                )
            except context_refusal.ContextBudgetExceeded as exc:
                raise _context_budget_http_error(exc)

    cancel_event = _external_cancel_event(request)
    cancel_keys = tuple(key for key in (payload.cancel_id, payload.session_id) if key)

    async def _watch_disconnect() -> None:
        # tool execution may emit no SSE lines for minutes, so poll for disconnects.
        while not cancel_event.is_set():
            if await request.is_disconnected():
                cancel_event.set()
                return
            await asyncio.sleep(0.1)

    async def _stream():
        _provider_kwargs = dict(
            temperature = (
                None
                if provider_type == "custom"
                and api_type == "responses"
                and "temperature" not in payload.model_fields_set
                else payload.temperature
            ),
            top_p = _top_p_explicit,
            # honor max_completion_tokens when max_tokens is absent to avoid provider defaults.
            max_tokens = _external_max_tokens,
            presence_penalty = payload.presence_penalty,
            top_k = _top_k_explicit,
            min_p = _min_p_explicit,
            repetition_penalty = _repetition_penalty_explicit,
            enable_thinking = payload.enable_thinking,
            reasoning_effort = payload.reasoning_effort,
            preserve_thinking = payload.preserve_thinking,
            enable_prompt_caching = payload.enable_prompt_caching,
            openai_code_exec_container_id = payload.openai_code_exec_container_id,
            anthropic_code_exec_container_id = payload.anthropic_code_exec_container_id,
            prompt_cache_ttl = payload.prompt_cache_ttl,
            compaction_threshold = payload.compaction_threshold,
            compaction_uncapped = _compaction_uncapped,
            compaction_fallback = _compaction_fallback,
            fast_mode = payload.fast_mode,
            response_format = _extract_response_format(payload),
            thread_id = payload.thread_id,
        )
        # A managed runtime that drops a reply still closes with [DONE]; it is cut short, not done.
        managed_finish = _TurnFinish()
        if run_studio_tool_loop:
            # Drop caller catalog and hosted names Unsloth runs; endpoint check must match Responses translator.
            hosted_provider_type = (
                "openai"
                if provider_type == "custom"
                and api_type == "responses"
                and _is_openai_family_cloud(base_url)
                else provider_type
            )
            loop_hosted_tools = hosted_only_tools(hosted_provider_type, payload.enabled_tools)

            def _end_provider_turn() -> None:
                managed_finish.end_turn()
                if not _ui_events:
                    _tool_call_stripper.end_turn()

            gen = stream_with_studio_tools(
                OAICompatTransport(
                    client,
                    model = model,
                    continue_final_message = _continue_final_message(payload),
                    message_fitter = _external_fit_steps if _fit_active else None,
                    overflow_refitter = _external_overflow_refit if _overflow_recovery else None,
                    first_turn_overrides = _first_turn_overrides,
                    reply_limit = _reply_room,
                    enabled_tools = loop_hosted_tools or None,
                    stream = True,
                    **_provider_kwargs,
                ),
                run = ToolLoopRun(
                    messages = chat_messages,
                    session_id = payload.session_id,
                    thread_id = payload.thread_id,
                    # Only model id the client sees; if omitted it falls back to external, and usage is unattributed.
                    model = model,
                    tool_choice = payload.tool_choice,
                    continue_final_message = _continue_final_message(payload),
                    supports_vision = _takes_tool_images,
                    promoted_image_parts = tuple(_external_promoted_parts),
                    served_window = _tool_result_window if managed is None else None,
                    max_tokens = _external_max_tokens,
                ),
                policy = ToolLoopPolicy(
                    tools = external_studio_tools,
                    max_calls = (
                        payload.max_tool_calls_per_message
                        if payload.max_tool_calls_per_message is not None
                        else DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
                    ),
                    timeout = payload.tool_call_timeout or 300,
                    permission_mode = payload.permission_mode or "auto",
                    sandbox_level = payload.sandbox_level,
                    confirm_calls = _permission_mode_confirm(payload)
                    or _off_mode_sandbox_gate(payload, _ui_events),
                    bypass_permissions = bool(payload.bypass_permissions),
                    rag_scope = payload.rag_scope,
                    auto_heal = payload.auto_heal_tool_calls,
                    nudge_tool_calls = payload.nudge_tool_calls,
                    deduplicate_tool_calls = payload.deduplicate_tool_calls,
                    # Matches the strip below: only a headerless caller has its calls
                    # withheld, so only it needs a healed one the wire never carried flagged.
                    on_withheld_tool_call = (None if _ui_events else _tool_call_stripper.arm),
                    on_provider_turn_end = _end_provider_turn,
                ),
                cancel_event = cancel_event,
                mcp_image = _mcp_image,
            )
        else:
            _sent_messages = chat_messages

            def _send_plain(messages, **overrides):
                return client.stream_chat_completion(
                    messages = messages,
                    model = model,
                    enabled_tools = payload.enabled_tools,
                    tools = payload.tools,
                    tool_choice = payload.tool_choice,
                    continue_final_message = _continue_final_message(payload),
                    stream = payload.stream,
                    **{**_provider_kwargs, **overrides},
                )

            async def _plain_turn():
                nonlocal _sent_messages
                overrides = dict(_first_turn_overrides)
                if _deferred_fit_plan is not None:
                    fit = None
                    async for step in _external_fit_steps(chat_messages, plan = _deferred_fit_plan):
                        if isinstance(step, str):
                            yield step
                        else:
                            fit = step
                    _sent_messages, overrides["max_tokens"], truncation_line = fit
                    if truncation_line:
                        yield truncation_line
                if _reply_room is not None:
                    overrides["max_tokens"] = _reply_room(_sent_messages)
                async for line in _send_plain(_sent_messages, **overrides):
                    yield line

            async def _recover_plain():
                fit = None
                async for step in _external_overflow_refit(_unfitted_messages):
                    if not isinstance(step, str):
                        fit = step
                if fit is None or fit[0] is None:
                    return None
                refit_messages, max_tokens, truncation_line = fit
                if _reply_room is not None:
                    max_tokens = _reply_room(refit_messages)

                async def _resend():
                    if truncation_line:
                        yield truncation_line
                    async for line in _send_plain(refit_messages, max_tokens = max_tokens):
                        yield line

                return _resend

            if _overflow_recovery and not _non_stream_custom_responses:
                from core.inference import cloud_compaction
                gen = cloud_compaction.stream_with_overflow_retry(_plain_turn, _recover_plain)
            else:
                gen = _plain_turn()
        # Stops FastFlowLM for a waiting swap; a durable run has no client disconnect, so this is its only Stop.
        if managed is not None or getattr(cancel_event, "durable", False):
            gen = _stop_on_cancel(gen, cancel_event)
        disconnect_task = asyncio.create_task(_watch_disconnect()) if run_studio_tool_loop else None

        def _managed_cut_short() -> bool:
            return (
                managed is not None
                and not stream_failed
                and not managed_finish.finished
                and not cancel_event.is_set()
            )

        def _fail_cut_short() -> str:
            api_monitor.fail(monitor_id, _NPU_CUT_SHORT_ERROR["message"])
            return "data: " + json.dumps({"error": dict(_NPU_CUT_SHORT_ERROR)}) + "\n\n"

        try:
            sent_done = False
            stream_failed = False
            if (
                _external_truncation
                and _external_truncation.get("dropped_messages")
                and not _non_stream_custom_responses
            ):
                yield _context_truncated_sse_chunk(
                    f"chatcmpl-{uuid.uuid4().hex}", model, _external_truncation
                )
            provider_compaction_reported = False
            async for line in gen:
                if _is_openai_sse_done(line) and _managed_cut_short():
                    # intercept [DONE] before the monitor records a cut-short reply as complete.
                    yield _fail_cut_short()
                    stream_failed = True
                if managed is not None:
                    managed_finish.see(line)
                monitor_event = _monitor_openai_sse_line(monitor_id, line)
                if monitor_event is None:
                    try:
                        # stamp TTFT only for delta streams; stream:false reports total latency.
                        _monitor_openai_chunk(
                            monitor_id, json.loads(line), streaming = bool(payload.stream)
                        )
                    except Exception:
                        pass
                if _non_stream_custom_responses:
                    yield line
                    continue
                if monitor_event == "error":
                    stream_failed = True
                # Providers always send usage; hide the usage-only chunk unless the caller opted in.
                if not _wants_stream_usage(payload) and _is_openai_usage_only_sse(line):
                    continue
                if not _ui_events and is_ui_control_sse_line(line):
                    if _drop_keepalive.due():
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    continue
                if not _ui_events and run_studio_tool_loop:
                    # strip calls only in the loop because plain-proxy calls belong to the caller.
                    line = _tool_call_stripper.strip(line)
                    if line is None:
                        if _drop_keepalive.due():
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue
                yield f"{line}\n\n"
                if (
                    _provider_compacts
                    and not provider_compaction_reported
                    and _is_compaction_block_sse(line)
                ):
                    provider_compaction_reported = True
                    yield _context_truncated_sse_chunk(
                        f"chatcmpl-{uuid.uuid4().hex}",
                        model,
                        {
                            **_provider_compaction_truncation(chat_messages),
                            # /compact lowered the provider's trigger for this request.
                            **(
                                {"manual": True, "checkpoint_started": True}
                                if _first_turn_overrides
                                else {}
                            ),
                        },
                    )
                # inspect the line directly because a disabled monitor would duplicate [DONE].
                if _is_openai_sse_done(line):
                    sent_done = True
            if _non_stream_custom_responses:
                return
            # emit withheld terminal state before [DONE] if the loop did not open the promised turn.
            _owed = _tool_call_stripper.owed_terminal_chunk()
            if _owed is not None and not stream_failed:
                managed_finish.see(_owed)
                _monitor_openai_sse_line(monitor_id, _owed)
                yield f"{_owed}\n\n"
            if not sent_done and _managed_cut_short():
                yield _fail_cut_short()
                stream_failed = True
            if managed is not None and cancel_event.is_set() and not sent_done:
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "id": f"chatcmpl-{uuid.uuid4().hex}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                    )
                    + "\n\n"
                )
            if not sent_done:
                if not stream_failed:
                    _monitor_openai_sse_line(monitor_id, "data: [DONE]")
                yield "data: [DONE]\n\n"
        except asyncio.CancelledError:
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except GeneratorExit:
            api_monitor.finish(
                monitor_id, early_close_status() if early_close_status else "cancelled"
            )
            raise
        except Exception as exc:
            logger.error("external_provider.stream_error", error = str(exc))
            api_monitor.fail(monitor_id, _friendly_error(exc))
            error = (
                _openai_stream_error_chunk(exc)
                if isinstance(exc, context_refusal.ContextBudgetExceeded)
                else {"error": {"message": _friendly_error(exc), "type": "server_error"}}
            )
            if _non_stream_custom_responses:
                yield json.dumps(error)
                return
            # A bare EOF reads as success to the chat client; surface the failure.
            yield "data: " + json.dumps(error) + "\n\n"
            yield "data: [DONE]\n\n"
        finally:
            cancel_event.set()
            if disconnect_task is not None:
                # cancel_event ends the loop if is_disconnected() swallows cancellation (#7617).
                disconnect_task.cancel()
                await asyncio.gather(disconnect_task, return_exceptions = True)
            try:
                await gen.aclose()
            except RuntimeError:
                pass  # httpcore cleanup may raise on Python 3.13 with httpcore 1.0.x
            await client.close()

    def _tracked_stream():
        if not run_studio_tool_loop and managed is None:
            return _stream()

        async def _wrapped():
            inner = _stream()
            with _TrackedCancel.for_payload(
                cancel_event, payload, *cancel_keys, external = managed is None
            ):
                try:
                    async for chunk in inner:
                        yield chunk
                finally:
                    # explicit close releases the upstream request before garbage collection.
                    await inner.aclose()

        return _wrapped()

    if _non_stream_custom_responses:
        body = "".join([chunk async for chunk in _stream()])
        try:
            content = json.loads(body)
        except json.JSONDecodeError:
            logger.error("external_provider.non_stream_invalid_json")
            api_monitor.fail(
                monitor_id,
                "External provider returned an invalid non-streaming response.",
            )
            return JSONResponse(
                status_code = 502,
                content = openai_error_body(
                    "External provider returned an invalid non-streaming response.",
                    status = 502,
                ),
            )
        error_message = (
            _monitor_openai_error_message(content) if isinstance(content, dict) else None
        )
        if (
            not error_message
            and isinstance(content, dict)
            and _external_truncation
            and _external_truncation.get("dropped_messages")
        ):
            content["context_truncated"] = _external_truncation
        retry_after_header = None
        if error_message:
            api_monitor.fail(monitor_id, error_message)
            error = content.get("error") if isinstance(content, dict) else None
            raw_status = error.get("code") if isinstance(error, dict) else None
            retry_after_header = _safe_retry_after_header(
                error.get("retry_after") if isinstance(error, dict) else None
            )
            try:
                upstream_status = int(raw_status)
            except (TypeError, ValueError):
                upstream_status = 0
            status_code = upstream_status if 400 <= upstream_status <= 599 else 502
        else:
            api_monitor.finish(monitor_id)
            status_code = 200
        return JSONResponse(
            status_code = status_code,
            content = content,
            headers = (
                {"Retry-After": retry_after_header} if retry_after_header is not None else None
            ),
        )

    return StreamingResponse(
        _tracked_stream(),
        media_type = "text/event-stream",
        headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


_NPU_CUT_SHORT_ERROR = {
    "message": "The NPU model stopped before finishing its reply.",
    "type": "upstream_error",
}


def _npu_kv_cache_full(usage: Any) -> bool:
    """Whether FastFlowLM's usage says the reply used the whole loaded context."""
    if not isinstance(usage, dict):
        return False
    # active_kv_tokens is the KV position; total_tokens undercounts by the empty think block's
    # three uncounted tokens when thinking is off.
    total = usage.get("active_kv_tokens")
    if not isinstance(total, int):
        total = usage.get("total_tokens")
    capacity = usage.get("max_kv_token_capacity")
    return (
        isinstance(total, int) and isinstance(capacity, int) and capacity > 0 and total >= capacity
    )


def _explain_npu_error_line(npu, mark, line: str) -> str:
    """A Lemonade SSE error line, its message carrying the reason lemond printed for it."""
    try:
        chunk = json.loads(line[len("data:") :].strip())
    except ValueError:
        return line
    error = chunk.get("error") if isinstance(chunk, dict) else None
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        error["message"] = npu.explain_failure(mark, error["message"])
    elif isinstance(error, str):
        chunk["error"] = npu.explain_failure(mark, error)
    else:
        return line
    return "data: " + json.dumps(chunk)


class _NpuStreamRelay:
    """Normalize model IDs, enforce stop sequences, and collect non-streaming replies.

    FastFlowLM ignores stop sequences, so buffer partial matches until resolved.
    """

    def __init__(self, public_model: str, stop: Optional[list[str]]) -> None:
        self.public_model = public_model
        self.stop = stop or []
        self._pending = ""
        self.stopped = False
        self.content = ""
        self.reasoning = ""
        self.tool_calls: dict[int, dict] = {}
        self.finish_reason: Optional[str] = None
        self.usage: Optional[dict] = None
        self.error: Optional[dict] = None
        self.completion_id: Optional[str] = None
        self.created: Optional[int] = None
        self.context_truncated: Optional[dict] = None

    def _held_back(self, text: str) -> int:
        """Length of the longest tail of ``text`` that begins some stop sequence."""
        longest = 0
        for stop in self.stop:
            for size in range(min(len(stop) - 1, len(text)), 0, -1):
                if stop.startswith(text[-size:]):
                    longest = max(longest, size)
                    break
        return longest

    def _take_content(self, text: str) -> str:
        buffer = self._pending + text
        hits = [index for index in (buffer.find(stop) for stop in self.stop) if index >= 0]
        if hits:
            self._pending = ""
            self.stopped = True
            return buffer[: min(hits)]
        keep = self._held_back(buffer)
        self._pending = buffer[len(buffer) - keep :] if keep else ""
        return buffer[: len(buffer) - keep] if keep else buffer

    def _chunk(
        self,
        delta: dict,
        finish_reason: Optional[str],
        tool_event: Optional[dict] = None,
    ) -> str:
        chunk = {
            "id": self.completion_id or "chatcmpl-npu",
            "object": "chat.completion.chunk",
            "created": self.created or int(time.time()),
            "model": self.public_model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if tool_event is not None:
            chunk["_toolEvent"] = tool_event
        return "data: " + json.dumps(chunk)

    def feed(self, line: str) -> list[str]:
        """The lines to send on for one line of the upstream stream."""
        if not line.startswith("data:"):
            return [line]
        raw = line[len("data:") :].strip()
        if raw == "[DONE]":
            out = []
            if self._pending:
                self.content += self._pending
                out.append(self._chunk({"content": self._pending}, None))
                self._pending = ""
            out.append(line)
            return out
        try:
            chunk = json.loads(raw)
        except ValueError:
            return [line]
        if not isinstance(chunk, dict):
            return [line]
        if "error" in chunk:
            self.error = (
                chunk["error"]
                if isinstance(chunk["error"], dict)
                else {"message": str(chunk["error"])}
            )
            return [line]
        if isinstance(chunk.get("context_truncated"), dict):
            self.context_truncated = chunk["context_truncated"]
        self.completion_id = self.completion_id or chunk.get("id")
        self.created = self.created or chunk.get("created")
        if "model" in chunk:
            chunk["model"] = self.public_model
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        out: list[str] = []
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str):
                self.reasoning += reasoning
            for call in delta.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                slot = self.tool_calls.setdefault(
                    int(call.get("index", len(self.tool_calls))),
                    {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                )
                slot["id"] = call.get("id") or slot["id"]
                function = call.get("function") or {}
                slot["function"]["name"] += function.get("name") or ""
                slot["function"]["arguments"] += function.get("arguments") or ""
            content = delta.get("content")
            if isinstance(content, str) and self.stop:
                visible = self._take_content(content)
                self.content += visible
                delta["content"] = visible
                if self.stopped:
                    self.finish_reason = "stop"
                    choice["finish_reason"] = None
                    out.append("data: " + json.dumps(chunk))
                    out.append(self._chunk({}, "stop"))
                    out.append("data: [DONE]")
                    return out
            elif isinstance(content, str):
                self.content += content
            if choice.get("finish_reason") is not None:
                if choice["finish_reason"] == "stop" and _npu_kv_cache_full(chunk.get("usage")):
                    # FastFlowLM says "stop" when the reply filled the context.
                    choice["finish_reason"] = "length"
                    out.append(self._chunk({}, None, {"type": "context_window_exceeded"}))
                self.finish_reason = choice["finish_reason"]
                if self._pending:
                    # The reply ended partway into a stop sequence, so what was held back is text.
                    delta["content"] = (delta.get("content") or "") + self._pending
                    self.content += self._pending
                    self._pending = ""
                    choice["delta"] = delta
        out.append("data: " + json.dumps(chunk))
        return out

    def completion(self) -> dict:
        # A tool-calling turn often streams only newlines as text; OpenAI sends null content there.
        content = self.content if self.content.strip() or not self.tool_calls else ""
        message: dict[str, Any] = {"role": "assistant", "content": content or None}
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        if self.tool_calls:
            message["tool_calls"] = [self.tool_calls[index] for index in sorted(self.tool_calls)]
        body = {
            "id": self.completion_id or f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": self.created or int(time.time()),
            "model": self.public_model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": self.finish_reason or "stop",
                    "logprobs": None,
                }
            ],
        }
        if self.usage is not None:
            body["usage"] = self.usage
        if self.context_truncated is not None:
            body["context_truncated"] = self.context_truncated
        return body


def _refuse_npu_chat_request(payload, *, supports_vision: bool, supports_tools: bool) -> None:
    """Reject a chat request FastFlowLM cannot serve; also run before a switch to an NPU model."""
    if _wants_multiple_choices(payload):
        _raise_unsupported_n("NPU chat completions")
    if _response_format_constrains_decoding(payload):
        _raise_unsupported_openai_parameter(
            "response_format",
            "response_format needs a grammar engine, and FastFlowLM on the NPU has none.",
        )
    if _raw_param := _raw_grammar_param(payload):
        _raise_unsupported_openai_parameter(
            _raw_param, f"{_raw_param} needs a grammar engine, and FastFlowLM on the NPU has none."
        )
    if getattr(payload, "seed", None) is not None:
        _raise_unsupported_openai_parameter(
            "seed", "FastFlowLM on the NPU does not take a sampling seed."
        )
    if getattr(payload, "frequency_penalty", 0.0):
        _raise_unsupported_openai_parameter(
            "frequency_penalty", "FastFlowLM on the NPU does not take a frequency penalty."
        )
    if getattr(payload, "logit_bias", None):
        _raise_unsupported_openai_parameter(
            "logit_bias", "FastFlowLM on the NPU does not take a logit bias."
        )
    if payload.logprobs or payload.top_logprobs is not None:
        _raise_unsupported_openai_parameter(
            "logprobs", "FastFlowLM on the NPU does not report log probabilities."
        )
    if (
        _request_has_video(payload)
        or payload.audio_base64
        or _messages_have_input_audio(payload.messages)
    ):
        raise HTTPException(
            status_code = 400, detail = "Audio and video input are not supported on the NPU."
        )
    if not supports_vision and _request_has_attached_image(payload):
        raise HTTPException(
            status_code = 400,
            detail = "This NPU model does not read images. Load a vision model to send one.",
        )
    if payload.tools and payload.tool_choice != "none":
        if payload.parallel_tool_calls is False:
            _raise_unsupported_openai_parameter(
                "parallel_tool_calls",
                "FastFlowLM on the NPU cannot limit a reply to one tool call.",
            )
        if payload.tool_choice not in (None, "auto"):
            _raise_unsupported_openai_parameter(
                "tool_choice", "FastFlowLM on the NPU chooses its own tool; use auto or none."
            )
        if not supports_tools:
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    "This NPU model does not support tool calling.",
                    status = 400,
                    code = "unsupported_parameter",
                    param = "tools",
                ),
            )


async def _npu_chat_completions(payload, request: Request, current_subject: str):
    """Proxy NPU chat, rejecting unsupported parameters.

    Always stream upstream: FastFlowLM's non-streaming replies mishandle reasoning
    and finish reasons on length cutoffs. Collect the stream for JSON callers.
    """
    from core.inference.npu_backend import NpuError, get_npu_backend

    npu = get_npu_backend()
    try:
        upstream = await asyncio.to_thread(npu.upstream)
    except NpuError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from None
    _refuse_npu_chat_request(
        payload,
        supports_vision = upstream.supports_vision,
        supports_tools = upstream.supports_tools,
    )
    if payload.tool_choice == "none":
        # FastFlowLM 1.0.3 ignores tool_choice and calls a tool anyway.
        payload.tools = None

    _normalize_chat_reasoning_controls(payload)
    if not upstream.supports_reasoning:
        payload.enable_thinking = False
    elif payload.enable_thinking is None:
        payload.enable_thinking = payload.reasoning_effort != "none"
    _fill_recommended_sampling_openai(
        payload,
        upstream.sampling_model or upstream.model,
        thinking = payload.enable_thinking if upstream.supports_reasoning else None,
    )

    wants_stream = bool(payload.stream)
    relay = _NpuStreamRelay(upstream.public_model, _normalize_stop_sequences(payload.stop))
    update: dict = {"stream": True}
    if not wants_stream:
        # The proxy drops the usage-only chunk unless the payload opts in, and the reply needs it.
        update["stream_options"] = {"include_usage": True}
    if upstream.context_length and _rolling_context_policy(payload) is not None:
        # Lemonade does not compact, so fit the chat to the loaded window as managed engines do.
        window = min(filter(None, (payload.context_window, upstream.context_length)))
        threshold = min(
            _EXTERNAL_COMPACTION_THRESHOLD_MAX,
            int(window * _compaction_share(payload)),
        )
        update["context_window"] = window
        update["compaction_threshold"] = min(payload.compaction_threshold or threshold, threshold)
    if _legacy_image_is_distinct(payload):
        # The proxy reads messages only, so splice a top-level image in as GGUF chat does.
        update["messages"] = [
            ChatMessage.model_validate(message)
            for message in _openai_messages_for_passthrough(payload, vision = True)
        ]
    upstream_payload = payload.model_copy(update = update)
    response = await _proxy_to_external_provider(
        upstream_payload,
        request,
        current_subject,
        managed = upstream,
        early_close_status = lambda: "completed" if relay.stopped else "cancelled",
    )

    async def _lines():
        body = response.body_iterator
        # Opened after every refusal: a window marks any load it overlaps as shared for good.
        output_mark = npu.output_mark(upstream)
        lines = iter_sse_lines(body)
        try:
            async for line in lines:
                if line.startswith("data:") and '"error"' in line:
                    line = await asyncio.to_thread(_explain_npu_error_line, npu, output_mark, line)
                if line.strip():
                    yield line
        finally:
            try:
                await lines.aclose()
            finally:
                await body.aclose()

    if wants_stream:

        async def _stream():
            lines = _lines()
            try:
                async for line in lines:
                    for out in relay.feed(line):
                        yield f"{out}\n\n"
                    if relay.stopped:
                        return
            finally:
                await lines.aclose()

        return StreamingResponse(
            _stream(),
            media_type = "text/event-stream",
            headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Nothing cancels a handler whose caller left, so watch for it: FastFlowLM is the one runtime.
    disconnected = threading.Event()

    async def _watch_disconnect() -> None:
        while not disconnected.is_set():
            if await request.is_disconnected():
                disconnected.set()
                return
            await asyncio.sleep(0.25)

    watcher = asyncio.create_task(_watch_disconnect())
    lines = _stop_on_cancel(_lines(), disconnected)
    try:
        async for line in lines:
            relay.feed(line)
            if relay.stopped or relay.error is not None:
                break
    finally:
        await _stop_local_disconnect_cancel_watcher(watcher)
        await lines.aclose()
    if disconnected.is_set():
        return Response(status_code = 499)
    if relay.error is not None:
        try:
            status = int(relay.error.get("code") or 502)
        except (TypeError, ValueError):
            status = 502
        status = status if 400 <= status < 600 else 502
        return JSONResponse(status_code = status, content = {"error": relay.error})
    if relay.finish_reason is None:
        return JSONResponse(status_code = 502, content = {"error": dict(_NPU_CUT_SHORT_ERROR)})
    return JSONResponse(content = relay.completion())


# ── OpenAI shell-tool container management ───────────────────────


def _resolve_openai_cloud_client(
    body: OpenAIContainerRequest, *, allow_saved_key: bool
) -> ExternalProviderClient:
    """Needs an OpenAI cloud base URL (shell tool exists only there); runs on the loop for one snapshot."""
    base_url = body.provider_base_url or get_base_url("openai")
    config: dict = {}
    saved_config = bool(body.provider_id and not body.encrypted_api_key)
    if saved_config:
        config = providers_db.get_provider(body.provider_id)
        if config is None:
            raise HTTPException(
                status_code = 404,
                detail = f"Provider config not found: {body.provider_id}",
            )
        if config["provider_type"] != "openai":
            raise HTTPException(
                status_code = 400,
                detail = "OpenAI container management requires a saved OpenAI provider.",
            )
        if config.get("shared_by_owner"):
            raise HTTPException(
                status_code = 403,
                detail = "OpenAI containers are not available on a connection shared by the owner.",
            )

        if not config["is_enabled"]:
            raise HTTPException(
                status_code = 400,
                detail = f"Provider '{config['display_name']}' is disabled.",
            )
        base_url = config["base_url"]
    from urllib.parse import urlparse

    parsed_base_url = urlparse(base_url)
    if parsed_base_url.scheme != "https" or parsed_base_url.hostname != "api.openai.com":
        raise HTTPException(
            status_code = 400,
            detail = (
                "OpenAI container management is only available on the "
                "managed cloud (api.openai.com). The provider's base URL "
                f"points at {base_url!r}."
            ),
        )
    api_key = resolve_provider_api_key_or_400(
        body.provider_id,
        body.encrypted_api_key,
        allow_saved_key = allow_saved_key,
    )
    if not api_key:
        raise HTTPException(status_code = 400, detail = "No OpenAI API key is saved.")
    # Same project / organization scope as chat on this connection.
    headers = config.get("extra_headers") if saved_config and allow_saved_key else None
    return ExternalProviderClient(
        provider_type = "openai",
        base_url = base_url,
        api_key = api_key,
        **({"extra_headers": headers} if headers else {}),
    )


def _summarize_container(raw: dict) -> OpenAIContainerSummary:
    expires = raw.get("expires_after")
    expires_minutes: Optional[int] = None
    if isinstance(expires, dict):
        minutes = expires.get("minutes")
        if isinstance(minutes, int):
            expires_minutes = minutes
    return OpenAIContainerSummary(
        id = str(raw.get("id") or ""),
        name = raw.get("name"),
        created_at = raw.get("created_at") if isinstance(raw.get("created_at"), int) else None,
        last_active_at = raw.get("last_active_at")
        if isinstance(raw.get("last_active_at"), int)
        else None,
        expires_after_minutes = expires_minutes,
        status = raw.get("status") if isinstance(raw.get("status"), str) else None,
    )


@router.post(
    "/external/openai/containers/list",
    response_model = ListOpenAIContainersResponse,
)
async def list_openai_containers(
    body: OpenAIContainerRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
) -> ListOpenAIContainersResponse:
    """List the user's OpenAI shell-tool containers."""
    client = _resolve_openai_cloud_client(body, allow_saved_key = not _request_has_api_key(request))
    try:
        try:
            raw = await client.list_openai_containers()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            raise HTTPException(
                status_code = exc.response.status_code if exc.response else 502,
                detail = f"OpenAI rejected /containers list: {detail}",
            )
        except httpx.HTTPError as exc:
            raise log_and_http_error(
                exc,
                502,
                "Could not reach OpenAI.",
                event = "openai_container_list.transport_error",
                log = logger,
            )
        # OpenAI lists expired containers indefinitely; hide them.
        return ListOpenAIContainersResponse(
            containers = [
                _summarize_container(c)
                for c in raw
                if isinstance(c, dict) and c.get("status") != "expired"
            ],
        )
    finally:
        await client.close()


@router.post(
    "/external/openai/containers/create",
    response_model = OpenAIContainerSummary,
)
async def create_openai_container(
    body: CreateOpenAIContainerBody,
    request: Request,
    _current_subject: str = Depends(get_current_subject),
) -> OpenAIContainerSummary:
    """Create a named container with the user-chosen idle TTL."""
    client = _resolve_openai_cloud_client(body, allow_saved_key = not _request_has_api_key(request))
    try:
        try:
            raw = await client.create_openai_container(
                name = body.name,
                ttl_minutes = body.ttl_minutes,
            )
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            raise HTTPException(
                status_code = exc.response.status_code if exc.response else 502,
                detail = f"OpenAI rejected /containers create: {detail}",
            )
        except httpx.HTTPError as exc:
            raise log_and_http_error(
                exc,
                502,
                "Could not reach OpenAI.",
                event = "openai_container_create.transport_error",
                log = logger,
            )
        if not isinstance(raw, dict):
            raise HTTPException(
                status_code = 502,
                detail = "OpenAI returned an unexpected container payload.",
            )
        return _summarize_container(raw)
    finally:
        await client.close()


@router.post("/external/openai/containers/delete", status_code = 204)
async def delete_openai_container(
    body: DeleteOpenAIContainerBody,
    request: Request,
    current_subject: str = Depends(get_current_subject),
) -> None:
    """Delete a named container by id."""
    logger.info(
        "openai_container_delete.request subject=%s container_id=%s base_url=%s",
        current_subject,
        body.container_id,
        body.provider_base_url,
    )
    client = _resolve_openai_cloud_client(body, allow_saved_key = not _request_has_api_key(request))
    try:
        try:
            await client.delete_openai_container(body.container_id)
            logger.info(
                "openai_container_delete.success container_id=%s",
                body.container_id,
            )
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            logger.warning(
                "openai_container_delete.openai_rejected container_id=%s status=%s body=%s",
                body.container_id,
                exc.response.status_code if exc.response else None,
                detail,
            )
            raise HTTPException(
                status_code = exc.response.status_code if exc.response else 502,
                detail = f"OpenAI rejected /containers delete: {detail}",
            )
        except httpx.HTTPError as exc:
            raise log_and_http_error(
                exc,
                502,
                "Could not reach OpenAI.",
                event = "openai_container_delete.transport_error",
                log = logger,
            )
    finally:
        await client.close()


_REASONING_EFFORT_VALUES = {"none", "minimal", "low", "medium", "high", "max", "xhigh"}


def _valid_reasoning_effort(value) -> Optional[str]:
    """An effort level the templates understand, else None."""
    if isinstance(value, str) and value in _REASONING_EFFORT_VALUES:
        return value
    return None


def _chat_template_reasoning_kwargs(payload) -> dict:
    """Validated reasoning controls from OpenAI ``extra_body``."""
    extra = getattr(payload, "model_extra", None)
    template_kwargs = extra.get("chat_template_kwargs") if isinstance(extra, dict) else None
    if not isinstance(template_kwargs, dict):
        return {}
    controls = {}
    enable_thinking = template_kwargs.get("enable_thinking")
    if isinstance(enable_thinking, bool):
        controls["enable_thinking"] = enable_thinking
    effort = _valid_reasoning_effort(template_kwargs.get("reasoning_effort"))
    if effort is not None:
        controls["reasoning_effort"] = effort
    preserve = template_kwargs.get("preserve_thinking")
    if isinstance(preserve, bool):
        controls["preserve_thinking"] = preserve
    return controls


_CHAT_TEMPLATE_REASONING_KEYS = ("enable_thinking", "reasoning_effort", "preserve_thinking")


def _consume_chat_template_reasoning_kwargs(payload) -> None:
    """Drop the reasoning keys a lift has just taken onto the typed fields, which is what makes the lift a fixed point; every render rebuilds the nested dict from those fields through ``_reasoning_template_kwargs``. Rebinds a filtered copy rather than popping: the dict is the parsed request body, shared with anything else holding it."""
    extra = getattr(payload, "model_extra", None)
    template_kwargs = extra.get("chat_template_kwargs") if isinstance(extra, dict) else None
    if not isinstance(template_kwargs, dict):
        return
    if not any(key in template_kwargs for key in _CHAT_TEMPLATE_REASONING_KEYS):
        return
    extra["chat_template_kwargs"] = {
        key: value
        for key, value in template_kwargs.items()
        if key not in _CHAT_TEMPLATE_REASONING_KEYS
    }


def _extra_chat_template_kwargs(payload) -> Optional[dict]:
    """Non-reasoning ``chat_template_kwargs`` (e.g. ``verification``), forwarded to llama-server as sent (#16545)."""
    extra = getattr(payload, "model_extra", None)
    template_kwargs = extra.get("chat_template_kwargs") if isinstance(extra, dict) else None
    if not isinstance(template_kwargs, dict):
        return None
    extras = {
        key: value
        for key, value in template_kwargs.items()
        if isinstance(key, str) and key not in _CHAT_TEMPLATE_REASONING_KEYS
    }
    return extras or None


def _with_extra_chat_template_kwargs(payload, template_kwargs: Optional[dict]) -> Optional[dict]:
    """Studio's resolved reasoning keys win over same-named caller extras."""
    extras = _extra_chat_template_kwargs(payload)
    return {**extras, **(template_kwargs or {})} if extras else template_kwargs


def _resolve_reasoning_controls(
    enable_thinking: Optional[bool], reasoning_effort: Optional[str]
) -> tuple[Optional[bool], Optional[str]]:
    """Resolve the on/off gate while keeping a compatible effort level."""
    if reasoning_effort is None:
        return enable_thinking, None
    effort_enables_thinking = reasoning_effort != "none"
    if enable_thinking is None:
        return effort_enables_thinking, reasoning_effort
    if enable_thinking != effort_enables_thinking:
        return enable_thinking, None
    return enable_thinking, reasoning_effort


def _normalize_chat_reasoning_controls(payload) -> None:
    """Merge typed and nested controls, then remove contradictory state. Consumes what it lifts, so the second call /v1/responses makes inside the chat route is a no-op; otherwise a dropped contradictory effort came back through the nested-effort rescue and reached generation."""
    nested = _chat_template_reasoning_kwargs(payload)
    _consume_chat_template_reasoning_kwargs(payload)
    fields_set = getattr(payload, "model_fields_set", set())
    typed_enable = payload.enable_thinking if "enable_thinking" in fields_set else None
    typed_effort = (
        _valid_reasoning_effort(payload.reasoning_effort)
        if "reasoning_effort" in fields_set
        else None
    )

    if typed_enable is not None or typed_effort is not None:
        enable_thinking, reasoning_effort = _resolve_reasoning_controls(typed_enable, typed_effort)
        nested_effort = nested.get("reasoning_effort")
        if typed_effort is None and nested_effort is not None:
            _, compatible_effort = _resolve_reasoning_controls(enable_thinking, nested_effort)
            if compatible_effort is not None:
                reasoning_effort = compatible_effort
    elif "enable_thinking" in nested or "reasoning_effort" in nested:
        enable_thinking, reasoning_effort = _resolve_reasoning_controls(
            nested.get("enable_thinking"), nested.get("reasoning_effort")
        )
    else:
        # Lowest priority: Anthropic ``thinking``, already mapped onto the boolean.
        enable_thinking = payload.enable_thinking
        reasoning_effort = _valid_reasoning_effort(payload.reasoning_effort)

    payload.enable_thinking = enable_thinking
    payload.reasoning_effort = reasoning_effort
    if payload.preserve_thinking is None and "preserve_thinking" in nested:
        payload.preserve_thinking = nested["preserve_thinking"]


def _sampling_thinking_mode(llama_backend, payload) -> Optional[bool]:
    if not getattr(llama_backend, "supports_reasoning", False):
        return None
    return _think_parsing_expected(llama_backend, payload)


def _client_sampling(payload) -> dict:
    from utils.inference.inference_config import SAMPLING_FIELD_NAMES
    return {
        f: (getattr(payload, f) if f in payload.model_fields_set else None)
        for f in SAMPLING_FIELD_NAMES
    }


def _fill_recommended_sampling_openai(
    payload,
    model_id,
    thinking = None,
    explicit = None,
) -> None:
    """Fills only fields the client did not send; a second fill must pass the first fill's explicit set."""
    from utils.inference.inference_config import resolve_effective_sampling

    if explicit is None:
        explicit = _client_sampling(payload)
    effective = resolve_effective_sampling(
        model_id, explicit, thinking = thinking, agentic = _payload_offers_tools(payload)
    )
    for field, value in effective.items():
        setattr(payload, field, value)


def _anthropic_offers_tools(payload) -> bool:
    """The Messages API spells tool_choice as {"type": "none"}; anything else may call a tool."""
    choice = getattr(payload, "tool_choice", None)
    kind = choice.get("type") if isinstance(choice, dict) else getattr(choice, "type", choice)
    if kind == "none":
        return False
    return bool(getattr(payload, "tools", None)) or bool(getattr(payload, "enable_tools", None))


def _agents_to_offer(payload) -> list[dict]:
    """Who can be given work in this chat's folder: a creative project has its specialists too, and one
    that becomes creative in this turn names them already: named only from the next message on, they
    changed the head of the prompt and the whole chat was read again."""
    from core.creative import start as creative_start
    from core.inference.tools import _get_workdir
    from core.plugins.agents import available_agents

    session_id = getattr(payload, "session_id", None)
    return available_agents(
        _get_workdir(session_id),
        listing = True,
        film = bool(getattr(payload, "messages", None))
        and bool(_asked_for(payload, lambda text: creative_start.offered(text, session_id))),
    )


def _plugin_agent_tool(payload = None) -> Optional[dict]:
    """run_agent (built-in explore and general-purpose agents, plus plugin agents) when a llama.cpp model is loaded."""
    try:
        from core.plugins.agents import tool_definition
        from core.plugins.model_router import ready_without_local

        if not get_llama_cpp_backend().is_loaded and not ready_without_local():
            return None
        return tool_definition(_agents_to_offer(payload))
    except Exception as exc:
        logger.debug("Plugin agents unavailable: %s", exc)
        return None


def _supervisor_tool(payload = None) -> Optional[dict]:
    """run_plan beside run_agent, where the window has room for a plan and its reports."""
    try:
        from core.plugins import supervisor

        context = int(get_llama_cpp_backend().context_length or 0)
        floor = int(os.environ.get("GANJALF_SUPERVISOR_MIN_CONTEXT") or supervisor.MIN_CONTEXT)
        return (
            None if 0 < context < floor else supervisor.tool_definition(_agents_to_offer(payload))
        )
    except Exception as exc:  # noqa: BLE001 -- run_agent still works
        logger.debug("Supervisor unavailable: %s", exc)
        return None


def _asked_for(payload, about) -> str:
    """The user's latest message ``about`` is true of; "" when none is.

    Any message of the chat counts, not only the last: a tool offered for the first request and taken away
    at the third ("and the vertical one, for the stories") changes the list the model reads before all
    else, and the whole chat was read again: 50,000 tokens, two and a half minutes.
    """
    from core.inference.skill_mentions import _text

    said = [
        _text(m.model_dump(include = {"role", "content"}))
        for m in payload.messages
        if m.role == "user"
    ]
    return next((text for text in reversed(said) if about(text)), "")


def _media_tools(payload) -> list[dict]:
    """edit_media and check_media, where FFmpeg is installed and the chat is about films or sound."""
    try:
        from core.inference.tools import _get_workdir
        from core.media import tools as media_tools

        session_id = getattr(payload, "session_id", None)
        workdir = _get_workdir(session_id)
        if not media_tools.available() or not (
            media_tools.pertinent("", workdir)
            or _asked_for(payload, lambda text: media_tools.pertinent(text, workdir))
        ):
            return []
        from core.creative import start as creative_start

        return creative_start.pointed_at(
            list(media_tools.TOOLS), _asked_for(payload, creative_start.wanted), session_id, workdir
        )
    except Exception as exc:  # noqa: BLE001 -- the chat still has its terminal
        logger.warning("Media tools unavailable: %s", exc)
        return []


def _game_tools(payload) -> list[dict]:
    """game_studio, where the chat is about a game or its folder holds one (core/games/)."""
    try:
        from core.games import service as games
        from core.inference.tools import _get_workdir

        workdir = _get_workdir(getattr(payload, "session_id", None))
        wanted = games.offered("", workdir) or _asked_for(
            payload, lambda text: games.offered(text, workdir)
        )
        return [games.TOOL] if wanted else []
    except Exception as exc:  # noqa: BLE001 -- the chat still has its other tools
        logger.warning("Game tool unavailable: %s", exc)
        return []


def _engineering_tools(payload) -> list[dict]:
    """``engineering``, which finds what can be worked out from a problem told in any words, and the
    simulators by themselves where the chat is about them or its folder holds one (core/engineering/)."""
    try:
        from core.engineering import service as engineering
        from core.inference.tools import _get_workdir

        workdir = _get_workdir(getattr(payload, "session_id", None))
        return [engineering.catalogue.TOOL] + engineering.offered(
            lambda about: bool(_asked_for(payload, about)), workdir
        )
    except Exception as exc:  # noqa: BLE001 -- the chat still has its other tools
        logger.warning("Engineering tools unavailable: %s", exc)
        return []


def _cad_tools(payload, creative: list[dict]) -> list[dict]:
    """creative_cad by itself, in an ordinary chat about something to print in 3D, cut or machine."""
    if creative:
        return []
    try:
        from core.creative.cad import service as creative_cad
        from core.inference.tools import _get_workdir
        return creative_cad.offered(
            lambda about: bool(_asked_for(payload, about)),
            _get_workdir(getattr(payload, "session_id", None)),
        )
    except Exception as exc:  # noqa: BLE001 -- the chat still has its other tools
        logger.warning("CAD tool unavailable: %s", exc)
        return []


def _with_a_picture_asked_for(payload) -> list[str]:
    """The tools the chat has on, and generate_image where a picture is asked for (core/creative/picture.py)."""
    enabled = list(payload.enabled_tools or [])
    try:
        from core.creative import picture

        # Only from the app's own chat with its tools on: an API client chooses its tools by name.
        if (
            "generate_image" not in enabled
            and "terminal" in enabled
            and getattr(payload, "session_id", None)
            and _asked_for(payload, picture.wanted)
        ):
            enabled.append("generate_image")
    except Exception as exc:  # noqa: BLE001 -- the chat still has its other tools
        logger.warning("Picture tool unavailable: %s", exc)
    return enabled


def _song_tool(payload, creative: list[dict]) -> list[dict]:
    """generate_music, in a chat where a song is asked for; a creative project has creative_generate."""
    if creative:
        return []
    try:
        from core.creative import song
        return [song.TOOL] if _asked_for(payload, song.wanted) else []
    except Exception as exc:  # noqa: BLE001 -- the chat still has its other tools
        logger.warning("Song tool unavailable: %s", exc)
        return []


def _creative_tools(payload) -> list[dict]:
    """creative_app and creative_generate, in a Creative Studio project (core/creative/), or in an
    ordinary one where a film is asked for (core/creative/start.py)."""
    try:
        from core.creative import start as creative_start
        from core.creative.apps import service as creative_apps, suite as creative_suite
        from core.creative.cad import service as creative_cad
        from core.creative.generation import service as creative_generation
        from core.creative.pipeline import director as creative_director, qc as creative_qc
        from core.creative.pipeline import specialists as creative_specialists
        from core.inference.tools import _get_workdir

        session_id = getattr(payload, "session_id", None)
        workdir = _get_workdir(session_id)
        if not creative_apps.offered(workdir) and not _asked_for(
            payload, lambda text: creative_start.offered(text, session_id)
        ):
            return []
        return [
            creative_director.TOOL,
            creative_specialists.TOOL,
            creative_apps.TOOL,
            creative_suite.TOOL,
            creative_cad.TOOL,
            creative_generation.TOOL,
            creative_qc.TOOL,
        ]
    except Exception as exc:  # noqa: BLE001 -- the chat still has its other tools
        logger.warning("Creative app tool unavailable: %s", exc)
        return []


def _check_page_offered(tool: dict) -> bool:
    """check_page only where the server has Playwright and Chromium; any other tool passes."""
    if tool.get("function", {}).get("name") != "check_page":
        return True
    from core.inference.page_check import check_page_available

    return check_page_available()


def _payload_offers_tools(payload) -> bool:
    """Client tools or Studio tools on, and tool_choice not "none": the turn may call a tool."""
    if getattr(payload, "tool_choice", None) == "none":
        return False
    return bool(getattr(payload, "tools", None)) or bool(getattr(payload, "enable_tools", None))


# llama-server names it repeat_penalty; mirrors _build_passthrough_payload.
_COMPLETIONS_SAMPLING_BODY_KEY = {"repetition_penalty": "repeat_penalty"}


def _fill_recommended_sampling_completions(body: dict, model_id) -> None:
    """Fields with no pin, client value or recommendation keep llama-server's own default."""
    from utils.inference.inference_config import resolve_effective_sampling, SAMPLING_FIELD_NAMES

    explicit = {f: body.get(_COMPLETIONS_SAMPLING_BODY_KEY.get(f, f)) for f in SAMPLING_FIELD_NAMES}
    effective = resolve_effective_sampling(model_id, explicit, fill_defaults = False)
    for field, value in effective.items():
        body[_COMPLETIONS_SAMPLING_BODY_KEY.get(field, field)] = value


class _DisconnectPolicyRequest:
    """Delegate a request while making generation disconnect policy explicit."""

    def __init__(self, request: Request, *, cancel_on_disconnect: bool) -> None:
        self._request = request
        self._cancel_on_disconnect = cancel_on_disconnect

    async def is_disconnected(self) -> bool:
        if not self._cancel_on_disconnect:
            return False
        return await self._request.is_disconnected()

    def __getattr__(self, name):
        return getattr(self._request, name)


def _chat_cancel_event(request: Request) -> threading.Event:
    """Reuse a durable run's event across auto-load and generation registration."""
    event = getattr(getattr(request, "state", None), "generation_cancel_event", None)
    return event if event is not None else threading.Event()


def _external_cancel_event(request: Request) -> threading.Event:
    """A durable chat run's event, so its Stop reaches the provider stream. Any other caller (a scheduled
    task) keeps a private one: the proxy sets it in teardown, which would read to that caller as a cancel."""
    event = _chat_cancel_event(request)
    return event if getattr(event, "durable", False) else threading.Event()


# UI control frames lack `choices` and break strict OpenAI clients; Studio opts in via header.
UI_STREAM_EVENTS_HEADER = "X-Unsloth-Events"


def _ui_stream_events_enabled(request: Optional[Request]) -> bool:
    """Whether this request opted into Unsloth's UI control frames on an OpenAI stream."""
    if request is None:
        return False
    # A compat route delegating to chat decides, since only it knows whether it relays them.
    delegated = getattr(getattr(request, "state", None), "ui_stream_events", None)
    if delegated is not None:
        return bool(delegated)
    headers = getattr(request, "headers", None)
    if headers is None:
        return False
    try:
        value = headers.get(UI_STREAM_EVENTS_HEADER)
    except Exception:
        return False
    return (value or "").strip() == "1"


def _accepts_keyword(fn, name: str) -> bool:
    import inspect
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# The loaded model serves the request, so a caller that cannot use speech says so per request.
REQUIRE_TEXT_HEADER = "X-Unsloth-Require-Text"


def _text_output_required(request: Optional[Request]) -> bool:
    """Whether this request refuses a spoken reply, whatever model ends up serving it."""
    if request is None:
        return False
    headers = getattr(request, "headers", None)
    if headers is None:
        return False
    try:
        value = headers.get(REQUIRE_TEXT_HEADER)
    except Exception:
        return False
    return (value or "").strip() == "1"


class _DroppedFrameKeepalive:
    """Paces an SSE keepalive comment in place of dropped UI control frames.

    A stall keepalive is only written while the generator is silent, and a control frame
    is not silence: it restarts that wait but, once gated off, puts nothing on the wire.
    A tool streaming stdout emits `tool_output` continuously, which also resets
    tool_stream_exec's own heartbeat, so a non-opt-in caller would see no bytes for the
    whole tool run and a Cloudflare quick tunnel drops the stream at ~100s idle. The
    Anthropic route pays the same cost on the same events; this is its `_last_drop_keepalive`.
    """

    def __init__(self, now: Optional[float] = None) -> None:
        self._last = time.monotonic() if now is None else now

    def due(self, now: Optional[float] = None) -> bool:
        current = time.monotonic() if now is None else now
        if current - self._last < _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S:
            return False
        self._last = current
        return True


def _chat_image_preflight(payload: ChatCompletionRequest, parsed_image_b64) -> dict:
    """The switch's ``image_preflight`` for a chat request carrying an image."""
    images_on_turn = _images_in_last_user_message(payload.messages)
    legacy_image_distinct = _legacy_image_is_distinct(payload)
    local_image_payloads = _request_local_image_payloads(payload)
    # A remote image the model reads is decoded after its fetch; no older image stands in for it.
    selected_image = _served_image_part(payload.messages)
    selects_remote = _remote_image_part(selected_image)
    image_b64 = (
        (payload.image_base64 if legacy_image_distinct else None)
        if selects_remote
        else parsed_image_b64 or payload.image_base64
    )
    if image_b64 is None and local_image_payloads and not selects_remote:
        image_b64 = local_image_payloads[0]
    # Read as the render reads it after the fetch; b64s stays as sent for GGUF to validate.
    served_messages = _remote_images_as_served(payload.messages)
    admitted_payloads = _conversation_with_image_markers(served_messages)[1]
    if legacy_image_distinct:
        admitted_payloads = [*admitted_payloads, payload.image_base64]
    return {
        "b64": image_b64,
        "b64s": local_image_payloads,
        "admitted": admitted_payloads,
        "multiple": (
            images_on_turn + int(legacy_image_distinct) > 1
            or bool((parsed_image_b64 or selects_remote) and legacy_image_distinct)
        ),
        # Refused after the load whatever the target is, so refused before evicting for it.
        "unservable_alongside": _newest_turn_shows_more_images_than_it_sends(
            served_messages, legacy_image_distinct
        ),
        "fetch_schemes": {
            several: [
                _image_url_scheme(part.image_url.url)
                for part in _served_remote_parts(payload.messages, several)
            ]
            for several in (False, True)
        },
    }


_CONNECTION_MODEL_PREFIX = "external::"


# The id the chat picker gives a Connection model: external::<connection id>::<url-encoded model>.
def _connection_model_ref(model: Any) -> Optional[tuple[str, str]]:
    if not isinstance(model, str) or not model.startswith(_CONNECTION_MODEL_PREFIX):
        return None
    provider_id, _, encoded = model[len(_CONNECTION_MODEL_PREFIX) :].partition("::")
    if not provider_id or not encoded:
        return None
    return provider_id, _urlunquote(encoded)


# Provider replay metadata agent clients drop: Gemini 3 answers 400 to a functionCall without its
# thoughtSignature (tool call extra_content), and Anthropic to a tool continuation without its signed
# thinking (message extra_content). Keep both by echoed tool id, capped per subject and overall.
_CONNECTION_TOOL_EXTRAS: collections.OrderedDict = collections.OrderedDict()
_CONNECTION_TOOL_EXTRAS_MAX = 4096
_CONNECTION_TOOL_EXTRAS_SUBJECTS_MAX = 64
_CONNECTION_TOOL_EXTRAS_LOCK = threading.Lock()


def _remember_connection_extra(subject: Optional[str], kind: str, tool_id: Any, extra: Any) -> None:
    if not isinstance(tool_id, str) or not tool_id or not isinstance(extra, dict) or not extra:
        return
    key = (kind, tool_id)
    with _CONNECTION_TOOL_EXTRAS_LOCK:
        extras = _CONNECTION_TOOL_EXTRAS.setdefault(subject or "", collections.OrderedDict())
        _CONNECTION_TOOL_EXTRAS.move_to_end(subject or "")
        extras[key] = extra
        extras.move_to_end(key)
        while len(extras) > _CONNECTION_TOOL_EXTRAS_MAX:
            extras.popitem(last = False)
        while len(_CONNECTION_TOOL_EXTRAS) > _CONNECTION_TOOL_EXTRAS_SUBJECTS_MAX:
            _CONNECTION_TOOL_EXTRAS.popitem(last = False)


def _connection_extra(subject: Optional[str], kind: str, tool_id: Any) -> Optional[dict]:
    with _CONNECTION_TOOL_EXTRAS_LOCK:
        extras = _CONNECTION_TOOL_EXTRAS.get(subject or "")
        extra = extras.get((kind, tool_id)) if extras is not None else None
        if extra is not None:
            # A replay keeps the account recent, so a new account does not evict its history.
            _CONNECTION_TOOL_EXTRAS.move_to_end(subject or "")
        return extra


class _ConnectionExtrasRecorder:
    """One reply's tool ids (as the client sees them) and its message-level extra_content."""

    def __init__(self, subject: Optional[str]) -> None:
        self.subject = subject
        self.tool_ids: list[str] = []
        self.message_extra: Optional[dict] = None

    def call(self, tool_id: Any, extra: Any) -> None:
        if isinstance(tool_id, str) and tool_id:
            self.tool_ids.append(tool_id)
            _remember_connection_extra(self.subject, "call", tool_id, extra)
            self._file_message_extra()

    def message(self, extra: Any) -> None:
        if isinstance(extra, dict) and extra:
            self.message_extra = extra
            self._file_message_extra()

    def chunk(
        self,
        chunk: Any,
        *,
        calls: bool = True,
    ) -> None:
        for choice in (chunk.get("choices") if isinstance(chunk, dict) else None) or []:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if not isinstance(delta, dict):
                continue
            self.message(delta.get("extra_content"))
            for call in (delta.get("tool_calls") if calls else None) or []:
                if isinstance(call, dict):
                    self.call(call.get("id"), call.get("extra_content"))

    def _file_message_extra(self) -> None:
        if self.message_extra:
            for tool_id in self.tool_ids:
                _remember_connection_extra(self.subject, "message", tool_id, self.message_extra)


def _restore_connection_tool_extras(subject: Optional[str], messages: Any) -> None:
    for message in messages or []:
        is_dict = isinstance(message, dict)
        tool_calls = message.get("tool_calls") if is_dict else getattr(message, "tool_calls", None)
        message_extra = None
        for call in tool_calls or []:
            if not isinstance(call, dict):
                continue
            message_extra = message_extra or _connection_extra(subject, "message", call.get("id"))
            if not call.get("extra_content"):
                extra = _connection_extra(subject, "call", call.get("id"))
                if extra:
                    call["extra_content"] = extra
        has_extra = (
            message.get("extra_content") if is_dict else getattr(message, "extra_content", None)
        )
        if message_extra and not has_extra:
            if is_dict:
                message["extra_content"] = message_extra
            else:
                message.extra_content = message_extra


async def _relay_recording_tool_extras(chunks, subject: Optional[str]):
    recorder = _ConnectionExtrasRecorder(subject)
    decoder = SSELineDecoder()

    def _record(line: str) -> None:
        if line.startswith("data:") and ('"tool_calls"' in line or '"extra_content"' in line):
            try:
                recorder.chunk(json.loads(line[5:]))
            except ValueError:
                pass

    try:
        async for chunk in chunks:
            yield chunk
            for line in decoder.feed(chunk):
                _record(line)
        for line in decoder.flush():
            _record(line)
    finally:
        await chunks.aclose()


async def _relay_split_thinking(
    chunks,
    stops: Any = None,
    parse_thinking: bool = True,
):
    """Native thinking arrives as a leading <think> block in content (the Studio chat's form); OpenAI
    clients read it from reasoning_content. The proxy forwards no stop sequences, so cut here."""
    think = _ResponsesReasoningExtractor(parse_think_markers = parse_thinking, single_block = True)
    stop = _StopSequenceFilter([stops] if isinstance(stops, str) else stops)
    lines = _sse_data_lines(chunks)
    try:
        async for line in lines:
            data = line[len("data:") :].strip() if line.startswith("data:") else ""
            if data == "[DONE]":
                reasoning, text = think.finish()
                text = stop.feed(text) + stop.flush()
                if reasoning or text:
                    delta = {
                        k: v for k, v in (("reasoning_content", reasoning), ("content", text)) if v
                    }
                    yield (
                        "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"
                    )
            elif data and '"choices"' in data:
                try:
                    chunk = json.loads(data)
                except ValueError:
                    chunk = None
                if isinstance(chunk, dict):
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") if isinstance(choice, dict) else None
                        if not isinstance(delta, dict):
                            continue
                        reasoning, text = think.feed(
                            delta.get("content") if isinstance(delta.get("content"), str) else "",
                            delta.get("reasoning_content"),
                        )
                        if choice.get("finish_reason"):
                            tail_reasoning, tail_text = think.finish()
                            reasoning, text = reasoning + tail_reasoning, text + tail_text
                        text = stop.feed(text)
                        if choice.get("finish_reason") and stop.hit is None:
                            text += stop.flush()
                        if stop.hit is not None:
                            choice["finish_reason"] = "stop"
                        delta.pop("reasoning_content", None)
                        delta.pop("content", None)
                        if text:
                            delta["content"] = text
                        if reasoning:
                            delta["reasoning_content"] = reasoning
                    line = "data: " + json.dumps(chunk)
            yield line + "\n"
            if stop.hit is not None:
                yield "\ndata: [DONE]\n\n"
                return
    finally:
        await lines.aclose()


async def _chat_completion_from_connection_stream(response: StreamingResponse, model: str):
    lines = _sse_data_lines(response.body_iterator)
    try:
        return await _collect_chat_completion(lines, model)
    finally:
        await lines.aclose()


async def _collect_chat_completion(lines, model: str):
    completion_id, created, finish, usage = None, int(time.time()), None, None
    content, reasoning, refusal = "", "", ""
    calls: dict[int, dict] = {}
    async for line in lines:
        data = line[len("data:") :].strip() if line.startswith("data:") else ""
        if data == "[DONE]":
            break
        if not data:
            continue
        try:
            chunk = json.loads(data)
        except ValueError:
            logger.warning("chat connection stream dropped an unparsable data line")
            continue
        if not isinstance(chunk, dict):
            continue
        error = chunk.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else str(error)
            try:
                status_code = int(error.get("code"))
            except (AttributeError, TypeError, ValueError):
                status_code = 502
            if not 400 <= status_code <= 599:
                status_code = 502
            return JSONResponse(
                status_code = status_code,
                content = openai_error_body(message or "The connection failed.", status = status_code),
            )
        completion_id = completion_id or chunk.get("id")
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
            refusal += delta.get("refusal") or ""
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(
                    part.get("index", len(calls)),
                    {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                )
                call["id"] = call["id"] or part.get("id")
                function = part.get("function") or {}
                call["function"]["name"] += function.get("name") or ""
                call["function"]["arguments"] += function.get("arguments") or ""
                if part.get("extra_content"):
                    call["extra_content"] = part["extra_content"]
            finish = choice.get("finish_reason") or finish
    message: dict = {"role": "assistant", "content": content or None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if refusal:
        message["refusal"] = refusal
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    body = {
        "id": completion_id or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish or "stop"}],
    }
    if usage:
        body["usage"] = usage
    return JSONResponse(body)


async def _ending_turn(
    chunks,
    turn: Optional[str],
    cancel_id: Optional[str] = None,
):
    """The stream as it is; at its end the turn's trace ends: completed, failed, or cancelled when
    the browser went away or Stop named this request (the stream then ends cleanly)."""
    from core.inference import agent_trace

    status = "cancelled"
    try:
        async for chunk in chunks:
            yield chunk
        status = "cancelled" if _was_cancelled(cancel_id) else "completed"
    except Exception:
        status = "failed"
        raise
    finally:
        try:
            # Closing this generator must still close the stream it relays: its own cleanup.
            close = getattr(chunks, "aclose", None)
            if close is not None:
                await close()
        finally:
            agent_trace.end_turn(turn, status)


@router.post("/chat/completions", dependencies = [Depends(_refuse_ignored_alias_load_settings)])
@account_access.gpu_busy_route
async def openai_chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    current_subject: str = Depends(get_current_subject),
):
    _admit_tool_access(payload)
    connection = _connection_model_ref(payload.model)
    if connection is not None and (payload.provider_id or payload.provider_type):
        connection = None
    collect = False
    if connection is not None:
        payload.provider_id, payload.external_model = connection
        _restore_connection_tool_extras(current_subject, payload.messages)
        # The proxy relays a stream:false provider body as is, so stream and answer from the chunks.
        collect = payload.stream is not True
        if collect:
            payload.stream = True
            payload.stream_options = {"include_usage": True}
    from auth.authentication import request_admitted_without_credential

    if (payload.provider_id or payload.provider_type) and request_admitted_without_credential(
        request
    ):
        raise HTTPException(
            status_code = 403,
            detail = "External providers can only be used from the Ganjalf UI or with an API key.",
        )
    # Ganjalf: this is the reply streamed straight to the browser (a generation run is the other
    # way); its turn's trace ends with the stream.
    from core.inference import agent_trace

    turn = payload.user_message_id if payload.thread_id else None
    agent_trace.resume_turn(turn)
    try:
        response = await produce_openai_chat_completions(
            payload,
            request,
            current_subject,
            cancel_on_disconnect = True,
        )
    except BaseException:
        agent_trace.end_turn(turn, "failed")
        raise
    if turn and isinstance(response, StreamingResponse):
        response.body_iterator = _ending_turn(
            response.body_iterator, turn, getattr(payload, "cancel_id", None)
        )
    else:
        agent_trace.end_turn(turn, "completed")
    if connection is None or not isinstance(response, StreamingResponse):
        return response
    response.body_iterator = _relay_split_thinking(
        _relay_recording_tool_extras(response.body_iterator, current_subject),
        payload.stop,
        # Thinking switched off: a leading tag is the answer's own text.
        parse_thinking = payload.enable_thinking is not False,
    )
    if collect:
        return await _chat_completion_from_connection_stream(response, payload.model)
    return response


async def produce_openai_chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    current_subject: str,
    *,
    cancel_on_disconnect: bool,
):
    """GGUF models route to llama-server, others to the transformers backend; stream defaults to false."""
    from core.chat_memory import apply_to_request

    request = _DisconnectPolicyRequest(
        request,
        cancel_on_disconnect = cancel_on_disconnect,
    )
    # Opt-in per request via UI_STREAM_EVENTS_HEADER; read once so every stream generator shares it.
    _ui_events = _ui_stream_events_enabled(request)
    # Seeded at stream start, so a tool already chatty past the window still gets a keepalive.
    _drop_keepalive = _DroppedFrameKeepalive()

    # Normalize "developer" to "system" before routing; some providers reject it.
    for _m in payload.messages:
        if _m.role == "developer":
            _m.role = "system"

    if payload.logprobs:
        _raise_unsupported_openai_parameter(
            "logprobs", "logprobs is not supported for chat completions."
        )
    if payload.top_logprobs is not None:
        _raise_unsupported_openai_parameter(
            "top_logprobs", "top_logprobs is not supported for chat completions."
        )

    # Before routing splits, or unsupported parts are silently dropped.
    _reject_unsupported_content_parts(payload)
    await _materialize_sandbox_attachments(payload)
    await _drop_changed_passages(payload)
    from core.inference import file_history

    file_history.set_turn(payload.thread_id, payload.user_message_id)
    from core.inference import agent_trace

    agent_trace.note_model(payload.external_model or payload.model)

    # ── External provider routing ────────────────────────────────
    # encrypted_api_key is optional: local providers may run without auth.
    if payload.provider_id or payload.provider_type:
        from auth.authentication import request_admitted_without_credential

        # caller-chosen egress from this host, which is not the loaded model on offer
        if request_admitted_without_credential(request):
            raise HTTPException(
                status_code = 403,
                detail = "External providers can only be used from the Ganjalf UI or with an API key.",
            )
        # Drop from keep-warm count or this stream would block local model switches.
        from core.inference.llama_keepwarm import untrack_current_request

        untrack_current_request(request.scope)
        if _wants_multiple_choices(payload):
            _raise_unsupported_n("external provider chat completions")
        # The proxy would drop these llama-server fields.
        if _raw_param := _raw_grammar_param(payload):
            _raise_unsupported_openai_parameter(
                _raw_param,
                f"{_raw_param} is a llama-server field and is applied only when a local GGUF "
                "model is loaded, not on an external provider.",
            )
        # _build_external_messages has no input_audio case; refuse rather than drop it.
        if _messages_have_input_audio(payload.messages):
            raise HTTPException(
                status_code = 400,
                detail = "Audio input is only supported on a local model with audio support.",
            )
        # A hosted request must not inherit an unrelated local model's window.
        apply_to_request(payload, payload.context_window)
        return await _proxy_to_external_provider(payload, request, current_subject)

    _mcp_image = await _request_mcp_image(payload, _ui_events)
    # Local path only: the lift targets audio_base64, which the proxy never reads.
    _normalise_chat_content_parts(payload)

    # Reject malformed function tools here, or llama-server fails opaquely with "Failed to parse tools".
    if payload.tools:
        for _tool in payload.tools:
            if not isinstance(_tool, dict):
                continue
            # llama-server 500s when a function tool omits "type"; default it to "function".
            if _tool.get("type") is None and isinstance(_tool.get("function"), dict):
                _tool["type"] = "function"
            if _tool.get("type") != "function":
                continue
            _fn = _tool.get("function")
            _name = _fn.get("name") if isinstance(_fn, dict) else None
            if not isinstance(_name, str) or not _name.strip():
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(
                        "Invalid 'tools': each tool must have a 'function' with a 'name'.",
                        status = 400,
                        code = "invalid_value",
                        param = "tools",
                    ),
                )
    # Refused on every backend, so reject before an auto-switch can evict the resident model.
    _reject_unhonorable_raw_grammar(payload)

    # Reject a system-only chat before any auto load, even with features off, to keep preview ownership.
    _pre_parsed = None
    _needs_vision = False
    _needs_image = False
    _modality_label = "image or audio"
    _needs_audio_input = False
    _needs_video = False
    _tool_images_only = False
    _predecoded_audio = None
    _preprepared_audio = None
    _image_preflight = None
    if _should_validate_before_switch():
        _pre_parsed = _extract_content_parts(payload.messages, keep_tool_images = True)
        if not _pre_parsed[1]:
            raise HTTPException(
                status_code = 400, detail = "At least one non-system message is required."
            )
        # Match the passthrough router's local-loop gate (`_tools_on or _mcp_allowed`); a policy-forced
        # loop must not steal client-tool passthrough. Reject before the switch evicts the model.
        from state.tool_policy import get_tool_policy as _get_tool_policy_pre

        _cli_policy_pre = _get_tool_policy_pre()
        _use_tools_intent = _effective_enable_tools(payload) or (
            bool(payload.mcp_enabled) and _cli_policy_pre is not False
        )
        if payload.tool_choice == "none" and not _explicit_studio_tool_loop_requested(payload):
            _use_tools_intent = False
        _client_tool_passthrough = (
            bool(payload.tools)
            or bool(payload.openai_code_exec_container_id)
            or bool(payload.anthropic_code_exec_container_id)
            # A JSON-schema response_format is grammar-constrained decoding; check it with the router's predicate.
            or _response_format_constrains_decoding(payload)
            or bool(_raw_grammar_fields(payload))
        )
        # Client-tool passthrough leaves confirm_tool_calls unset; only an explicit True rejects.
        _studio_local_tool_loop = bool(_use_tools_intent) and (
            _explicit_studio_tool_loop_requested(payload) or not _client_tool_passthrough
        )
        # Non-streaming only: pre-switch we know only intent; per-backend guards handle streams.
        if (
            not payload.bypass_permissions
            and not payload.stream
            and (
                (_confirm_gate_needs_stream(payload) and _studio_local_tool_loop)
                or (payload.confirm_tool_calls is True and _client_tool_passthrough)
            )
        ):
            raise HTTPException(
                status_code = 400,
                detail = openai_error_body(
                    "confirm_tool_calls requires stream=true and the X-Unsloth-Events: 1 "
                    'header for local tool execution; set permission_mode to "off" to '
                    "run tools without confirmation.",
                    status = 400,
                    code = "invalid_request_error",
                    param = "confirm_tool_calls",
                ),
            )
        # Reject a nameless tool_choice function before the switch swaps the model.
        _tc = payload.tool_choice
        if isinstance(_tc, dict) and _tc.get("type") == "function":
            _tc_fn = _tc.get("function")
            _tc_name = _tc_fn.get("name") if isinstance(_tc_fn, dict) else None
            if not isinstance(_tc_name, str) or not _tc_name.strip():
                raise HTTPException(
                    status_code = 400,
                    detail = openai_error_body(
                        "Invalid 'tool_choice': the forced function must have a 'name'.",
                        status = 400,
                        code = "invalid_value",
                        param = "tool_choice",
                    ),
                )
        # target-independent, unlike the format-dependent checks the switch itself runs.
        _audio_rejection = _request_audio_rejection(payload)
        if _audio_rejection is not None:
            raise HTTPException(status_code = _audio_rejection[0], detail = _audio_rejection[1])
        # stream + n>1 is invalid on every local path; reject before loading another model.
        if payload.stream and _wants_multiple_choices(payload):
            _raise_unsupported_n("streaming chat completions")
        # Audio input rides the same mmproj projector as vision; guard both before the switch.
        _needs_image = bool(_pre_parsed[2]) or _request_has_attached_image(payload)
        _tool_images_only = (
            _needs_image
            and not payload.image_base64
            and not _messages_have_image(m for m in payload.messages if m.role != "tool")
        )
        # Video needs the projector too; its /props gate runs only after load, so refuse before any eviction.
        _needs_video = _request_has_video(payload)
        _needs_vision = _needs_image or bool(payload.audio_base64) or _needs_video
        # Name only the modalities actually attached, so a refusal never reports one the request lacks.
        _modality_label = (
            " or ".join(
                name
                for name, present in (
                    ("image", _needs_image),
                    ("audio", bool(payload.audio_base64)),
                    ("video", _needs_video),
                )
                if present
            )
            or _modality_label
        )
        # Size is known now and a model switch is costly, so refuse an oversized clip before loading.
        _video_rejection = _request_video_rejection(payload)
        if _video_rejection is not None:
            raise HTTPException(status_code = _video_rejection[0], detail = _video_rejection[1])
        _needs_audio_input = bool(payload.audio_base64)

    # the rest of the audio checks depend on the target's format, so the switch runs them.
    _audio_preflight = (
        {
            "clips": _request_audio_clips(payload),
            "continue_final": _continue_final_message(payload),
            "has_image": _images_in_last_user_message(payload.messages)
            or _legacy_image_is_distinct(payload),
            "has_video": _needs_video,
        }
        if _needs_audio_input
        else None
    )
    if _needs_image and _pre_parsed is not None:
        _image_preflight = _chat_image_preflight(payload, _pre_parsed[2])

    def _npu_switch_check(model) -> None:
        # NPU chat runs no MCP tool loop, so it refuses an MCP image after the switch.
        _refuse_unused_mcp_image(_mcp_image)
        _refuse_npu_chat_request(payload, supports_vision = model.vision, supports_tools = model.tools)

    # Defer the resident claim: chat has several post-switch capability checks that can still
    # reject (Whisper without audio, n>1 on a non-GGUF backend, tool or response_format
    # passthrough), so claiming here could strand a preview-owned model for a request that
    # never generates. The middleware instead claims the slot on a successful 2xx non-preview
    # response.
    await _maybe_auto_switch_model(
        _switch_model_for_payload(payload),
        request,
        current_subject,
        require_vision = _needs_vision,
        require_image = _needs_image,
        modality_label = _modality_label,
        claim_resident = False,
        require_audio_input = _needs_audio_input,
        require_video = _needs_video,
        audio_preflight = _audio_preflight,
        image_preflight = _image_preflight,
        tool_images_only = _tool_images_only,
        serves_npu = True,
        npu_request_check = _npu_switch_check,
    )
    if _audio_preflight is not None:
        _predecoded_audio = _audio_preflight.get("decoded")
        _preprepared_audio = _audio_preflight.get("prepared")

    from core.inference.npu_backend import peek_npu_backend

    _npu = peek_npu_backend()
    _using_npu = _npu is not None and _npu.is_loaded and routed_slot.get() is None
    # Auto-switching also selects kept slots: budget facts against the serving model.
    _messages_before_memory = payload.messages
    apply_to_request(
        payload, _npu.loaded_context_length if _using_npu else _monitor_context_length()
    )
    if _pre_parsed is not None and payload.messages is not _messages_before_memory:
        _pre_parsed = await _extract_content_parts_async(payload.messages, keep_tool_images = True)
    if _using_npu:
        _refuse_unused_mcp_image(_mcp_image)
        return await _npu_chat_completions(payload, request, current_subject)

    llama_backend = get_llama_cpp_backend()
    using_gguf = llama_backend.is_loaded

    # Lift ``extra_body`` template controls before sampling and generation read them.
    _normalize_chat_reasoning_controls(payload)

    # ── Determine which backend is active ─────────────────────
    # Single-model server: any model name serves the loaded model; payload.model is a label.
    monitor_id = None

    async def _monitored_generate_audio(model_label: str, context_length: Optional[int] = None):
        if _text_output_required(request):
            raise HTTPException(
                status_code = 400,
                detail = "This request requires text output; select a text model.",
            )
        tts_monitor_id = None
        if not getattr(request.state, "skip_api_monitor", False):
            tts_monitor_id = api_monitor.start(
                endpoint = request.url.path,
                via_api_key = _request_used_api_key(request),
                method = request.method,
                model = model_label,
                prompt = _monitor_prompt_from_messages(payload.messages),
                context_length = context_length,
                subject = current_subject,
            )
        try:
            response = await generate_audio(payload, request)
        except asyncio.CancelledError:
            api_monitor.finish(tts_monitor_id, "cancelled")
            raise
        except Exception as e:
            api_monitor.fail(tts_monitor_id, _friendly_error(e))
            raise
        if isinstance(response, JSONResponse):
            try:
                body = json.loads(response.body.decode())
                choices = body.get("choices") or []
                message = (choices[0].get("message") or {}) if choices else {}
                content = message.get("content")
                if isinstance(content, str):
                    api_monitor.set_reply(tts_monitor_id, content)
            except Exception:
                pass
        api_monitor.finish(tts_monitor_id)
        return response

    # Place above the backend branch: audio returns inside it, so it must read normalized stop sequences.
    normalized_stop = _normalize_stop_sequences(payload.stop)

    if using_gguf:
        if "audio" in (payload.modalities or ()):
            raise HTTPException(status_code = 400, detail = "The loaded model cannot answer in speech.")
        # Advertised repo id after an auto-switch load, else a clean public id,
        # never the absolute .gguf path.
        model_name = _llama_public_model_id(llama_backend, payload.model)
        if getattr(llama_backend, "_is_audio", False):
            if _wants_multiple_choices(payload):
                _raise_unsupported_n("GGUF audio chat completions")
            if _response_format_constrains_decoding(payload):
                # No grammar can constrain a waveform, and this branch skips response_format routing, so refuse here.
                _raise_unsupported_openai_parameter(
                    "response_format",
                    "response_format cannot be honored by an audio reply; send the "
                    "request to a text model to use guided decoding.",
                )
            if _raw_param := _raw_grammar_param(payload):
                _raise_unsupported_openai_parameter(
                    _raw_param,
                    f"{_raw_param} cannot be honored by an audio reply; send the request to a "
                    "text model to use it.",
                )
            _reject_audio_output_continuation(payload)
            # This branch speaks only the newest user TEXT; an image would go unread.
            if _images_in_last_user_message(payload.messages) or _legacy_image_is_distinct(payload):
                raise HTTPException(
                    status_code = 400,
                    detail = (
                        "This model generates speech and does not read images."
                        " Load a vision model to send one."
                    ),
                )
            _refuse_unused_mcp_image(_mcp_image)
            return await _monitored_generate_audio(
                model_name,
                context_length = llama_backend.context_length,
            )
    else:
        backend = await asyncio.to_thread(get_inference_backend)
        if not backend.active_model_name:
            await _raise_no_model_loaded(
                "No model loaded. Call POST /inference/load first.",
                _switch_model_for_payload(payload),
                request,
                status = 400,
            )
        # Public id so the response never echoes a local path.
        model_name = _orchestrator_public_model_id(backend) or payload.model
        model_info = backend.models.get(backend.active_model_name, {})
        # Before the speech and audio-input dispatches, which return before the clip is attached.
        _video_clips: list[str] = []
        if _request_has_video(payload):
            _video_clips = _local_video_clips(payload, model_info)
            # Settled here: a model without audio input never enters the audio-input path.
            if payload.audio_base64:
                raise HTTPException(status_code = 400, detail = _AUDIO_VIDEO_INPUT_DETAIL)
        # One SSE stream carries a single choice; the pre-switch check may not have run.
        if payload.stream and _wants_multiple_choices(payload):
            _raise_unsupported_n("streaming chat completions")
        model_info = backend.models.get(backend.active_model_name, {})
        if _raw_param := _raw_grammar_param(payload):
            _raise_unsupported_openai_parameter(
                _raw_param,
                f"{_raw_param} is a llama-server field and is applied only when a GGUF model "
                "is loaded.",
            )
        if _response_format_constrains_decoding(payload):
            _audio_reply = model_info.get("is_audio") and model_info.get("audio_type") != "whisper"
            _transcribes = model_info.get("audio_type") == "whisper"
            _listens = payload.audio_base64 and model_info.get("has_audio_input")
            if _audio_reply or _transcribes or _listens:
                _raise_unsupported_openai_parameter(
                    "response_format",
                    "response_format is not supported when the reply comes from an audio "
                    "route: a waveform admits no grammar, and transcription and audio-input "
                    "answers are decoded without one. Send the request to a text model.",
                )
        # Callable client tools set the format aside (_response_format_beside_tools), so nothing
        # below applies, unless the request asks for Unsloth's own loop, which keeps the format.
        if _response_format_constrains_decoding(payload) and (
            _explicit_studio_tool_loop_requested(payload)
            or not _tools_outrank_response_format(payload, payload.tools)
        ):
            _engine_grammar = model_info.get("engine") in ("vllm", "sglang")
            if not (model_info.get("is_mlx") or _engine_grammar):
                _raise_unsupported_openai_parameter(
                    "response_format",
                    "response_format needs a grammar engine, and the transformers backend "
                    "has none; load an MLX or GGUF model to use it.",
                )
            if payload.tool_choice not in (None, "auto", "none"):
                _raise_unsupported_openai_parameter(
                    "tool_choice",
                    "response_format cannot be combined with a tool_choice that requires a "
                    "call: guided decoding admits only the document, so no tool would be "
                    "called. Use tool_choice 'auto' or 'none'.",
                )
            if _continue_final_message(payload, thought = True):
                _raise_unsupported_openai_parameter(
                    "response_format",
                    "response_format cannot resume a partial assistant message: guided "
                    "decoding starts a new document rather than continuing the text before "
                    "it. Send the turn without continue_final_message.",
                )
            if not _engine_grammar:
                await asyncio.get_running_loop().run_in_executor(
                    _SCHEMA_VALIDATION_EXECUTOR, _reject_unhonorable_response_format, payload
                )

        # ── Audio TTS path: auto-route to audio generation ────
        # Whisper is ASR, not TTS, so it skips this branch and is handled in the audio input path below.
        if model_info.get("is_audio") and model_info.get("audio_type") != "whisper":
            if _wants_multiple_choices(payload):
                _raise_unsupported_n("non-GGUF audio chat completions")
            _reject_audio_output_continuation(payload)
            # generate_audio speaks only the newest user text, so refuse an attached image here.
            if _images_in_last_user_message(payload.messages) or _legacy_image_is_distinct(payload):
                raise HTTPException(
                    status_code = 400,
                    detail = (
                        "This model generates speech and does not read images."
                        " Load a vision model to send one."
                    ),
                )
            _refuse_unused_mcp_image(_mcp_image)
            return await _monitored_generate_audio(model_name)

        # ── Whisper without audio: return clear error ──
        if payload.audio_base64 and _wants_multiple_choices(payload):
            _raise_unsupported_n("non-GGUF audio-input chat completions")
        if model_info.get("audio_type") == "whisper" and not payload.audio_base64:
            raise HTTPException(
                status_code = 400,
                detail = "Whisper models require audio input. Please upload an audio file.",
            )

        if not getattr(request.state, "skip_api_monitor", False):
            monitor_id = api_monitor.start(
                endpoint = request.url.path,
                via_api_key = _request_used_api_key(request),
                method = request.method,
                model = model_name,
                prompt = _monitor_prompt_from_messages(payload.messages),
                context_length = _monitor_context_length(),
                subject = current_subject,
            )

        # With auto-switch off the capability check never ran, so refuse unreadable audio here.
        if payload.audio_base64 and not model_info.get("has_audio_input"):
            _audio_unsupported_detail = (
                "The loaded model cannot read audio input. Load a model with audio support."
            )
            api_monitor.fail(monitor_id, _audio_unsupported_detail)
            raise HTTPException(status_code = 400, detail = _audio_unsupported_detail)
        # mlx-vlm drops or misplaces extra clips; bound clips before decoding.
        _audio_rejection = _request_audio_rejection(payload)
        if _audio_rejection is not None:
            api_monitor.fail(monitor_id, _audio_rejection[1])
            raise HTTPException(status_code = _audio_rejection[0], detail = _audio_rejection[1])
        if payload.extra_audio_base64 and model_info.get("is_mlx"):
            api_monitor.fail(monitor_id, _MLX_MULTI_AUDIO_DETAIL)
            raise HTTPException(status_code = 400, detail = _MLX_MULTI_AUDIO_DETAIL)

        _speak = "audio" in (payload.modalities or ())
        _speak_detail = None
        if _speak and not model_info.get("speaks"):
            _speak_detail = "The loaded model cannot answer in speech."
        elif _speak and not payload.audio_base64:
            _speak_detail = "A spoken reply answers a spoken question: send it as audio_base64."
        elif _speak and payload.extra_audio_base64:
            _speak_detail = "A spoken reply answers one audio clip: drop extra_audio_base64."
        elif _speak and _has_openai_tool_history(_after_newest_user_turn(payload.messages)):
            # The spoken prompt ends on the newest user turn, so later tool results would be lost.
            _speak_detail = (
                "A spoken reply answers the newest user turn: drop the tool turns after it."
            )
        elif _speak and _normalize_stop_sequences(payload.stop):
            # The speech cannot be cut at a text marker, so the stop would not hold.
            _speak_detail = "Stop sequences do not apply to a spoken reply."
        if _speak_detail is not None:
            api_monitor.fail(monitor_id, _speak_detail)
            raise HTTPException(status_code = 400, detail = _speak_detail)

        # ── Audio INPUT path: decode WAV and route to audio input generation ──
        if payload.audio_base64 and model_info.get("has_audio_input"):
            _refuse_unused_mcp_image(_mcp_image)
            # Client tools as the text path takes them: none under tool_choice none, the forced one alone.
            _audio_tools = None
            if payload.tools and payload.tool_choice != "none":
                from core.inference.chat_template_helpers import forced_tool_name

                if model_info.get("audio_type") == "whisper" or _speak:
                    _detail = "Tools do not apply to a transcription or a spoken reply."
                    api_monitor.fail(monitor_id, _detail)
                    _raise_unsupported_openai_parameter("tools", _detail)
                _forced = forced_tool_name(payload.tool_choice)
                _audio_tools = [
                    tool
                    for tool in payload.tools
                    if not _forced
                    or ((tool.get("function") or {}) if isinstance(tool, dict) else {}).get("name")
                    == _forced
                ]
                # Heal and render the same catalogue: a tool dropped for markup was never shown (#7066).
                from core.inference.chat_template_helpers import (
                    chat_render_target,
                    renderable_tool_catalog_for_targets,
                )

                _audio_target = chat_render_target(
                    model_info.get("processor"), model_info.get("tokenizer")
                )
                _audio_tools = await asyncio.to_thread(
                    renderable_tool_catalog_for_targets,
                    _audio_tools,
                    (_audio_target, getattr(_audio_target, "tokenizer", _audio_target)),
                    model_info,
                    active_model_name = backend.active_model_name,
                )
                _tool_refusal = None
                if _forced and not _audio_tools:
                    _tool_refusal = (
                        "tool_choice",
                        f"Invalid 'tool_choice': function '{_forced}' is not enabled.",
                    )
                elif not _sf_rendered_features(backend, model_info, payload.tools)[0].get(
                    "supports_tools"
                ):
                    _tool_refusal = (
                        "tools",
                        "Client-supplied tools require a chat template with tool-call "
                        "support; the current model/template does not advertise tools.",
                    )
                if _tool_refusal is not None:
                    api_monitor.fail(monitor_id, _tool_refusal[1])
                    _raise_unsupported_openai_parameter(*_tool_refusal)
            # Tool calls and results reach the template as sent, which alternating turns would drop.
            _audio_tool_kwargs = (
                {"tools": _audio_tools or []}
                if _audio_tools or _has_openai_tool_history(payload.messages)
                else {}
            )
            _audio_heal = (
                heal_gate(
                    payload.auto_heal_tool_calls,
                    _audio_tools,
                    payload.tool_choice,
                    response_format = _extract_response_format(payload),
                )
                if _audio_tools
                else None
            )
            # No boundary to resume from: this route re-listens and answers afresh.
            if _continue_final_message(payload):
                raise HTTPException(
                    status_code = 400,
                    detail = "continue_final_message is not supported with audio input.",
                )
            # Only audio is forwarded, so refuse an image on this turn; earlier-turn images are fine.
            # api_monitor directly: _reject is not bound this early.
            if _images_in_last_user_message(payload.messages) or _legacy_image_is_distinct(payload):
                _audio_image_detail = _AUDIO_IMAGE_INPUT_DETAIL
                api_monitor.fail(monitor_id, _audio_image_detail)
                raise HTTPException(status_code = 400, detail = _audio_image_detail)
            try:
                # Normally decoded before the switch; only paths that skipped that preflight decode here.
                audio_arrays = (
                    _predecoded_audio
                    if _predecoded_audio is not None
                    else await asyncio.to_thread(_decode_audio_clips, _request_audio_clips(payload))
                )
                audio_array = audio_arrays[0]
                # Passed only when present, so single-clip calls are unchanged.
                extra_audio_kwargs = (
                    {"extra_audio_arrays": audio_arrays[1:]} if len(audio_arrays) > 1 else {}
                )
                system_prompt, chat_messages, _ = await _extract_content_parts_async(
                    payload.messages
                )
                # A spoken reply answers the question, so the transcription default does not apply.
                system_prompt = (
                    _apply_current_date_prompt(system_prompt, request)
                    if _speak
                    else _audio_input_system_prompt(system_prompt, request)
                )
            except _DecodedAudioTooLongError as e:
                # A limit the caller can act on, not a server fault.
                api_monitor.fail(monitor_id, str(e))
                raise HTTPException(
                    status_code = 413,
                    detail = _audio_too_long_detail(),
                )
            except Exception as e:
                api_monitor.fail(monitor_id, _friendly_error(e))
                raise
            cancel_event = _chat_cancel_event(request)
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            # Fill recommended sampling + operator pins so audio-input honors them like chat.
            _fill_recommended_sampling_openai(
                payload, getattr(backend, "active_model_name", None) or model_name
            )

            # Request-scoped usage/budget receptacle (filled at gen_done).
            _audio_stats_holder: dict = {}

            def audio_input_generate():
                if model_info.get("audio_type") == "whisper":
                    return backend.generate_whisper_response(
                        audio_array = audio_array,
                        use_adapter = payload.use_adapter,
                        cancel_event = cancel_event,
                        stats_holder = _audio_stats_holder,
                        **extra_audio_kwargs,
                    )
                return backend.generate_audio_input_response(
                    messages = chat_messages,
                    system_prompt = system_prompt,
                    audio_array = audio_array,
                    temperature = payload.temperature,
                    top_p = payload.top_p,
                    top_k = payload.top_k,
                    min_p = payload.min_p,
                    max_new_tokens = _effective_max_tokens(payload),
                    repetition_penalty = payload.repetition_penalty,
                    # Compare sends audio_base64 and use_adapter in one body.
                    use_adapter = payload.use_adapter,
                    cancel_event = cancel_event,
                    stats_holder = _audio_stats_holder,
                    stop = normalized_stop,
                    **extra_audio_kwargs,
                    **({"speak": True} if _speak else {}),
                    **_audio_tool_kwargs,
                )

            if payload.stream:
                _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
                _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
                _tracker.__enter__()

                async def audio_input_stream():
                    disconnect_watcher = asyncio.create_task(
                        _await_disconnect_then_cancel(request, cancel_event)
                    )
                    try:
                        from core.inference.llama_keepwarm import mark_current_response_failed

                        yield _chat_role_chunk(completion_id, created, model_name)
                        healer = (
                            StreamToolCallHealer(_audio_heal, _audio_tools) if _audio_heal else None
                        )
                        heal_state = {"idx": 0}

                        gen = audio_input_generate()
                        gen_step = ThreadStepper(gen).next
                        _DONE = object()
                        cancelled = False
                        while True:
                            if cancel_event.is_set():
                                cancelled = True
                                # Flag failed so the middleware does not claim a preview-owned model.
                                mark_current_response_failed()
                                break
                            if await request.is_disconnected():
                                cancel_event.set()
                                api_monitor.finish(monitor_id, "cancelled")
                                mark_current_response_failed()
                                return
                            chunk_text = await gen_step(_DONE)
                            if chunk_text is _DONE:
                                if cancel_event.is_set():
                                    cancelled = True
                                    mark_current_response_failed()
                                break
                            if isinstance(chunk_text, GenStreamError):
                                _msg = _friendly_gen_stream_error(chunk_text)
                                api_monitor.fail(monitor_id, _msg)
                                yield _openai_stream_error_sse(
                                    {"error": {"message": _msg, "type": "server_error"}}
                                )
                                return
                            if isinstance(chunk_text, dict):
                                yield _chat_chunk_sse(
                                    completion_id,
                                    created,
                                    model_name,
                                    delta = ChoiceDelta(audio = _speech_reply_audio(chunk_text)),
                                    finish_reason = None,
                                )
                                continue
                            if chunk_text and healer is not None:
                                for line in _sf_heal_events_to_sse(
                                    healer.feed(chunk_text),
                                    completion_id,
                                    created,
                                    model_name,
                                    heal_state,
                                    payload.parallel_tool_calls,
                                    monitor_id,
                                ):
                                    yield line
                            elif chunk_text:
                                api_monitor.append_reply(monitor_id, chunk_text)
                                yield _chat_content_chunk(
                                    completion_id, created, model_name, chunk_text
                                )
                        # A cancelled stream must not heal incomplete markup into a call.
                        if healer is not None and not cancelled:
                            for line in _sf_heal_events_to_sse(
                                healer.finalize(),
                                completion_id,
                                created,
                                model_name,
                                heal_state,
                                payload.parallel_tool_calls,
                                monitor_id,
                            ):
                                yield line

                        _audio_stats = _audio_stats_holder.get("stats")
                        _audio_finish = (
                            "stop"
                            if cancelled
                            else "tool_calls"
                            if healer is not None and healer.healed
                            else _stats_finish_reason(_audio_stats)
                        )
                        # The worker fills these stats for both backends (MLX adds timings), so the row has counts and speed.
                        if isinstance(_audio_stats, dict):
                            _monitor_usage(
                                monitor_id,
                                _audio_stats.get("usage"),
                                _monitor_context_length(),
                                timings = _audio_stats.get("timings"),
                            )
                        # Before finish(): a later write would escape the clearing a cancelled row gets.
                        api_monitor.set_perf(monitor_id, stop_reason = _audio_finish)
                        api_monitor.finish(monitor_id, "cancelled" if cancelled else "completed")
                        yield _chat_final_chunk(completion_id, created, model_name, _audio_finish)
                        yield "data: [DONE]\n\n"
                    except asyncio.CancelledError:
                        cancel_event.set()
                        api_monitor.finish(monitor_id, "cancelled")
                        raise
                    except context_refusal.ContextBudgetExceeded as e:
                        api_monitor.fail(monitor_id, _friendly_error(e))
                        yield _openai_stream_error_sse(_openai_stream_error_chunk(e))
                    except Exception as e:
                        logger.error(f"Error during audio input streaming: {e}", exc_info = True)
                        _msg = _friendly_error(e)
                        api_monitor.fail(monitor_id, _msg)
                        # _openai_stream_error_sse marks the response failed, so the middleware won't claim a preview model.
                        yield _openai_stream_error_sse(
                            {"error": {"message": _msg, "type": "server_error"}}
                        )
                    finally:
                        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                        _tracker.__exit__(None, None, None)

                return _sse_streaming_response(
                    audio_input_stream(),
                    unstarted_cleanup = _tracked_cancel_unstarted_cleanup(_tracker),
                    monitor_id = monitor_id,
                )
            else:
                # Register even non-streaming: an unregistered request lets a swap cancel it instead of 409.
                _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
                _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
                _tracker.__enter__()
                try:
                    _speech_reply = {}

                    def _drain_audio_input():
                        text_parts = []
                        for chunk_text in audio_input_generate():
                            if isinstance(chunk_text, GenStreamError):
                                return chunk_text
                            if isinstance(chunk_text, dict):
                                _speech_reply.update(_speech_reply_audio(chunk_text))
                                continue
                            text_parts.append(chunk_text)
                        return "".join(text_parts)

                    full_text = await _run_blocking_generation(
                        _drain_audio_input,
                        cancel_event,
                        name = "openai-audio-input-nonstream",
                    )
                    if isinstance(full_text, GenStreamError):
                        _msg = _friendly_gen_stream_error(full_text)
                        api_monitor.fail(monitor_id, _msg)
                        raise HTTPException(status_code = 500, detail = _msg)
                except asyncio.CancelledError:
                    cancel_event.set()
                    api_monitor.finish(monitor_id, "cancelled")
                    raise
                except HTTPException:
                    raise
                except context_refusal.ContextBudgetExceeded as e:
                    api_monitor.fail(monitor_id, _friendly_error(e))
                    raise _context_budget_http_error(e)
                except Exception as e:
                    api_monitor.fail(monitor_id, _friendly_error(e))
                    raise
                finally:
                    # Nested under the except arms too: api_monitor.fail() can throw, and a leaked entry 409s swaps.
                    _tracker.__exit__(None, None, None)
                _audio_json_stats = _audio_stats_holder.get("stats")
                _audio_json_finish = (
                    "stop" if cancel_event.is_set() else _stats_finish_reason(_audio_json_stats)
                )
                _audio_msg = {"role": "assistant", "content": full_text}
                if (
                    _audio_heal
                    and not cancel_event.is_set()
                    and heal_openai_message(_audio_msg, _audio_heal, _audio_tools)
                ):
                    _audio_json_finish = "tool_calls"
                    if payload.parallel_tool_calls is False:
                        _audio_msg["tool_calls"] = _audio_msg["tool_calls"][:1]
                _audio_calls = "; ".join(
                    f"{call['function']['name']}({call['function']['arguments']})"
                    for call in _audio_msg.get("tool_calls") or []
                )
                api_monitor.set_reply(
                    monitor_id,
                    (_audio_msg["content"] or "")
                    + (f"[tool_calls] {_audio_calls}" if _audio_calls else ""),
                )
                _mark_cancelled_json_response_failed(request, cancel_event)
                if isinstance(_audio_json_stats, dict):
                    _monitor_usage(
                        monitor_id,
                        _audio_json_stats.get("usage"),
                        _monitor_context_length(),
                        timings = _audio_json_stats.get("timings"),
                    )
                api_monitor.set_perf(monitor_id, stop_reason = _audio_json_finish)
                api_monitor.finish(monitor_id)
                _audio_usage = (_audio_json_stats or {}).get("usage") or {}
                response = ChatCompletion(
                    id = completion_id,
                    created = created,
                    model = model_name,
                    choices = [
                        CompletionChoice(
                            message = CompletionMessage(
                                content = _audio_msg["content"],
                                audio = _speech_reply or None,
                                tool_calls = _audio_msg.get("tool_calls"),
                            ),
                            finish_reason = _audio_json_finish,
                        )
                    ],
                    usage = CompletionUsage(
                        prompt_tokens = _audio_usage.get("prompt_tokens") or 0,
                        completion_tokens = _audio_usage.get("completion_tokens") or 0,
                        total_tokens = (
                            _audio_usage.get("total_tokens")
                            or (_audio_usage.get("prompt_tokens") or 0)
                            + (_audio_usage.get("completion_tokens") or 0)
                        ),
                        prompt_tokens_details = _prompt_tokens_details(
                            _audio_usage.get("prompt_tokens_details")
                        ),
                    ),
                )
                return _model_json_response(response)

    if monitor_id is None and not getattr(request.state, "skip_api_monitor", False):
        monitor_id = api_monitor.start(
            endpoint = request.url.path,
            via_api_key = _request_used_api_key(request),
            method = request.method,
            model = model_name,
            prompt = _monitor_prompt_from_messages(payload.messages),
            context_length = _monitor_context_length(),
            subject = current_subject,
        )

    # Finalize the monitor entry on validation rejection before raising.
    def _reject(status_code: int, detail: Any) -> "HTTPException":
        if monitor_id is not None:
            fail_detail = detail if isinstance(detail, str) else json.dumps(detail, default = str)
            api_monitor.fail(monitor_id, fail_detail)
        return HTTPException(status_code = status_code, detail = detail)

    def _reject_missing_forced_tool(tool_choice, selected_tools) -> None:
        from core.inference.chat_template_helpers import catalog_tool_names, forced_tool_name
        forced_name = forced_tool_name(tool_choice)
        if forced_name and forced_name not in catalog_tool_names(selected_tools):
            raise _reject(
                400,
                openai_error_body(
                    f"Invalid 'tool_choice': function '{forced_name}' is not enabled.",
                    status = 400,
                    code = "invalid_value",
                    param = "tool_choice",
                ),
            )

    def _reject_unsupported_n(path_label: str) -> "HTTPException":
        return _reject(
            400,
            openai_error_body(
                f"n > 1 is not supported for {path_label}.",
                status = 400,
                code = "unsupported_parameter",
                param = "n",
            ),
        )

    # Fill omitted fields from per-model recommended sampling and UNSLOTH_SAMPLING_* pins.
    # Placed after external-provider routing so only local backends are touched.
    _reco_model_id = (
        getattr(llama_backend, "model_identifier", None)
        if using_gguf
        else getattr(backend, "active_model_name", None)
    ) or model_name
    _client_sampling_fields = _client_sampling(payload)
    _fill_recommended_sampling_openai(
        payload,
        _reco_model_id,
        thinking = _sampling_thinking_mode(llama_backend, payload) if using_gguf else None,
        explicit = _client_sampling_fields,
    )

    # ── Standard OpenAI function-calling pass-through (GGUF only) ────
    # Client-supplied OpenAI tools go to llama-server verbatim. Must run BEFORE
    # _extract_content_parts, which cannot handle role=tool or tool_calls-only messages.
    effective_max_tokens = _effective_openai_max_tokens(payload)

    _has_tool_messages = _has_openai_tool_history(payload.messages)
    _has_tool_catalog = bool(payload.tools and len(payload.tools) > 0)
    _has_active_tool_catalog = _has_tool_catalog and payload.tool_choice != "none"
    # History from Unsloth's own loop is not a client contract (same as _takes_tool_passthrough).
    _has_client_tool_history = _has_tool_messages and not _only_studio_tool_history(payload)
    _has_client_tool_contract = _has_active_tool_catalog or _has_client_tool_history
    # Backends that cannot run the tool loop (e.g. DiffusionGemma) must not steal client tools.
    _studio_tool_loop_requested = (
        _explicit_studio_tool_loop_requested(payload) and llama_backend.supports_tools
    )
    _client_disabled_tool_calls = payload.tool_choice == "none" and not _studio_tool_loop_requested
    # Only asks if search_conversation is reachable, never narrows catalogue; else keep rolling window.
    _tool_loop_unusable = (
        _client_disabled_tool_calls
        or payload.max_tool_calls_per_message == 0
        or _wants_multiple_choices(payload)
        # Non-streaming confirm gate has no channel; an epoch here would wedge the thread with 400s.
        or (
            _confirm_gate_needs_stream(payload)
            and not payload.bypass_permissions
            and not payload.stream
        )
    )
    _supports_tool_passthrough = getattr(
        llama_backend, "supports_tool_passthrough", llama_backend.supports_tools
    )
    # Before the route split so both paths treat a tool-result image as a note on text-only GGUF.
    if using_gguf and not llama_backend.is_vision:
        _omit_tool_images(payload.messages)
    # Before the passthrough dispatch and the parse, so every later reader sees the fold.
    if using_gguf and _folds_studio_tool_history(payload, llama_backend):
        payload.messages = _folded_studio_tool_messages(payload.messages)
        _pre_parsed = None
    if (
        using_gguf
        and not _studio_tool_loop_requested
        and _has_client_tool_contract
        and not _supports_tool_passthrough
    ):
        raise _reject(
            400,
            openai_error_body(
                (
                    "Client-supplied tools or tool-call history require a GGUF chat template "
                    "with tool-call support; the current model/template does not advertise tools."
                ),
                status = 400,
                code = "unsupported_parameter",
                param = "tools" if payload.tools else "messages",
            ),
        )
    # Shared with the token counter. Guided decoding routes here too: the other path drops schema.
    if using_gguf and _takes_tool_passthrough(payload, llama_backend):
        if getattr(llama_backend, "is_diffusion", False) and (
            _raw_param := _raw_grammar_param(payload)
        ):
            raise _reject(
                400,
                openai_error_body(
                    f"{_raw_param} is not supported by diffusion models; load an autoregressive "
                    "GGUF to use it.",
                    status = 400,
                    code = "unsupported_parameter",
                    param = _raw_param,
                ),
            )
        _refuse_unused_mcp_image(_mcp_image)
        if _wants_multiple_choices(payload):
            raise _reject_unsupported_n("GGUF tool, response_format or grammar passthrough")
        _reject_unresumable_thought(payload, llama_backend, _reject)
        if payload.audio_base64:
            # Passthrough forwards verbatim, so transcoded audio would never be injected.
            raise _reject(
                400,
                "Audio input is not supported together with guided decoding or client-supplied tools yet.",
            )
        if _request_has_video(payload):
            # _build_openai_passthrough_body forwards a fixed field list, so the clip would be dropped.
            raise _reject(
                400,
                "Video input is not supported together with guided decoding or client-supplied tools yet.",
            )

        # Text-only GGUFs get a clear 400 instead of an opaque llama-server error.
        if not llama_backend.is_vision and (
            payload.image_base64
            or any(
                isinstance(m.content, list)
                and any(isinstance(p, ImageContentPart) for p in m.content)
                for m in payload.messages
            )
        ):
            raise _reject(
                400,
                "Image provided but current GGUF model does not support vision.",
            )

        # Fetch before taking an admission lease so a slow image host holds no inference slot.
        if _messages_have_remote_image(payload.messages):
            try:
                await asyncio.to_thread(_inline_request_remote_images, payload)
            except HTTPException as exc:
                raise _reject(exc.status_code, exc.detail)

        cancel_event = _chat_cancel_event(request)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        # `stream` defaults to False (OpenAI parity); non-SSE clients rely on it.
        if payload.stream:
            return await _openai_passthrough_stream(
                request,
                cancel_event,
                llama_backend,
                payload,
                model_name,
                completion_id,
                monitor_id = monitor_id,
            )
        _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
        _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
        _tracker.__enter__()
        try:
            return await _openai_passthrough_non_streaming(
                llama_backend,
                payload,
                model_name,
                monitor_id = monitor_id,
                request = request,
                cancel_event = cancel_event,
            )
        finally:
            _tracker.__exit__(None, None, None)

    if not using_gguf and _messages_have_remote_image(
        m for m in payload.messages if m.role not in ("system", "developer")
    ):
        if not model_info.get("is_vision"):
            raise _reject(
                400, "Image provided but current model is text-only. Load a vision model."
            )
        try:
            await asyncio.to_thread(
                _inline_served_remote_images, payload, _serves_several_images(backend)
            )
        except HTTPException as exc:
            raise _reject(exc.status_code, exc.detail)
        _pre_parsed = None

    _cut_recovery = await asyncio.to_thread(_recover_cut_thought, payload) if using_gguf else None
    if _cut_recovery is not None:
        # The recovery rewrote the messages an auto-switch may already have parsed.
        _pre_parsed = None

    # ── Parse messages (handles multimodal content parts) ─────
    # Reuse the pre-hook parse when an auto-switch already did it; otherwise parse the messages here.
    if _pre_parsed is not None:
        system_prompt, chat_messages, extracted_image_b64 = _pre_parsed
    else:
        system_prompt, chat_messages, extracted_image_b64 = _extract_content_parts(
            payload.messages, keep_tool_images = True
        )
    if using_gguf and not _has_system_turn(payload.messages):
        # Ollama applies a Modelfile SYSTEM only when the request has no system turn of its own.
        system_prompt = await asyncio.to_thread(_resident_ollama_system_prompt, llama_backend)
    if _cut_recovery is not None and not _cut_recovery[2]:
        # This request only: the next one rebuilds its system prompt without it.
        system_prompt = f"{(system_prompt or '').rstrip()}\n\n{_cut_recovery[0]}".strip()
    # applied once so both backends inherit it, with or without tools, and never state it twice.
    _user_system_prompt = system_prompt
    # What renders through the processor template; the MCP scan runs off-loop (12 MB envelope).
    _renders_media = (
        _request_has_attached_image(payload)
        or _request_has_video(payload)
        or (
            _request_has_promotable_mcp_images(payload, exact = False)
            and await asyncio.to_thread(_request_has_promotable_mcp_images, payload)
        )
    )
    _date_controls = _template_controls(payload)
    system_prompt = _apply_current_date_prompt(
        system_prompt, request, image = _renders_media, controls = _date_controls
    )

    if not chat_messages:
        raise _reject(400, "At least one non-system message is required.")

    # ── GGUF path: proxy to llama-server /v1/chat/completions ──
    if using_gguf:
        # wav/mp3 pass through (llama-server decodes them); other containers are transcoded to WAV.
        prepared_audio: list[tuple[str, str]] = []
        if payload.audio_base64:
            if not getattr(llama_backend, "_has_audio_input", False):
                raise _reject(
                    400,
                    "Audio provided but current GGUF model does not support audio input.",
                )
            audio_rejection = _request_audio_rejection(payload)
            if audio_rejection is not None:
                raise _reject(*audio_rejection)
            try:
                prepared_audio = (
                    _preprepared_audio
                    if _preprepared_audio is not None
                    else await asyncio.to_thread(
                        _prepare_audio_clips_for_llama, _request_audio_clips(payload)
                    )
                )
            except _DecodedAudioTooLongError as e:
                # A valid but over-long file reports the duration limit like the non-GGUF path, not corrupt audio.
                logger.info("Audio rejected at the duration limit: %s", e)
                raise _reject(413, _audio_too_long_detail())
            except _AudioTooShortError:
                raise _reject(400, _AUDIO_TOO_SHORT_DETAIL)
            except Exception as e:
                logger.warning("Audio decode failed: %s", e, exc_info = True)
                raise _reject(400, "Could not decode the provided audio file.")
            # Admission reads duration from wav/mp3 headers; other formats would be charged by bytes.
            payload.audio_base64 = prepared_audio[0][0]
            payload.extra_audio_base64 = [clip for clip, _ in prepared_audio[1:]] or None

        # llama-server samples frames but encodes each at the clip's resolution.
        video_b64 = None
        if _request_has_video(payload):
            if not getattr(llama_backend, "_has_video_input", False):
                if getattr(llama_backend, "_video_needs_ffmpeg", False):
                    raise _reject(400, _VIDEO_NEEDS_FFMPEG_DETAIL)
                raise _reject(
                    400,
                    "Video provided but the current GGUF model cannot take video input. "
                    "It needs an mmproj with video support, and ffmpeg/ffprobe installed.",
                )
            video_rejection = _request_video_rejection(payload)
            if video_rejection is not None:
                raise _reject(*video_rejection)
            if payload.video_base64:
                video_b64, _ = _video_b64_rejection(payload.video_base64)
                try:
                    video_b64 = await _shrink_clip_for_llama(video_b64, llama_backend)
                except HTTPException as e:
                    raise _reject(e.status_code, e.detail) from None

        # The loop's image cap counts the whole conversation, so seed it with replayed parts.
        _gguf_replayed_image_parts: list = []
        _reject_unresumable_thought(payload, llama_backend, _reject)
        gguf_messages, _ = await _openai_messages_for_gguf_chat_async(
            payload,
            llama_backend.is_vision,
            _gguf_replayed_image_parts,
        )
        gguf_messages = _set_or_prepend_system_message(gguf_messages, system_prompt)
        image_b64 = None
        for audio_b64, audio_format in prepared_audio:
            _inject_audio_part(gguf_messages, audio_b64, audio_format)
        if video_b64:
            _inject_video_part(gguf_messages, video_b64)
        try:
            await _shrink_video_parts(gguf_messages, llama_backend)
        except HTTPException as e:
            raise _reject(e.status_code, e.detail) from None
        _translate_video_parts(gguf_messages)
        # A failed transcode hands back the original, so this also catches one clip still over budget.
        if _forwarded_video_chars(gguf_messages) > _LLAMA_VIDEO_FORWARD_B64_CHARS:
            raise _reject(413, _VIDEO_OVER_FORWARD_BUDGET)

        cancel_event = _chat_cancel_event(request)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        _gguf_think_prov: dict = {"wrapped": 0}
        if _continue_final_message(payload) and getattr(
            payload.messages[-1], "reasoning_content", None
        ):
            # Resuming the answer of a turn whose reasoning was split out: tags that follow are literal.
            _gguf_think_prov["split"] = True

        def _new_chat_reasoning_extractor():
            return _ResponsesReasoningExtractor(
                parse_think_markers = _responses_should_parse_think_markers(
                    payload,
                    llama_backend,
                ),
                think_provenance = _gguf_think_prov,
            )

        _gguf_monitor_callback = (
            _monitor_perf_callback(monitor_id, llama_backend.context_length)
            if not _wants_multiple_choices(payload)
            else None
        )
        # Only a stream has a stall loop to feed; elsewhere the monitor callback (or None) stands.
        _gguf_prefill_signal = _PrefillProgressSignal(
            _gguf_monitor_callback,
            live = bool(payload.stream and _ui_events and not _wants_multiple_choices(payload)),
        )
        _gguf_perf_callback = _gguf_prefill_signal if payload.stream else _gguf_monitor_callback

        def _gguf_chat_delta_line(delta: ChoiceDelta, finish_reason = None) -> str:
            if delta.reasoning_content is not None and delta.content is None:
                delta = delta.model_copy(update = {"content": ""})
            chunk = ChatCompletionChunk(
                id = completion_id,
                created = created,
                model = model_name,
                choices = [
                    ChunkChoice(
                        delta = delta,
                        finish_reason = finish_reason,
                    )
                ],
            )
            return f"data: {chunk.model_dump_json(exclude_none = True)}\n\n"

        # ── Tool-calling path (agentic loop) ──────────────────
        # mcp_enabled also opens the loop but must still honor a CLI --disable-tools policy.
        from state.tool_policy import get_tool_policy as _get_tool_policy_g

        _cli_policy = _get_tool_policy_g()
        _tools_on = False if _client_disabled_tool_calls else _effective_enable_tools(payload)
        if _tools_on and not _launcher_tool_default_applies(payload, _ui_events):
            _tools_on = False
        _mcp_allowed = (
            not _client_disabled_tool_calls
            and bool(payload.mcp_enabled)
            and _cli_policy is not False
        )
        use_tools = (_tools_on or _mcp_allowed) and llama_backend.supports_tools
        # Compacted threads open the loop for search_conversation, but only with supports_tools
        # and context_overflow == truncate_oldest (otherwise no reset can happen).
        if (
            not use_tools
            and not _tool_loop_unusable
            and llama_backend.supports_tools
            and (
                _checkpoint_recall_may_enable_tools(payload)
                # The cut thought is archived, so the note's search_conversation is there to call.
                or (_cut_recovery is not None and _cut_recovery[1])
            )
        ):
            use_tools = True

        if use_tools:
            from core.inference.tools import set_mcp_listing_context_tokens

            set_mcp_listing_context_tokens(
                getattr(llama_backend, "context_length", None),
                payload.thread_id,
                payload.messages,
                payload.tool_choice,
                getattr(payload, "mcp_image", None),
            )
            tools_to_use = await _select_request_tools(
                payload,
                supports_vision = bool(getattr(llama_backend, "is_vision", False)),
                tools_on = _tools_on,
                mcp_allowed = _mcp_allowed,
                engine = llama_backend,
                encoder = getattr(llama_backend, "_mmproj_projector_type", None) or "",
                # Process policy says a reset is possible somewhere, not that this request can do one.
                checkpoint_fitted = _rolling_context_policy(payload) is not None,
                ui_events = _ui_events,
            )
            _reject_missing_forced_tool(payload.tool_choice, tools_to_use)
            # Skip the loop when no tool survived so 'empty = allow all' cannot reach built-ins.
            if not tools_to_use:
                use_tools = False

        if _response_format_constrains_decoding(payload):
            # Neither the loop nor the generator forwards response_format; refuse rather than violate it.
            raise _reject(
                400,
                openai_error_body(
                    "response_format is not supported with Ganjalf tool execution; "
                    "send the request without enable_tools to use guided decoding.",
                    status = 400,
                    code = "unsupported_parameter",
                    param = "response_format",
                ),
            )
        if _raw_param := _raw_grammar_param(payload):
            # Only an Unsloth tool-loop request reaches here; every other one took the passthrough.
            raise _reject(
                400,
                openai_error_body(
                    f"{_raw_param} is not supported with Ganjalf tool execution; "
                    "send the request without enable_tools to use it.",
                    status = 400,
                    code = "unsupported_parameter",
                    param = _raw_param,
                ),
            )

        _refuse_unused_mcp_image(_mcp_image, _catalog_names(tools_to_use) if use_tools else None)
        if use_tools:
            # Derive confirm from permission_mode for CLI-forced loops; a non-stream ask/auto is rejected below.
            _effective_confirm = _permission_mode_confirm(payload)
            # Bypass, or auto with only always-safe tools, never prompts, so no stream is required.
            if _confirm_gate_has_no_channel(payload, _ui_events, _catalog_names(tools_to_use)):
                raise _reject(
                    400,
                    openai_error_body(
                        "confirm_tool_calls requires stream=true and the X-Unsloth-Events: 1 "
                        'header for local tool execution; set permission_mode to "off" to '
                        "run tools without confirmation.",
                        status = 400,
                        code = "invalid_request_error",
                        param = "confirm_tool_calls",
                    ),
                )
            # After the channel check, which "off" never trips.
            _effective_confirm = _effective_confirm or _off_mode_sandbox_gate(payload, _ui_events)
            if _wants_multiple_choices(payload):
                raise _reject_unsupported_n("GGUF tool chat completions")
            # main's tool turn: the date and the caller's prompt, not the template's chat default.
            system_prompt = _apply_current_date_prompt(
                _user_system_prompt,
                request,
                include_api_key = True,
                template_default = False,
                tools = True,
                controls = _date_controls,
            )
            gguf_messages = _set_or_prepend_system_message(gguf_messages, system_prompt)
            # ── Tool-use system prompt nudge ──────────────────────
            _nudge = _build_tool_action_nudge(
                tools = tools_to_use,
                model_name = model_name,
                full_access = bool(payload.bypass_permissions),
                user_folder = await _tools_run_in_user_folder(payload, tools_to_use),
                session_id = getattr(payload, "session_id", None),
            )
            # Ganjalf: a request that names sub-agents or a reviewer goes to run_plan.
            # And a stopped plan of this chat is resumed, not redone by hand.
            try:
                from core.plugins.supervisor import plan_request_note, stopped_plan_note
                _plan_note = "\n\n".join(
                    note
                    for note in (
                        plan_request_note(tools_to_use, gguf_messages),
                        stopped_plan_note(
                            tools_to_use,
                            getattr(payload, "session_id", None),
                            getattr(payload, "thread_id", None),
                        ),
                    )
                    if note
                )
            except Exception:  # noqa: BLE001 -- a hint must never break a chat
                _plan_note = ""
            if _plan_note:
                _nudge = f"{_nudge}\n\n{_plan_note}".strip()

            # Nudge the model to ground in attached documents instead of memory.
            _nudge = await _apply_rag_nudge(_nudge, tools_to_use, rag_scope = payload.rag_scope)
            gguf_messages = await _without_changed_documents(
                gguf_messages, tools_to_use, payload.rag_scope
            )
            # Only _fit_context can reset the epoch, and only when truncation was requested.
            _nudge = _apply_compaction_nudge(
                _nudge,
                tools_to_use,
                checkpoint_fitted = _rolling_context_policy(payload) is not None,
                payload = payload,
            )

            # A preset that already holds the agentic protocol keeps the only copy.
            _nudge = drop_repeated_protocol(system_prompt, _nudge)
            if _nudge:
                # Append nudge to system prompt (preserve user's prompt)
                if system_prompt:
                    system_prompt = system_prompt.rstrip() + "\n\n" + _nudge
                else:
                    system_prompt = _nudge
                gguf_messages = _set_or_prepend_system_message(gguf_messages, system_prompt)

            from core.inference import prompt_head

            _chat_id = getattr(payload, "thread_id", None)
            prompt_head.note(
                (current_subject, _chat_id) if _chat_id else None, tools_to_use, gguf_messages
            )
            from core.inference.tools import mcp_match_exchange

            _gguf_mcp_exchange = mcp_match_exchange(gguf_messages, tools_to_use)

            _gguf_auto_heal_tool_calls = (
                payload.auto_heal_tool_calls if payload.auto_heal_tool_calls is not None else True
            )
            # Generator is built before the reservation exists but not iterated until after.
            _gguf_admission_hold: dict = {"reservation": None}
            _gguf_decode_lock = threading.Lock()
            _gguf_decode: dict = {"slot": None, "erased": False}

            def _gguf_record_decode_slot(base_url: str, slot: int) -> None:
                with _gguf_decode_lock:
                    _gguf_decode["slot"] = (base_url, slot)
                    _gguf_decode["erased"] = False

            def _gguf_recost(conversation) -> None:
                with _gguf_decode_lock:
                    erased = _gguf_decode["erased"]
                    _gguf_decode["slot"] = None
                    _gguf_decode["erased"] = False
                _openai_llama_admission_recost(
                    _gguf_admission_hold["reservation"],
                    conversation,
                    request = request,
                    llama_backend = llama_backend,
                    # Payload the reservation was priced from; each round is charged for media and non-message prompt.
                    payload = payload,
                    # NOT `or 0`: None means uncapped; zero would re-cost the loop on its first round.
                    output_tokens = effective_max_tokens,
                    injected_tools = tools_to_use,
                    count_prepared_prompt = True,
                    # Same event the loop polls, so a cache-room wait still honors Stop.
                    cancel_event = cancel_event,
                    # Erased cells make yielding honest, so a grown round may wait.
                    cache_is_empty = erased,
                )

            # Active tool names gating the bare-rehearsal strip, matching the loop gate.
            _gguf_display_tool_names = _display_tool_name_gate(tools_to_use)

            # ── Strip stale tool-call XML from conversation history ─
            # Continuation target keeps exact whitespace: the frontend appends output to its partial.
            _gguf_continue_target = (
                gguf_messages[-1]
                if _continue_final_message(payload, thought = True) and gguf_messages
                else None
            )
            for _msg in gguf_messages:
                if _msg.get("role") == "assistant" and isinstance(_msg.get("content"), str):
                    # Gate on enabled tool names like the live strip, so an inactive foo[ARGS]{...} survives replay.
                    _stripped = _strip_tool_xml_for_display(
                        _msg["content"],
                        auto_heal_tool_calls = _gguf_auto_heal_tool_calls,
                        enabled_tool_names = _gguf_display_tool_names,
                    )
                    _msg["content"] = (
                        _stripped if _msg is _gguf_continue_target else _stripped.strip()
                    )

            def gguf_generate_with_tools():
                from core.inference.skill_mentions import load_mentioned_skills
                from state.tool_approvals import LiveToolPermissions

                gguf_live_permissions = LiveToolPermissions(payload.session_id, cancel_event)

                skill_instruction_ids = set()
                yield from load_mentioned_skills(
                    gguf_messages,
                    # "none" / a zero budget withdraw read_skill, so they withdraw the preload too.
                    tools_to_use
                    if payload.tool_choice != "none" and payload.max_tool_calls_per_message != 0
                    else [],
                    permission_mode = payload.permission_mode,
                    bypass_permissions = bool(payload.bypass_permissions),
                    confirm_tool_calls = _effective_confirm,
                    session_id = payload.session_id,
                    cancel_event = cancel_event,
                    context_length = llama_backend.context_length,
                    continue_final_message = _continue_final_message(payload, thought = True),
                    protected_message_ids = skill_instruction_ids,
                    permission_upgrade = gguf_live_permissions,
                )
                yield from llama_backend.generate_chat_completion_with_tools(
                    mcp_match_exchange = _gguf_mcp_exchange,
                    reasoning_provenance = _gguf_think_prov,
                    live_permissions = gguf_live_permissions,
                    instruction_anchor_ids = skill_instruction_ids,
                    messages = gguf_messages,
                    replayed_image_parts = tuple(_gguf_replayed_image_parts),
                    tools = tools_to_use,
                    temperature = payload.temperature,
                    top_p = payload.top_p,
                    top_k = payload.top_k,
                    min_p = payload.min_p,
                    max_tokens = effective_max_tokens,
                    repetition_penalty = payload.repetition_penalty,
                    presence_penalty = payload.presence_penalty,
                    frequency_penalty = payload.frequency_penalty,
                    logit_bias = payload.logit_bias,
                    stop = normalized_stop,
                    cancel_event = cancel_event,
                    seed = payload.seed,
                    enable_thinking = payload.enable_thinking,
                    reasoning_effort = payload.reasoning_effort,
                    preserve_thinking = payload.preserve_thinking,
                    thinking_budget_tokens = requested_thinking_budget(payload),
                    continue_final_message = _continue_final_message(payload, thought = True),
                    auto_heal_tool_calls = _gguf_auto_heal_tool_calls,
                    deduplicate_tool_calls = payload.deduplicate_tool_calls is not False,
                    nudge_tool_calls = payload.nudge_tool_calls,
                    tool_choice = payload.tool_choice,
                    max_tool_iterations = payload.max_tool_calls_per_message
                    if payload.max_tool_calls_per_message is not None
                    else DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE,
                    tool_call_timeout = payload.tool_call_timeout
                    if payload.tool_call_timeout is not None
                    else 300,
                    session_id = payload.session_id,
                    thread_id = payload.thread_id,
                    rag_scope = payload.rag_scope,
                    disable_parallel_tool_use = payload.parallel_tool_calls is False,
                    # Bypass Permissions takes precedence over the confirm gate: never prompt while bypassing.
                    confirm_tool_calls = _effective_confirm and not bool(payload.bypass_permissions),
                    mcp_image = _mcp_image,
                    bypass_permissions = bool(payload.bypass_permissions),
                    permission_mode = payload.permission_mode,
                    sandbox_level = payload.sandbox_level,
                    perf_callback = _gguf_perf_callback,
                    on_conversation_grew = _gguf_recost,
                    chat_template_kwargs = _extra_chat_template_kwargs(payload),
                    # Only streams park and reclaim; an MCP image forces the approval wait in any mode.
                    on_decode_slot = _gguf_record_decode_slot
                    if payload.stream
                    and (
                        (_effective_confirm and not payload.bypass_permissions)
                        or _mcp_image is not None
                    )
                    else None,
                    context_overflow = _rolling_context_policy(payload),
                    context_policy = _request_context_policy(payload),
                    compaction_headroom_ratio = _request_compaction_headroom_ratio(payload),
                    compact_context = getattr(payload, "compact_context", None) is True,
                )

            _tool_admission_mode = "chat_tool_stream" if payload.stream else "chat_tool_nonstream"
            try:
                reservation, admission_config = await _reserve_counted_gguf_chat(
                    messages = gguf_messages,
                    request = request,
                    llama_backend = llama_backend,
                    payload = payload,
                    # Server-side catalogue: not in payload.tools and roughly 1250 prompt tokens.
                    injected_tools = tools_to_use,
                    # Server-side loop from any tool source opens at an equal share; _gguf_recost re-costs it.
                    tool_loop = True,
                )
                # Hand the rounds their reservation now; the generator is not iterated before admission returns.
                _gguf_admission_hold["reservation"] = reservation
            except LlamaAdmissionQueueFull as exc:
                _llama_admission_log(
                    "queue-full",
                    snapshot = exc.snapshot,
                    request = request,
                    mode = _tool_admission_mode,
                    completion_id = completion_id,
                    level = "warning",
                )
                api_monitor.fail(monitor_id, str(exc))
                raise _openai_admission_http_exception(exc, status_code = 429)

            _tool_sentinel = object()
            # True only once the sync generator returned on its own; see _gguf_decode_finished.
            _tool_decode_finished = False

            _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
            _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
            _tracker.__enter__()

            async def gguf_tool_stream():
                nonlocal _tool_decode_finished
                gen = None
                next_task = None
                stream_completed = False
                # A call parked on approval gives its slot back, else unanswered prompts hold every slot.
                _parked = False

                _reclaim_task = None
                _reclaim_stop = asyncio.Event()

                def _erase_and_record(target) -> bool:
                    if not llama_backend.release_idle_chat_slot(*target):
                        return False
                    with _gguf_decode_lock:
                        _gguf_decode["erased"] = True
                    return True

                async def _reclaim_approval_cache(lease):
                    """Erases only on demand, since cells are dropped not spilled; Stop is honored only before the send."""
                    try:
                        while not lease.reclaim_would_admit():
                            try:
                                await asyncio.wait_for(
                                    _reclaim_stop.wait(), _APPROVAL_CACHE_RECLAIM_POLL_S
                                )
                            except asyncio.TimeoutError:
                                continue
                            return
                        with _gguf_decode_lock:
                            target = _gguf_decode["slot"]
                            erased = _gguf_decode["erased"]
                        if target is None or _reclaim_stop.is_set():
                            return
                        if not erased and not await asyncio.to_thread(_erase_and_record, target):
                            return
                        lease.release_parked_cache()
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.debug("Approval cache reclamation failed", exc_info = True)

                def _watch_for_reclaim(lease) -> None:
                    nonlocal _reclaim_task
                    with _gguf_decode_lock:
                        known = _gguf_decode["slot"] is not None
                    if not known or _reclaim_task is not None:
                        return
                    _reclaim_stop.clear()
                    _reclaim_task = asyncio.create_task(_reclaim_approval_cache(lease))

                async def _settle_reclaim_watch() -> None:
                    """Waits out a sending erase instead of cancelling, since cancelling would not
                    stop the worker."""
                    nonlocal _reclaim_task
                    task, _reclaim_task = _reclaim_task, None
                    if task is None:
                        return
                    _reclaim_stop.set()
                    try:
                        await task
                    except Exception:
                        logger.debug("Approval cache reclamation failed", exc_info = True)

                def _stop_reclaim_watch() -> None:
                    nonlocal _reclaim_task
                    _reclaim_stop.set()
                    if _reclaim_task is not None:
                        _reclaim_task.cancel()
                        _reclaim_task = None

                async def _park_admission(on: bool, *, wait: bool = True):
                    nonlocal _parked
                    if on == _parked:
                        return
                    # Use this run's lease: queues key on base_url and a reload mints a new port.
                    lease = reservation.lease_nowait()
                    if lease is None:
                        return
                    if on:
                        if not lease.park():
                            return
                        _watch_for_reclaim(lease)
                    elif wait:
                        await _settle_reclaim_watch()
                        await lease.unpark_async(cancel_event = cancel_event)
                    else:
                        # Tearing down; the lease is released separately.
                        _stop_reclaim_watch()
                        lease.unpark()
                    _parked = on

                disconnect_watcher = asyncio.create_task(
                    _await_disconnect_then_cancel(request, cancel_event)
                )
                try:
                    from core.inference.llama_keepwarm import mark_current_response_failed

                    yield _chat_role_chunk(completion_id, created, model_name)

                    # Open in this context BEFORE the task/thread below copy it, or refit refusals are lost.
                    context_refusal.open_slot()
                    # In a thread so the event loop stays free for disconnect detection.
                    gen = gguf_generate_with_tools()
                    gen_step = ThreadStepper(gen).next
                    prev_text = ""
                    _gguf_display_strip = _StreamingDisplayStrip(
                        auto_heal_tool_calls = _gguf_auto_heal_tool_calls,
                        enabled_tool_names = _gguf_display_tool_names,
                    )
                    reasoning_extractor = _new_chat_reasoning_extractor()
                    _gguf_turn_raw = ""
                    _stream_usage = None
                    _stream_timings = None
                    _stream_finish = None
                    approval_flush_pending = False

                    def _release_held_mention():
                        nonlocal prev_text, _gguf_turn_raw
                        span = reasoning_extractor.server_wrap_span(_gguf_turn_raw)
                        clean = _held_mention_display(
                            _gguf_display_strip, _gguf_turn_raw[span:], _gguf_auto_heal_tool_calls
                        )
                        if clean is not None:
                            clean = _gguf_turn_raw[:span] + clean
                        _gguf_turn_raw = ""
                        if clean is None:
                            return []
                        new_text = clean[len(prev_text) :]
                        prev_text = clean
                        chunks = []
                        if not new_text:
                            return chunks
                        reasoning_delta, visible_delta = reasoning_extractor.feed(new_text)
                        if reasoning_delta:
                            api_monitor.mark_first_token(monitor_id)
                            chunks.append(
                                _gguf_chat_delta_line(
                                    ChoiceDelta(reasoning_content = reasoning_delta)
                                )
                            )
                        if visible_delta:
                            api_monitor.append_reply(monitor_id, visible_delta)
                            chunks.append(_gguf_chat_delta_line(ChoiceDelta(content = visible_delta)))
                        return chunks

                    def _flush_reasoning_extractor():
                        final_reasoning, final_visible = reasoning_extractor.finish()
                        chunks = []
                        if final_reasoning:
                            # Held-back markers can make this the FIRST output of all.
                            api_monitor.mark_first_token(monitor_id)
                            chunks.append(
                                _gguf_chat_delta_line(
                                    ChoiceDelta(reasoning_content = final_reasoning)
                                )
                            )
                        if final_visible:
                            api_monitor.append_reply(monitor_id, final_visible)
                            chunks.append(_gguf_chat_delta_line(ChoiceDelta(content = final_visible)))
                        return chunks

                    _room_notice = _RoomNotice(
                        _gguf_admission_hold["reservation"], bool(payload.thread_id)
                    )
                    # Set by the frame that ends a park: other tabs clear their prompt on it, so it
                    # is forwarded first and the slot is retaken before the generator does more.
                    resume_before_next = False
                    while True:
                        if cancel_event.is_set():
                            mark_current_response_failed()
                            break
                        if await request.is_disconnected():
                            cancel_event.set()
                            mark_current_response_failed()
                            api_monitor.finish(monitor_id, "cancelled")
                            return

                        if resume_before_next:
                            resume_before_next = False
                            await _park_admission(False)

                        next_task = asyncio.create_task(gen_step(_tool_sentinel))
                        try:
                            # asyncio.wait never cancels next_task, matching the finally-drain shield.
                            wait_timeout = (
                                TOOL_APPROVAL_FLUSH_DELAY_S
                                if approval_flush_pending
                                else _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S
                            )
                            async for stall_line in _stall_wait_frames(
                                next_task, _gguf_prefill_signal, wait_timeout
                            ):
                                yield stall_line
                                if (room_line := _room_notice.frame()) is not None:
                                    yield room_line
                            if (room_line := _room_notice.frame()) is not None:
                                yield room_line
                            event = next_task.result()
                            approval_flush_pending = False
                        finally:
                            if next_task.done():
                                next_task = None
                        if event is _tool_sentinel:
                            _tool_decode_finished = True
                            break

                        # Anything after the gated tool_start is the answer, except the context meter sent before the wait.
                        if not (
                            (event["type"] == "tool_start" and event.get("awaiting_confirmation"))
                            or event["type"] == "context_usage"
                            or (
                                event["type"] == "skill_load"
                                and event.get("status") == "awaiting_approval"
                            )
                        ):
                            resume_before_next = True

                        if event["type"] == "heartbeat":
                            # Tool-wrapper heartbeat while a server-side tool blocks; keeps SSE alive.
                            yield _OPENAI_TOOL_HEARTBEAT_SSE
                            continue

                        if event["type"] in (
                            "tool_output",
                            "tool_args",
                            "skill_load",
                            "tool_model_note",
                            "tool_approved",
                        ):
                            if (
                                event["type"] == "skill_load"
                                and event.get("status") == "awaiting_approval"
                            ):
                                await _park_admission(True)
                                approval_flush_pending = True
                            # Live stdout/stderr and tool-call args go verbatim to the UI; the final result comes in tool_end.
                            if _ui_events:
                                yield f"data: {json.dumps(event)}\n\n"
                            elif _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            continue

                        if event["type"] == "status":
                            # Empty status marks an iteration boundary; reset the cumulative cursor.
                            if not event["text"]:
                                for chunk in _release_held_mention() + _flush_reasoning_extractor():
                                    yield chunk
                                prev_text = ""
                                reasoning_extractor = _new_chat_reasoning_extractor()
                            # Tool status goes out as a custom SSE event; empty ones clear the UI badges.
                            if _ui_events:
                                status_data = json.dumps(
                                    {
                                        "type": "tool_status",
                                        "content": event["text"],
                                    }
                                )
                                yield f"data: {status_data}\n\n"
                            elif _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            continue

                        if event["type"] in ("tool_start", "tool_end"):
                            if event["type"] == "tool_end":
                                _gguf_prefill_signal.round_ended()
                            if event["type"] == "tool_start":
                                # Gated with the card since the stamp is set once: a caller that cannot
                                # see the card would otherwise report the tool run as its TTFT.
                                if _ui_events:
                                    api_monitor.mark_first_token(monitor_id, decoded = False)
                                for chunk in _release_held_mention() + _flush_reasoning_extractor():
                                    yield chunk
                                prev_text = ""
                                reasoning_extractor = _new_chat_reasoning_extractor()
                                # Yielded just before the loop blocks on the user.
                                await _park_admission(bool(event.get("awaiting_confirmation")))
                                approval_flush_pending = bool(event.get("awaiting_confirmation"))
                            if _ui_events:
                                yield f"data: {json.dumps(event)}\n\n"
                            elif _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            continue

                        if event["type"] == "metadata":
                            _stream_usage = event.get("usage")
                            _stream_timings = event.get("timings")
                            _stream_finish = event.get("finish_reason")
                            continue

                        if event["type"] == "context_usage":
                            # Must not reach the content branch below: its empty text resets prev_text.
                            if _ui_events:
                                yield f"data: {json.dumps(event)}\n\n"
                            elif _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            continue

                        if event["type"] == "quote_cut":
                            # Bypass content handling to avoid resetting the text cursor.
                            if _ui_events:
                                yield _quote_cut_sse_chunk(
                                    completion_id, model_name, event.get("looped") is True
                                )
                            elif _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            continue

                        if event["type"] == "reasoning_summary":
                            # Forward server-side reasoning timing to the UI.
                            if _ui_events:
                                yield f"data: {json.dumps(event)}\n\n"
                            elif _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            continue

                        if event["type"] == "context_truncated":
                            yield _context_truncated_sse_chunk(
                                completion_id,
                                model_name,
                                {key: value for key, value in event.items() if key != "type"},
                            )
                            continue

                        # Sanitize the full cumulative text then diff, so cross-chunk XML tags are handled.
                        raw_cumulative = event.get("text", "")
                        _gguf_turn_raw = raw_cumulative
                        span = reasoning_extractor.server_wrap_span(raw_cumulative)
                        clean_cumulative = raw_cumulative[:span] + _gguf_display_strip.strip(
                            _hold_pending_mention(raw_cumulative[span:], _gguf_auto_heal_tool_calls)
                        )
                        new_text = clean_cumulative[len(prev_text) :]
                        prev_text = clean_cumulative
                        if not new_text:
                            continue
                        reasoning_delta, visible_delta = reasoning_extractor.feed(new_text)
                        if reasoning_delta:
                            api_monitor.mark_first_token(monitor_id)
                            yield _gguf_chat_delta_line(
                                ChoiceDelta(reasoning_content = reasoning_delta)
                            )
                        if visible_delta:
                            api_monitor.append_reply(monitor_id, visible_delta)
                            yield _gguf_chat_delta_line(ChoiceDelta(content = visible_delta))

                    for chunk in _release_held_mention() + _flush_reasoning_extractor():
                        yield chunk

                    final_chunk = ChatCompletionChunk(
                        id = completion_id,
                        created = created,
                        model = model_name,
                        choices = [
                            ChunkChoice(
                                delta = ChoiceDelta(),
                                finish_reason = _clamp_finish_reason(_stream_finish),
                            )
                        ],
                    )
                    # finish_reason chunk must precede the usage chunk and [DONE] for OpenAI clients.
                    yield f"data: {final_chunk.model_dump_json(exclude_none = True)}\n\n"
                    usage_line = _openai_stream_usage_chunk(
                        payload,
                        completion_id,
                        created,
                        model_name,
                        _stream_usage,
                        _stream_timings,
                    )
                    if usage_line is not None:
                        yield usage_line
                    _monitor_usage(
                        monitor_id,
                        _stream_usage,
                        _monitor_context_length(),
                        timings = _stream_timings,
                        stop_reason = _clamp_finish_reason(_stream_finish),
                    )
                    if cancel_event.is_set():
                        mark_current_response_failed()
                    api_monitor.finish(
                        monitor_id, "cancelled" if cancel_event.is_set() else "completed"
                    )
                    stream_completed = True
                    yield "data: [DONE]\n\n"

                except asyncio.CancelledError:
                    cancel_event.set()
                    api_monitor.finish(monitor_id, "cancelled")
                    raise
                except Exception as e:
                    logger.error(f"Error during GGUF tool streaming: {e}", exc_info = True)
                    api_monitor.fail(monitor_id, _friendly_error(e))
                    # Recover if an MTP crash killed the server mid-stream.
                    get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                    error_chunk = _openai_stream_error_chunk(e)
                    yield _openai_stream_error_sse(error_chunk)
                finally:
                    # A disconnect mid-approval must not leave a slot parked.
                    await _park_admission(False, wait = False)
                    try:
                        if not stream_completed:
                            cancel_event.set()
                        task_to_drain = next_task
                        next_task = None
                        while task_to_drain is not None and not task_to_drain.done():
                            try:
                                await asyncio.shield(task_to_drain)
                            except asyncio.CancelledError:
                                cancel_event.set()
                                continue
                            except Exception:
                                break
                        if task_to_drain is not None and task_to_drain.done():
                            try:
                                task_to_drain.exception()
                            except (asyncio.CancelledError, Exception):
                                pass
                        if gen is not None and not stream_completed:
                            try:
                                await asyncio.to_thread(gen.close)
                            except (RuntimeError, ValueError):
                                pass
                            except Exception:
                                logger.debug(
                                    "Error closing GGUF tool stream generator during cleanup",
                                    exc_info = True,
                                )
                        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                    finally:
                        _tracker.__exit__(None, None, None)

            if payload.stream:
                stream_lease = reservation.lease_nowait()
                admission_wait_started_at = None
                if stream_lease is None:
                    admission_wait_started_at = time.monotonic()
                    _llama_admission_log(
                        "queued",
                        reservation,
                        request = request,
                        mode = _tool_admission_mode,
                        completion_id = completion_id,
                        level = "debug",
                    )

                async def admitted_gguf_tool_stream():
                    lease = stream_lease
                    stream_started = False
                    stream_cancelled = False
                    try:
                        if lease is None:
                            async for wait_item in _announced_admission_wait(
                                reservation,
                                admission_config,
                                request = request,
                                cancel_event = cancel_event,
                                tell = bool(payload.thread_id),
                            ):
                                if isinstance(wait_item, str):
                                    yield wait_item
                                    continue
                                lease = wait_item
                                _llama_admission_log(
                                    "granted-after-wait",
                                    reservation,
                                    request = request,
                                    mode = _tool_admission_mode,
                                    wait_started_at = admission_wait_started_at,
                                    completion_id = completion_id,
                                    level = "debug",
                                )
                                break
                        if lease is None:
                            return
                        await _raise_if_openai_admission_cancelled(
                            reservation,
                            request = request,
                            cancel_event = cancel_event,
                        )
                        iterator = gguf_tool_stream()
                        stream_started = True
                        try:
                            async for chunk in iterator:
                                # Release before the yield; see gguf_stream_chunks.
                                if (
                                    lease is not None
                                    and _tool_decode_finished
                                    and chunk == _SSE_DONE_CHUNK
                                ):
                                    lease.release()
                                yield chunk
                        except asyncio.CancelledError:
                            stream_cancelled = True
                            raise
                        finally:
                            await _close_openai_admitted_stream_iterator(
                                iterator,
                                cancelled = stream_cancelled,
                            )
                    except LlamaAdmissionTimeout as exc:
                        _llama_admission_log(
                            "timeout",
                            reservation,
                            request = request,
                            mode = _tool_admission_mode,
                            wait_started_at = admission_wait_started_at,
                            completion_id = completion_id,
                            level = "warning",
                        )
                        api_monitor.fail(monitor_id, str(exc))
                        yield _openai_stream_error_sse(
                            _openai_admission_error_body(exc, status_code = 503)
                        )
                    except LlamaAdmissionCancelled:
                        _llama_admission_log(
                            "cancelled-before-upstream",
                            reservation,
                            request = request,
                            mode = _tool_admission_mode,
                            wait_started_at = admission_wait_started_at,
                            completion_id = completion_id,
                            level = "debug",
                        )
                        api_monitor.finish(monitor_id, "cancelled")
                        return
                    except asyncio.CancelledError:
                        api_monitor.finish(monitor_id, "cancelled")
                        raise
                    except HTTPException as exc:
                        status_code = getattr(exc, "status_code", 500) or 500
                        detail = exc.detail
                        error = (
                            detail
                            if isinstance(detail, dict) and "error" in detail
                            else openai_error_body(str(detail), status = status_code)
                        )
                        api_monitor.fail(monitor_id, str(detail))
                        yield _openai_stream_error_sse(error)
                    finally:
                        if lease is not None:
                            lease.release()
                        if not stream_started:
                            api_monitor.finish(monitor_id, "cancelled")
                            reservation.cancel()
                            _tracker.__exit__(None, None, None)

                async def _gguf_tool_admission_unstarted_cleanup() -> None:
                    api_monitor.finish(monitor_id, "cancelled")
                    if stream_lease is not None:
                        stream_lease.release()
                    reservation.cancel()
                    _tracker.__exit__(None, None, None)

                return _sse_streaming_response(
                    admitted_gguf_tool_stream(),
                    unstarted_cleanup = _gguf_tool_admission_unstarted_cleanup,
                    monitor_id = monitor_id,
                )

            # Non-streaming: drain into one ChatCompletion; CLI forced tools reach this path.
            def _drain_gguf_tool_loop():
                full_text = ""
                usage = None
                finish = None
                timings = None
                context_truncation = None
                gen = gguf_generate_with_tools()
                raw_text = None
                turn_mark = snapshot_mark = _think_ledger_mark(_gguf_think_prov)
                try:
                    for event in gen:
                        if cancel_event.is_set():
                            break
                        if event.get("type") == "tool_start" or (
                            event.get("type") == "status" and not event.get("text")
                        ):
                            # A new turn opens its own leading wrap, as in the streaming route.
                            turn_mark = _think_ledger_mark(_gguf_think_prov)
                        if event.get("type") == "metadata":
                            usage = event.get("usage")
                            finish = event.get("finish_reason")
                            timings = event.get("timings")
                        elif event.get("type") == "context_truncated":
                            context_truncation = _accumulate_context_truncation(
                                context_truncation, event
                            )
                        elif event.get("type") == "content":
                            # Taken with the snapshot: a terminal empty status would move the mark past it.
                            snapshot_mark = turn_mark
                            # Content is cumulative within a turn and resets
                            # between turns, so the last event holds the final
                            # turn's text. As in the safetensors drain, a visible
                            # preamble emitted before a tool call (its own earlier
                            # turn) isn't carried -- only the final turn is.
                            raw_text = event.get("text", "")
                    provenance = {**_gguf_think_prov, **snapshot_mark}
                    if raw_text is not None:
                        # Stripped once: stripping every cumulative event is quadratic in the turn.
                        span = _ResponsesReasoningExtractor(
                            think_provenance = provenance
                        ).server_wrap_span(raw_text)
                        full_text = raw_text[:span] + _strip_tool_xml_for_display(
                            raw_text[span:],
                            auto_heal_tool_calls = _gguf_auto_heal_tool_calls,
                            enabled_tool_names = _gguf_display_tool_names,
                        )
                    return full_text, usage, finish, timings, context_truncation, provenance
                finally:
                    # Close on early break/cancel so the llama-server socket is released.
                    try:
                        gen.close()
                    except (RuntimeError, ValueError):
                        pass

            drain_task = None

            async def _drain_cancelled_gguf_tool_task():
                if drain_task is None:
                    return
                while not drain_task.done():
                    try:
                        await asyncio.shield(drain_task)
                    except asyncio.CancelledError:
                        cancel_event.set()
                        continue
                    except Exception:
                        break
                if drain_task.done():
                    try:
                        drain_task.exception()
                    except (asyncio.CancelledError, Exception):
                        pass

            admission_lease = None
            admission_wait_started_at = None
            try:
                if reservation.lease_nowait() is None:
                    admission_wait_started_at = time.monotonic()
                    _llama_admission_log(
                        "queued",
                        reservation,
                        request = request,
                        mode = _tool_admission_mode,
                        completion_id = completion_id,
                        level = "debug",
                    )
                admission_lease = await _wait_for_openai_admission_non_streaming(
                    reservation,
                    admission_config,
                    request = request,
                    cancel_event = cancel_event,
                )
                if admission_wait_started_at is not None:
                    _llama_admission_log(
                        "granted-after-wait",
                        reservation,
                        request = request,
                        mode = _tool_admission_mode,
                        wait_started_at = admission_wait_started_at,
                        completion_id = completion_id,
                        level = "debug",
                    )
                await _raise_if_openai_admission_cancelled(
                    reservation,
                    request = request,
                    cancel_event = cancel_event,
                )
                # Open before the task/thread copy the context so _friendly_error sees the slot.
                context_refusal.open_slot()
                drain_task = asyncio.create_task(asyncio.to_thread(_drain_gguf_tool_loop))
                disconnect_watcher = asyncio.create_task(
                    _await_disconnect_then_cancel(request, cancel_event)
                )
                try:
                    (
                        full_text,
                        completion_usage,
                        completion_finish,
                        completion_timings,
                        completion_context_truncation,
                        think_provenance,
                    ) = await asyncio.shield(drain_task)
                finally:
                    await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                reasoning_text, visible_text = _extract_responses_reasoning(
                    full_text,
                    parse_think_markers = _responses_should_parse_think_markers(
                        payload, llama_backend
                    ),
                    think_provenance = think_provenance,
                )
                message_kwargs = {"content": visible_text}
                if reasoning_text:
                    message_kwargs["reasoning_content"] = reasoning_text
                _usage = completion_usage or {}
                _prompt_tokens = _usage.get("prompt_tokens") or 0
                _completion_tokens = _usage.get("completion_tokens") or 0
                response = ChatCompletion(
                    id = completion_id,
                    created = created,
                    model = model_name,
                    choices = [
                        CompletionChoice(
                            message = CompletionMessage(**message_kwargs),
                            finish_reason = _clamp_finish_reason(completion_finish),
                        )
                    ],
                    usage = CompletionUsage(
                        prompt_tokens = _prompt_tokens,
                        completion_tokens = _completion_tokens,
                        total_tokens = _prompt_tokens + _completion_tokens,
                        prompt_tokens_details = _prompt_tokens_details(
                            _usage.get("prompt_tokens_details")
                        ),
                    ),
                )
                api_monitor.set_reply(monitor_id, visible_text)
                _monitor_usage(
                    monitor_id,
                    {
                        "prompt_tokens": _prompt_tokens,
                        "completion_tokens": _completion_tokens,
                        "total_tokens": _prompt_tokens + _completion_tokens,
                    },
                    _monitor_context_length(),
                    timings = completion_timings,
                    stop_reason = _clamp_finish_reason(completion_finish),
                )
                # Cancel still returns JSON 200; flag failed so middleware does not claim a preview slot.
                if cancel_event.is_set():
                    from core.inference.llama_keepwarm import mark_current_response_failed
                    mark_current_response_failed()
                api_monitor.finish(
                    monitor_id, "cancelled" if cancel_event.is_set() else "completed"
                )
                return _model_json_response_with_context_truncation(
                    response, completion_context_truncation
                )
            except asyncio.CancelledError:
                cancel_event.set()
                await _drain_cancelled_gguf_tool_task()
                api_monitor.finish(monitor_id, "cancelled")
                reservation.cancel()
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)
                raise
            except LlamaAdmissionTimeout as exc:
                _llama_admission_log(
                    "timeout",
                    reservation,
                    request = request,
                    mode = _tool_admission_mode,
                    wait_started_at = admission_wait_started_at,
                    completion_id = completion_id,
                    level = "warning",
                )
                api_monitor.fail(monitor_id, str(exc))
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)
                raise _openai_admission_http_exception(exc, status_code = 503)
            except LlamaAdmissionCancelled as exc:
                _llama_admission_log(
                    "cancelled-before-upstream",
                    reservation,
                    request = request,
                    mode = _tool_admission_mode,
                    wait_started_at = admission_wait_started_at,
                    completion_id = completion_id,
                    level = "debug",
                )
                api_monitor.finish(monitor_id, "cancelled")
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)
                raise HTTPException(
                    status_code = 499,
                    detail = _openai_admission_error_body(exc, status_code = 499),
                )
            except Exception as e:
                logger.error(f"Error during GGUF tool completion: {e}", exc_info = True)
                api_monitor.fail(monitor_id, _friendly_error(e))
                # Recover if an MTP crash killed the server.
                get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                # Map upstream 4xx (e.g. over-context) to a 400 instead of leaking a 500.
                _cls = _classify_llama_generation_error(e)
                if _cls is not None:
                    raise HTTPException(
                        status_code = 400,
                        detail = openai_error_body(
                            _friendly_error(e),
                            status = 400,
                            code = "context_length_exceeded" if _cls else None,
                            param = "messages",
                        ),
                    )
                raise HTTPException(
                    status_code = 500, detail = _recovery_blocked_reason() or safe_error_detail(e)
                )
            finally:
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)

        # ── Standard GGUF path (no tools) ─────────────────────

        def gguf_generate(choice_index: int = 0):
            _seed = _choice_seed(payload.seed, choice_index, negative_is_random = True)
            return llama_backend.generate_chat_completion(
                reasoning_provenance = _gguf_think_prov,
                messages = gguf_messages,
                image_b64 = image_b64,
                temperature = payload.temperature,
                top_p = payload.top_p,
                top_k = payload.top_k,
                min_p = payload.min_p,
                max_tokens = effective_max_tokens,
                repetition_penalty = payload.repetition_penalty,
                presence_penalty = payload.presence_penalty,
                frequency_penalty = payload.frequency_penalty,
                logit_bias = payload.logit_bias,
                stop = normalized_stop,
                cancel_event = cancel_event,
                enable_thinking = payload.enable_thinking,
                reasoning_effort = payload.reasoning_effort,
                preserve_thinking = payload.preserve_thinking,
                thinking_budget_tokens = requested_thinking_budget(payload),
                continue_final_message = _continue_final_message(payload, thought = True),
                seed = _seed,
                perf_callback = _gguf_perf_callback,
                context_overflow = _rolling_context_policy(payload),
                context_policy = _request_context_policy(payload),
                compaction_headroom_ratio = _request_compaction_headroom_ratio(payload),
                compact_context = getattr(payload, "compact_context", None) is True,
                thread_id = payload.thread_id,
                # Tell the epoch gate tools are withheld; it cannot see that from process policy.
                tools_withheld = _tool_loop_unusable,
                chat_template_kwargs = _extra_chat_template_kwargs(payload),
                # Once per thread: a recovery whose own thought is cut ends as before.
                record_cut_thought = _cut_recovery is None,
            )

        _gguf_sentinel = object()
        # True only once the sync generator returned on its own; a cancel still emits [DONE].
        _gguf_decode_finished = False

        if payload.stream:
            if _wants_multiple_choices(payload):
                raise _reject_unsupported_n("streaming GGUF chat completions")
            _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
            _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
            _tracker.__enter__()
            try:
                reservation, admission_config = await _reserve_counted_gguf_chat(
                    messages = gguf_messages,
                    request = request,
                    llama_backend = llama_backend,
                    payload = payload,
                )
            except LlamaAdmissionQueueFull as exc:
                _tracker.__exit__(None, None, None)
                _llama_admission_log(
                    "queue-full",
                    snapshot = exc.snapshot,
                    request = request,
                    mode = "chat_standard_stream",
                    completion_id = completion_id,
                    level = "warning",
                )
                api_monitor.fail(monitor_id, str(exc))
                raise _openai_admission_http_exception(exc, status_code = 429)
            except BaseException:
                _tracker.__exit__(None, None, None)
                raise

            async def gguf_stream_chunks():
                nonlocal _gguf_decode_finished
                disconnect_watcher = asyncio.create_task(
                    _await_disconnect_then_cancel(request, cancel_event)
                )
                gen = None
                next_task = None
                stream_completed = False
                try:
                    from core.inference.llama_keepwarm import mark_current_response_failed

                    yield _chat_role_chunk(completion_id, created, model_name)

                    # In a thread so the event loop stays free for disconnect detection.
                    gen = gguf_generate()
                    gen_step = ThreadStepper(gen).next
                    prev_text = ""
                    reasoning_extractor = _new_chat_reasoning_extractor()
                    _stream_usage = None
                    _stream_timings = None
                    _stream_finish = None
                    while True:
                        if cancel_event.is_set():
                            mark_current_response_failed()
                            break
                        if await request.is_disconnected():
                            cancel_event.set()
                            mark_current_response_failed()
                            api_monitor.finish(monitor_id, "cancelled")
                            return
                        next_task = asyncio.create_task(gen_step(_gguf_sentinel))
                        try:
                            # Stall-timeout wait: keepalive while the generator stays
                            # silent (e.g. no-tool prefill). asyncio.wait never cancels
                            # next_task, matching the finally-drain shield (see GGUF stream).
                            async for stall_line in _stall_wait_frames(
                                next_task,
                                _gguf_prefill_signal,
                                _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S,
                            ):
                                yield stall_line
                            cumulative = next_task.result()
                        finally:
                            if next_task.done():
                                next_task = None
                        if cumulative is _gguf_sentinel:
                            _gguf_decode_finished = True
                            break
                        # Capture server metadata for the final usage chunk
                        if isinstance(cumulative, dict):
                            if cumulative.get("type") == "metadata":
                                _stream_usage = cumulative.get("usage")
                                _stream_timings = cumulative.get("timings")
                                _stream_finish = cumulative.get("finish_reason")
                            elif cumulative.get("type") == "quote_cut":
                                if _ui_events:
                                    yield _quote_cut_sse_chunk(
                                        completion_id, model_name, cumulative.get("looped") is True
                                    )
                                elif _drop_keepalive.due():
                                    yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            elif cumulative.get("type") == "diffusion_frame":
                                # Diffusion frames go raw on tool_status and never enter the cumulative diff.
                                if _ui_events:
                                    yield f"data: {json.dumps(cumulative)}\n\n"
                                elif _drop_keepalive.due():
                                    yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                            elif cumulative.get("type") == "context_truncated":
                                yield _context_truncated_sse_chunk(
                                    completion_id,
                                    model_name,
                                    {
                                        key: value
                                        for key, value in cumulative.items()
                                        if key != "type"
                                    },
                                )
                            else:
                                logger.warning(
                                    "gguf_stream_chunks: unexpected dict event: %s",
                                    {k: v for k, v in cumulative.items() if k != "timings"},
                                )
                            continue
                        new_text = cumulative[len(prev_text) :]
                        prev_text = cumulative
                        if not new_text:
                            continue
                        reasoning_delta, visible_delta = reasoning_extractor.feed(new_text)
                        if reasoning_delta:
                            api_monitor.mark_first_token(monitor_id)
                            yield _gguf_chat_delta_line(
                                ChoiceDelta(reasoning_content = reasoning_delta)
                            )
                        if visible_delta:
                            api_monitor.append_reply(monitor_id, visible_delta)
                            yield _gguf_chat_delta_line(ChoiceDelta(content = visible_delta))

                    final_reasoning, final_visible = reasoning_extractor.finish()
                    if final_reasoning:
                        # Held-back markers can make this the FIRST output of all.
                        api_monitor.mark_first_token(monitor_id)
                        yield _gguf_chat_delta_line(ChoiceDelta(reasoning_content = final_reasoning))
                    if final_visible:
                        api_monitor.append_reply(monitor_id, final_visible)
                        yield _gguf_chat_delta_line(ChoiceDelta(content = final_visible))

                    # Final chunk
                    final_chunk = ChatCompletionChunk(
                        id = completion_id,
                        created = created,
                        model = model_name,
                        choices = [
                            ChunkChoice(
                                delta = ChoiceDelta(),
                                finish_reason = _clamp_finish_reason(_stream_finish),
                            )
                        ],
                    )
                    # finish_reason chunk must precede the usage chunk and [DONE].
                    yield f"data: {final_chunk.model_dump_json(exclude_none = True)}\n\n"
                    usage_line = _openai_stream_usage_chunk(
                        payload,
                        completion_id,
                        created,
                        model_name,
                        _stream_usage,
                        _stream_timings,
                    )
                    if usage_line is not None:
                        yield usage_line
                    _monitor_usage(
                        monitor_id,
                        _stream_usage,
                        _monitor_context_length(),
                        timings = _stream_timings,
                        stop_reason = _clamp_finish_reason(_stream_finish),
                    )
                    if cancel_event.is_set():
                        mark_current_response_failed()
                    api_monitor.finish(
                        monitor_id, "cancelled" if cancel_event.is_set() else "completed"
                    )
                    stream_completed = True
                    yield "data: [DONE]\n\n"

                except asyncio.CancelledError:
                    cancel_event.set()
                    api_monitor.finish(monitor_id, "cancelled")
                    raise
                except Exception as e:
                    logger.error(f"Error during GGUF streaming: {e}", exc_info = True)
                    api_monitor.fail(monitor_id, _friendly_error(e))
                    error_chunk = _openai_stream_error_chunk(e)
                    yield _openai_stream_error_sse(error_chunk)
                finally:
                    try:
                        if not stream_completed:
                            cancel_event.set()
                        task_to_drain = next_task
                        next_task = None
                        while task_to_drain is not None and not task_to_drain.done():
                            try:
                                await asyncio.shield(task_to_drain)
                            except asyncio.CancelledError:
                                cancel_event.set()
                                continue
                            except Exception:
                                break
                        if task_to_drain is not None and task_to_drain.done():
                            try:
                                task_to_drain.exception()
                            except (asyncio.CancelledError, Exception):
                                pass
                        if gen is not None and not stream_completed:
                            try:
                                await asyncio.to_thread(gen.close)
                            except (RuntimeError, ValueError):
                                pass
                            except Exception:
                                logger.debug(
                                    "Error closing GGUF stream generator during cleanup",
                                    exc_info = True,
                                )
                        await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                    finally:
                        _tracker.__exit__(None, None, None)

            stream_lease = reservation.lease_nowait()
            admission_wait_started_at = None
            if stream_lease is None:
                admission_wait_started_at = time.monotonic()
                _llama_admission_log(
                    "queued",
                    reservation,
                    request = request,
                    mode = "chat_standard_stream",
                    completion_id = completion_id,
                    level = "debug",
                )

            async def admitted_gguf_stream_chunks():
                lease = stream_lease
                stream_started = False
                stream_cancelled = False
                try:
                    if lease is None:
                        async for wait_item in _announced_admission_wait(
                            reservation,
                            admission_config,
                            request = request,
                            cancel_event = cancel_event,
                            tell = bool(payload.thread_id),
                        ):
                            if isinstance(wait_item, str):
                                yield wait_item
                                continue
                            lease = wait_item
                            _llama_admission_log(
                                "granted-after-wait",
                                reservation,
                                request = request,
                                mode = "chat_standard_stream",
                                wait_started_at = admission_wait_started_at,
                                completion_id = completion_id,
                                level = "debug",
                            )
                            break
                    if lease is None:
                        return
                    await _raise_if_openai_admission_cancelled(
                        reservation,
                        request = request,
                        cancel_event = cancel_event,
                    )
                    iterator = gguf_stream_chunks()
                    stream_started = True
                    try:
                        async for chunk in iterator:
                            # Release before the final yield: the finally only runs at ASGI teardown.
                            # Exact equality, not endswith: _openai_stream_error_sse ends in the same
                            # sentinel but still owns the slot.
                            if (
                                lease is not None
                                and _gguf_decode_finished
                                and chunk == _SSE_DONE_CHUNK
                            ):
                                lease.release()
                            yield chunk
                    except asyncio.CancelledError:
                        stream_cancelled = True
                        raise
                    finally:
                        await _close_openai_admitted_stream_iterator(
                            iterator,
                            cancelled = stream_cancelled,
                        )
                except LlamaAdmissionTimeout as exc:
                    _llama_admission_log(
                        "timeout",
                        reservation,
                        request = request,
                        mode = "chat_standard_stream",
                        wait_started_at = admission_wait_started_at,
                        completion_id = completion_id,
                        level = "warning",
                    )
                    api_monitor.fail(monitor_id, str(exc))
                    yield _openai_stream_error_sse(
                        _openai_admission_error_body(exc, status_code = 503)
                    )
                except LlamaAdmissionCancelled:
                    _llama_admission_log(
                        "cancelled-before-upstream",
                        reservation,
                        request = request,
                        mode = "chat_standard_stream",
                        wait_started_at = admission_wait_started_at,
                        completion_id = completion_id,
                        level = "debug",
                    )
                    api_monitor.finish(monitor_id, "cancelled")
                    return
                except asyncio.CancelledError:
                    api_monitor.finish(monitor_id, "cancelled")
                    raise
                except HTTPException as exc:
                    status_code = getattr(exc, "status_code", 500) or 500
                    detail = exc.detail
                    error = (
                        detail
                        if isinstance(detail, dict) and "error" in detail
                        else openai_error_body(str(detail), status = status_code)
                    )
                    api_monitor.fail(monitor_id, str(detail))
                    yield _openai_stream_error_sse(error)
                finally:
                    if lease is not None:
                        lease.release()
                    if not stream_started:
                        api_monitor.finish(monitor_id, "cancelled")
                        reservation.cancel()
                        _tracker.__exit__(None, None, None)

            async def _gguf_admission_unstarted_cleanup() -> None:
                api_monitor.finish(monitor_id, "cancelled")
                if stream_lease is not None:
                    stream_lease.release()
                reservation.cancel()
                _tracker.__exit__(None, None, None)

            return _sse_streaming_response(
                admitted_gguf_stream_chunks(),
                unstarted_cleanup = _gguf_admission_unstarted_cleanup,
                monitor_id = monitor_id,
            )
        else:
            try:
                reservation, admission_config = await _reserve_counted_gguf_chat(
                    messages = gguf_messages,
                    request = request,
                    llama_backend = llama_backend,
                    payload = payload,
                )
            except LlamaAdmissionQueueFull as exc:
                _llama_admission_log(
                    "queue-full",
                    snapshot = exc.snapshot,
                    request = request,
                    mode = "chat_standard_nonstream",
                    completion_id = completion_id,
                    level = "warning",
                )
                api_monitor.fail(monitor_id, str(exc))
                raise _openai_admission_http_exception(exc, status_code = 429)

            _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
            _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
            _tracker.__enter__()
            admission_lease = None
            admission_wait_started_at = None
            try:
                if reservation.lease_nowait() is None:
                    admission_wait_started_at = time.monotonic()
                    _llama_admission_log(
                        "queued",
                        reservation,
                        request = request,
                        mode = "chat_standard_nonstream",
                        completion_id = completion_id,
                        level = "debug",
                    )
                admission_lease = await _wait_for_openai_admission_non_streaming(
                    reservation,
                    admission_config,
                    request = request,
                    cancel_event = cancel_event,
                )
                if admission_wait_started_at is not None:
                    _llama_admission_log(
                        "granted-after-wait",
                        reservation,
                        request = request,
                        mode = "chat_standard_nonstream",
                        wait_started_at = admission_wait_started_at,
                        completion_id = completion_id,
                        level = "debug",
                    )
                await _raise_if_openai_admission_cancelled(
                    reservation,
                    request = request,
                    cancel_event = cancel_event,
                )
            except asyncio.CancelledError:
                api_monitor.finish(monitor_id, "cancelled")
                reservation.cancel()
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)
                raise
            except LlamaAdmissionTimeout as exc:
                _llama_admission_log(
                    "timeout",
                    reservation,
                    request = request,
                    mode = "chat_standard_nonstream",
                    wait_started_at = admission_wait_started_at,
                    completion_id = completion_id,
                    level = "warning",
                )
                api_monitor.fail(monitor_id, str(exc))
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)
                raise _openai_admission_http_exception(exc, status_code = 503)
            except LlamaAdmissionCancelled as exc:
                _llama_admission_log(
                    "cancelled-before-upstream",
                    reservation,
                    request = request,
                    mode = "chat_standard_nonstream",
                    wait_started_at = admission_wait_started_at,
                    completion_id = completion_id,
                    level = "debug",
                )
                api_monitor.finish(monitor_id, "cancelled")
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)
                raise HTTPException(
                    status_code = 499,
                    detail = _openai_admission_error_body(exc, status_code = 499),
                )

            try:
                # The single decode slot yields one at a time, so n choices run sequentially.
                drain_task = None

                async def _drain_cancelled_gguf_task():
                    if drain_task is None:
                        return
                    while not drain_task.done():
                        try:
                            await asyncio.shield(drain_task)
                        except asyncio.CancelledError:
                            cancel_event.set()
                            continue
                        except Exception:
                            break
                    if drain_task.done():
                        try:
                            drain_task.exception()
                        except (asyncio.CancelledError, Exception):
                            pass

                def _drain_gguf_choices():
                    _n = payload.n or 1
                    _choices = []
                    _monitor_replies = []
                    _prompt_tokens = 0
                    _sum_completion = 0
                    _prompt_details = None
                    _last_timings = None
                    _last_finish = None
                    _context_truncation = None
                    for _idx in range(_n):
                        # Stop spawning the remaining choices once cancelled.
                        if cancel_event.is_set():
                            break
                        full_text = ""
                        completion_usage = None
                        completion_finish = None
                        _choice_context_truncation = None
                        _choice_mark = _think_ledger_mark(_gguf_think_prov)
                        for token in gguf_generate(_idx):
                            if isinstance(token, dict):
                                if token.get("type") == "metadata":
                                    completion_usage = token.get("usage")
                                    completion_finish = token.get("finish_reason")
                                    _last_timings = token.get("timings")
                                    _last_finish = completion_finish
                                elif token.get("type") == "context_truncated":
                                    _choice_context_truncation = _accumulate_context_truncation(
                                        _choice_context_truncation, token
                                    )
                                continue
                            full_text = token

                        if _choice_context_truncation is not None and (
                            _context_truncation is None
                            or int(_choice_context_truncation.get("dropped_messages") or 0)
                            >= int(_context_truncation.get("dropped_messages") or 0)
                        ):
                            # Choices share one prompt: report the max truncation, not the sum.
                            _context_truncation = _choice_context_truncation

                        reasoning_text, visible_text = _extract_responses_reasoning(
                            full_text,
                            parse_think_markers = _responses_should_parse_think_markers(
                                payload,
                                llama_backend,
                            ),
                            think_provenance = {**_gguf_think_prov, **_choice_mark},
                        )
                        message_kwargs = {"content": visible_text}
                        if reasoning_text:
                            message_kwargs["reasoning_content"] = reasoning_text
                        _choices.append(
                            CompletionChoice(
                                index = _idx,
                                message = CompletionMessage(**message_kwargs),
                                finish_reason = _clamp_finish_reason(completion_finish),
                            )
                        )
                        _monitor_replies.append(visible_text)
                        if completion_usage:
                            # Prompt shared across n choices: count its tokens once.
                            _prompt_tokens = completion_usage.get("prompt_tokens") or _prompt_tokens
                            _sum_completion += completion_usage.get("completion_tokens") or 0
                            if _prompt_details is None:
                                _prompt_details = completion_usage.get("prompt_tokens_details")
                    return (
                        _n,
                        _choices,
                        _monitor_replies,
                        _prompt_tokens,
                        _sum_completion,
                        _prompt_details,
                        _last_timings,
                        _last_finish,
                        _context_truncation,
                    )

                # See the tool-loop drain: the slot has to exist before the copies.
                context_refusal.open_slot()
                drain_task = asyncio.create_task(asyncio.to_thread(_drain_gguf_choices))
                disconnect_watcher = asyncio.create_task(
                    _await_disconnect_then_cancel(request, cancel_event)
                )
                try:
                    (
                        _n,
                        _choices,
                        _monitor_replies,
                        _prompt_tokens,
                        _sum_completion,
                        _prompt_details,
                        _last_timings,
                        _last_finish,
                        _context_truncation,
                    ) = await asyncio.shield(drain_task)
                finally:
                    await _stop_local_disconnect_cancel_watcher(disconnect_watcher)

                _mark_cancelled_json_response_failed(request, cancel_event)

                response = ChatCompletion(
                    id = completion_id,
                    created = created,
                    model = model_name,
                    choices = _choices,
                    usage = CompletionUsage(
                        prompt_tokens = _prompt_tokens,
                        completion_tokens = _sum_completion,
                        total_tokens = _prompt_tokens + _sum_completion,
                        prompt_tokens_details = _prompt_tokens_details(_prompt_details),
                    ),
                )
                monitor_reply = _monitor_replies[-1] if _monitor_replies else ""
                if _n > 1:
                    monitor_reply = "\n\n".join(
                        f"Choice {_idx + 1}:\n{text}" for _idx, text in enumerate(_monitor_replies)
                    )
                api_monitor.set_reply(monitor_id, monitor_reply)
                _monitor_usage(
                    monitor_id,
                    {
                        "prompt_tokens": _prompt_tokens,
                        "completion_tokens": _sum_completion,
                        "total_tokens": _prompt_tokens + _sum_completion,
                    },
                    _monitor_context_length(),
                    # Omit for n > 1: they describe only the final choice.
                    timings = _last_timings if len(_monitor_replies) <= 1 else None,
                    stop_reason = (
                        _clamp_finish_reason(_last_finish)
                        if _last_finish and len(_monitor_replies) <= 1
                        else None
                    ),
                )
                api_monitor.finish(
                    monitor_id, "cancelled" if cancel_event.is_set() else "completed"
                )
                return _model_json_response_with_context_truncation(response, _context_truncation)

            except asyncio.CancelledError:
                cancel_event.set()
                await _drain_cancelled_gguf_task()
                api_monitor.finish(monitor_id, "cancelled")
                raise
            except Exception as e:
                logger.error(f"Error during GGUF completion: {e}", exc_info = True)
                api_monitor.fail(monitor_id, _friendly_error(e))
                # Recover if an MTP crash killed the server.
                get_llama_cpp_backend()._maybe_recover_from_mtp_crash(e)
                # Map upstream 4xx (e.g. over-context) to a 400 instead of leaking a 500.
                _cls = _classify_llama_generation_error(e)
                if _cls is not None:
                    raise HTTPException(
                        status_code = 400,
                        detail = openai_error_body(
                            _friendly_error(e),
                            status = 400,
                            code = "context_length_exceeded" if _cls else None,
                            param = "messages",
                        ),
                    )
                raise HTTPException(
                    status_code = 500, detail = _recovery_blocked_reason() or safe_error_detail(e)
                )
            finally:
                if admission_lease is not None:
                    admission_lease.release()
                _tracker.__exit__(None, None, None)
    # ── Standard Unsloth path ─────────────────────────────────
    # Re-derived: an auto-switch may have changed models.
    served_images: list[str] = []
    images: list = []
    _managed_images = backend.models.get(backend.active_model_name, {}).get("engine") in (
        "vllm",
        "sglang",
    )
    if _serves_several_images(backend) and not _managed_images:
        _, _msgs, _payloads = _extract_content_parts(
            payload.messages, structured = True, keep_tool_images = True
        )
        _legacy_distinct = _legacy_image_is_distinct(payload)
        # A legacy image the messages do not carry joins the newest user turn, as GGUF splices it.
        if _legacy_distinct:
            _payloads = _serve_legacy_image_on_the_newest_turn(
                _msgs, _payloads, payload.image_base64
            )
        # Only above one image, so an ordinary single-image request renders exactly as before.
        if len(_payloads) > 1 and not _newest_turn_shows_more_images_than_it_sends(
            payload.messages, _legacy_distinct
        ):
            chat_messages, served_images = _msgs, _payloads

    # Decode image (from content parts OR legacy field)
    image_b64 = extracted_image_b64 or payload.image_base64
    image = None
    # Count image PARTS, not decoded ones: remote or empty URLs yield no base64.
    images_on_turn = _images_in_last_user_message(payload.messages)

    _managed_promoted_parts: list = []
    if _managed_images:
        if not backend.models.get(backend.active_model_name, {}).get(
            "supports_tools"
        ) and _only_studio_tool_history(payload):
            # A model switch can leave Studio tool turns in a plain-chat conversation.
            payload.messages = _folded_studio_tool_messages(payload.messages)
            for message in payload.messages:
                if message.tool_calls:
                    message.content = _merge_user_content(
                        message.content,
                        "Tool calls: " + json.dumps(message.tool_calls, ensure_ascii = False),
                    )
                    message.tool_calls = None
        # Fetch remote image URLs here: the engine's own fetch has no SSRF guard.
        if _messages_have_remote_image(payload.messages):
            try:
                await asyncio.to_thread(_inline_request_remote_images, payload)
            except HTTPException as exc:
                raise _reject(exc.status_code, exc.detail)
        chat_messages = [
            message
            for message in await _promote_mcp_history_images_async(
                _openai_messages_for_passthrough(
                    payload, normalize_images = False, promote_mcp_images = False
                ),
                vision = bool(backend.models.get(backend.active_model_name, {}).get("is_vision")),
                promoted_out = _managed_promoted_parts,
            )
            if message.get("role") not in ("system", "developer")
        ]
        if any(
            isinstance(message.get("content"), list)
            and any(part.get("type") == "image_url" for part in message["content"])
            for message in chat_messages
        ) and not backend.models.get(backend.active_model_name, {}).get("is_vision"):
            raise _reject(
                400, "Image provided but current model is text-only. Load a vision model."
            )
        _managed_image_count = sum(
            part.get("type") == "image_url"
            for message in chat_messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        if _managed_image_count > _MAX_SERVED_IMAGES:
            raise _reject(
                400,
                f"This request carries {_managed_image_count} images; at most "
                f"{_MAX_SERVED_IMAGES} are served per request. Send fewer, or split the conversation.",
            )

    if not _managed_images and (image_b64 or images_on_turn > 1):
        try:
            model_info = backend.models.get(backend.active_model_name, {})
            if not model_info.get("is_vision"):
                # _reject, not a bare raise: the monitor row is open and must be closed.
                raise _reject(
                    400,
                    "Image provided but current model is text-only. Load a vision model.",
                )

            # A distinct legacy image counts as a second image; otherwise it would go unread.
            _legacy_is_distinct = _legacy_image_is_distinct(payload)
            if not served_images and (
                images_on_turn + int(_legacy_is_distinct) > 1
                or (extracted_image_b64 and _legacy_is_distinct)
            ):
                raise _reject(
                    400,
                    (
                        "This model takes one image per message. Attach one, or load a"
                        " GGUF build of it, which accepts several."
                    ),
                )

            if served_images:
                images = await _decode_request_images(backend, served_images, reject = _reject)
            elif image_b64:
                image = await asyncio.to_thread(
                    _decode_and_resize_image,
                    backend,
                    image_b64,
                )

        except HTTPException:
            raise
        except Exception as e:
            # log_and_http_error does not know the monitor row, so pass its public detail to _reject to close it.
            decode_error = log_and_http_error(
                e,
                400,
                "Failed to decode image",
                event = "inference.decode_image_failed",
                log = logger,
            )
            raise _reject(decode_error.status_code, decode_error.detail)

    # Classify capability flags from the loaded template.
    _sf_model_info = backend.models.get(backend.active_model_name, {})
    _sf_fit_overflow = (
        _rolling_context_policy(payload)
        if _sf_model_info.get("is_mlx") or _sf_model_info.get("engine") in ("vllm", "sglang")
        else None
    )
    if _sf_model_info.get("engine") in ("vllm", "sglang"):
        if _managed_engine_unsupported_controls(payload, _sf_model_info):
            raise _reject(
                400,
                "This engine integration does not support adapters or reasoning controls.",
            )
        if _continue_final_message(payload, thought = True) and not _continue_final_message(payload):
            raise _reject(
                400, "This engine cannot resume a response that stopped mid-thought. Use Retry."
            )
        from routes.managed_engine_chat import managed_tool_chat

        response = await managed_tool_chat(
            payload,
            request,
            backend,
            chat_messages,
            system_prompt,
            monitor_id,
            promoted_image_parts = tuple(_managed_promoted_parts),
        )
        if response is not None:
            return response
    # Decode cache shared with the client-tool rebuild so large pictures decode once.
    _sf_mcp_decode_cache: dict = {}
    # Pass DECODED pictures: the worker's decode skips 16-bit scaling and color conversion.
    chat_messages, sf_mcp_images = await _promote_local_mcp_images_async(
        chat_messages,
        vision = bool(_sf_model_info.get("is_vision")),
        decode_cache = _sf_mcp_decode_cache,
        caller_images = images or served_images,
    )
    # Resolve tool policy BEFORE classifying the protocol: the branch must match generation.
    from state.tool_policy import get_tool_policy as _get_tool_policy_sf

    _sf_cli_policy = _get_tool_policy_sf()
    _sf_tools_on = _effective_enable_tools(payload)
    # A request that says anything about tools keeps its opt-out; the launcher default
    # does not apply (mirrors GGUF _client_disabled_tool_calls / _takes_tool_passthrough).
    if _sf_tools_on and not _launcher_tool_default_applies(payload, _ui_events):
        _sf_tools_on = False
    if _response_format_constrains_decoding(payload) and not _explicit_studio_tool_loop_requested(
        payload
    ):
        _sf_tools_on = False
    # Nothing below reads tool_choice: drop the catalogue for none, or a headerless stream waits an hour.
    if payload.tool_choice == "none":
        _sf_tools_on = False
    _sf_mcp_allowed = (
        payload.tool_choice != "none" and bool(payload.mcp_enabled) and _sf_cli_policy is not False
    )
    # tool_choice asked directly: _tool_loop_unusable weighs it against GGUF's tools.
    _sf_recall_loop_usable = (
        payload.tool_choice != "none"
        # Managed engines refuse tools on this path; their tool turns go through managed_tool_chat.
        and _sf_model_info.get("engine") not in ("vllm", "sglang")
        and not _tool_loop_unusable
        and not _has_client_tool_contract
        and not _response_format_constrains_decoding(payload)
        and (_ui_events or not _confirm_gate_would_prompt(payload, ("search_conversation",)))
    )
    # GGUF parity: a checkpointed thread reopens the loop with search_conversation alone.
    _sf_recall_reopens_loop = (
        _sf_fit_overflow is not None
        and not (_sf_tools_on or _sf_mcp_allowed)
        and _sf_recall_loop_usable
        and _checkpoint_recall_may_enable_tools(payload)
    )

    # Some named templates expose reasoning only in their tool_use branch.
    _sf_server_tool_intent = payload.tool_choice != "none" and bool(
        _sf_tools_on or _sf_recall_reopens_loop or _explicit_studio_tool_loop_requested(payload)
    )
    # Detection only; must not follow tool_choice or client tool history loses its fields.
    _sf_template_tools = payload.tools or None
    if not _sf_template_tools and (
        _sf_server_tool_intent or any(m.role == "tool" or m.tool_calls for m in payload.messages)
    ):
        _sf_template_tools = ({},)

    # Must match what generation renders: normalized messages and the same <think> sweep.
    try:
        from core.inference.chat_template_helpers import (
            neutralize_control_markup_in_messages as _sf_sweep,
        )
        _sf_probe_messages = (
            jsonable_encoder(
                _sf_sweep(
                    ([{"role": "system", "content": system_prompt}] if system_prompt else [])
                    + chat_messages
                )
            )
            or None
        )
    except Exception:
        _sf_probe_messages = None

    def _sf_response_protocol(
        tools = None,
        template = None,
        prefer_tool_use = True,
    ):
        # Forward only the non-default: unconditional breaks stubs predating the parameter.
        _pref = {} if prefer_tool_use else {"prefer_tool_use": False}
        if template is None:
            features, body = _sf_rendered_features(backend, _sf_model_info, tools, **_pref)
        else:
            body = template
            # One specific body, so no reasoning rescue from an unselected branch.
            _pref["reasoning_fallback"] = False
            features = _detect_safetensors_features(backend, body, tools = tools, **_pref)
        # The prefill probe needs the ONE body that renders, not the collection (#10092).
        try:
            from core.inference.chat_template_helpers import (
                _selected_template_strings_from_value,
            )
            _selected = _selected_template_strings_from_value(
                body, tools, prefer_tool_use = prefer_tool_use
            )
            if _selected:
                body = _selected[0]
        except Exception:
            logger.debug("safetensors_prefill_template_selection_failed", exc_info = True)
        parse_think = _sf_parse_think_markers(
            features,
            payload.enable_thinking,
            payload.reasoning_effort,
        )
        reasoning_prefilled = _sf_reasoning_prefill_mode(
            features,
            payload.enable_thinking,
            body,
            reasoning_effort = payload.reasoning_effort,
            messages = _sf_probe_messages,
        )
        return features, parse_think, reasoning_prefilled

    # Branch selection must match whether this request renders tools.
    _sf_features, _sf_parse_think, _sf_reasoning_prefilled = _sf_response_protocol(
        _sf_template_tools
    )

    # Replayed MCP pictures use the processor path, so classify against its template.
    _sf_has_any_image = image is not None or bool(sf_mcp_images) or bool(images)
    # Resolved BEFORE the capability gate below, which classifies from this body (#10092).
    _sf_image_tpl = (
        (_sf_model_info.get("chat_template_info") or {}).get("processor_template")
        # A clip renders through the processor as an image does.
        if _sf_has_any_image or _video_clips
        else None
    )
    # Differs from processor_template: a template-less processor still places the image.
    _sf_renders_image = _sf_has_any_image and bool(
        (_sf_model_info.get("chat_template_info") or {}).get("renders_image")
    )
    if _sf_image_tpl is not None:
        # Reclassify the WHOLE protocol: a processor body can carry an undeclared reasoning channel.
        _sf_features, _sf_parse_think, _sf_reasoning_prefilled = _sf_response_protocol(
            _sf_template_tools,
            template = _sf_image_tpl,
            prefer_tool_use = False,
        )

    # The safetensors thinking mode is only known from the template classified above.
    if _sf_features.get("supports_reasoning"):
        _fill_recommended_sampling_openai(
            payload,
            _reco_model_id,
            thinking = bool(_sf_parse_think),
            explicit = _client_sampling_fields,
        )

    # Only the first turn continues and prefills nothing; later tool-loop turns prefill as usual.
    _sf_continue = _continue_final_message(payload, thought = bool(_sf_model_info.get("is_mlx")))
    _sf_resumes_thought = _sf_continue and not _continue_final_message(payload)
    _sf_continued_turn = [_sf_continue]

    _sf_single_block = _response_format_constrains_decoding(payload)

    def _new_sf_reasoning_extractor():
        prefilled = _sf_reasoning_prefilled
        if _sf_continued_turn[0]:
            _sf_continued_turn[0] = False
            prefilled = _sf_resumes_thought
        return _ResponsesReasoningExtractor(
            parse_think_markers = _sf_parse_think,
            reasoning_prefilled = prefilled,
            single_block = _sf_single_block,
        )

    cancel_event = _chat_cancel_event(request)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # ── Safetensors tool-calling path ─────────────────────────
    # Disabled for gpt-oss (Harmony channels, not <tool_call> XML).
    _sf_is_gptoss = False
    try:
        _sf_is_gptoss = bool(hasattr(backend, "_is_gpt_oss_model") and backend._is_gpt_oss_model())
    except Exception:
        _sf_is_gptoss = False

    _sf_tool_budget = (
        payload.max_tool_calls_per_message
        if payload.max_tool_calls_per_message is not None
        else DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
    )

    # _sf_cli_policy, _sf_tools_on and _sf_mcp_allowed resolve first, so both paths share one decision.
    _sf_use_tools = (
        (_sf_tools_on or _sf_mcp_allowed or _sf_recall_reopens_loop)
        and _sf_features.get("supports_tools", False)
        # Images stay in the loop only for vision models without a client catalog, so client
        # tools are not swapped for built-ins. Replayed MCP images count too.
        and (not _sf_has_any_image or (bool(_sf_model_info.get("is_vision")) and not payload.tools))
        # A video clip stays out of the loop, as on main.
        and not _video_clips
        and not _sf_is_gptoss
        and _sf_tool_budget > 0
    )

    if _sf_use_tools:
        from core.inference.tools import set_mcp_listing_context_tokens

        set_mcp_listing_context_tokens(
            _monitor_context_length(),
            payload.thread_id,
            payload.messages,
            payload.tool_choice,
            getattr(payload, "mcp_image", None),
        )
        _sf_tools_to_use = await _select_request_tools(
            payload,
            tools_on = _sf_tools_on,
            mcp_allowed = _sf_mcp_allowed,
            supports_vision = bool(_sf_model_info.get("is_vision")),
            checkpoint_fitted = _sf_fit_overflow is not None,
            ui_events = _ui_events,
            engine = backend,
            encoder = functools.partial(
                _loaded_model_type, backend.active_model_name, _sf_model_info
            ),
        )
        _reject_missing_forced_tool(payload.tool_choice, _sf_tools_to_use)
        # Refuse the loop when nothing survived so built-in calls can't use the empty allow-list.
        if not _sf_tools_to_use:
            _sf_use_tools = False

    if _sf_use_tools and _wants_multiple_choices(payload):
        _raise_unsupported_n("non-GGUF tool chat completions", monitor_id)

    if _sf_use_tools and _response_format_constrains_decoding(payload):
        raise _reject(
            400,
            openai_error_body(
                "response_format is not supported with Ganjalf tool execution; "
                "send the request without enable_tools or mcp_enabled to use "
                "guided decoding.",
                status = 400,
                code = "unsupported_parameter",
                param = "response_format",
            ),
        )

    _refuse_unused_mcp_image(
        _mcp_image, _catalog_names(_sf_tools_to_use) if _sf_use_tools else None
    )
    if _sf_use_tools:
        # Derive confirm from permission_mode for CLI-forced loops (matches GGUF).
        _sf_effective_confirm = _permission_mode_confirm(payload)
        # Bypass, or auto with only always-safe tools, never prompts, so no stream is required.
        if _confirm_gate_has_no_channel(payload, _ui_events, _catalog_names(_sf_tools_to_use)):
            raise _reject(
                400,
                openai_error_body(
                    "confirm_tool_calls requires stream=true and the X-Unsloth-Events: 1 "
                    'header for local tool execution; set permission_mode to "off" to '
                    "run tools without confirmation.",
                    status = 400,
                    code = "invalid_request_error",
                    param = "confirm_tool_calls",
                ),
            )
        # After the channel check, which "off" never trips (see the GGUF branch).
        _sf_effective_confirm = _sf_effective_confirm or _off_mode_sandbox_gate(payload, _ui_events)
        _sf_nudge = _build_tool_action_nudge(
            tools = _sf_tools_to_use,
            model_name = model_name,
            full_access = bool(payload.bypass_permissions),
            user_folder = await _tools_run_in_user_folder(payload, _sf_tools_to_use),
        )

        # RAG nudge, mirroring the GGUF path.
        _sf_nudge = await _apply_rag_nudge(_sf_nudge, _sf_tools_to_use, rag_scope = payload.rag_scope)
        chat_messages = await _without_changed_documents(
            chat_messages, _sf_tools_to_use, payload.rag_scope
        )
        _sf_nudge = _apply_compaction_nudge(
            _sf_nudge,
            _sf_tools_to_use,
            checkpoint_fitted = _sf_fit_overflow is not None,
            payload = payload,
        )

        _sf_system_prompt = _apply_current_date_prompt(
            _user_system_prompt,
            request,
            include_api_key = True,
            template_default = False,
            image = _sf_has_any_image or bool(_video_clips),
            tools = True,
            controls = _date_controls,
        )
        _sf_nudge = drop_repeated_protocol(_sf_system_prompt, _sf_nudge)
        if _sf_nudge:
            if _sf_system_prompt:
                _sf_system_prompt = _sf_system_prompt.rstrip() + "\n\n" + _sf_nudge
            else:
                _sf_system_prompt = _sf_nudge

        _sf_auto_heal_tool_calls = (
            payload.auto_heal_tool_calls if payload.auto_heal_tool_calls is not None else True
        )
        # Active tool names gating the bare-rehearsal strip, matching the loop gate.
        _sf_display_tool_names = _display_tool_name_gate(_sf_tools_to_use)

        # Strip stale tool-call XML from prior assistant turns. The continuation target
        # keeps its exact whitespace (see the GGUF path).
        _sf_continue_target = chat_messages[-1] if _sf_continue and chat_messages else None
        _sf_chat_messages = []
        for _msg in chat_messages:
            if _msg.get("role") == "assistant" and isinstance(_msg.get("content"), str):
                _sf_stripped = _strip_tool_xml_for_display(
                    _msg["content"],
                    auto_heal_tool_calls = _sf_auto_heal_tool_calls,
                    enabled_tool_names = _sf_display_tool_names,
                )
                _sf_chat_messages.append(
                    {
                        **_msg,
                        "content": (
                            _sf_stripped if _msg is _sf_continue_target else _sf_stripped.strip()
                        ),
                    }
                )
            else:
                _sf_chat_messages.append(_msg)

        # Attachment goes last to match its marker; MCP pictures came from earlier turns.
        _sf_loop_images = list(sf_mcp_images)
        # Position read off the conversation: the attachment's turn can precede a tool's pictures.
        _sf_attachment_at: list[int] = []
        if image is not None:
            # Trim BEFORE the attachment's marker exists: the trim drops by marker ordinal
            # against a replay-only payload list.
            trim_mcp_image_turns(
                _sf_chat_messages, sf_mcp_images, limit = _MCP_MAX_TOTAL_MODEL_IMAGES - 1
            )
            # Snapshot after the trim, so "history" names the markers that survived it.
            _sf_prior_markers = mcp_image_marker_parts(_sf_chat_messages)
            # A positional VLM binds the Nth pixel to the Nth marker.
            _sf_chat_messages = mark_mcp_image_turn(
                _sf_chat_messages,
                1,
                ordinal = _user_ordinal_supplying_the_image(payload.messages),
            )
            _sf_loop_images = mcp_pixels_in_marker_order(
                _sf_chat_messages,
                _sf_prior_markers,
                sf_mcp_images,
                _pil_to_png_b64(image),
                placed_at = _sf_attachment_at,
            )
        elif images:
            # Promotion already interleaved the caller's decoded images in marker order.
            _sf_attachment_at = [
                at for at, one in enumerate(_sf_loop_images) if any(one is own for own in images)
            ]

        # Request-scoped usage/timings receptacle (filled at gen_done).
        _sf_stats_holder: dict = {}

        from core.inference.tools import mcp_match_exchange

        _sf_mcp_exchange = mcp_match_exchange(_sf_chat_messages, _sf_tools_to_use)

        _sf_website_policy = getattr(payload, "_website_policy", None)
        _sf_website_policy_kwargs = (
            {"website_policy": _sf_website_policy} if _sf_website_policy else {}
        )

        def sf_generate_with_tools():
            return backend.generate_chat_completion_with_tools(
                messages = _sf_chat_messages,
                tools = _sf_tools_to_use,
                mcp_match_exchange = _sf_mcp_exchange,
                system_prompt = _sf_system_prompt or "",
                images = _sf_loop_images or None,
                # The caller's own picture is not the loop's to evict.
                caller_image_indexes = tuple(_sf_attachment_at),
                temperature = payload.temperature,
                top_p = payload.top_p,
                top_k = payload.top_k,
                min_p = payload.min_p,
                max_tokens = effective_max_tokens,
                repetition_penalty = payload.repetition_penalty,
                presence_penalty = payload.presence_penalty,
                seed = payload.seed,
                frequency_penalty = payload.frequency_penalty,
                logit_bias = payload.logit_bias,
                stop = normalized_stop,
                cancel_event = cancel_event,
                enable_thinking = payload.enable_thinking,
                reasoning_effort = payload.reasoning_effort,
                preserve_thinking = payload.preserve_thinking,
                continue_final_message = _sf_continue,
                auto_heal_tool_calls = _sf_auto_heal_tool_calls,
                deduplicate_tool_calls = payload.deduplicate_tool_calls is not False,
                nudge_tool_calls = payload.nudge_tool_calls,
                tool_choice = payload.tool_choice,
                disable_parallel_tool_use = payload.parallel_tool_calls is False,
                max_tool_iterations = _sf_tool_budget,
                tool_call_timeout = payload.tool_call_timeout
                if payload.tool_call_timeout is not None
                else 300,
                session_id = payload.session_id,
                thread_id = payload.thread_id,
                rag_scope = payload.rag_scope,
                # Bypass Permissions takes precedence over the confirm gate: never prompt while bypassing.
                confirm_tool_calls = _sf_effective_confirm and not bool(payload.bypass_permissions),
                mcp_image = _mcp_image,
                bypass_permissions = bool(payload.bypass_permissions),
                permission_mode = payload.permission_mode,
                sandbox_level = payload.sandbox_level,
                use_adapter = payload.use_adapter,
                stats_holder = _sf_stats_holder,
                reasoning_prefilled = _sf_reasoning_prefilled,
                context_overflow = _sf_fit_overflow,
                context_policy = _request_context_policy(payload),
                compaction_headroom_ratio = _request_compaction_headroom_ratio(payload),
                compact_context = getattr(payload, "compact_context", None) is True,
                **_sf_website_policy_kwargs,
            )

        _sf_tool_sentinel = object()
        _sf_cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
        _sf_tracker = _TrackedCancel.for_payload(cancel_event, payload, *_sf_cancel_keys)
        _sf_tracker.__enter__()

        async def sf_tool_stream():
            gen = None
            _sf_next_task = None
            disconnect_watcher = asyncio.create_task(
                _await_disconnect_then_cancel(request, cancel_event)
            )
            try:
                from core.inference.llama_keepwarm import mark_current_response_failed

                yield _chat_role_chunk(completion_id, created, model_name)

                gen = sf_generate_with_tools()
                gen_step = ThreadStepper(gen).next
                prev_text = ""
                _sf_display_strip = _StreamingDisplayStrip(
                    auto_heal_tool_calls = _sf_auto_heal_tool_calls,
                    enabled_tool_names = _sf_display_tool_names,
                )
                reasoning_extractor = _new_sf_reasoning_extractor()
                approval_flush_pending = False
                _sf_turn_raw = ""

                def _sf_release_held_mention():
                    nonlocal prev_text, _sf_turn_raw
                    clean = _held_mention_display(
                        _sf_display_strip, _sf_turn_raw, _sf_auto_heal_tool_calls
                    )
                    _sf_turn_raw = ""
                    if clean is None:
                        return []
                    new_text = clean[len(prev_text) :]
                    prev_text = clean
                    out = []
                    if not new_text:
                        return out
                    reasoning_delta, visible_delta = reasoning_extractor.feed(new_text)
                    if reasoning_delta:
                        api_monitor.mark_first_token(monitor_id)
                        out.append(
                            _chat_reasoning_chunk(
                                completion_id, created, model_name, reasoning_delta
                            )
                        )
                    if visible_delta:
                        api_monitor.append_reply(monitor_id, visible_delta)
                        out.append(
                            _chat_content_chunk(completion_id, created, model_name, visible_delta)
                        )
                    return out

                def _sf_flush_reasoning():
                    # Drain the extractor at turn/stream end (mirrors GGUF); only visible text hits the monitor.
                    fr, fv = reasoning_extractor.finish()
                    out = []
                    if fr:
                        # Held-back markers can make this the FIRST output of all.
                        api_monitor.mark_first_token(monitor_id)
                        out.append(_chat_reasoning_chunk(completion_id, created, model_name, fr))
                    if fv:
                        api_monitor.append_reply(monitor_id, fv)
                        out.append(_chat_content_chunk(completion_id, created, model_name, fv))
                    return out

                while True:
                    if cancel_event.is_set():
                        backend.reset_generation_state(cancel_event)
                        mark_current_response_failed()
                        break
                    if await request.is_disconnected():
                        cancel_event.set()
                        backend.reset_generation_state(cancel_event)
                        mark_current_response_failed()
                        api_monitor.finish(monitor_id, "cancelled")
                        return

                    # Keepalive so silent backend segments do not exceed proxy timeouts.
                    _sf_next_task = asyncio.create_task(gen_step(_sf_tool_sentinel))
                    wait_timeout = (
                        TOOL_APPROVAL_FLUSH_DELAY_S
                        if approval_flush_pending
                        else _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S
                    )
                    while True:
                        _sf_done, _ = await asyncio.wait(
                            {_sf_next_task},
                            timeout = wait_timeout,
                        )
                        if _sf_done:
                            break
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        approval_flush_pending = False
                        wait_timeout = _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S
                    event = _sf_next_task.result()
                    approval_flush_pending = False
                    # Done; drop the reference so the finally-block drain no-ops.
                    _sf_next_task = None
                    if event is _sf_tool_sentinel:
                        break
                    if isinstance(event, GenStreamError):
                        backend.reset_generation_state(cancel_event)
                        _msg = _friendly_gen_stream_error(event)
                        api_monitor.fail(monitor_id, _msg)
                        yield _openai_stream_error_sse(
                            {"error": {"message": _msg, "type": "server_error"}}
                        )
                        return
                    if not isinstance(event, dict):
                        raise RuntimeError(
                            f"Invalid safetensors tool event: {type(event).__name__}"
                        )

                    if event["type"] == "heartbeat":
                        # Tool-execution wrapper heartbeat -> SSE comment.
                        yield _OPENAI_TOOL_HEARTBEAT_SSE
                        continue

                    if event["type"] in ("tool_output", "tool_args", "tool_approved"):
                        # Live stdout/stderr, tool-call arguments as the model writes them, or an approval.
                        if _ui_events:
                            yield f"data: {json.dumps(event)}\n\n"
                        elif _drop_keepalive.due():
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue

                    if event["type"] == "status":
                        if not event["text"]:
                            # Iteration boundary: flush reasoning, then a fresh prefilled extractor for the next turn.
                            for _c in _sf_release_held_mention() + _sf_flush_reasoning():
                                yield _c
                            prev_text = ""
                            reasoning_extractor = _new_sf_reasoning_extractor()
                        if _ui_events:
                            status_data = json.dumps(
                                {
                                    "type": "tool_status",
                                    "content": event["text"],
                                }
                            )
                            yield f"data: {status_data}\n\n"
                        elif _drop_keepalive.due():
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue

                    if event["type"] == "skill_load":
                        approval_flush_pending = event.get("status") == "awaiting_approval"
                        if _ui_events:
                            yield f"data: {json.dumps(event)}\n\n"
                        elif _drop_keepalive.due():
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue
                    if event["type"] in ("tool_start", "tool_end"):
                        if event["type"] == "tool_start":
                            # Gated with the card: the stamp is set once.
                            if _ui_events:
                                api_monitor.mark_first_token(monitor_id, decoded = False)
                            # Flush reasoning before tool_start so the thinking block closes ahead of the card.
                            for _c in _sf_release_held_mention() + _sf_flush_reasoning():
                                yield _c
                            prev_text = ""
                            reasoning_extractor = _new_sf_reasoning_extractor()
                            approval_flush_pending = bool(event.get("awaiting_confirmation"))
                        if _ui_events:
                            yield f"data: {json.dumps(event)}\n\n"
                        elif _drop_keepalive.due():
                            yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue

                    if event["type"] == "context_truncated":
                        yield _context_truncated_sse_chunk(
                            completion_id,
                            model_name,
                            {key: value for key, value in event.items() if key != "type"},
                        )
                        continue

                    # Diff cumulative cleaned text against last snapshot.
                    raw_cumulative = event.get("text", "")
                    _sf_turn_raw = raw_cumulative
                    clean_cumulative = _sf_display_strip.strip(
                        _hold_pending_mention(raw_cumulative, _sf_auto_heal_tool_calls)
                    )
                    new_text = clean_cumulative[len(prev_text) :]
                    prev_text = clean_cumulative
                    if not new_text:
                        continue
                    # Split reasoning vs visible; only visible reaches the monitor.
                    reasoning_delta, visible_delta = reasoning_extractor.feed(new_text)
                    if reasoning_delta:
                        api_monitor.mark_first_token(monitor_id)
                        yield _chat_reasoning_chunk(
                            completion_id, created, model_name, reasoning_delta
                        )
                    if visible_delta:
                        api_monitor.append_reply(monitor_id, visible_delta)
                        yield _chat_content_chunk(completion_id, created, model_name, visible_delta)

                for _c in _sf_release_held_mention() + _sf_flush_reasoning():
                    yield _c
                # Request-scoped holder so concurrent streams cannot read each other's stats.
                _stats = _sf_stats_holder.get("stats")
                # The last turn's budget decides: an earlier capped turn does not truncate this answer.
                _sf_finish = "stop" if cancel_event.is_set() else _stats_finish_reason(_stats)
                yield _chat_final_chunk(completion_id, created, model_name, _sf_finish)
                # Outside the stats block: a run with unknown token count reports no stats.
                api_monitor.set_perf(monitor_id, stop_reason = _sf_finish)
                if _stats:
                    usage_line = _openai_stream_usage_chunk(
                        payload,
                        completion_id,
                        created,
                        model_name,
                        _stats.get("usage"),
                        _stats.get("timings"),
                    )
                    if usage_line is not None:
                        yield usage_line
                    _monitor_usage(
                        monitor_id,
                        _stats.get("usage"),
                        timings = _stats.get("timings"),
                    )
                if cancel_event.is_set():
                    mark_current_response_failed()
                api_monitor.finish(
                    monitor_id, "cancelled" if cancel_event.is_set() else "completed"
                )
                yield "data: [DONE]\n\n"

            except asyncio.CancelledError:
                cancel_event.set()
                backend.reset_generation_state(cancel_event)
                api_monitor.finish(monitor_id, "cancelled")
                raise
            except GenStreamErrorRaised as exc:
                backend.reset_generation_state(cancel_event)
                _msg = _friendly_gen_stream_error(exc)
                api_monitor.fail(monitor_id, _msg)
                yield _openai_stream_error_sse({"error": {"message": _msg, "type": "server_error"}})
            except context_refusal.ContextBudgetExceeded as e:
                backend.reset_generation_state(cancel_event)
                api_monitor.fail(monitor_id, _friendly_error(e))
                yield _openai_stream_error_sse(_openai_stream_error_chunk(e))
            except Exception:
                backend.reset_generation_state(cancel_event)
                # Generic message; trace stays in the log (CWE-209).
                logger.exception("safetensors tool stream error")
                api_monitor.fail(monitor_id, "An internal error occurred.")
                error_chunk = {
                    "error": {
                        "message": "An internal error occurred.",
                        "type": "server_error",
                    },
                }
                yield _openai_stream_error_sse(error_chunk)
            finally:
                await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                # Closing mid-next(gen) raises 'generator already executing' and skips cleanup.
                await _drain_pending_worker(_sf_next_task, cancel_event)
                if gen is not None:
                    try:
                        # Close off the event loop so a disconnect can't stall it.
                        await asyncio.to_thread(gen.close)
                    except (RuntimeError, ValueError):
                        pass
                _sf_tracker.__exit__(None, None, None)

        if payload.stream:
            return _sse_streaming_response(
                sf_tool_stream(),
                unstarted_cleanup = _tracked_cancel_unstarted_cleanup(_sf_tracker),
                monitor_id = monitor_id,
            )

        # Non-streaming JSON: drain the loop, build one ChatCompletion.
        try:
            _sf_context_truncation = None

            def _drain_to_text():
                nonlocal _sf_context_truncation
                full_text = ""
                # Only the resumed turn skips the generation prompt; track the mode of the kept turn.
                continued = _sf_continue
                prefilled = _sf_resumes_thought if continued else _sf_reasoning_prefilled
                gen = sf_generate_with_tools()
                raw_text = None
                for event in gen:
                    if cancel_event.is_set():
                        break
                    if isinstance(event, GenStreamError):
                        raise HTTPException(
                            status_code = 500,
                            detail = _friendly_gen_stream_error(event),
                        )
                    if not isinstance(event, dict):
                        raise RuntimeError(
                            f"Invalid safetensors tool event: {type(event).__name__}"
                        )
                    _event_type = event.get("type")
                    if _event_type == "content":
                        raw_text = event.get("text", "")
                        prefilled = _sf_resumes_thought if continued else _sf_reasoning_prefilled
                    elif _event_type == "tool_start" or (
                        _event_type == "status" and not event.get("text")
                    ):
                        continued = False
                    elif _event_type == "context_truncated":
                        _sf_context_truncation = _accumulate_context_truncation(
                            _sf_context_truncation, event
                        )
                if raw_text is not None:
                    full_text = _strip_tool_xml_for_display(
                        raw_text,
                        auto_heal_tool_calls = _sf_auto_heal_tool_calls,
                        enabled_tool_names = _sf_display_tool_names,
                    )
                return full_text, prefilled

            content_text, _sf_drain_prefilled = await asyncio.to_thread(_drain_to_text)
            # Split prefilled <think> out of the visible answer (GGUF parity); the monitor gets visible text only.
            _reasoning_text, _visible_text = _extract_responses_reasoning(
                content_text,
                parse_think_markers = _sf_parse_think,
                reasoning_prefilled = _sf_drain_prefilled,
            )
            api_monitor.set_reply(monitor_id, _visible_text)
            _stats = _sf_stats_holder.get("stats")
            # Outside the stats block: a run with unknown token count reports no stats.
            _sf_json_finish = "stop" if cancel_event.is_set() else _stats_finish_reason(_stats)
            api_monitor.set_perf(monitor_id, stop_reason = _sf_json_finish)
            if _stats:
                _monitor_usage(
                    monitor_id,
                    _stats.get("usage"),
                    timings = _stats.get("timings"),
                )
            if cancel_event.is_set():
                from core.inference.llama_keepwarm import mark_current_response_failed
                mark_current_response_failed()
            api_monitor.finish(monitor_id, "cancelled" if cancel_event.is_set() else "completed")
            _sf_msg_kwargs = {"content": _visible_text}
            if _reasoning_text:
                _sf_msg_kwargs["reasoning_content"] = _reasoning_text
            _sf_usage = (_stats or {}).get("usage") or {}
            response = ChatCompletion(
                id = completion_id,
                created = created,
                model = model_name,
                choices = [
                    CompletionChoice(
                        message = CompletionMessage(**_sf_msg_kwargs),
                        finish_reason = _sf_json_finish,
                    )
                ],
                usage = CompletionUsage(
                    prompt_tokens = _sf_usage.get("prompt_tokens") or 0,
                    completion_tokens = _sf_usage.get("completion_tokens") or 0,
                    total_tokens = (
                        _sf_usage.get("total_tokens")
                        or (_sf_usage.get("prompt_tokens") or 0)
                        + (_sf_usage.get("completion_tokens") or 0)
                    ),
                    prompt_tokens_details = _prompt_tokens_details(
                        _sf_usage.get("prompt_tokens_details")
                    ),
                ),
            )
            return _model_json_response_with_context_truncation(response, _sf_context_truncation)
        except asyncio.CancelledError:
            cancel_event.set()
            backend.reset_generation_state(cancel_event)
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except GenStreamErrorRaised as exc:
            backend.reset_generation_state(cancel_event)
            _msg = _friendly_gen_stream_error(exc)
            api_monitor.fail(monitor_id, _msg)
            raise HTTPException(status_code = 500, detail = _msg)
        except HTTPException as exc:
            backend.reset_generation_state(cancel_event)
            api_monitor.fail(monitor_id, str(exc.detail))
            raise
        except context_refusal.ContextBudgetExceeded as e:
            backend.reset_generation_state(cancel_event)
            api_monitor.fail(monitor_id, _friendly_error(e))
            raise _context_budget_http_error(e)
        except Exception:
            backend.reset_generation_state(cancel_event)
            # CWE-209: generic detail; full trace in log.
            logger.exception("safetensors tool completion error")
            api_monitor.fail(monitor_id, "An internal error occurred.")
            raise HTTPException(
                status_code = 500,
                detail = "An internal error occurred.",
            )
        finally:
            _sf_tracker.__exit__(None, None, None)

    # Attachment and replay reach the backend as one sequence; trim replay to reserve its slot.
    if image is not None and sf_mcp_images:
        trim_mcp_image_turns(chat_messages, sf_mcp_images, limit = _MCP_MAX_TOTAL_MODEL_IMAGES - 1)

    # Shared generation kwargs
    gen_kwargs = dict(
        messages = chat_messages,
        system_prompt = system_prompt,
        image = image,
        images = sf_mcp_images or images or None,
        # The extractor takes the newest user image anywhere, so find the supplying turn.
        image_ordinal = _user_ordinal_supplying_the_image(payload.messages),
        temperature = payload.temperature,
        top_p = payload.top_p,
        top_k = payload.top_k,
        min_p = payload.min_p,
        max_new_tokens = effective_max_tokens,
        repetition_penalty = payload.repetition_penalty,
        presence_penalty = payload.presence_penalty,
        seed = payload.seed,
        frequency_penalty = payload.frequency_penalty,
        logit_bias = payload.logit_bias,
        stop = normalized_stop,
        response_format = _extract_response_format(payload),
    )
    if _video_clips:
        gen_kwargs["videos"] = _video_clips
    # The worker/template wrapper peels off kwargs the template doesn't accept.
    if payload.enable_thinking is not None:
        gen_kwargs["enable_thinking"] = payload.enable_thinking
    if payload.reasoning_effort is not None:
        gen_kwargs["reasoning_effort"] = payload.reasoning_effort
    if payload.preserve_thinking is not None:
        gen_kwargs["preserve_thinking"] = payload.preserve_thinking
    if _sf_continue:
        gen_kwargs["continue_final_message"] = True

    # Client-tool passthrough heals text-form calls; a catalog the model cannot render is refused.
    _sf_has_tool_msgs = any(m.role == "tool" or m.tool_calls for m in payload.messages)
    # Classified against the processor body so the loop and generation agree on tool support.
    _sf_supports_tools = _sf_features.get("supports_tools", False)
    if _has_active_tool_catalog and (_sf_is_gptoss or not _sf_supports_tools):
        raise _reject(
            400,
            openai_error_body(
                (
                    "Client-supplied tools are not supported for gpt-oss on this backend; "
                    "load a GGUF build of the model."
                    if _sf_is_gptoss
                    else "Client-supplied tools require a chat template with tool-call support; "
                    "the current model/template does not advertise tools."
                ),
                status = 400,
                code = "unsupported_parameter",
                param = "tools",
            ),
        )
    # Gate on _sf_use_tools, not mcp_enabled: an empty MCP registry must not drop client tools.
    _sf_client_tools = (
        # Read the resolved value: recomputing would undo the launcher-default withdrawal above.
        (not _sf_tools_on or ((_sf_has_any_image or bool(_video_clips)) and not _sf_use_tools))
        and not _sf_use_tools
        and not _sf_is_gptoss
        and _sf_supports_tools
        and ((payload.tools and len(payload.tools) > 0) or _sf_has_tool_msgs)
    )
    _sf_response_format = _response_format_beside_tools(
        payload, payload.tools if _sf_client_tools else None
    )
    gen_kwargs["response_format"] = _sf_response_format
    _sf_single_block = _sf_single_block and _sf_response_format is not None
    # apply_chat_template sanitizes the catalog it renders, so a tool dropped for unsafe
    # markup never reached the prompt. Gating the healer on the caller's list instead would
    # promote a dropped tool with a clean NAME out of text-form output, handing the client a
    # call for a tool the model was never shown (#7066).
    from core.inference.chat_template_helpers import (
        chat_render_target as _sf_chat_render_target,
        markup_for_tokenizer as _sf_markup_for,
        neutralize_tool_descriptions as _sf_neutralize_tools,
        renderable_tool_catalog_for_targets as _sf_renderable_tools,
    )

    _sf_markup = _sf_markup_for(_sf_model_info.get("tokenizer"))

    # MLX renders via the processor, transformers via the tokenizer: intersect both catalogs.
    _sf_processor = _sf_model_info.get("processor")
    _sf_tokenizer = _sf_model_info.get("tokenizer")
    _sf_mlx_target = _sf_chat_render_target(_sf_processor, _sf_tokenizer)
    _sf_hf_target = getattr(_sf_mlx_target, "tokenizer", _sf_mlx_target)
    _sf_chat_targets = (
        (_sf_mlx_target,) if _sf_hf_target is _sf_mlx_target else (_sf_mlx_target, _sf_hf_target)
    )
    # Qwen2.5-VL processor body omits tools but its tokenizer body has them, so healing from the tokenizer promotes calls the render never carried
    _sf_healing_tools = (
        # Must be safe under every selectable template: a native fallback can drop a tool the active one kept. Threaded: native template load blocks
        await asyncio.to_thread(
            _sf_renderable_tools,
            payload.tools,
            _sf_chat_targets,
            _sf_model_info,
            active_model_name = backend.active_model_name,
            template = _sf_image_tpl,
            template_is_processor = _sf_image_tpl is not None,
        )
        if _sf_client_tools
        else None
    )
    _sf_heal = (
        heal_gate(
            payload.auto_heal_tool_calls,
            _sf_healing_tools,
            payload.tool_choice,
            response_format = _sf_response_format,
        )
        if _sf_client_tools
        else None
    )
    # llama-server parses the model's own call markup; here the healer must. The load-time template counts: a mapped template does not change what the model writes.
    _sf_native_tools = (
        native_tool_format(
            _sf_image_tpl,
            (_sf_model_info.get("chat_template_info") or {}).get("template"),
            *(getattr(target, "chat_template", None) for target in _sf_chat_targets),
        )
        if _sf_heal
        else None
    )
    _sf_call_prefix = ""
    if _sf_heal and payload.tool_choice not in (None, "auto") and not _sf_continue:
        from core.inference.passthrough_healing import forced_call_prefix
        _sf_call_prefix = forced_call_prefix(
            _sf_heal,
            _sf_image_tpl,
            (_sf_model_info.get("chat_template_info") or {}).get("template"),
            *(getattr(target, "chat_template", None) for target in _sf_chat_targets),
        )
    if _sf_client_tools:
        # Re-derive from messages to keep tool history; fold system and developer into one system message; tool_choice none drops tools or markup leaks as prose
        _sf_tc = payload.tool_choice
        _sf_forced = None
        if isinstance(_sf_tc, dict) and isinstance(_sf_tc.get("function"), dict):
            _sf_forced = _sf_tc["function"].get("name")
        if _sf_tc == "none":
            _sf_client_catalog = None
        elif isinstance(_sf_forced, str):
            _sf_client_catalog = [
                t
                for t in payload.tools or []
                if isinstance(t, dict)
                and isinstance(t.get("function"), dict)
                and t["function"].get("name") == _sf_forced
            ] or None
        else:
            _sf_client_catalog = payload.tools
        _sf_client_system_prompt = _apply_current_date_prompt(
            _user_system_prompt,
            request,
            image = _sf_has_any_image or bool(_video_clips),
            tools = bool(_sf_client_catalog),
            controls = _date_controls,
        )
        if served_images:
            # One pass over the conversation this renders, so markers and payloads stay in step.
            _sf_rebuilt, _sf_payloads = _conversation_with_image_markers(
                _openai_messages_for_passthrough(
                    payload, normalize_images = False, promote_mcp_images = False
                )
            )
            _sf_rebuilt, _sf_rebuilt_images = await _promote_local_mcp_images_async(
                _sf_rebuilt,
                vision = _sf_renders_image,
                decode_cache = _sf_mcp_decode_cache,
                caller_images = _sf_payloads,
            )
            # The same pictures the extraction already decoded, unless the rebuild dropped one.
            gen_kwargs["images"] = await _decode_request_images(
                backend, _sf_rebuilt_images, dict(zip(served_images, images)), reject = _reject
            )
            gen_kwargs["messages"] = _set_or_prepend_system_message(
                _structured_tool_history_for_local_template(_sf_rebuilt), _sf_client_system_prompt
            )
        else:
            # Promote after flattening, which drops images; keep one marker per batch in place or merged forward: a detached one breaks image limits and turn alternation
            _sf_rebuilt, _sf_rebuilt_images = await _promote_local_mcp_images_async(
                _structured_tool_history_for_local_template(
                    _flatten_content_parts_for_local_template(
                        _openai_messages_for_passthrough(
                            payload, normalize_images = False, promote_mcp_images = False
                        )
                    )
                ),
                vision = _sf_renders_image,
                decode_cache = _sf_mcp_decode_cache,
            )
            if image is not None and _sf_rebuilt_images:
                # The attachment and the replay reach the backend as one sequence, so reserve its slot here as the server-tool path does
                trim_mcp_image_turns(
                    _sf_rebuilt, _sf_rebuilt_images, limit = _MCP_MAX_TOTAL_MODEL_IMAGES - 1
                )
            gen_kwargs["messages"] = _set_or_prepend_system_message(
                _sf_rebuilt, _sf_client_system_prompt
            )
            gen_kwargs["images"] = _sf_rebuilt_images or None
        # Mark the image owner turn so newest-user scans cannot move an older picture; no part lists for text-template renders; not when pictures were replayed
        if _sf_renders_image and not _sf_rebuilt_images and not served_images:
            _sf_image_ordinal = _user_ordinal_supplying_the_image(payload.messages)
            if _sf_image_ordinal is not None:
                gen_kwargs["messages"] = _mark_image_owner_turn(
                    gen_kwargs["messages"], _sf_image_ordinal
                )
        gen_kwargs["system_prompt"] = ""
        gen_kwargs["tools"] = _sf_client_catalog
    elif _sf_renders_image and not sf_mcp_images:
        # Only when nothing was replayed: a marker added here is counted as replayed history and binds the pixels to the wrong turns
        _sf_image_ordinal = _user_ordinal_supplying_the_image(payload.messages)
        if _sf_image_ordinal is not None:
            gen_kwargs["messages"] = _mark_image_owner_turn(
                gen_kwargs["messages"], _sf_image_ordinal
            )

    # Re-resolve with the exact rendered schemas; the tokenizer body would undo the above.
    _, _sf_parse_think, _sf_reasoning_prefilled = _sf_response_protocol(
        gen_kwargs.get("tools"),
        template = _sf_image_tpl,
        prefer_tool_use = _sf_image_tpl is None,
    )
    if _sf_call_prefix:
        _sf_reasoning_prefilled = False
    if gen_kwargs.get("response_format") is not None:
        gen_kwargs["reasoning_is_extracted"] = bool(_sf_parse_think)

    # Request-scoped usage/timings receptacle (filled at gen_done).
    stats_holder: dict = {}
    _sf_context_truncation_holder: dict = {"value": None}
    # Diffusion canvas frames only for a streaming, single-choice reply to a client rendering Studio events.
    _sf_ui_events = _ui_stream_events_enabled(request)
    _sf_frame_kwargs = (
        {"diffusion_frames": True}
        if payload.stream
        and _sf_ui_events
        and (payload.n or 1) == 1
        and _accepts_keyword(backend.generate_chat_response, "diffusion_frames")
        else {}
    )

    if payload.use_adapter is not None:

        def _sf_raw_generate(kw):
            return backend.generate_with_adapter_control(
                use_adapter = payload.use_adapter,
                cancel_event = cancel_event,
                stats_holder = stats_holder,
                **_sf_frame_kwargs,
                **kw,
            )
    else:

        def _sf_raw_generate(kw):
            return backend.generate_chat_response(
                cancel_event = cancel_event,
                stats_holder = stats_holder,
                **_sf_frame_kwargs,
                **kw,
            )

    # A plain reset needs the next turn to reopen the loop, which renders the tool branch.
    # A vision model renders text turns through its processor body too (Qwen2.5-VL drops tools, #7066).
    _sf_recall_tpl = (_sf_model_info.get("chat_template_info") or {}).get("processor_template")
    _sf_recall_reachable = (
        _sf_fit_overflow is not None
        and _sf_recall_loop_usable
        and not _sf_is_gptoss
        and bool(
            (
                _sf_rendered_features(backend, _sf_model_info, ({},))[0]
                if _sf_recall_tpl is None
                else _detect_safetensors_features(
                    backend, _sf_recall_tpl, tools = ({},), prefer_tool_use = False
                )
            ).get("supports_tools")
        )
    )

    _sf_fit_cache: dict = {}

    def _sf_fit_request():
        # On the generation thread, once: every choice and retry starts from this prompt.
        if "kwargs" in _sf_fit_cache:
            return _sf_fit_cache["kwargs"], ()
        fitted_kwargs, events = gen_kwargs, ()
        # The count cannot price video, or an attachment beside replayed pictures.
        if _sf_fit_overflow and all(gen_kwargs.get(key) is None for key in ("images", "videos")):
            fitted = backend.compact_chat_context(
                gen_kwargs.get("messages") or [],
                system_prompt = gen_kwargs.get("system_prompt") or "",
                tools = gen_kwargs.get("tools"),
                context_overflow = _sf_fit_overflow,
                context_policy = _request_context_policy(payload),
                compaction_headroom_ratio = _request_compaction_headroom_ratio(payload),
                force_reset = getattr(payload, "compact_context", None) is True,
                max_tokens = effective_max_tokens,
                thread_id = payload.thread_id,
                cancel_event = cancel_event,
                enable_thinking = gen_kwargs.get("enable_thinking"),
                reasoning_effort = gen_kwargs.get("reasoning_effort"),
                preserve_thinking = gen_kwargs.get("preserve_thinking"),
                continue_final_message = bool(gen_kwargs.get("continue_final_message", False)),
                recall_reachable = _sf_recall_reachable,
                images = [image] if image is not None else None,
            )
            fitted_kwargs = {
                **gen_kwargs,
                "messages": fitted["messages"],
                "system_prompt": fitted["system_prompt"],
            }
            if fitted.get("dropped_images"):
                fitted_kwargs["image"] = None
            events = fitted.get("events") or ()
        if _sf_call_prefix:
            # After fitting: compaction leaves a prompt ending in a continuation untouched.
            fitted_kwargs = {
                **fitted_kwargs,
                "messages": [
                    *(fitted_kwargs.get("messages") or []),
                    {"role": "assistant", "content": _sf_call_prefix},
                ],
                "continue_final_message": True,
            }
        _sf_fit_cache["kwargs"] = fitted_kwargs
        return fitted_kwargs, events

    def generate(messages_override = None, choice_index = 0):
        def _run():
            generation_kwargs, events = _sf_fit_request()
            yield from events
            if messages_override is not None:
                generation_kwargs = {**generation_kwargs, "messages": messages_override}
            if choice_index:
                generation_kwargs = {
                    **generation_kwargs,
                    "seed": _choice_seed(payload.seed, choice_index),
                }
            yield from _sf_raw_generate(generation_kwargs)

        return _run()

    # ── Streaming response ────────────────────────────────────────
    if payload.stream:
        _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
        _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
        _tracker.__enter__()

        async def stream_chunks():
            gen = None
            _next_task = None
            disconnect_watcher = asyncio.create_task(
                _await_disconnect_then_cancel(request, cancel_event)
            )
            try:
                from core.inference.llama_keepwarm import mark_current_response_failed

                yield _chat_role_chunk(completion_id, created, model_name)

                # Text-form tool calls are healed on the fly; with healing off (None) the stream is relayed verbatim.
                healer = (
                    StreamToolCallHealer(_sf_heal, _sf_healing_tools, native = _sf_native_tools)
                    if _sf_heal
                    else None
                )
                heal_state = {"idx": 0}

                prev_text = ""
                # Split prefilled <think> into reasoning_content deltas (GGUF parity); single turn, serves MLX.
                reasoning_extractor = _new_sf_reasoning_extractor()
                # Worker thread: a blocking _gen_lock in compare mode would otherwise freeze the loop.
                _DONE = object()  # sentinel for generator exhaustion
                gen = generate()
                gen_step = ThreadStepper(gen).next
                while True:
                    if cancel_event.is_set():
                        backend.reset_generation_state(cancel_event)
                        mark_current_response_failed()
                        break
                    # next(gen, _DONE) avoids StopIteration, which can't cross asyncio futures.
                    _next_task = asyncio.create_task(gen_step(_DONE))
                    while True:
                        _done_tasks, _ = await asyncio.wait(
                            {_next_task},
                            timeout = _LOCAL_TOOL_STREAM_STALL_KEEPALIVE_S,
                        )
                        if _done_tasks:
                            break
                        yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                    cumulative = _next_task.result()
                    # Done; drop the reference so the finally-block drain no-ops.
                    _next_task = None
                    if cumulative is _DONE:
                        break
                    if isinstance(cumulative, dict):
                        if cumulative.get("type") == "context_truncated":
                            yield _context_truncated_sse_chunk(
                                completion_id,
                                model_name,
                                {key: value for key, value in cumulative.items() if key != "type"},
                            )
                        elif cumulative.get("type") == "diffusion_frame":
                            # As on the GGUF path: never in the transcript.
                            if _sf_ui_events:
                                yield f"data: {json.dumps(cumulative)}\n\n"
                            elif _drop_keepalive.due():
                                yield _OPENAI_PASSTHROUGH_SSE_KEEPALIVE
                        continue
                    if isinstance(cumulative, GenStreamError):
                        backend.reset_generation_state(cancel_event)
                        _msg = _friendly_gen_stream_error(cumulative)
                        api_monitor.fail(monitor_id, _msg)
                        _refused = _refused_parameter(cumulative)
                        yield _openai_stream_error_sse(
                            openai_error_body(
                                _msg,
                                status = 400,
                                code = "unsupported_parameter",
                                param = _refused,
                            )
                            if _refused
                            else {"error": {"message": _msg, "type": "server_error"}}
                        )
                        return
                    if await request.is_disconnected():
                        cancel_event.set()
                        backend.reset_generation_state(cancel_event)
                        mark_current_response_failed()
                        api_monitor.finish(monitor_id, "cancelled")
                        return
                    if cumulative:
                        cumulative = _sf_call_prefix + cumulative
                    new_text = cumulative[len(prev_text) :]
                    prev_text = cumulative
                    if not new_text:
                        continue
                    # Split reasoning first so tool markup inside a reasoning block is never healed.
                    reasoning_delta, visible_delta = reasoning_extractor.feed(new_text)
                    if reasoning_delta:
                        api_monitor.mark_first_token(monitor_id)
                        yield _chat_reasoning_chunk(
                            completion_id, created, model_name, reasoning_delta
                        )
                    if visible_delta:
                        if healer is None:
                            # With healing on, _sf_heal_events_to_sse records the reply instead.
                            api_monitor.append_reply(monitor_id, visible_delta)
                            yield _chat_content_chunk(
                                completion_id, created, model_name, visible_delta
                            )
                        else:
                            for line in _sf_heal_events_to_sse(
                                healer.feed(visible_delta),
                                completion_id,
                                created,
                                model_name,
                                heal_state,
                                payload.parallel_tool_calls,
                                monitor_id,
                            ):
                                yield line

                final_reasoning, final_visible = reasoning_extractor.finish()
                if final_reasoning:
                    # Held-back markers can make this the FIRST output of all.
                    api_monitor.mark_first_token(monitor_id)
                    yield _chat_reasoning_chunk(completion_id, created, model_name, final_reasoning)
                if final_visible:
                    if healer is None:
                        api_monitor.append_reply(monitor_id, final_visible)
                        yield _chat_content_chunk(completion_id, created, model_name, final_visible)
                    else:
                        for line in _sf_heal_events_to_sse(
                            healer.feed(final_visible),
                            completion_id,
                            created,
                            model_name,
                            heal_state,
                            payload.parallel_tool_calls,
                            monitor_id,
                        ):
                            yield line

                # A cancelled stream must not heal incomplete markup into a tool the user cancelled.
                _cancelled = cancel_event.is_set()
                # Request-scoped holder so concurrent streams cannot read each other's stats.
                _stats = stats_holder.get("stats")
                # A cancelled turn is never 'length'.
                _finish = (
                    "stop"
                    if _cancelled
                    else _safetensors_finish_reason(
                        _stats,
                        payload,
                        is_mlx = bool(_sf_model_info.get("is_mlx", False)),
                        durable_run = not cancel_on_disconnect,
                    )
                )
                if healer is not None and not _cancelled:
                    for line in _sf_heal_events_to_sse(
                        healer.finalize(promote = _finish != "length"),
                        completion_id,
                        created,
                        model_name,
                        heal_state,
                        payload.parallel_tool_calls,
                        monitor_id,
                    ):
                        yield line

                # Truncation wins over a healed call so the client still sees the cut.
                if healer is not None and not _cancelled and healer.healed and _finish != "length":
                    _finish = "tool_calls"
                yield _chat_final_chunk(completion_id, created, model_name, _finish)
                # Outside the stats block: a run with unknown token count reports no stats.
                api_monitor.set_perf(monitor_id, stop_reason = _finish)
                if _stats:
                    usage_line = _openai_stream_usage_chunk(
                        payload,
                        completion_id,
                        created,
                        model_name,
                        _stats.get("usage"),
                        _stats.get("timings"),
                    )
                    if usage_line is not None:
                        yield usage_line
                    _monitor_usage(
                        monitor_id,
                        _stats.get("usage"),
                        timings = _stats.get("timings"),
                    )
                if cancel_event.is_set():
                    mark_current_response_failed()
                api_monitor.finish(
                    monitor_id, "cancelled" if cancel_event.is_set() else "completed"
                )
                yield "data: [DONE]\n\n"

            except asyncio.CancelledError:
                cancel_event.set()
                backend.reset_generation_state(cancel_event)
                api_monitor.finish(monitor_id, "cancelled")
                raise
            except GenStreamErrorRaised as exc:
                # Honor the public flag so operational errors surface their real message (compare-mode adapters).
                backend.reset_generation_state(cancel_event)
                _msg = _friendly_gen_stream_error(exc)
                api_monitor.fail(monitor_id, _msg)
                _refused = _refused_parameter(exc)
                yield _openai_stream_error_sse(
                    openai_error_body(
                        _msg, status = 400, code = "unsupported_parameter", param = _refused
                    )
                    if _refused
                    else {"error": {"message": _msg, "type": "server_error"}}
                )
            except context_refusal.ContextBudgetExceeded as e:
                backend.reset_generation_state(cancel_event)
                api_monitor.fail(monitor_id, _friendly_error(e))
                yield _openai_stream_error_sse(_openai_stream_error_chunk(e))
            except Exception as e:
                backend.reset_generation_state(cancel_event)
                logger.error(f"Error during OpenAI streaming: {e}", exc_info = True)
                _msg = _friendly_error(e)
                api_monitor.fail(monitor_id, _msg)
                from core.inference.engine_transport import EngineHTTPError

                error_chunk = (
                    _openai_stream_error_chunk(e)
                    if isinstance(e, EngineHTTPError)
                    else {"error": {"message": _msg, "type": "server_error"}}
                )
                yield _openai_stream_error_sse(error_chunk)
            finally:
                await _stop_local_disconnect_cancel_watcher(disconnect_watcher)
                # Drain the next(gen) worker before closing: closing mid-next raises generator already executing and skips the cleanup finally
                await _drain_pending_worker(_next_task, cancel_event)
                if gen is not None:
                    try:
                        # Close off the event loop so a disconnect can't stall it.
                        await asyncio.to_thread(gen.close)
                    except (RuntimeError, ValueError):
                        pass
                _tracker.__exit__(None, None, None)

        return _sse_streaming_response(
            stream_chunks(),
            unstarted_cleanup = _tracked_cancel_unstarted_cleanup(_tracker),
            monitor_id = monitor_id,
        )

    # ── Non-streaming response ────────────────────────────────────
    else:
        # Register so a swap returns 409 instead of cancelling (/unload runs no idle drain).
        _cancel_keys = (payload.cancel_id, payload.session_id, completion_id)
        _tracker = _TrackedCancel.for_payload(cancel_event, payload, *_cancel_keys)
        _tracker.__enter__()
        try:
            _n = payload.n or 1
            _choices = []
            _monitor_replies = []
            _prompt_tokens = 0
            _sum_completion = 0
            _prompt_details = None
            _last_stats = None

            def _note_fit(event):
                if event.get("type") == "context_truncated":
                    _sf_context_truncation_holder["value"] = _accumulate_context_truncation(
                        None, event
                    )

            def _drain_generate(messages_override = None, choice_index = 0):
                final = ""
                for token in generate(messages_override, choice_index = choice_index):
                    if isinstance(token, dict):
                        _note_fit(token)
                        continue
                    if isinstance(token, GenStreamError):
                        return token
                    final = token
                return final

            _produced: dict = {}

            async def _produce_choices(_indices):
                """These choices' first replies, asked for in one command."""
                rows = [
                    {} if idx == 0 else {"seed": _choice_seed(payload.seed, idx)}
                    for idx in _indices
                ]
                batch_stats: dict = {}
                texts = [""] * len(rows)
                _finished = set()

                def _drain_batch():
                    fitted_kwargs, fit_events = _sf_fit_request()
                    for event in fit_events:
                        _note_fit(event)
                    for event in backend.generate_chat_batch(
                        rows = rows,
                        cancel_event = cancel_event,
                        stats_holder = batch_stats,
                        **fitted_kwargs,
                    ):
                        if isinstance(event, GenStreamError):
                            return event
                        _row, _text = event
                        if _text is None:
                            _finished.add(_row)
                        else:
                            texts[_row] = _text
                    return None

                failed = await _run_blocking_generation(
                    _drain_batch,
                    cancel_event,
                    name = "openai-chat-nonstream-batch",
                )
                _reported = batch_stats.get("stats") or []

                def _keep(_row, idx):
                    _stats = _reported[_row] if _row < len(_reported) else None
                    if texts[_row] or _stats is not None:
                        _produced[idx] = (texts[_row], _stats)

                if isinstance(failed, GenStreamError):
                    backend.reset_generation_state(cancel_event)
                    logger.warning(
                        "Falling back to one command per choice: %s",
                        _friendly_gen_stream_error(failed),
                    )
                    for _row, idx in enumerate(_indices):
                        if _row in _finished:
                            _keep(_row, idx)
                    return False
                for _row, idx in enumerate(_indices):
                    _keep(_row, idx)
                return any(idx in _produced for idx in _indices)

            async def _one_choice(choice_index):
                """Each choice gets its own seed and stats, matching how the llama-server path
                drains its own n."""
                # Cleared per choice so a cancelled choice does not inherit the previous token count.
                stats_holder.pop("stats", None)
                if choice_index in _produced:
                    full_text, stats_holder["stats"] = _produced[choice_index]
                else:
                    full_text = await _run_blocking_generation(
                        lambda: _drain_generate(choice_index = choice_index),
                        cancel_event,
                        name = "openai-chat-nonstream",
                    )
                if isinstance(full_text, GenStreamError):
                    backend.reset_generation_state(cancel_event)
                    _msg = _friendly_gen_stream_error(full_text)
                    api_monitor.fail(monitor_id, _msg)
                    _refused = _refused_parameter(full_text)
                    if _refused:
                        raise _reject(
                            400,
                            openai_error_body(
                                _msg,
                                status = 400,
                                code = "unsupported_parameter",
                                param = _refused,
                            ),
                        )
                    raise HTTPException(status_code = 500, detail = _msg)
                if full_text:
                    # The prefill alone is no call: an empty or cancelled reply stays empty.
                    full_text = _sf_call_prefix + full_text

                # Heal only visible text so tool markup inside reasoning is never promoted.
                _reasoning_text, _visible_text = _extract_responses_reasoning(
                    full_text,
                    parse_think_markers = _sf_parse_think,
                    reasoning_prefilled = (
                        _sf_resumes_thought if _sf_continue else _sf_reasoning_prefilled
                    ),
                    single_block = _sf_single_block,
                )
                # Promotes text-form calls; an opt-in single nudge retry handles unparseable tool markup.
                _msg = {"role": "assistant", "content": _visible_text}
                if _reasoning_text:
                    _msg["reasoning_content"] = _reasoning_text
                # A Stop aimed at another choice must not rewrite this finished choice's reason.
                _finish = (
                    "stop"
                    if cancel_event.is_set() and choice_index not in _produced
                    else _stats_finish_reason(stats_holder.get("stats"))
                )
                if _sf_heal:
                    # Truncation wins: a call open at the cut stays text and the reason stays 'length'.
                    if heal_openai_message(
                        _msg,
                        _sf_heal,
                        _sf_healing_tools,
                        allow_incomplete = _finish != "length",
                        native = _sf_native_tools,
                    ):
                        if _finish != "length":
                            _finish = "tool_calls"
                    elif not _sf_call_prefix and nudge_enabled(
                        payload.nudge_tool_calls,
                        response_format = _sf_response_format,
                    ):
                        _data = {
                            "choices": [
                                {"message": {"role": "assistant", "content": _visible_text}}
                            ]
                        }
                        if nudge_should_retry(_data, _sf_heal, _sf_healing_tools):
                            # A failed retry must not 500; keep the first response. Popped, not read, so a
                            # retry that raises before publishing cannot double the completion count.
                            _first_stats = stats_holder.pop("stats", None)
                            try:
                                # Mark the owning turn before the correction is appended,
                                # or the reverse scan attaches the picture to it (#10092).
                                # The fitted prompt: the retry extends it and is not refitted.
                                _nudge_fitted = _sf_fit_request()[0]
                                _nudge_base = _nudge_fitted["messages"]
                                # A picture the fit dropped with its turn is not marked again.
                                _nudge_image = (
                                    _sf_renders_image and _nudge_fitted.get("image") is image
                                )
                                if _nudge_image or _video_clips:
                                    from core.inference.chat_template_helpers import (
                                        messages_with_attached_image as _nudge_attach,
                                    )
                                    _nudge_base = _nudge_attach(
                                        _nudge_base,
                                        image = _nudge_image,
                                        video = len(_video_clips),
                                    )
                                retry_messages = [
                                    *_nudge_base,
                                    *nudge_messages(_data, _sf_heal),
                                ]
                                retry_text = await _run_blocking_generation(
                                    lambda: _drain_generate(
                                        retry_messages, choice_index = choice_index
                                    ),
                                    cancel_event,
                                    name = "openai-chat-nudge-nonstream",
                                )
                                # Re-split reasoning on retry so visible text heals into a call; a nudge is not a continuation.
                                _retry_reasoning, _retry_visible = _extract_responses_reasoning(
                                    retry_text,
                                    parse_think_markers = _sf_parse_think,
                                    reasoning_prefilled = _sf_reasoning_prefilled,
                                )
                                retry_msg = {"role": "assistant", "content": _retry_visible}
                                if _retry_reasoning:
                                    retry_msg["reasoning_content"] = _retry_reasoning
                                # The winning attempt's prompt is reported; completions of both are summed.
                                _retry_finish = _stats_finish_reason(stats_holder.get("stats"))
                                if heal_openai_message(
                                    retry_msg,
                                    _sf_heal,
                                    _sf_healing_tools,
                                    allow_incomplete = _retry_finish != "length",
                                    native = _sf_native_tools,
                                ):
                                    _visible_text, _msg, _finish = (
                                        _retry_visible,
                                        retry_msg,
                                        "length" if _retry_finish == "length" else "tool_calls",
                                    )
                                    stats_holder["stats"] = _summed_tool_loop_stats(
                                        _first_stats, stats_holder.get("stats")
                                    )
                                else:
                                    # Retry produced no healable call -> first response wins.
                                    stats_holder["stats"] = _summed_tool_loop_stats(
                                        stats_holder.get("stats"), _first_stats
                                    )
                            except Exception as retry_exc:
                                logger.debug(
                                    "Nudge retry failed; keeping first response: %s", retry_exc
                                )
                                stats_holder["stats"] = _summed_tool_loop_stats(
                                    stats_holder.get("stats"), _first_stats
                                )
                    # parallel_tool_calls=false: cap to one call (GGUF parity).
                    if payload.parallel_tool_calls is False:
                        _tcs = _msg.get("tool_calls")
                        if isinstance(_tcs, list) and len(_tcs) > 1:
                            _msg["tool_calls"] = _tcs[:1]
                return _msg, _finish, stats_holder.get("stats")

            from core.inference.llama_server_args import PARALLEL_DEFAULT

            _width = getattr(backend, "effective_parallel_slots", PARALLEL_DEFAULT)
            if _n > 1 and _width > 1 and payload.use_adapter is None and not cancel_event.is_set():
                for _start in range(0, _n, _width):
                    if cancel_event.is_set():
                        break
                    if not await _produce_choices(range(_start, min(_start + _width, _n))):
                        break

            for _idx in range(_n):
                if _idx and cancel_event.is_set() and _idx not in _produced:
                    continue
                _msg, _finish, _choice_stats = await _one_choice(_idx)
                _choices.append(
                    CompletionChoice(
                        index = _idx,
                        message = CompletionMessage(
                            content = _msg["content"],
                            reasoning_content = _msg.get("reasoning_content"),
                            tool_calls = _msg.get("tool_calls"),
                        ),
                        finish_reason = _finish,
                    )
                )
                _monitor_replies.append(_msg)
                if _choice_stats:
                    _last_stats = _choice_stats
                    _choice_usage = _choice_stats.get("usage") or {}
                    # Prompt shared across n choices: count its tokens once.
                    if _choice_usage.get("prompt_tokens"):
                        _prompt_tokens = _choice_usage["prompt_tokens"]
                        # Details come from the same choice as prompt_tokens, else cached can exceed prompt.
                        _prompt_details = _choice_usage.get("prompt_tokens_details")
                    _sum_completion += _choice_usage.get("completion_tokens") or 0
            _mark_cancelled_json_response_failed(request, cancel_event)
            _msg, _finish = _monitor_replies[-1], _choices[-1].finish_reason

            # Built once, so what the monitor records is this same object and cannot disagree with the body.
            _usage = CompletionUsage(
                prompt_tokens = _prompt_tokens,
                completion_tokens = _sum_completion,
                total_tokens = _prompt_tokens + _sum_completion,
                prompt_tokens_details = _prompt_tokens_details(_prompt_details),
            )
            response = ChatCompletion(
                id = completion_id,
                created = created,
                model = model_name,
                choices = _choices,
                usage = _usage,
            )

            def _reply_text(msg, finish):
                _text = msg.get("content") or ""
                if finish != "tool_calls":
                    return _text
                _calls_text = "; ".join(
                    f"{(tc.get('function') or {}).get('name', '')}"
                    f"({(tc.get('function') or {}).get('arguments', '')})"
                    for tc in msg.get("tool_calls") or []
                )
                return _text + (f"[tool_calls] {_calls_text}" if _calls_text else "")

            if len(_choices) > 1:
                # Label every choice as llama-server does so the last one does not hide the rest; number by each choice index since cancelled turns skip unproduced ones
                _monitor_reply = "\n\n".join(
                    f"Choice {_choice.index + 1}:\n{_reply_text(_reply, _choice.finish_reason)}"
                    for _reply, _choice in zip(_monitor_replies, _choices)
                )
            else:
                _monitor_reply = _reply_text(_msg, _finish)
            api_monitor.set_reply(monitor_id, _monitor_reply)
            if len(_choices) <= 1:
                # Suppressed for n > 1: choices can end differently.
                api_monitor.set_perf(monitor_id, stop_reason = _finish)
            if _last_stats:
                _monitor_usage(
                    monitor_id,
                    _usage.model_dump(),
                    # Omitted for n > 1: timings describe only the last choice.
                    timings = _last_stats.get("timings") if len(_choices) <= 1 else None,
                )
            api_monitor.finish(monitor_id)
            return _model_json_response_with_context_truncation(
                response, _sf_context_truncation_holder["value"]
            )

        except asyncio.CancelledError:
            cancel_event.set()
            backend.reset_generation_state(cancel_event)
            api_monitor.finish(monitor_id, "cancelled")
            raise
        except HTTPException:
            raise
        except GenStreamErrorRaised as exc:
            # Compare-mode adapter failure: honor the public flag and the refused parameter so a contract refusal stays a client error
            backend.reset_generation_state(cancel_event)
            _msg = _friendly_gen_stream_error(exc)
            api_monitor.fail(monitor_id, _msg)
            _refused = _refused_parameter(exc)
            if _refused:
                raise _reject(
                    400,
                    openai_error_body(
                        _msg, status = 400, code = "unsupported_parameter", param = _refused
                    ),
                )
            raise HTTPException(status_code = 500, detail = _msg)
        except context_refusal.ContextBudgetExceeded as e:
            backend.reset_generation_state(cancel_event)
            api_monitor.fail(monitor_id, _friendly_error(e))
            raise _context_budget_http_error(e)
        except Exception as e:
            backend.reset_generation_state(cancel_event)
            logger.error(f"Error during OpenAI completion: {e}", exc_info = True)
            api_monitor.fail(monitor_id, _friendly_error(e))
            from core.inference.engine_transport import EngineHTTPError

            if isinstance(e, EngineHTTPError):
                raise _openai_passthrough_error(e.status_code, e.body)
            raise HTTPException(status_code = 500, detail = safe_error_detail(e))
        finally:
            # Nested under the except arms too: reset_generation_state() can throw, and a leaked entry 409s swaps.
            _tracker.__exit__(None, None, None)
