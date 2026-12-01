"""Contracts for the Hugging Face token validation indicator."""

import re
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
GENERAL_TAB = REPO / "studio/frontend/src/features/settings/tabs/general-tab.tsx"
VALIDATION_HOOK = REPO / "studio/frontend/src/hooks/use-hf-token-validation.ts"
HF_TOKEN_SHAPE = REPO / "studio/frontend/src/lib/hf-token-shape.ts"
TOKEN_INDICATOR = REPO / "studio/frontend/src/features/hub/components/hf-token-indicator.tsx"
EN_LOCALE = REPO / "studio/frontend/src/i18n/locales/en.ts"
RUN_PREVIEW = REPO / "studio/frontend/src/features/studio/wizard/run-preview-card.tsx"
TRAINING_READINESS = REPO / "studio/frontend/src/features/training/hooks/use-training-readiness.ts"
START_TRAINING_CTA = REPO / "studio/frontend/src/features/studio/wizard/start-training-cta.tsx"
TRAINING_CONFIG_STORE = (
    REPO / "studio/frontend/src/features/training/stores/training-config-store.ts"
)
STUDIO_NAVIGATION = REPO / "studio/frontend/src/features/studio/use-studio-navigation.ts"
TRAIN_SUBNAV = REPO / "studio/frontend/src/features/studio/studio-navigation.tsx"
TRAINING_ACTIONS = REPO / "studio/frontend/src/features/training/hooks/use-training-actions.ts"
FRESH_TRAINING_START = (
    REPO / "studio/frontend/src/features/training/lib/start-fresh-training-run.ts"
)
TRAINING_START_INPUTS = REPO / "studio/frontend/src/features/training/lib/training-start-inputs.ts"
RESUME_TRAINING_START = REPO / "studio/frontend/src/features/training/lib/resume-training-run.ts"
TRAINING_RUNTIME_STORE = (
    REPO / "studio/frontend/src/features/training/stores/training-runtime-store.ts"
)
TRAINING_RUNTIME_LIFECYCLE = (
    REPO / "studio/frontend/src/features/training/hooks/use-training-runtime-lifecycle.ts"
)
TRAINING_START_RUNTIME = (
    REPO / "studio/frontend/src/features/training/lib/training-start-runtime.ts"
)
CONFIRM_TOKEN = REPO / "studio/frontend/src/features/hf-auth/confirm-token.ts"
TRAIN_API = REPO / "studio/frontend/src/features/training/api/train-api.ts"


def test_success_tick_requires_the_current_token_to_be_validated():
    source = GENERAL_TAB.read_text(encoding = "utf-8")

    assert "tokenIsCurrent && tokenValidation.isValid === true" in source
    assert 'tokenValidated ? "pr-14" : "pr-8"' in source
    assert "{tokenValidated ? (" in source
    assert 'aria-label={t("settings.general.tokenValidated")}' in source
    assert 'aria-label={t("settings.general.tokenSaved")}' not in source


def test_validation_result_must_belong_to_the_current_normalized_token():
    source = VALIDATION_HOOK.read_text(encoding = "utf-8")

    assert "const normalizedToken = token.trim()" in source
    assert "useDebouncedValue(normalizedToken, 500)" in source
    assert 'normalizedToken && !normalizedToken.startsWith("hf_")' in source
    assert 'error: "Token must start with hf_."' in source
    assert "if (!isCompleteHfTokenShape(normalizedToken)) return INITIAL" in source
    shape = re.search(
        r"const COMPLETE_HF_TOKEN = /(.+)/;", HF_TOKEN_SHAPE.read_text(encoding = "utf-8")
    )
    assert shape is not None
    complete = re.compile(shape.group(1))
    assert complete.fullmatch("hf_" + "a" * 34)
    assert complete.fullmatch("hf_oauth_" + "a" * 30)
    assert not complete.fullmatch("hf_oauth_" + "a" * 29)
    assert not complete.fullmatch("hf_" + "a" * 33)
    assert not complete.fullmatch("hf_" + "a" * 34 + "-")
    assert "if (completed.token !== normalizedToken)" in source
    assert "if (completed.token !== debouncedToken)" not in source


def test_anonymous_token_decision_does_not_erase_a_replacement_token():
    source = CONFIRM_TOKEN.read_text(encoding = "utf-8")
    anonymous = source.split('if (decision === "anonymous")', 1)[1].split(
        'if (decision === "replace")', 1
    )[0]

    assert "const tokenStore = useHfTokenStore.getState()" in anonymous
    assert "if (tokenStore.token === normalized)" in anonymous
    assert "tokenStore.clearToken()" in anonymous
