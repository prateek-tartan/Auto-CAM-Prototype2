"""Token estimation helpers with provider tokenizer fallback."""

from __future__ import annotations

import logging
import math

from app.config import settings

logger = logging.getLogger(__name__)

_ENCODER = None
_ENCODER_INIT = False


def _get_encoder():
    global _ENCODER_INIT, _ENCODER
    if _ENCODER_INIT:
        return _ENCODER
    _ENCODER_INIT = True
    if settings.tokenizer_mode != "provider":
        return None
    try:
        import tiktoken

        _ENCODER = tiktoken.encoding_for_model(settings.openai_model)
        return _ENCODER
    except Exception as exc:  # pragma: no cover - optional runtime dependency path
        logger.warning("tokenizer_provider_unavailable fallback=heuristic error=%s", exc)
        return None


def estimate_tokens(text: str) -> int:
    encoder = _get_encoder()
    if encoder is not None:
        try:
            return max(1, len(encoder.encode(text)))
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("tokenizer_provider_failed fallback=heuristic error=%s", exc)
    return max(1, math.ceil(len(text) / 4))

