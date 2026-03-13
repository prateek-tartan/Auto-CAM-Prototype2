"""Chat model factory."""

from __future__ import annotations

import logging
import os

from langchain_openai import ChatOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


def _create_openai_model() -> ChatOpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")
    logger.info(
        "llm_openai_config model=%s reasoning_effort=%s output_version=%s",
        settings.openai_model,
        "high",
        "responses/v1",
    )
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=0,
        timeout=300,
        reasoning={"effort": "high"},
        output_version="responses/v1",
    )
def create_chat_model() -> ChatOpenAI:
    """Create the OpenAI chat model instance."""
    return _create_openai_model()
