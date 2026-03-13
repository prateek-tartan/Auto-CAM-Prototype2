"""LangSmith tracing helpers."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

logger = logging.getLogger(__name__)


def initialize_langsmith_tracing() -> None:
    """Initialize LangSmith client when tracing is enabled by env vars."""
    tracing_enabled = os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true"
    if not tracing_enabled:
        logger.info("langsmith_tracing_disabled")
        return

    try:
        from langsmith import Client

        client = Client()
        project = os.getenv("LANGSMITH_PROJECT", "<unset>")
        logger.info("langsmith_tracing_enabled project=%s client=%s", project, client.__class__.__name__)
    except Exception as exc:  # pragma: no cover - depends on runtime env
        logger.warning("langsmith_tracing_init_failed error=%s", exc)


def get_traceable_decorator(*, name: str, run_type: str = "chain") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Return LangSmith traceable decorator when available, else no-op."""
    try:
        from langsmith import traceable

        return traceable(name=name, run_type=run_type)
    except Exception:
        def _noop(func: Callable[..., Any]) -> Callable[..., Any]:
            return func

        return _noop
