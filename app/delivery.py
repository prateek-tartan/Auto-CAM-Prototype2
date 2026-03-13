"""Output persistence and callback delivery helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import re

import requests

from app.config import settings

logger = logging.getLogger(__name__)


class CallbackDeliveryError(RuntimeError):
    """Raised when webhook delivery fails."""


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem or "CAM"
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return sanitized or "CAM"


def save_markdown_output(markdown: str, source_filename: str) -> Path:
    """Persist markdown to outputs folder and return saved path."""
    output_dir = Path(settings.outputs_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Naming strategy: <sanitized_input_stem>_<UTC timestamp>.md
    filename = f"{_safe_stem(source_filename)}_{timestamp}.md"
    path = output_dir / filename
    path.write_text(markdown, encoding="utf-8")
    logger.info("delivery_saved path=%s source_filename=%s", path, source_filename)
    _prune_old_markdowns(output_dir=output_dir, keep_recent=max(0, settings.outputs_keep_recent_md))
    return path


def _prune_old_markdowns(output_dir: Path, keep_recent: int) -> None:
    if keep_recent <= 0:
        return
    markdown_files = sorted(
        output_dir.glob("*.md"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    stale = markdown_files[keep_recent:]
    for file_path in stale:
        try:
            file_path.unlink()
            logger.info("delivery_pruned_old_markdown path=%s", file_path)
        except FileNotFoundError:
            continue


def post_callback_delivery(callback_url: str, markdown: str, saved_path: Path) -> None:
    """POST CAM payload to callback URL."""
    payload = {
        "filename": saved_path.name,
        "saved_path": str(saved_path),
        "content_type": "text/markdown",
        "content": markdown,
    }
    try:
        logger.info("delivery_callback_start callback_url=%s saved_path=%s", callback_url, saved_path)
        response = requests.post(
            callback_url,
            json=payload,
            timeout=settings.webhook_timeout_seconds,
        )
        response.raise_for_status()
        logger.info("delivery_callback_success callback_url=%s status_code=%s", callback_url, response.status_code)
    except requests.RequestException as exc:
        logger.warning("delivery_callback_error callback_url=%s error=%s", callback_url, exc)
        raise CallbackDeliveryError(f"Webhook delivery failed: {exc}") from exc
