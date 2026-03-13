"""Response utilities."""

from __future__ import annotations

import io

from fastapi.responses import StreamingResponse


def markdown_download_response(markdown: str, filename: str) -> StreamingResponse:
    payload = io.BytesIO(markdown.encode("utf-8"))
    response = StreamingResponse(payload, media_type="text/markdown")
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response

