"""DOCX parsing and preprocessing helpers."""

from __future__ import annotations

import io
import re

from docx import Document

from app.models import SourceUnit


class DocxParseError(ValueError):
    """Raised when a DOCX file cannot be parsed into useful text."""


def extract_docx_text(content: bytes) -> str:
    """Extract plain text from a DOCX payload."""
    source_units = extract_docx_source_units(content)
    return "\n".join(unit.text.split(": ", 1)[1] for unit in source_units)


def extract_docx_source_units(content: bytes) -> list[SourceUnit]:
    """Extract normalized SourceUnit records from a DOCX payload."""
    if not content:
        raise DocxParseError("Uploaded file is empty.")

    try:
        document = Document(io.BytesIO(content))
    except Exception as exc:  # pragma: no cover - parser internals
        raise DocxParseError("Unable to read DOCX payload.") from exc

    paragraphs = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    if not paragraphs:
        raise DocxParseError("DOCX file contains no readable text.")
    source_units: list[SourceUnit] = []
    cursor = 0
    for index, paragraph in enumerate(paragraphs, start=1):
        text = re.sub(r"\s+", " ", paragraph).strip()
        if not text:
            continue
        line_ref = f"L{index:04d}"
        hint = _heuristic_section_hint(text)
        start = cursor
        end = start + len(text)
        source_units.append(
            SourceUnit(
                unit_id=f"U{index:06d}",
                text=f"{line_ref}: {text}",
                page_or_block_index=index,
                doc_section_hint=hint,
                char_span=(start, end),
                line_ref=line_ref,
            )
        )
        cursor = end + 1
    return source_units


def _heuristic_section_hint(text: str) -> str | None:
    lowered = text.lower()
    if any(keyword in lowered for keyword in ("pan", "aadhaar", "kyc", "gst", "udyam")):
        return "compliance"
    if any(keyword in lowered for keyword in ("loan", "facility", "emi", "tenor")):
        return "facility"
    if any(keyword in lowered for keyword in ("turnover", "revenue", "bank", "cash", "foir", "dscr")):
        return "financial"
    if any(keyword in lowered for keyword in ("collateral", "mortgage", "security", "property")):
        return "collateral"
    return None


def build_traceable_source_text(raw_text: str) -> str:
    """Number each source line so model output can reference exact evidence."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    numbered = [f"L{index:04d}: {line}" for index, line in enumerate(lines, start=1)]
    return "\n".join(numbered)


def source_units_to_traceable_text(source_units: list[SourceUnit]) -> str:
    return "\n".join(unit.text for unit in source_units)
