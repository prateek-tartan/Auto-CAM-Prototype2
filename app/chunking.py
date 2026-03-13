"""Adaptive chunking utilities with structure-aware metadata."""

from __future__ import annotations

import re

from app.models import Chunk, SourceUnit
from app.tokenizer import estimate_tokens

PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
GSTIN_RE = re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b")
DATE_RE = re.compile(r"\b(?:[0-3]?[0-9][/-][01]?[0-9][/-][0-9]{2,4}|[A-Za-z]{3,9}\s+[0-9]{1,2},\s*[0-9]{4})\b")
AMOUNT_RE = re.compile(r"(?:₹|Rs\.?|INR)\s?[0-9][0-9,]*(?:\.[0-9]+)?", re.IGNORECASE)
HEADING_RE = re.compile(r"^[A-Z][A-Za-z0-9&/() ,.-]{3,}$")


def _extract_entities(text: str) -> dict[str, list[str]]:
    entities = {
        "pan": sorted(set(PAN_RE.findall(text))),
        "gstin": sorted(set(GSTIN_RE.findall(text))),
        "date_like": sorted(set(DATE_RE.findall(text))),
        "amount_like": sorted(set(AMOUNT_RE.findall(text))),
    }
    return {key: value for key, value in entities.items() if value}


def _numeric_density(text: str) -> float:
    if not text:
        return 0.0
    numeric = sum(1 for ch in text if ch.isdigit())
    return numeric / len(text)


def _is_table_like_line(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    separators = stripped.count("|") + stripped.count("\t")
    has_many_numbers = len(re.findall(r"\d", stripped)) >= 6
    return separators >= 2 or has_many_numbers


def _derive_section_hints(buffer: list[SourceUnit]) -> list[str]:
    hints: list[str] = []
    seen: set[str] = set()
    for unit in buffer:
        hint = (unit.doc_section_hint or "").strip()
        if hint and hint.lower() not in seen:
            hints.append(hint)
            seen.add(hint.lower())
    return hints


def chunk_source_units(
    source_units: list[SourceUnit],
    max_chunk_tokens: int,
    overlap_units: int,
    dense_chunk_reduction_factor: float,
    max_chunks: int,
) -> list[Chunk]:
    if not source_units:
        return []

    chunks: list[Chunk] = []
    start = 0
    chunk_id = 1
    total_units = len(source_units)
    safe_overlap = max(0, overlap_units)

    while start < total_units and len(chunks) < max_chunks:
        buffer: list[SourceUnit] = []
        buffer_tokens = 0
        idx = start
        rolling_text = ""
        table_like_rows = 0
        while idx < total_units:
            unit = source_units[idx]
            unit_tokens = estimate_tokens(unit.text)
            rolling_text = f"{rolling_text}\n{unit.text}".strip()
            density = _numeric_density(rolling_text)
            current_limit = max_chunk_tokens
            if density >= 0.15:
                current_limit = max(120, int(max_chunk_tokens * dense_chunk_reduction_factor))

            if buffer and buffer_tokens + unit_tokens > current_limit:
                # Prefer ending at heading boundary if currently healthy sized.
                if HEADING_RE.match(unit.text.strip()) and buffer_tokens >= int(current_limit * 0.6):
                    break
                break

            buffer.append(unit)
            buffer_tokens += unit_tokens
            if _is_table_like_line(unit.text):
                table_like_rows += 1
            idx += 1

            if buffer_tokens >= current_limit:
                break

        if not buffer:
            buffer = [source_units[start]]
            idx = start + 1
            buffer_tokens = estimate_tokens(buffer[0].text)

        text = "\n".join(item.text for item in buffer).strip()
        refs = [item.line_ref for item in buffer]
        section_hints = _derive_section_hints(buffer)
        entities = _extract_entities(text)
        contains_table_like = table_like_rows > 0
        chunks.append(
            Chunk(
                chunk_id=f"C{chunk_id:04d}",
                text=text,
                token_estimate=buffer_tokens,
                source_refs=refs,
                section_hints=section_hints,
                contains_table_like=contains_table_like,
                numeric_density=_numeric_density(text),
                entities=entities,
            )
        )
        chunk_id += 1
        next_start = idx - safe_overlap
        start = max(start + 1, next_start)

    return chunks
