from __future__ import annotations

from io import BytesIO

from docx import Document

from app.parser import (
    DocxParseError,
    build_traceable_source_text,
    extract_docx_source_units,
    extract_docx_text,
    source_units_to_traceable_text,
)


def _build_docx_bytes(lines: list[str]) -> bytes:
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_extract_docx_text() -> None:
    payload = _build_docx_bytes(["Borrower: ABC Pvt Ltd", "Facility: Term Loan"])
    text = extract_docx_text(payload)
    assert text == "Borrower: ABC Pvt Ltd\nFacility: Term Loan"


def test_extract_docx_text_raises_for_empty_content() -> None:
    try:
        extract_docx_text(b"")
    except DocxParseError as exc:
        assert str(exc) == "Uploaded file is empty."
    else:  # pragma: no cover
        raise AssertionError("Expected DocxParseError for empty content.")


def test_build_traceable_source_text() -> None:
    numbered = build_traceable_source_text("A\n\nB")
    assert numbered == "L0001: A\nL0002: B"


def test_extract_docx_source_units() -> None:
    payload = _build_docx_bytes(["PAN: AAAPL1234C", "Turnover: 1000000"])
    units = extract_docx_source_units(payload)
    assert len(units) == 2
    assert units[0].line_ref == "L0001"
    assert units[0].unit_id == "U000001"
    assert "PAN: AAAPL1234C" in units[0].text


def test_source_units_to_traceable_text() -> None:
    payload = _build_docx_bytes(["A", "B"])
    units = extract_docx_source_units(payload)
    text = source_units_to_traceable_text(units)
    assert text == "L0001: A\nL0002: B"
