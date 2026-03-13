from __future__ import annotations

from app.prompts.final_verifier import (
    build_final_verifier_prompt,
    parse_final_verifier_output,
)


def test_build_final_verifier_prompt_contains_markdown() -> None:
    prompt = build_final_verifier_prompt("## Executive Summary\n- Test")
    assert "CAM_MARKDOWN_START" in prompt
    assert "## Executive Summary" in prompt
    assert "CAM_MARKDOWN_END" in prompt


def test_parse_final_verifier_output_pass() -> None:
    text = """STATUS: PASS
BLOCKING_ERRORS:
- None
SECTIONS_TO_REWRITE:
- None
NOTES:
- Looks consistent.
"""
    result = parse_final_verifier_output(text)
    assert result.status == "PASS"
    assert result.blocking_errors == []
    assert result.sections_to_rewrite == []
    assert result.notes == ["Looks consistent."]


def test_parse_final_verifier_output_fail() -> None:
    text = """STATUS: FAIL
BLOCKING_ERRORS:
- Unsupported DSCR formula
- Missing [source: Lxxxx] in Rule Summary
SECTIONS_TO_REWRITE:
- Repayment Capacity & Proposed Loan Fit
- Rule Summary
NOTES:
- High risk of numeric hallucination.
"""
    result = parse_final_verifier_output(text)
    assert result.status == "FAIL"
    assert len(result.blocking_errors) == 2
    assert len(result.sections_to_rewrite) == 2
