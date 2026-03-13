from __future__ import annotations

from app.models import Chunk, SectionEvidence
from app.numeric import extract_numeric_facts, validate_numeric_claims


def test_numeric_trust_input_is_lax() -> None:
    chunks = [
        Chunk(
            chunk_id="C0001",
            text="L0001: DSCR 1.2 FOIR 48 EMI 24000 turnover INR 1200000",
            token_estimate=30,
            source_refs=["L0001"],
        )
    ]
    evidence = SectionEvidence(
        section="Repayment Capacity & Proposed Loan Fit",
        query="dscr foir emi",
        chunks=chunks,
    )
    facts = extract_numeric_facts(chunks)
    report = validate_numeric_claims(
        section="Repayment Capacity & Proposed Loan Fit",
        markdown="- DSCR 1.2 and FOIR 48 are acceptable.",
        evidence=evidence,
        numeric_facts=facts,
        numeric_strictness="trust_input",
    )
    assert report.passed is True
    assert report.critical_failures == []

