"""Section-aware retrieval query builder."""

from __future__ import annotations

from dataclasses import dataclass

from app.models import SourceUnit
from app.prompts.sections import SECTION_RETRIEVAL_QUERIES

NUMERIC_SECTION_TOKENS = {
    "Financial Performance & Tax Filings": ["turnover", "dscr", "foir", "outstanding"],
    "Bank Statement & Cash Flow Analysis": ["emi", "cash flow", "bounce", "credits", "debits"],
    "Credit Bureau & Existing Liabilities": ["cibil", "outstanding", "enquiry", "dpd"],
    "Repayment Capacity & Proposed Loan Fit": ["dscr", "foir", "emi", "capacity"],
}


@dataclass(frozen=True)
class SectionQuery:
    section: str
    query_text: str
    required_entity_hints: list[str]
    is_numeric_section: bool


def _collect_global_entities(source_units: list[SourceUnit], max_units: int = 1200) -> dict[str, set[str]]:
    pools: dict[str, set[str]] = {"pan": set(), "gst": set(), "fy": set(), "loan_amount": set()}
    for unit in source_units[:max_units]:
        text = unit.text.upper()
        for token in text.split():
            if len(token) == 10 and token[:5].isalpha() and token[5:9].isdigit():
                pools["pan"].add(token.strip(",.;:()"))
            if len(token) >= 15 and "GST" in text:
                pools["gst"].add(token.strip(",.;:()"))
            if token.startswith("FY"):
                pools["fy"].add(token.strip(",.;:()"))
        if "LOAN" in text and any(ch.isdigit() for ch in text):
            pools["loan_amount"].add("loan_amount_present")
    return pools


def build_section_query(
    section: str,
    source_units: list[SourceUnit],
) -> SectionQuery:
    base_query = SECTION_RETRIEVAL_QUERIES.get(section, section.lower())
    entities = _collect_global_entities(source_units)
    hints: list[str] = []
    for key in ("pan", "gst", "fy", "loan_amount"):
        values = sorted(entities[key])
        if values:
            hints.extend(values[:2])
    numeric_terms = NUMERIC_SECTION_TOKENS.get(section, [])
    query_parts = [base_query]
    if hints:
        query_parts.append(" ".join(hints))
    if numeric_terms:
        query_parts.append(" ".join(numeric_terms))
    return SectionQuery(
        section=section,
        query_text=" | ".join(query_parts),
        required_entity_hints=hints,
        is_numeric_section=bool(numeric_terms),
    )

