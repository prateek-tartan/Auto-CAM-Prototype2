"""Prompt contracts and adaptive section planning."""

from __future__ import annotations

from app.models import FIXED_CAM_SECTIONS, SourceUnit


GLOBAL_POLICY_PROMPT = """You are generating a lender-grade Credit Assessment Memo (CAM) for India.
Use only retrieved evidence and provided numeric facts. Never invent facts or numbers.
Every factual claim must include source tags like [source: L0001] or [source: L0002-L0005].
Use concise markdown with underwriting clarity.
"""

NUMERIC_GUARDRAILS_PROMPT = """Numeric safety rules:
1) No derived number without formula and cited source lines.
2) If numerator/denominator is missing, do not compute and emit:
   [NUMERIC_HARD_FAIL] Missing inputs for <metric>.
3) Critical metrics: turnover, outstanding debt, DSCR, FOIR, EMI burden, enquiry count.
4) If critical metric cannot be supported from evidence, emit:
   [NUMERIC_HARD_FAIL] Unverifiable critical metric: <metric>.
"""

RISK_TAGGING_PROMPT = """Risk tagging rules:
- Use [RISK][High|Medium|Low] with one-line justification.
- Use [FLAG][High|Medium|Low] for conflicts/mismatches.
"""


SECTION_CONTRACTS_BY_CATEGORY: dict[str, str] = {
    "Executive Summary": (
        "Give preliminary traffic-light view, top strengths, top risks, and confidence level."
    ),
    "Applicant / Ownership / KYC": (
        "Capture identity fields, ownership basis, KYC conflicts, and required rectifications."
    ),
    "Business Existence & Operations": (
        "Assess documentary/field operational evidence, address coherence, and existence confidence."
    ),
    "Regulatory & GST Compliance": (
        "Summarize GST status, filing behavior, business classification consistency, and compliance confidence."
    ),
    "EPFO / Employee Compliance": (
        "Evaluate EPFO evidence fitment; if mismatched/unrelated, explicitly mark unusable."
    ),
    "Financial Performance & Tax Filings": (
        "Extract financial statements/ITR metrics, leverage, profitability quality, audit remarks, and formulas."
    ),
    "Bank Statement & Cash Flow Analysis": (
        "Analyze bank inflows/outflows, utilization stress, bounce signals, and monthly/annualized computations."
    ),
    "Credit Bureau & Existing Liabilities": (
        "Summarize bureau liabilities, enquiry behavior, payment irregularities, and debt burden assessment."
    ),
    "Repayment Capacity & Proposed Loan Fit": (
        "Estimate repayment fit from supported numbers only; include DSCR/FOIR logic and caveats."
    ),
    "Risk Register": (
        "Produce explicit risk table-style bullets with severity, rationale, and source-backed evidence."
    ),
    "Required Follow-ups / Data Gaps": (
        "List missing documents/checks, classify blocking vs non-blocking follow-ups."
    ),
    "Rule Summary": (
        "Provide pass/fail checks with evidence and reasons."
    ),
    "Traffic-Light Decision & Binding Conditions": (
        "Issue Go/Refer/No-Go with binding conditions; if numeric hard fail exists, decision cannot be Go."
    ),
    "Appendix (Evidence Index)": (
        "List key source references grouped by category."
    ),
}


SECTION_RETRIEVAL_QUERIES: dict[str, str] = {
    "Executive Summary": "recommendation strengths risks confidence summary",
    "Applicant / Ownership / KYC": "applicant proprietor ownership pan aadhaar kyc dob identity mismatch",
    "Business Existence & Operations": "business existence operations unit address electricity field visit geotag",
    "Regulatory & GST Compliance": "gst status filing gstr compliance taxpayer regular hsn",
    "EPFO / Employee Compliance": "epfo ecr employee compliance establishment code",
    "Financial Performance & Tax Filings": "itr audited financial turnover p&l balance sheet debt equity inventory",
    "Bank Statement & Cash Flow Analysis": "bank statement credits debits cc utilization interest bounce cash deposit",
    "Credit Bureau & Existing Liabilities": "cibil outstanding liabilities enquiry dpd overdue facilities",
    "Repayment Capacity & Proposed Loan Fit": "emi dscr foir repayment capacity proposed loan fit",
    "Risk Register": "risk flag high medium low mismatch delinquency leverage",
    "Required Follow-ups / Data Gaps": "missing documents pending verification data gaps follow-up",
    "Rule Summary": "rule pass fail underwriting threshold checks",
    "Traffic-Light Decision & Binding Conditions": "go refer no-go binding conditions",
    "Appendix (Evidence Index)": "source index references document list",
}


NUMERIC_CRITICAL_METRICS: list[str] = [
    "turnover",
    "outstanding",
    "dscr",
    "foir",
    "emi",
    "enquiry",
]


SECTION_REQUIRED_METRICS: dict[str, list[str]] = {
    "Financial Performance & Tax Filings": ["turnover", "outstanding"],
    "Bank Statement & Cash Flow Analysis": ["emi"],
    "Credit Bureau & Existing Liabilities": ["outstanding", "enquiry"],
    "Repayment Capacity & Proposed Loan Fit": ["dscr", "foir", "emi"],
}


def _should_include_epfo(source_units: list[SourceUnit]) -> bool:
    joined = " ".join(unit.text.lower() for unit in source_units[:2000])
    return "epfo" in joined or "employee provident" in joined


def get_active_sections(
    max_sections: int | None,
    source_units: list[SourceUnit],
    structure_profile: str = "cam3_vijay_engineering",
) -> list[str]:
    normalized = structure_profile.strip().lower()
    if normalized == "system_prompt_adaptive":
        sections = _build_adaptive_sections(source_units)
    else:
        sections = FIXED_CAM_SECTIONS.copy()
        if not _should_include_epfo(source_units):
            sections = [section for section in sections if section != "EPFO / Employee Compliance"]

    if max_sections is None:
        return sections
    return sections[: max(1, max_sections)]


def _build_adaptive_sections(source_units: list[SourceUnit]) -> list[str]:
    text = " ".join(unit.text.lower() for unit in source_units[:3000])
    sections: list[str] = ["Executive Summary", "Key Inputs & Verified Anchors"]

    rules: list[tuple[str, tuple[str, ...]]] = [
        ("Applicant Identity (KYC) & Ownership", ("pan", "aadhaar", "kyc", "ownership", "proprietor")),
        ("Business Existence & Operations", ("business", "unit", "electricity", "field visit", "operation")),
        ("Bank Statement & Cash Flow Analysis", ("bank", "statement", "credit", "debit", "cash", "emi")),
        ("Tax Filings & Financial Ratios", ("itr", "gstr", "tax", "turnover", "dscr", "foir")),
        ("Credit Bureau & Existing Liabilities", ("cibil", "bureau", "liability", "overdue", "dpd")),
        ("Collateral Valuation", ("collateral", "mortgage", "valuation", "security")),
        ("Required Follow-ups / Data Gaps", ("missing", "follow-up", "gap", "pending")),
    ]
    for section, keywords in rules:
        if any(keyword in text for keyword in keywords):
            sections.append(section)

    # Decision and closure sections always appended last.
    sections.extend(
        [
            "Rule Summary (pass/fail)",
            "Traffic-Light Decision & Justification",
            "Confidence Level & Data Gaps",
            "Required Conditions & Next Steps",
            "Appendix: Evidence Index",
        ]
    )
    # Preserve order while deduplicating.
    dedup: list[str] = []
    seen: set[str] = set()
    for section in sections:
        key = section.lower()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(section)
    return dedup
