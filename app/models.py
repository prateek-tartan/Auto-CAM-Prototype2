"""Shared internal models for CAM generation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


FIXED_CAM_SECTIONS: list[str] = [
    "Executive Summary",
    "Applicant / Ownership / KYC",
    "Business Existence & Operations",
    "Regulatory & GST Compliance",
    "EPFO / Employee Compliance",
    "Financial Performance & Tax Filings",
    "Bank Statement & Cash Flow Analysis",
    "Credit Bureau & Existing Liabilities",
    "Repayment Capacity & Proposed Loan Fit",
    "Risk Register",
    "Required Follow-ups / Data Gaps",
    "Rule Summary",
    "Traffic-Light Decision & Binding Conditions",
    "Appendix (Evidence Index)",
]


@dataclass(frozen=True)
class SourceUnit:
    unit_id: str
    text: str
    page_or_block_index: int
    doc_section_hint: str | None
    char_span: tuple[int, int]
    line_ref: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    token_estimate: int
    source_refs: list[str]
    section_hints: list[str] = field(default_factory=list)
    contains_table_like: bool = False
    numeric_density: float = 0.0
    entities: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class SectionEvidence:
    section: str
    query: str
    chunks: list[Chunk]


@dataclass(frozen=True)
class SectionDraft:
    section: str
    markdown: str
    source_refs: list[str]
    retries: int = 0
    failed: bool = False
    failure_reason: str | None = None
    numeric_validation_status: str = "unknown"
    critical_failures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class NumericFact:
    metric_name: str
    value: str
    unit: str
    source_refs: list[str]
    confidence: str
    derivation: str | None = None


@dataclass(frozen=True)
class SectionValidationReport:
    section: str
    passed: bool
    warnings: list[str]
    critical_failures: list[str]


@dataclass(frozen=True)
class NumericValidationReport:
    section: str
    passed: bool
    critical_failures: list[str]
    supported_metrics: list[str]


@dataclass(frozen=True)
class ReconciliationReport:
    warnings: list[str]
    unresolved_critical_conflicts: list[str]


@dataclass
class CAMAssemblyReport:
    markdown: str
    chunk_count: int
    sections_completed: int
    total_sections: int
    total_model_calls: int
    retrieval_hits: int
    warnings: list[str] = field(default_factory=list)
    sections_failed: int = 0
    critical_numeric_failures: int = 0
    decision_eligible: bool = True
    retrieval_mode: str = "lexical"
    avg_candidate_score: float = 0.0
    numeric_evidence_coverage: float = 0.0
    lexical_candidates: int = 0
    semantic_candidates: int = 0
    reranked_candidates: int = 0
