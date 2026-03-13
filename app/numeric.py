"""Deterministic numeric extraction and validation."""

from __future__ import annotations

import re
from collections import defaultdict

from app.models import Chunk, NumericFact, NumericValidationReport, SectionEvidence
from app.prompts.sections import NUMERIC_CRITICAL_METRICS, SECTION_REQUIRED_METRICS

MONEY_RE = re.compile(r"(?:₹|Rs\.?|INR)\s?[0-9][0-9,]*(?:\.[0-9]+)?", re.IGNORECASE)
PERCENT_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?%")
NUMBER_RE = re.compile(r"\b[0-9][0-9,]*(?:\.[0-9]+)?\b")

METRIC_ALIASES: dict[str, list[str]] = {
    "turnover": ["turnover", "sales", "revenue"],
    "outstanding": ["outstanding", "o/s", "os", "balance outstanding", "debt"],
    "dscr": ["dscr"],
    "foir": ["foir"],
    "emi": ["emi", "installment"],
    "enquiry": ["enquiry", "enquiries", "inquiry", "inquiries"],
}


def _infer_metric_from_context(text: str) -> str | None:
    lowered = text.lower()
    for metric, aliases in METRIC_ALIASES.items():
        if any(alias in lowered for alias in aliases):
            return metric
    return None


def extract_numeric_facts(chunks: list[Chunk]) -> list[NumericFact]:
    facts: list[NumericFact] = []
    for chunk in chunks:
        for line in chunk.text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            metric = _infer_metric_from_context(stripped)
            if not metric:
                continue
            matches: list[tuple[str, str]] = []
            matches += [(value, "money") for value in MONEY_RE.findall(stripped)]
            matches += [(value, "percent") for value in PERCENT_RE.findall(stripped)]
            if not matches:
                matches += [(value, "number") for value in NUMBER_RE.findall(stripped)]
            for value, unit in matches:
                facts.append(
                    NumericFact(
                        metric_name=metric,
                        value=value,
                        unit=unit,
                        source_refs=chunk.source_refs.copy(),
                        confidence="high",
                        derivation=None,
                    )
                )
    return facts


def build_numeric_registry(chunks: list[Chunk]) -> dict[str, list[NumericFact]]:
    registry: dict[str, list[NumericFact]] = defaultdict(list)
    for fact in extract_numeric_facts(chunks):
        registry[fact.metric_name].append(fact)
    return dict(registry)


def numeric_coverage_for_section(section: str, registry: dict[str, list[NumericFact]]) -> float:
    required = SECTION_REQUIRED_METRICS.get(section, [])
    if not required:
        return 1.0
    present = sum(1 for metric in required if registry.get(metric))
    return present / max(1, len(required))


def _has_formula(markdown: str) -> bool:
    lowered = markdown.lower()
    return "=" in markdown or "formula" in lowered or "method" in lowered or "≈" in markdown


def validate_numeric_claims(
    section: str,
    markdown: str,
    evidence: SectionEvidence,
    numeric_facts: list[NumericFact],
    numeric_strictness: str,
) -> NumericValidationReport:
    if numeric_strictness == "trust_input":
        # Lax mode: treat document numeric mentions as acceptable without strict support checks.
        supported = sorted({fact.metric_name for fact in numeric_facts})
        return NumericValidationReport(
            section=section,
            passed=True,
            critical_failures=[],
            supported_metrics=supported,
        )

    strict_mode = numeric_strictness == "hard_fail"
    required = SECTION_REQUIRED_METRICS.get(section, [])
    by_metric: dict[str, list[NumericFact]] = defaultdict(list)
    for fact in numeric_facts:
        by_metric[fact.metric_name].append(fact)

    critical_failures: list[str] = []
    supported_metrics: list[str] = []
    evidence_refs = {ref for chunk in evidence.chunks for ref in chunk.source_refs}

    for metric in required:
        facts = by_metric.get(metric, [])
        if not facts:
            critical_failures.append(f"Unverifiable critical metric: {metric}")
            continue
        supporting = [fact for fact in facts if set(fact.source_refs) & evidence_refs]
        if not supporting:
            critical_failures.append(f"Missing supporting source for critical metric: {metric}")
            continue
        supported_metrics.append(metric)

    lower_markdown = markdown.lower()
    for metric in NUMERIC_CRITICAL_METRICS:
        if metric in lower_markdown and metric not in supported_metrics and metric in required:
            critical_failures.append(f"Critical metric appears without support: {metric}")

    for metric in ("dscr", "foir", "emi"):
        if metric in lower_markdown and not _has_formula(markdown):
            critical_failures.append(f"Missing formula/method for derived metric: {metric}")

    passed = not critical_failures if strict_mode else True
    return NumericValidationReport(
        section=section,
        passed=passed,
        critical_failures=critical_failures,
        supported_metrics=supported_metrics,
    )
