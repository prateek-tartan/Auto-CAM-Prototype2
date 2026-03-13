"""Cross-section consistency and contradiction checks."""

from __future__ import annotations

import re
from collections import defaultdict

from app.models import ReconciliationReport, SectionDraft

METRIC_CAPTURE = {
    "turnover": re.compile(r"\bturnover\b[^0-9₹]*(₹?\s?[0-9][0-9,]*(?:\.[0-9]+)?)", re.IGNORECASE),
    "outstanding": re.compile(r"\boutstanding\b[^0-9₹]*(₹?\s?[0-9][0-9,]*(?:\.[0-9]+)?)", re.IGNORECASE),
    "dscr": re.compile(r"\bdscr\b[^0-9]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    "foir": re.compile(r"\bfoir\b[^0-9]*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
}


def reconcile_sections(section_drafts: list[SectionDraft]) -> ReconciliationReport:
    values: dict[str, set[str]] = defaultdict(set)
    for draft in section_drafts:
        for metric, pattern in METRIC_CAPTURE.items():
            for match in pattern.finditer(draft.markdown):
                values[metric].add(match.group(1).replace(" ", ""))

    warnings: list[str] = []
    critical: list[str] = []
    for metric, metric_values in values.items():
        if len(metric_values) > 1:
            message = (
                f"[FLAG][High] Conflicting {metric} values across sections: "
                f"{sorted(metric_values)}. Use authoritative latest evidence and explain selection."
            )
            warnings.append(message)
            critical.append(metric)

    return ReconciliationReport(
        warnings=warnings,
        unresolved_critical_conflicts=critical,
    )

