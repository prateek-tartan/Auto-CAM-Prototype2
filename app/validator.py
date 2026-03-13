"""Validation checks for assembled CAM sections."""

from __future__ import annotations

import re

from app.models import FIXED_CAM_SECTIONS, SectionDraft, SectionValidationReport

CITATION_RE = re.compile(r"\[source:\s*L\d{4}(?:-L\d{4})?\]", re.IGNORECASE)


def validate_section_drafts(
    section_drafts: list[SectionDraft],
    expected_sections: list[str] | None = None,
) -> tuple[list[str], list[SectionValidationReport]]:
    warnings: list[str] = []
    reports: list[SectionValidationReport] = []
    by_section = {draft.section: draft for draft in section_drafts}
    section_order = expected_sections or FIXED_CAM_SECTIONS
    for section in section_order:
        if section not in by_section:
            warnings.append(f"Missing required section: {section}")
            reports.append(
                SectionValidationReport(
                    section=section,
                    passed=False,
                    warnings=[f"Missing required section: {section}"],
                    critical_failures=[],
                )
            )
            continue
        draft = by_section[section]
        section_warnings: list[str] = []
        if not CITATION_RE.search(draft.markdown):
            issue = f"No citation found in section: {section}"
            warnings.append(issue)
            section_warnings.append(issue)
        if draft.failed:
            issue = f"Section failed generation: {section} ({draft.failure_reason})"
            warnings.append(issue)
            section_warnings.append(issue)

        reports.append(
            SectionValidationReport(
                section=section,
                passed=not section_warnings and not draft.failed,
                warnings=section_warnings,
                critical_failures=draft.critical_failures,
            )
        )
    return warnings, reports
