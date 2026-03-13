"""Deterministic CAM assembly."""

from __future__ import annotations

from app.models import FIXED_CAM_SECTIONS, ReconciliationReport, SectionDraft


def assemble_cam_markdown(
    section_drafts: list[SectionDraft],
    validation_warnings: list[str],
    reconciliation_report: ReconciliationReport,
    decision_eligible: bool,
    critical_numeric_failures: int,
    section_order: list[str] | None = None,
) -> str:
    section_map = {draft.section: draft for draft in section_drafts}
    ordered_sections = section_order or FIXED_CAM_SECTIONS
    parts: list[str] = []

    for section in ordered_sections:
        parts.append(f"## {section}")
        draft = section_map.get(section)
        if not draft:
            parts.append(
                "### Extracted / Observed Data\n"
                "- Not determinable from provided data. [source: L0001]\n\n"
                "### Reasoned Interpretation & Analysis\n"
                "- Insufficient evidence for this section.\n\n"
                "### Conclusion / Section Status\n"
                "- Needs follow-up."
            )
            continue
        if draft.numeric_validation_status == "failed":
            parts.append(
                f"{draft.markdown.strip()}\n\n"
                f"### Conclusion / Section Status\n"
                f"- [FLAG][High] FAILED_NUMERIC_VERIFICATION: {', '.join(draft.critical_failures) or 'unspecified'}"
            )
        else:
            parts.append(draft.markdown.strip() or "- Not determinable from provided data. [source: L0001]")

    parts.append("## Rule Summary (System Validation)")
    parts.append(f"- Sections with structural warnings: {len(validation_warnings)}")
    parts.append(f"- Critical numeric failures: {critical_numeric_failures}")
    if validation_warnings:
        for warning in validation_warnings:
            parts.append(f"- [FLAG][Medium] {warning}")
    if reconciliation_report.warnings:
        for warning in reconciliation_report.warnings:
            parts.append(f"- {warning}")

    parts.append("## Traffic-Light Decision & Binding Conditions")
    if decision_eligible:
        parts.append("- Preliminary Traffic-Light: **Refer** (final lender decision required).")
    else:
        parts.append("- Preliminary Traffic-Light: **Refer** (Go blocked due to numeric/consistency failures).")
    parts.append("- Binding conditions:")
    parts.append("- Resolve all [NUMERIC_HARD_FAIL] items with source-backed values and formulas.")
    parts.append("- Reconcile conflicting critical metrics across sections.")
    parts.append("- Refresh missing documents and rerun CAM.")

    parts.append("## Confidence & Data Gaps")
    if critical_numeric_failures > 0 or reconciliation_report.unresolved_critical_conflicts:
        parts.append("- Overall confidence: Low")
    elif validation_warnings:
        parts.append("- Overall confidence: Medium")
    else:
        parts.append("- Overall confidence: Medium-High")
    parts.append("- Blocking gaps and follow-ups are listed section-wise above.")

    parts.append("## Appendix (Evidence Index)")
    for section in ordered_sections:
        draft = section_map.get(section)
        refs = ", ".join(draft.source_refs) if draft and draft.source_refs else "No references"
        parts.append(f"- {section}: {refs}")

    return "\n\n".join(parts).strip() + "\n"
