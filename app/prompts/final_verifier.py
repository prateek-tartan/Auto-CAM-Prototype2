"""Global final verifier prompt for CAM quality gate."""

from __future__ import annotations

from dataclasses import dataclass


FINAL_VERIFIER_SYSTEM_PROMPT = """You are the final CAM verifier.
Audit the provided CAM markdown for:
1) Section completeness and required micro-structure.
2) Citation traceability using [source: Lxxxx] tags.
3) Numeric integrity for critical metrics:
   - turnover, outstanding debt, DSCR, FOIR, EMI burden, enquiry count
4) Formula/method presence for derived metrics (DSCR/FOIR/EMI/ratios).
5) Cross-section metric consistency (no contradictory values unless explicitly reconciled).
6) Decision gate compliance:
   - If any critical numeric metric is unsupported, Go decision is not allowed.

Output format (strict):
STATUS: PASS|FAIL
BLOCKING_ERRORS:
- <error 1>
- <error 2>
SECTIONS_TO_REWRITE:
- <section name>
- <section name>
NOTES:
- <short note>

Rules:
- If no blocking errors, still include BLOCKING_ERRORS with '- None'.
- If no rewrites required, include SECTIONS_TO_REWRITE with '- None'.
- Do not include any text outside the schema above.
"""


def build_final_verifier_prompt(cam_markdown: str) -> str:
    return (
        f"{FINAL_VERIFIER_SYSTEM_PROMPT}\n\n"
        "CAM_MARKDOWN_START\n"
        f"{cam_markdown}\n"
        "CAM_MARKDOWN_END\n"
    )


@dataclass(frozen=True)
class FinalVerifierResult:
    status: str
    blocking_errors: list[str]
    sections_to_rewrite: list[str]
    notes: list[str]


def parse_final_verifier_output(text: str) -> FinalVerifierResult:
    status = "FAIL"
    blocking_errors: list[str] = []
    sections_to_rewrite: list[str] = []
    notes: list[str] = []

    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("STATUS:"):
            value = line.split(":", 1)[1].strip().upper()
            status = "PASS" if value == "PASS" else "FAIL"
            current = None
            continue
        if line == "BLOCKING_ERRORS:":
            current = "blocking"
            continue
        if line == "SECTIONS_TO_REWRITE:":
            current = "sections"
            continue
        if line == "NOTES:":
            current = "notes"
            continue
        if line.startswith("-"):
            item = line[1:].strip()
            if item.lower() == "none":
                continue
            if current == "blocking":
                blocking_errors.append(item)
            elif current == "sections":
                sections_to_rewrite.append(item)
            elif current == "notes":
                notes.append(item)

    if status == "PASS" and blocking_errors:
        status = "FAIL"

    return FinalVerifierResult(
        status=status,
        blocking_errors=blocking_errors,
        sections_to_rewrite=sections_to_rewrite,
        notes=notes,
    )

