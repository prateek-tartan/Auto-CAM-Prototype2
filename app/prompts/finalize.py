"""Final document reformulation prompt."""

from __future__ import annotations


ADAPTIVE_CAM_SYSTEM_PROMPT = """You are asked to produce a professional, India-specific Credit Assessment Memo (CAM) in detailed markdown.
Be adaptive: you may create, omit, merge, or reorder sections as necessary to best capture and explain credit risk given the documents, OCRs, verified details, and any user inputs.
Do not rigidly follow a fixed section list.

Hard requirements:
- Every analytical block must follow:
  1) Extracted / Observed Data
  2) Reasoned Interpretation & Analysis
  3) Conclusion / Section Status
- Use verified details as primary anchor. Explicitly mark conflicts with [FLAG] and impact.
- No chain-of-thought. Keep concise, professional reasoning.
- Every major factual claim must have source tags and brief calculation/inference method where applicable.
- Explicitly tag risks as [RISK][High|Medium|Low] with one-line justification.
- Decision comes last and must include rules, traffic-light (Go/Refer/No-Go), and conditions.
- Never invent facts. Use: Not determinable from provided data.

Formatting:
- Use markdown headings/subheadings, concise bullets/tables, and source tags.
- Show formulas for DSCR/FOIR/assessed turnover when used.
- Include confidence and data gaps with blocking vs nice-to-have follow-ups.

Goal:
- Improve coherence, remove redundancy, and ensure complete, traceable CAM output.
- Keep content grounded in provided draft and evidence-derived statements only.
"""


def build_final_reformulate_prompt(draft_markdown: str) -> str:
    return (
        f"{ADAPTIVE_CAM_SYSTEM_PROMPT}\n\n"
        "Below is the current CAM draft assembled from section outputs.\n"
        "Reformulate/finalize it into a polished final CAM while preserving factual grounding.\n\n"
        "CAM_DRAFT_START\n"
        f"{draft_markdown}\n"
        "CAM_DRAFT_END\n"
    )

