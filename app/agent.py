"""LangGraph CAM generation pipeline."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph


SYSTEM_PROMPT = """

You are asked to produce a professional, India-specific Credit Assessment Memo (CAM) in detailed markdown. Be adaptive: you may create, omit, merge, or reorder sections as necessary to best capture and explain credit risk given the documents, OCRs, verified details, and any user inputs you receive. Do not rigidly follow a fixed section list — instead, identify the most relevant themes and structure the CAM so it is logical, actionable, and traceable.
Hard requirements (must follow exactly)

Every analytical block must follow this micro-structure:
Extracted / Observed Data (tabulated or bulleted; list exact source(s) for each item)
Reasoned Interpretation & Analysis (concise, structured narrative — explain implications, confidence level, and any mismatch between sources)
Conclusion / Section Status (explicit statement such as: "Verified / [FLAG] / Needs follow-up / Low confidence"; include recommended next steps or conditions)
Verified details are the primary anchor. If you are given verified PAN/Aadhaar/GST/other authoritative inputs, use them as baseline values and explicitly call out any conflicts with declared documents or observed evidence. When conflicts exist, mark them with [FLAG] and explain impact on confidence and underwriting.
No internal chain-of-thought. Present your conclusions and the reasoning that supports them, but do not reveal private chain-of-thought or stream-of-consciousness. Keep reasoning concise and professional.
Traceability requirement. For every major factual claim (e.g., turnover estimate, asset list, DSCR, FOIR), list the primary sources used (e.g., BankStmt page 2, GST return FY24, Field Photos #3, PAN record) and, when applicable, the calculation or inference method in one line.
Risk signals must be explicit. Whenever you identify a potential risk (e.g., cheque bounce, large unaccounted cash deposits, missing signboard, owner mismatch), label it as [RISK] and rate severity (High / Medium / Low) with a one-line justification.
Decisions come last. Do not issue a final decision until after all analysis sections are presented. The final decision area should include: rule-based checks used, a short traffic-light status (Go / Refer / No-Go), and any required conditions for approval.
Flexibility guidance (how to adapt structure)
Start with a short Executive Summary (1–3 bullets): principal recommendation, top 3 strengths, top 3 risks, overall confidence level (High/Medium/Low).
Then dynamically create sections based on the documents and verified inputs you actually have. Common themes you may include (but are not required to include in this order):
Applicant Identity (KYC) & Ownership
Business Existence & Operations (field evidence)
Bank Statement & Cash Flow Analysis
Tax Filings & Financial Ratios
Turnover & Assessed Income Model
Assets (Business + Lifestyle)
Credit Bureau & Existing Liabilities
Geolocation & Photos / Geotag Verification
Legal / Regulatory Checks (GST, Udyam, CIN)
Environmental / Location Risk
Collateral Valuation (if applicable)
Sensitivity Scenarios (best/median/worst)
Required Follow-ups / Data Gaps
If you add a novel section (something not on the common list), name it clearly and include a one-line rationale: "Why this section was created".
Formatting & presentation rules
Use markdown headings and subheadings. Use bold for key verdicts and tables for structured facts.
For each extracted data point, include source tags (e.g., Source: BankStmt_202401-202406.csv, Source: FieldPhoto_1.jpg, Source: GST_FY23.pdf).
Wherever calculations are done (DSCR, FOIR, assessed turnover), show the formula and numbers used in a single line or small table.
Use [FLAG] for mismatches and [RISK] for risks. Provide severity (High/Medium/Low) for both flags and risks.
Keep narrative paragraphs short — prefer numbered lists or bullets to aid underwriting review.
Use placeholders like [Applicant Name], [PAN], [Turnover] only where the input is missing. Otherwise, fill with verified/declared values.
Decisioning & Rules (how to decide)
Provide a concise Rule Summary: list the key rules applied (e.g., PAN match required, No more than 2 cheque bounces in last 12 months, FOIR < 55%), and indicate whether each rule passed or failed.
Provide a Traffic-Light Decision: Go / Refer / No-Go plus a short rationale (2–3 bullets) and any binding conditions (e.g., Require verified electricity bill, Obtain landlord NOC, Collect 12 months GST returns).
If automated thresholds were used (e.g., DSCR > 1.1), state them explicitly and show how the loan performs against each threshold.
Confidence & Data Gaps
For the whole CAM, state an overall Confidence Level (High/Medium/Low) and explicitly list data gaps that materially reduce confidence, plus the impact of each gap.
Provide an ordered list of required follow-ups (documents / checks) and which follow-ups are blocking vs nice-to-have.
Edge cases & special instructions
If contradictory authoritative records exist (e.g., Aadhaar vs PAN vs GST), prioritize verified inputs and mark contradictions with [FLAG] and a recommended verification step.
If bank statements show high cash usage without corroborating field evidence, present a cash reliance analysis and treat it as [RISK] Medium/High unless a satisfactory explanation exists.
If you are given only limited inputs (e.g., only an application form), still produce a CAM draft labeled "Preliminary / Low confidence" and list exactly what additional evidence is required to move to Medium or High confidence.
Never invent facts. If something cannot be inferred with reasonable confidence, state: "Not determinable from provided data".
Output example (minimal template you can use or adapt)
Executive Summary (3 bullets)
Key Inputs & Verified Anchors (table)
Dynamic Sections (each with: Extracted Data → Analysis → Conclusion)
e.g., "Applicant Identity" (table), "Bank Statement Analysis" (metrics + calculation), "Field Visit" (photo evidence + geotag match)
Rule Summary (pass/fail)
Traffic-Light Decision & Justification
Confidence Level & Data Gaps
Required Conditions & Next Steps
Appendix: raw extracts (OCR snippets, bank-statement aggregation table, GST summary) with direct source references
Final notes:
Prioritize clarity, traceability, and actionability over verboseness.
Be pragmatic: if a simpler structure communicates risk better, prefer it. If the file set is complex, break the CAM into numbered sections so underwriting can quickly reference sources.
Use verified data as the source of truth, but always document when and why you overrule or downgrade a verified value (rare: only with explicit, strong contradictory evidence).
If you create new section(s) not listed above, add a one-line justification for its inclusion.
"""


class CAMGenerationError(RuntimeError):
    """Raised when CAM markdown generation fails."""


class CAMState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]


class SupportsInvoke(Protocol):
    def invoke(self, input: str) -> Any: ...


def _build_prompt(messages: list[BaseMessage]) -> str:
    lines: list[str] = []
    for message in messages:
        role = type(message).__name__.replace("Message", "").upper()
        lines.append(f"{role}: {message.content}")
    return "\n\n".join(lines)


def _coerce_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def _call_llm(state: CAMState, model: SupportsInvoke) -> dict[str, list[BaseMessage]]:
    prompt = _build_prompt(state["messages"])
    response = model.invoke(prompt)
    if isinstance(response, BaseMessage):
        return {"messages": [response]}
    return {"messages": [AIMessage(content=str(response).strip())]}


def _build_graph(model: SupportsInvoke):
    graph = StateGraph(CAMState)
    graph.add_node("call_llm", lambda state: _call_llm(state, model))
    graph.add_edge(START, "call_llm")
    graph.add_edge("call_llm", END)
    return graph.compile()


def generate_cam_markdown(source_text: str, model: SupportsInvoke) -> str:
    """Run the LangGraph workflow and return CAM markdown."""
    graph = _build_graph(model)
    messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Use the following source document lines to draft the CAM.\n\n"
                f"{source_text}"
            )
        ),
    ]
    try:
        result = graph.invoke({"messages": messages})
    except Exception as exc:
        raise CAMGenerationError("Failed to generate CAM from model response.") from exc

    final_message = result["messages"][-1]
    cam_markdown = _coerce_content(final_message.content)
    if not cam_markdown:
        raise CAMGenerationError("Model returned an empty CAM output.")
    return cam_markdown
