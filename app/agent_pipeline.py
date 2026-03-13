"""Serial-first retrieval CAM generation pipeline."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langchain_core.messages import BaseMessage

from app.assembler import assemble_cam_markdown
from app.chunking import chunk_source_units
from app.config import settings
from app.models import CAMAssemblyReport, SectionDraft, SectionEvidence, SourceUnit
from app.numeric import (
    build_numeric_registry,
    extract_numeric_facts,
    numeric_coverage_for_section,
    validate_numeric_claims,
)
from app.prompts.finalize import build_final_reformulate_prompt
from app.prompts.final_verifier import (
    build_final_verifier_prompt,
    parse_final_verifier_output,
)
from app.prompts.sections import (
    GLOBAL_POLICY_PROMPT,
    NUMERIC_GUARDRAILS_PROMPT,
    RISK_TAGGING_PROMPT,
    SECTION_CONTRACTS_BY_CATEGORY,
    get_active_sections,
)
from app.query_builder import build_section_query
from app.retrieval_hybrid import retrieve_section_evidence_hybrid
from app.retrieval_lexical import build_lexical_index, retrieve_section_evidence
from app.retrieval_semantic import build_semantic_index
from app.prompts.system_prompt import SYSTEM_PROMPT
from app.reconciliation import reconcile_sections
from app.tracing import get_traceable_decorator
from app.validator import validate_section_drafts

logger = logging.getLogger(__name__)
trace_pipeline = get_traceable_decorator(name="cam_pipeline_run", run_type="chain")
trace_section = get_traceable_decorator(name="cam_section_generate", run_type="llm")
trace_format_prompt = get_traceable_decorator(name="format_prompt", run_type="chain")
trace_invoke_llm = get_traceable_decorator(name="invoke_llm", run_type="llm")
trace_parse_output = get_traceable_decorator(name="parse_output", run_type="chain")
trace_run_section_pipeline = get_traceable_decorator(name="run_pipeline", run_type="chain")
trace_finalize_prompt = get_traceable_decorator(name="finalize_format_prompt", run_type="chain")
trace_finalize_invoke = get_traceable_decorator(name="finalize_invoke_llm", run_type="llm")
trace_finalize_parse = get_traceable_decorator(name="finalize_parse_output", run_type="chain")


def _is_reasoning_effort_rejection(exc: Exception) -> bool:
    effort = "high"
    message = str(exc).lower()
    rejection_terms = ("invalid", "unsupported", "not supported", "must be", "unknown")
    return (
        (("reasoning" in message and "effort" in message) or effort in message)
        and any(term in message for term in rejection_terms)
    )


def _coerce_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type == "text":
                    parts.append(str(item.get("text", "")))
                    continue
                # Some providers/tools return nested content blocks.
                nested = item.get("content")
                if isinstance(nested, str):
                    parts.append(nested)
        return "\n".join(part for part in parts if part).strip()
    if isinstance(content, BaseMessage):
        value = content.content
        if isinstance(value, str):
            return value.strip()
        return _coerce_content(value)
    return str(content).strip()


def _invoke_model_with_tracing(
    model: Any,
    prompt: str,
    run_name: str,
    tags: list[str],
    metadata: dict[str, Any],
) -> Any:
    """Invoke model with LangSmith runnable config, fallback for non-runnable fakes."""
    try:
        return model.invoke(
            prompt,
            config={
                "run_name": run_name,
                "tags": tags,
                "metadata": metadata,
            },
        )
    except TypeError:
        # Some local test doubles / non-runnable clients only support invoke(input).
        return model.invoke(prompt)


def _format_evidence_for_prompt(evidence: SectionEvidence) -> str:
    if not evidence.chunks:
        return "No relevant evidence retrieved."
    parts: list[str] = []
    for chunk in evidence.chunks:
        refs = ", ".join(chunk.source_refs)
        parts.append(f"[{chunk.chunk_id}] refs={refs}\n{chunk.text}")
    return "\n\n".join(parts)


@trace_format_prompt
def _build_section_prompt(
    section: str,
    evidence: SectionEvidence,
    numeric_strictness: str,
) -> str:
    contract = SECTION_CONTRACTS_BY_CATEGORY.get(
        section,
        "Build this section based on available evidence. Keep it traceable and concise.",
    )
    strict_rule = (
        "Numeric strictness: hard_fail."
        if numeric_strictness == "hard_fail"
        else (
            "Numeric strictness: trust_input (accept document-provided metrics unless obviously malformed)."
            if numeric_strictness == "trust_input"
            else "Numeric strictness: allow_with_flag."
        )
    )
    return (
        f"{SYSTEM_PROMPT}\n"
        f"{GLOBAL_POLICY_PROMPT}\n"
        f"{NUMERIC_GUARDRAILS_PROMPT}\n"
        f"{RISK_TAGGING_PROMPT}\n"
        f"{strict_rule}\n"
        f"Section: {section}\n"
        f"Section contract: {contract}\n\n"
        "Required micro-structure:\n"
        "1) Extracted / Observed Data\n"
        "2) Reasoned Interpretation & Analysis\n"
        "3) Conclusion / Section Status\n\n"
        f"Evidence:\n{_format_evidence_for_prompt(evidence)}\n\n"
        "Return markdown for this section only."
    )


@trace_invoke_llm
def _invoke_section_llm(
    model: Any,
    prompt: str,
    *,
    section: str,
    numeric_strictness: str,
    rewrite_mode: bool,
) -> Any:
    return _invoke_model_with_tracing(
        model=model,
        prompt=prompt,
        run_name=f"cam_section:{section}",
        tags=["cam", "section", "generation"],
        metadata={
            "section": section,
            "numeric_strictness": numeric_strictness,
            "rewrite_mode": rewrite_mode,
        },
    )


@trace_parse_output
def _parse_llm_output(response: Any) -> str:
    return _coerce_content(response)


@trace_finalize_prompt
def _build_finalize_prompt(draft_markdown: str) -> str:
    return build_final_reformulate_prompt(draft_markdown)


@trace_finalize_invoke
def _invoke_finalize_llm(model: Any, prompt: str) -> Any:
    return _invoke_model_with_tracing(
        model=model,
        prompt=prompt,
        run_name="cam_finalize_document",
        tags=["cam", "finalize", "polish"],
        metadata={},
    )


@trace_finalize_parse
def _parse_finalize_output(response: Any) -> str:
    return _coerce_content(response)


@trace_section
@trace_run_section_pipeline
def _generate_section(
    section: str,
    evidence: SectionEvidence,
    model: Any,
    numeric_strictness: str,
    rewrite_feedback: str | None = None,
) -> SectionDraft:
    attempt = 1
    numeric_facts = extract_numeric_facts(evidence.chunks)
    try:
        prompt = _build_section_prompt(section, evidence, numeric_strictness)
        if rewrite_feedback:
            prompt = (
                f"{prompt}\n\n"
                "Rewrite instructions from final verifier:\n"
                f"{rewrite_feedback}\n"
                "Address all issues and regenerate this section."
            )
        response = _invoke_section_llm(
            model=model,
            prompt=prompt,
            section=section,
            numeric_strictness=numeric_strictness,
            rewrite_mode=bool(rewrite_feedback),
        )
        markdown = _parse_llm_output(response)
        if not markdown:
            raise RuntimeError("Empty section output.")

        numeric_report = validate_numeric_claims(
            section=section,
            markdown=markdown,
            evidence=evidence,
            numeric_facts=numeric_facts,
            numeric_strictness=numeric_strictness,
        )
        if not numeric_report.passed:
            message = "; ".join(numeric_report.critical_failures)
            markdown = f"{markdown}\n\n[NUMERIC_HARD_FAIL] {message}"
            if numeric_strictness == "hard_fail":
                raise RuntimeError(message)

        return SectionDraft(
            section=section,
            markdown=markdown,
            source_refs=sorted({ref for chunk in evidence.chunks for ref in chunk.source_refs}),
            retries=0,
            numeric_validation_status="passed" if numeric_report.passed else "failed",
            critical_failures=numeric_report.critical_failures,
        )
    except Exception as exc:  # pragma: no cover - provider/runtime path
        if _is_reasoning_effort_rejection(exc):
            raise RuntimeError(
                "OpenAI reasoning configuration rejected by provider "
                f"(provider=openai, model={settings.openai_model}, "
                "reasoning_effort=high)."
            ) from exc
        return SectionDraft(
            section=section,
            markdown="- Not determinable from provided data. [source: L0001]",
            source_refs=sorted({ref for chunk in evidence.chunks for ref in chunk.source_refs}),
            retries=0,
            failed=True,
            failure_reason=str(exc),
            numeric_validation_status="failed",
            critical_failures=[str(exc)],
        )


def _generate_sections_parallel(
    sections: list[str],
    evidence_by_section: dict[str, SectionEvidence],
    model: Any,
    numeric_strictness: str,
) -> list[SectionDraft]:
    drafts: list[SectionDraft] = []
    with ThreadPoolExecutor(max_workers=max(1, settings.max_parallel_sections)) as executor:
        futures = {
            executor.submit(
                _generate_section,
                section,
                evidence_by_section[section],
                model,
                numeric_strictness,
            ): section
            for section in sections
        }
        for future in as_completed(futures):
            drafts.append(future.result())
    drafts.sort(key=lambda item: sections.index(item.section))
    return drafts


def _generate_sections_serial(
    sections: list[str],
    evidence_by_section: dict[str, SectionEvidence],
    model: Any,
    numeric_strictness: str,
    progress_verbose: bool,
) -> list[SectionDraft]:
    drafts: list[SectionDraft] = []
    total = len(sections)
    for index, section in enumerate(sections, start=1):
        start = time.perf_counter()
        if progress_verbose:
            logger.info("[%s/%s] %s started...", index, total, section)
        draft = _generate_section(section, evidence_by_section[section], model, numeric_strictness)
        elapsed = time.perf_counter() - start
        if progress_verbose:
            if draft.failed or draft.numeric_validation_status == "failed":
                reason = ", ".join(draft.critical_failures) or (draft.failure_reason or "unknown")
                logger.warning("[%s/%s] %s failed numeric/quality check: %s (%.1fs)", index, total, section, reason, elapsed)
            else:
                logger.info("[%s/%s] %s done (%.1fs)", index, total, section, elapsed)
        drafts.append(draft)
    return drafts


@trace_pipeline
def run_parallel_retrieval_pipeline(
    source_units: list[SourceUnit],
    model: Any,
    max_sections: int | None = None,
    execution_mode: str = "serial",
    structure_profile: str = "cam3_vijay_engineering",
    numeric_strictness: str = "hard_fail",
    progress_verbose: bool = True,
    final_verifier_enabled: bool | None = None,
    final_verifier_max_rewrite_rounds: int | None = None,
    final_reformulator_enabled: bool | None = None,
) -> CAMAssemblyReport:
    start_time = time.perf_counter()
    logger.info(
        "pipeline_start source_units=%s max_sections=%s execution_mode=%s structure_profile=%s",
        len(source_units),
        max_sections,
        execution_mode,
        structure_profile,
    )
    chunks = chunk_source_units(
        source_units=source_units,
        max_chunk_tokens=settings.max_chunk_tokens,
        overlap_units=settings.chunk_overlap_units,
        dense_chunk_reduction_factor=settings.dense_chunk_reduction_factor,
        max_chunks=settings.max_chunks,
    )
    if not chunks:
        raise RuntimeError("No chunks generated from input source units.")

    sections = get_active_sections(
        max_sections=max_sections,
        source_units=source_units,
        structure_profile=structure_profile,
    )
    call_budget = min(settings.max_total_model_calls, len(sections))
    sections = sections[:call_budget]
    logger.info("pipeline_sections_planned count=%s sections=%s", len(sections), sections)

    retrieval_mode = settings.retrieval_mode if settings.retrieval_mode in {"hybrid", "lexical"} else "lexical"
    index = build_lexical_index(chunks)
    semantic_index = None
    if retrieval_mode == "hybrid":
        semantic_index = build_semantic_index(chunks)
        if semantic_index is not None and not semantic_index.enabled:
            retrieval_mode = "lexical"
    numeric_registry = build_numeric_registry(chunks)
    evidence_by_section: dict[str, SectionEvidence] = {}
    retrieval_hits = 0
    lexical_candidates_total = 0
    semantic_candidates_total = 0
    reranked_candidates_total = 0
    avg_score_sum = 0.0
    avg_score_count = 0
    numeric_coverage_sum = 0.0
    for section in sections:
        section_query = build_section_query(section, source_units)
        logger.info("retrieval_query section=%s query=%s", section, section_query.query_text)
        if retrieval_mode == "hybrid":
            section_numeric_facts = [
                fact
                for metric_facts in numeric_registry.values()
                for fact in metric_facts
            ]
            evidence, metrics = retrieve_section_evidence_hybrid(
                section=section,
                section_query=section_query,
                lexical_index=index,
                semantic_index=semantic_index,
                numeric_facts=section_numeric_facts,
                max_tokens=settings.max_retrieval_tokens_per_section,
            )
            lexical_candidates_total += int(metrics.get("lexical_candidates", 0))
            semantic_candidates_total += int(metrics.get("semantic_candidates", 0))
            reranked_candidates_total += int(metrics.get("reranked_candidates", 0))
            if float(metrics.get("avg_candidate_score", 0.0)) > 0:
                avg_score_sum += float(metrics.get("avg_candidate_score", 0.0))
                avg_score_count += 1
            logger.info(
                "retrieval section=%s mode=hybrid lexical=%s semantic=%s reranked=%s selected_ids=%s token_budget=%s",
                section,
                metrics.get("lexical_candidates", 0),
                metrics.get("semantic_candidates", 0),
                metrics.get("reranked_candidates", 0),
                [chunk.chunk_id for chunk in evidence.chunks],
                sum(chunk.token_estimate for chunk in evidence.chunks),
            )
        else:
            evidence = retrieve_section_evidence(
                index=index,
                section=section,
                top_k=settings.retrieval_final_top_k if settings.retrieval_final_top_k > 0 else settings.retrieval_top_k,
                max_tokens=settings.max_retrieval_tokens_per_section,
                query_override=section_query.query_text,
            )
            lexical_candidates_total += min(len(chunks), settings.retrieval_lexical_top_k)
            reranked_candidates_total += len(evidence.chunks)
            logger.info(
                "retrieval section=%s mode=lexical selected_ids=%s token_budget=%s",
                section,
                [chunk.chunk_id for chunk in evidence.chunks],
                sum(chunk.token_estimate for chunk in evidence.chunks),
            )
        evidence_by_section[section] = evidence
        retrieval_hits += len(evidence.chunks)
        numeric_cov = numeric_coverage_for_section(section, numeric_registry)
        numeric_coverage_sum += numeric_cov
        logger.info("retrieval_coverage section=%s chunks=%s numeric_coverage=%.2f", section, len(evidence.chunks), numeric_cov)

    if execution_mode == "parallel":
        section_drafts = _generate_sections_parallel(
            sections=sections,
            evidence_by_section=evidence_by_section,
            model=model,
            numeric_strictness=numeric_strictness,
        )
    else:
        section_drafts = _generate_sections_serial(
            sections=sections,
            evidence_by_section=evidence_by_section,
            model=model,
            numeric_strictness=numeric_strictness,
            progress_verbose=progress_verbose,
        )

    def recompute_state(current_drafts: list[SectionDraft]):
        warnings, _ = validate_section_drafts(current_drafts, expected_sections=sections)
        recon = reconcile_sections(current_drafts)
        numeric_failures = sum(len(draft.critical_failures) for draft in current_drafts)
        failed_sections_count = len([draft for draft in current_drafts if draft.failed])
        eligible = (
            numeric_failures == 0
            and not recon.unresolved_critical_conflicts
            and failed_sections_count == 0
        )
        assembled = assemble_cam_markdown(
            section_drafts=current_drafts,
            validation_warnings=warnings,
            reconciliation_report=recon,
            decision_eligible=eligible,
            critical_numeric_failures=numeric_failures,
            section_order=sections,
        )
        return assembled, warnings, recon, numeric_failures, failed_sections_count, eligible

    (
        markdown,
        validation_warnings,
        reconciliation_report,
        critical_numeric_failures,
        sections_failed,
        decision_eligible,
    ) = recompute_state(section_drafts)

    reformulator_enabled = (
        settings.enable_final_reformulator
        if final_reformulator_enabled is None
        else final_reformulator_enabled
    )
    if reformulator_enabled:
        try:
            logger.info("finalize_document_start")
            finalize_prompt = _build_finalize_prompt(markdown)
            finalize_response = _invoke_finalize_llm(model, finalize_prompt)
            finalized_markdown = _parse_finalize_output(finalize_response)
            if finalized_markdown:
                markdown = finalized_markdown
                logger.info("finalize_document_complete")
        except Exception as exc:  # pragma: no cover - provider/runtime path
            logger.warning("finalize_document_failed error=%s", exc)

    verifier_enabled = settings.enable_final_verifier if final_verifier_enabled is None else final_verifier_enabled
    rewrite_rounds = (
        settings.final_verifier_max_rewrite_rounds
        if final_verifier_max_rewrite_rounds is None
        else max(0, final_verifier_max_rewrite_rounds)
    )
    if verifier_enabled:
        section_index = {draft.section.lower(): idx for idx, draft in enumerate(section_drafts)}
        round_no = 0
        while True:
            logger.info("final_verifier_start round=%s", round_no + 1)
            verifier_prompt = build_final_verifier_prompt(markdown)
            verifier_response = _coerce_content(
                _invoke_model_with_tracing(
                    model=model,
                    prompt=verifier_prompt,
                    run_name="cam_final_verifier",
                    tags=["cam", "final-verifier", "quality-gate"],
                    metadata={
                        "round": round_no + 1,
                        "execution_mode": execution_mode,
                        "numeric_strictness": numeric_strictness,
                    },
                )
            )
            verifier_result = parse_final_verifier_output(verifier_response)
            if verifier_result.status == "PASS":
                logger.info("final_verifier_pass round=%s", round_no + 1)
                break

            decision_eligible = False
            if verifier_result.blocking_errors:
                validation_warnings.extend(
                    f"[FINAL_VERIFIER][BLOCKING] {err}" for err in verifier_result.blocking_errors
                )
            logger.warning(
                "final_verifier_failed round=%s blocking=%s rewrites=%s",
                round_no + 1,
                len(verifier_result.blocking_errors),
                len(verifier_result.sections_to_rewrite),
            )

            if round_no >= rewrite_rounds or not verifier_result.sections_to_rewrite:
                break

            rewritten_any = False
            feedback = "\n".join(verifier_result.blocking_errors) if verifier_result.blocking_errors else "General verifier failure."
            for raw_section in verifier_result.sections_to_rewrite:
                idx = section_index.get(raw_section.strip().lower())
                if idx is None:
                    continue
                section_name = section_drafts[idx].section
                logger.info("final_verifier_rewrite section=%s round=%s", section_name, round_no + 1)
                section_drafts[idx] = _generate_section(
                    section=section_name,
                    evidence=evidence_by_section.get(section_name, SectionEvidence(section=section_name, query="", chunks=[])),
                    model=model,
                    numeric_strictness=numeric_strictness,
                    rewrite_feedback=feedback,
                )
                rewritten_any = True

            if not rewritten_any:
                break

            (
                markdown,
                validation_warnings,
                reconciliation_report,
                critical_numeric_failures,
                sections_failed,
                decision_eligible,
            ) = recompute_state(section_drafts)
            round_no += 1

    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
    logger.info(
        "pipeline_complete sections_completed=%s total_sections=%s sections_failed=%s critical_numeric_failures=%s decision_eligible=%s retrieval_mode=%s elapsed_ms=%s",
        len([d for d in section_drafts if not d.failed]),
        len(sections),
        sections_failed,
        critical_numeric_failures,
        decision_eligible,
        retrieval_mode,
        elapsed_ms,
    )
    avg_candidate_score = avg_score_sum / avg_score_count if avg_score_count else 0.0
    numeric_evidence_coverage = numeric_coverage_sum / max(1, len(sections))
    return CAMAssemblyReport(
        markdown=markdown,
        chunk_count=len(chunks),
        sections_completed=len([draft for draft in section_drafts if not draft.failed]),
        total_sections=len(sections),
        total_model_calls=len(sections),
        retrieval_hits=retrieval_hits,
        warnings=validation_warnings + reconciliation_report.warnings,
        sections_failed=sections_failed,
        critical_numeric_failures=critical_numeric_failures,
        decision_eligible=decision_eligible,
        retrieval_mode=retrieval_mode,
        avg_candidate_score=avg_candidate_score,
        numeric_evidence_coverage=numeric_evidence_coverage,
        lexical_candidates=lexical_candidates_total,
        semantic_candidates=semantic_candidates_total,
        reranked_candidates=reranked_candidates_total,
    )
