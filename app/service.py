"""Application service orchestration."""

from __future__ import annotations

import logging

from app.agent import generate_cam_markdown
from app.agent_pipeline import run_parallel_retrieval_pipeline
from app.config import settings
from app.llm import create_chat_model
from app.models import CAMAssemblyReport
from app.parser import extract_docx_source_units, source_units_to_traceable_text
from app.tracing import get_traceable_decorator

logger = logging.getLogger(__name__)
trace_service = get_traceable_decorator(name="cam_service_generate_report", run_type="chain")


def generate_cam_from_docx(content: bytes) -> str:
    """Compatibility wrapper for single-call generation."""
    report = generate_cam_report_from_docx(content, mode="single_call")
    return report.markdown


@trace_service
def generate_cam_report_from_docx(
    content: bytes,
    mode: str | None = None,
    max_sections: int | None = None,
    structure_profile: str | None = None,
    numeric_strictness: str | None = None,
    execution_mode: str | None = None,
    progress_verbose: bool | None = None,
) -> CAMAssemblyReport:
    """Parse DOCX bytes and generate CAM output report."""
    effective_mode = (mode or settings.default_generation_mode).strip().lower()
    effective_structure = (structure_profile or settings.default_structure_profile).strip().lower()
    effective_numeric = (numeric_strictness or settings.default_numeric_strictness).strip().lower()
    effective_execution = (execution_mode or settings.default_execution_mode).strip().lower()
    effective_progress = settings.default_progress_verbose if progress_verbose is None else progress_verbose
    logger.info(
        "service_generation_start mode=%s max_sections=%s structure=%s numeric=%s execution=%s progress=%s",
        effective_mode,
        max_sections,
        effective_structure,
        effective_numeric,
        effective_execution,
        effective_progress,
    )
    source_units = extract_docx_source_units(content)
    logger.info("service_source_units_ready count=%s", len(source_units))
    model = create_chat_model()

    if effective_mode == "single_call":
        traceable_text = source_units_to_traceable_text(source_units)
        markdown = generate_cam_markdown(traceable_text, model)
        logger.info("service_single_call_complete")
        return CAMAssemblyReport(
            markdown=markdown,
            chunk_count=1,
            sections_completed=1,
            total_sections=1,
            total_model_calls=1,
            retrieval_hits=0,
            warnings=[],
        )

    if effective_mode != "parallel_retrieval":
        raise RuntimeError("Unsupported generation mode. Use 'parallel_retrieval' or 'single_call'.")

    logger.info("service_parallel_pipeline_start")
    return run_parallel_retrieval_pipeline(
        source_units=source_units,
        model=model,
        max_sections=max_sections,
        execution_mode=effective_execution,
        structure_profile=effective_structure,
        numeric_strictness=effective_numeric,
        progress_verbose=effective_progress,
    )
