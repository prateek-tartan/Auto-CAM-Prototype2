"""FastAPI entrypoint."""

from __future__ import annotations

import logging
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.agent import CAMGenerationError
from app.config import settings
from app.delivery import CallbackDeliveryError, post_callback_delivery, save_markdown_output
from app.logging_config import configure_logging
from app.parser import DocxParseError
from app.responses import markdown_download_response
from app.service import generate_cam_report_from_docx
from app.tracing import initialize_langsmith_tracing

configure_logging()
logger = logging.getLogger(__name__)
initialize_langsmith_tracing()

app = FastAPI(title="Auto-CAM Prototype2", version="0.1.0")


@app.post("/generate-cam")
async def generate_cam(
    file: UploadFile = File(...),
    callback_url: str | None = Form(default=None),
    mode: str | None = Form(default=None),
    max_sections: int | None = Form(default=None),
    structure_profile: str | None = Form(default=None),
    numeric_strictness: str | None = Form(default=None),
    execution_mode: str | None = Form(default=None),
    progress_verbose: bool | None = Form(default=None),
    debug_trace: bool = Form(default=False),
):
    request_id = uuid4().hex[:12]
    filename = (file.filename or "").strip()
    effective_provider = "openai"
    effective_model = settings.openai_model
    effective_reasoning_effort = "high"
    effective_output_version = "responses/v1"
    logger.info(
        "cam_request_received request_id=%s filename=%s mode=%s max_sections=%s structure=%s numeric=%s execution=%s progress=%s debug_trace=%s callback=%s provider=%s model=%s reasoning_effort=%s output_version=%s",
        request_id,
        filename or "<empty>",
        mode or settings.default_generation_mode,
        max_sections,
        structure_profile or settings.default_structure_profile,
        numeric_strictness or settings.default_numeric_strictness,
        execution_mode or settings.default_execution_mode,
        settings.default_progress_verbose if progress_verbose is None else progress_verbose,
        debug_trace,
        bool(callback_url),
        effective_provider,
        effective_model,
        effective_reasoning_effort or "<none>",
        effective_output_version or "<default>",
    )
    if not filename.lower().endswith(".docx"):
        logger.warning("cam_request_invalid_extension request_id=%s filename=%s", request_id, filename)
        raise HTTPException(status_code=400, detail="Only .docx files are supported.")

    content = await file.read()
    await file.close()
    if not content:
        logger.warning("cam_request_empty_file request_id=%s filename=%s", request_id, filename)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > settings.max_docx_bytes:
        logger.warning(
            "cam_request_size_exceeded request_id=%s filename=%s size=%s limit=%s",
            request_id,
            filename,
            len(content),
            settings.max_docx_bytes,
        )
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds size limit of {settings.max_docx_bytes} bytes.",
        )

    try:
        report = generate_cam_report_from_docx(
            content=content,
            mode=mode,
            max_sections=max_sections,
            structure_profile=structure_profile,
            numeric_strictness=numeric_strictness,
            execution_mode=execution_mode,
            progress_verbose=progress_verbose,
        )
        cam_markdown = report.markdown
        logger.info(
            "cam_generation_complete request_id=%s chunk_count=%s sections_completed=%s total_sections=%s model_calls=%s retrieval_hits=%s",
            request_id,
            report.chunk_count,
            report.sections_completed,
            report.total_sections,
            report.total_model_calls,
            report.retrieval_hits,
        )
    except DocxParseError as exc:
        logger.warning("cam_parse_error request_id=%s error=%s", request_id, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CAMGenerationError as exc:
        logger.exception("cam_model_error request_id=%s", request_id)
        raise HTTPException(
            status_code=502,
            detail="CAM generation failed due to model error.",
        ) from exc
    except RuntimeError as exc:
        # Covers missing API key from model factory.
        logger.exception("cam_runtime_error request_id=%s", request_id)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    saved_path = save_markdown_output(cam_markdown, filename)
    logger.info("cam_output_saved request_id=%s saved_path=%s", request_id, saved_path)

    if callback_url:
        try:
            post_callback_delivery(callback_url, cam_markdown, saved_path)
            logger.info("cam_callback_delivered request_id=%s callback_url=%s", request_id, callback_url)
        except CallbackDeliveryError as exc:
            logger.warning("cam_callback_failed request_id=%s error=%s", request_id, exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    response = markdown_download_response(cam_markdown, settings.output_filename)
    response.headers["X-CAM-Saved-Path"] = str(saved_path)
    response.headers["X-CAM-Sections-Total"] = str(report.total_sections)
    response.headers["X-CAM-Sections-Failed"] = str(report.sections_failed)
    response.headers["X-CAM-Numeric-Critical-Failures"] = str(report.critical_numeric_failures)
    response.headers["X-CAM-Decision-Eligible"] = str(report.decision_eligible).lower()
    if callback_url:
        response.headers["X-Callback-Delivered"] = "true"
    if debug_trace:
        response.headers["X-CAM-Chunk-Count"] = str(report.chunk_count)
        response.headers["X-CAM-Sections-Completed"] = str(report.sections_completed)
        response.headers["X-CAM-Total-Sections"] = str(report.total_sections)
        response.headers["X-CAM-Total-Model-Calls"] = str(report.total_model_calls)
        response.headers["X-CAM-Retrieval-Hits"] = str(report.retrieval_hits)
        response.headers["X-CAM-Retrieval-Mode"] = report.retrieval_mode
        response.headers["X-CAM-Lexical-Candidates"] = str(report.lexical_candidates)
        response.headers["X-CAM-Semantic-Candidates"] = str(report.semantic_candidates)
        response.headers["X-CAM-Reranked-Candidates"] = str(report.reranked_candidates)
    logger.info("cam_response_ready request_id=%s", request_id)
    return response
