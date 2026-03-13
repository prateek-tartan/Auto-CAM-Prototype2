from __future__ import annotations

from app.agent_pipeline import _coerce_content, run_parallel_retrieval_pipeline
from app.chunking import chunk_source_units
from app.models import Chunk, SectionDraft, SourceUnit
from app.query_builder import build_section_query
from app.retrieval_hybrid import retrieve_section_evidence_hybrid
from app.retrieval import build_lexical_index, retrieve_section_evidence
from app.retrieval_semantic import build_semantic_index
from app.validator import validate_section_drafts


def _source_unit(idx: int, text: str) -> SourceUnit:
    line_ref = f"L{idx:04d}"
    return SourceUnit(
        unit_id=f"U{idx:06d}",
        text=f"{line_ref}: {text}",
        page_or_block_index=idx,
        doc_section_hint=None,
        char_span=(idx * 10, idx * 10 + len(text)),
        line_ref=line_ref,
    )


class FakeModel:
    def __init__(self):
        self.calls = 0

    def invoke(self, input: str):
        self.calls += 1
        return (
            "### Extracted / Observed Data\n"
            "- Sample fact [source: L0001]\n\n"
            "### Reasoned Interpretation & Analysis\n"
            "- Sample analysis.\n\n"
            "### Conclusion / Section Status\n"
            "- Verified."
        )


class FakeVerifierRewriteModel:
    def __init__(self):
        self.verifier_calls = 0
        self.rewrite_hits = 0

    def invoke(self, input: str):
        if "CAM_MARKDOWN_START" in input:
            self.verifier_calls += 1
            if self.verifier_calls == 1:
                return (
                    "STATUS: FAIL\n"
                    "BLOCKING_ERRORS:\n"
                    "- Missing source in Applicant section\n"
                    "SECTIONS_TO_REWRITE:\n"
                    "- Applicant / Ownership / KYC\n"
                    "NOTES:\n"
                    "- Rewrite needed.\n"
                )
            return (
                "STATUS: PASS\n"
                "BLOCKING_ERRORS:\n"
                "- None\n"
                "SECTIONS_TO_REWRITE:\n"
                "- None\n"
                "NOTES:\n"
                "- Good.\n"
            )

        if "Rewrite instructions from final verifier" in input:
            self.rewrite_hits += 1
            return (
                "### Extracted / Observed Data\n"
                "- Rewritten fact [source: L0001]\n\n"
                "### Reasoned Interpretation & Analysis\n"
                "- Rewritten analysis.\n\n"
                "### Conclusion / Section Status\n"
                "- Verified."
            )

        return (
            "### Extracted / Observed Data\n"
            "- Initial fact [source: L0001]\n\n"
            "### Reasoned Interpretation & Analysis\n"
            "- Initial analysis.\n\n"
            "### Conclusion / Section Status\n"
            "- Verified."
        )


class FakeReasoningRejectModel:
    def invoke(self, input: str):
        raise Exception("Invalid reasoning.effort: xhigh")


def test_chunking_respects_limits() -> None:
    units = [_source_unit(i, f"Paragraph {i} with value {i * 100}") for i in range(1, 30)]
    chunks = chunk_source_units(
        source_units=units,
        max_chunk_tokens=80,
        overlap_units=1,
        dense_chunk_reduction_factor=0.6,
        max_chunks=20,
    )
    assert chunks
    assert len(chunks) <= 20
    assert all(chunk.token_estimate <= 120 for chunk in chunks)


def test_retrieval_returns_relevant_chunks() -> None:
    chunks = [
        Chunk(
            chunk_id="C0001",
            text="L0001: Borrower PAN and GST details",
            token_estimate=20,
            source_refs=["L0001"],
        ),
        Chunk(
            chunk_id="C0002",
            text="L0002: DSCR 1.4 and FOIR 42 with turnover",
            token_estimate=20,
            source_refs=["L0002"],
        ),
    ]
    index = build_lexical_index(chunks)
    evidence = retrieve_section_evidence(
        index=index,
        section="Financial Performance & Tax Filings",
        top_k=2,
        max_tokens=100,
    )
    assert evidence.chunks
    assert evidence.chunks[0].chunk_id == "C0002"


def test_retrieval_skips_oversized_first_chunk() -> None:
    chunks = [
        Chunk(
            chunk_id="C0001",
            text="L0001: very large section with turnover and dscr",
            token_estimate=500,
            source_refs=["L0001"],
        ),
        Chunk(
            chunk_id="C0002",
            text="L0002: turnover 1000000 and dscr 1.4",
            token_estimate=40,
            source_refs=["L0002"],
        ),
    ]
    index = build_lexical_index(chunks)
    evidence = retrieve_section_evidence(
        index=index,
        section="Financial Performance & Tax Filings",
        top_k=2,
        max_tokens=120,
    )
    assert evidence.chunks
    assert all(chunk.token_estimate <= 120 for chunk in evidence.chunks)
    assert all(chunk.chunk_id != "C0001" for chunk in evidence.chunks)


def test_coerce_content_ignores_reasoning_blocks() -> None:
    payload = [
        {"id": "rs_123", "type": "reasoning", "summary": []},
        {"type": "text", "text": "## Heading\n- item"},
    ]
    assert _coerce_content(payload) == "## Heading\n- item"


def test_validator_flags_missing_citations() -> None:
    warnings, _ = validate_section_drafts(
        [SectionDraft(section="Executive Summary", markdown="- no cite", source_refs=[])]
    )
    assert any("No citation found" in warning for warning in warnings)


def test_parallel_pipeline_generates_sections() -> None:
    units = [
        _source_unit(1, "Borrower PAN AAAPL1234C and GST active"),
        _source_unit(2, "Turnover 1000000, DSCR 1.3, FOIR 41"),
        _source_unit(3, "Collateral is residential property valued 5000000"),
    ]
    model = FakeModel()
    report = run_parallel_retrieval_pipeline(
        source_units=units,
        model=model,
        max_sections=2,
        execution_mode="serial",
        structure_profile="cam3_vijay_engineering",
        numeric_strictness="allow_with_flag",
        final_reformulator_enabled=False,
    )
    assert report.chunk_count >= 1
    assert report.total_sections == 2
    assert report.sections_completed == 2
    assert "## Executive Summary" in report.markdown
    assert model.calls >= 2


def test_hybrid_retrieval_returns_financial_chunk() -> None:
    units = [
        _source_unit(1, "Borrower PAN AAAPL1234C and GST active"),
        _source_unit(2, "DSCR 1.4 and FOIR 42 with turnover INR 1200000 and EMI 22000"),
        _source_unit(3, "Unrelated narrative about shop signage and route"),
    ]
    chunks = chunk_source_units(
        source_units=units,
        max_chunk_tokens=120,
        overlap_units=0,
        dense_chunk_reduction_factor=0.6,
        max_chunks=10,
    )
    lexical = build_lexical_index(chunks)
    semantic = build_semantic_index(chunks)
    section_query = build_section_query("Repayment Capacity & Proposed Loan Fit", units)
    evidence, _ = retrieve_section_evidence_hybrid(
        section="Repayment Capacity & Proposed Loan Fit",
        section_query=section_query,
        lexical_index=lexical,
        semantic_index=semantic,
        numeric_facts=[],
        max_tokens=300,
    )
    assert evidence.chunks
    assert any("DSCR" in chunk.text for chunk in evidence.chunks)


def test_semantic_index_fallback_without_keys(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chunks = [
        Chunk(chunk_id="C0001", text="alpha beta", token_estimate=10, source_refs=["L0001"]),
    ]
    index = build_semantic_index(chunks)
    assert index.enabled is False


def test_final_verifier_rewrites_specific_section() -> None:
    units = [
        _source_unit(1, "Borrower PAN AAAPL1234C and GST active"),
        _source_unit(2, "Turnover 1000000, DSCR 1.3, FOIR 41"),
    ]
    model = FakeVerifierRewriteModel()
    report = run_parallel_retrieval_pipeline(
        source_units=units,
        model=model,
        max_sections=2,
        execution_mode="serial",
        structure_profile="cam3_vijay_engineering",
        numeric_strictness="allow_with_flag",
        final_verifier_enabled=True,
        final_verifier_max_rewrite_rounds=1,
        final_reformulator_enabled=False,
    )
    assert model.verifier_calls >= 2
    assert model.rewrite_hits >= 1
    assert report.total_sections == 2


def test_pipeline_fails_fast_on_reasoning_effort_rejection(monkeypatch) -> None:
    units = [
        _source_unit(1, "Borrower PAN AAAPL1234C and GST active"),
        _source_unit(2, "Turnover 1000000, DSCR 1.3, FOIR 41"),
    ]
    monkeypatch.setattr("app.agent_pipeline._is_reasoning_effort_rejection", lambda exc: True)
    model = FakeReasoningRejectModel()

    try:
        run_parallel_retrieval_pipeline(
            source_units=units,
            model=model,
            max_sections=1,
            execution_mode="serial",
            structure_profile="cam3_vijay_engineering",
            numeric_strictness="allow_with_flag",
            final_reformulator_enabled=False,
        )
    except RuntimeError as exc:
        assert "OpenAI reasoning configuration rejected by provider" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected fail-fast RuntimeError for reasoning effort rejection.")
