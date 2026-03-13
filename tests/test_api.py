from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.delivery import CallbackDeliveryError
from app.main import app
from app.models import CAMAssemblyReport
from app.parser import DocxParseError

client = TestClient(app)


def test_generate_cam_rejects_non_docx() -> None:
    response = client.post(
        "/generate-cam",
        files={"file": ("loan.txt", b"not-a-docx", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Only .docx files are supported."


def test_generate_cam_rejects_empty_payload() -> None:
    response = client.post(
        "/generate-cam",
        files={
            "file": (
                "loan.docx",
                b"",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."


def test_generate_cam_maps_parser_errors(monkeypatch) -> None:
    def fake_generate(
        *,
        content: bytes,
        mode=None,
        max_sections=None,
        structure_profile=None,
        numeric_strictness=None,
        execution_mode=None,
        progress_verbose=None,
    ) -> CAMAssemblyReport:
        raise DocxParseError("Unable to parse.")

    monkeypatch.setattr("app.main.generate_cam_report_from_docx", fake_generate)
    response = client.post(
        "/generate-cam",
        files={
            "file": (
                "loan.docx",
                b"fake-docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Unable to parse."


def test_generate_cam_maps_runtime_errors(monkeypatch) -> None:
    def fake_generate(
        *,
        content: bytes,
        mode=None,
        max_sections=None,
        structure_profile=None,
        numeric_strictness=None,
        execution_mode=None,
        progress_verbose=None,
    ) -> CAMAssemblyReport:
        raise RuntimeError(
            "OpenAI reasoning configuration rejected by provider "
            "(provider=openai, model=gpt-5.2, reasoning_effort=xhigh)."
        )

    monkeypatch.setattr("app.main.generate_cam_report_from_docx", fake_generate)
    response = client.post(
        "/generate-cam",
        files={
            "file": (
                "loan.docx",
                b"fake-docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 503
    assert "reasoning configuration rejected" in response.json()["detail"].lower()


def test_generate_cam_success_response(monkeypatch) -> None:
    def fake_generate(
        *,
        content: bytes,
        mode=None,
        max_sections=None,
        structure_profile=None,
        numeric_strictness=None,
        execution_mode=None,
        progress_verbose=None,
    ) -> CAMAssemblyReport:
        assert content == b"fake-docx"
        return CAMAssemblyReport(
            markdown="# Executive Summary\n- Approved",
            chunk_count=2,
            sections_completed=8,
            total_sections=8,
            total_model_calls=8,
            retrieval_hits=9,
            sections_failed=1,
            critical_numeric_failures=2,
            decision_eligible=False,
        )

    monkeypatch.setattr("app.main.generate_cam_report_from_docx", fake_generate)
    monkeypatch.setattr(
        "app.main.save_markdown_output",
        lambda markdown, source_filename: Path("outputs/CAM_test.md"),
    )
    response = client.post(
        "/generate-cam",
        files={
            "file": (
                "loan.docx",
                b"fake-docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert (
        response.headers["content-disposition"]
        == 'attachment; filename="CAM.md"'
    )
    assert response.headers["x-cam-saved-path"] == "outputs/CAM_test.md"
    assert response.headers["x-cam-sections-total"] == "8"
    assert response.headers["x-cam-sections-failed"] == "1"
    assert response.headers["x-cam-numeric-critical-failures"] == "2"
    assert response.headers["x-cam-decision-eligible"] == "false"
    assert response.text == "# Executive Summary\n- Approved"


def test_generate_cam_triggers_callback(monkeypatch) -> None:
    called: dict[str, str] = {}

    monkeypatch.setattr(
        "app.main.generate_cam_report_from_docx",
        lambda *, content, mode=None, max_sections=None, structure_profile=None, numeric_strictness=None, execution_mode=None, progress_verbose=None: CAMAssemblyReport(
            markdown="# Executive Summary\n- Callback sent",
            chunk_count=2,
            sections_completed=8,
            total_sections=8,
            total_model_calls=8,
            retrieval_hits=9,
        ),
    )
    monkeypatch.setattr(
        "app.main.save_markdown_output",
        lambda markdown, source_filename: Path("outputs/CAM_callback.md"),
    )

    def fake_post_callback(url: str, markdown: str, saved_path: Path) -> None:
        called["url"] = url
        called["markdown"] = markdown
        called["saved_path"] = str(saved_path)

    monkeypatch.setattr("app.main.post_callback_delivery", fake_post_callback)

    response = client.post(
        "/generate-cam",
        data={"callback_url": "https://example.com/webhook"},
        files={
            "file": (
                "loan.docx",
                b"fake-docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 200
    assert response.headers["x-callback-delivered"] == "true"
    assert called["url"] == "https://example.com/webhook"
    assert called["saved_path"] == "outputs/CAM_callback.md"


def test_generate_cam_callback_failure_returns_502(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.generate_cam_report_from_docx",
        lambda *, content, mode=None, max_sections=None, structure_profile=None, numeric_strictness=None, execution_mode=None, progress_verbose=None: CAMAssemblyReport(
            markdown="# Executive Summary\n- Callback failed",
            chunk_count=2,
            sections_completed=8,
            total_sections=8,
            total_model_calls=8,
            retrieval_hits=9,
        ),
    )
    monkeypatch.setattr(
        "app.main.save_markdown_output",
        lambda markdown, source_filename: Path("outputs/CAM_callback.md"),
    )

    def fake_post_callback(url: str, markdown: str, saved_path: Path) -> None:
        raise CallbackDeliveryError("Webhook delivery failed: boom")

    monkeypatch.setattr("app.main.post_callback_delivery", fake_post_callback)

    response = client.post(
        "/generate-cam",
        data={"callback_url": "https://example.com/webhook"},
        files={
            "file": (
                "loan.docx",
                b"fake-docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 502
    assert "Webhook delivery failed" in response.json()["detail"]


def test_generate_cam_debug_trace_headers(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.main.generate_cam_report_from_docx",
        lambda *, content, mode=None, max_sections=None, structure_profile=None, numeric_strictness=None, execution_mode=None, progress_verbose=None: CAMAssemblyReport(
            markdown="# Executive Summary\n- Trace",
            chunk_count=12,
            sections_completed=7,
            total_sections=8,
            total_model_calls=8,
            retrieval_hits=31,
        ),
    )
    monkeypatch.setattr(
        "app.main.save_markdown_output",
        lambda markdown, source_filename: Path("outputs/CAM_trace.md"),
    )

    response = client.post(
        "/generate-cam",
        data={"debug_trace": "true", "mode": "parallel_retrieval", "max_sections": "6"},
        files={
            "file": (
                "loan.docx",
                b"fake-docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 200
    assert response.headers["x-cam-chunk-count"] == "12"
    assert response.headers["x-cam-sections-completed"] == "7"
    assert response.headers["x-cam-total-sections"] == "8"
    assert response.headers["x-cam-total-model-calls"] == "8"
    assert response.headers["x-cam-retrieval-hits"] == "31"
    assert response.headers["x-cam-retrieval-mode"] == "lexical"
    assert response.headers["x-cam-lexical-candidates"] == "0"
    assert response.headers["x-cam-semantic-candidates"] == "0"
    assert response.headers["x-cam-reranked-candidates"] == "0"
