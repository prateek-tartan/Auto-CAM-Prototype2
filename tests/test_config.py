from __future__ import annotations

from app.config import Settings


def test_openai_reasoning_effort_parses_exact_value(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "xhigh")
    settings = Settings()
    assert settings.openai_reasoning_effort == "xhigh"


def test_openai_reasoning_optional_fields_empty_to_none(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "")
    monkeypatch.setenv("OPENAI_REASONING_SUMMARY", "   ")
    monkeypatch.delenv("OPENAI_OUTPUT_VERSION", raising=False)
    settings = Settings()
    assert settings.openai_reasoning_effort is None
    assert settings.openai_reasoning_summary is None
    assert settings.openai_output_version is None
