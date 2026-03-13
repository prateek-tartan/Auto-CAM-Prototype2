from __future__ import annotations

from types import SimpleNamespace

import app.llm as llm


def test_create_openai_model_includes_reasoning_kwargs(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(llm, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        llm,
        "settings",
        SimpleNamespace(
            openai_model="gpt-5.2",
        ),
    )

    llm._create_openai_model()
    assert captured["model"] == "gpt-5.2"
    assert captured["reasoning"] == {"effort": "high"}
    assert captured["output_version"] == "responses/v1"
    assert captured["timeout"] == 300
    assert captured["temperature"] == 0


def test_create_chat_model_google_path_unchanged(monkeypatch) -> None:
    sentinel = object()
    monkeypatch.setattr(llm, "_create_openai_model", lambda: sentinel)
    assert llm.create_chat_model() is sentinel
