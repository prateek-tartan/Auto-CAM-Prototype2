from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.delivery import save_markdown_output


def test_save_markdown_prunes_old_files(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "app.delivery.settings",
        SimpleNamespace(
            outputs_dir=str(tmp_path),
            outputs_keep_recent_md=2,
            webhook_timeout_seconds=15,
        ),
    )

    p1 = save_markdown_output("# one", "loan_a.docx")
    p2 = save_markdown_output("# two", "loan_b.docx")
    p3 = save_markdown_output("# three", "loan_c.docx")

    files = sorted(tmp_path.glob("*.md"))
    assert len(files) == 2
    assert p3.exists()
    assert p2.exists()
    assert not p1.exists()
