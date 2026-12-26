"""Phase 7 smoke test: verify Streamlit app initializes cleanly without exceptions."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders(monkeypatch) -> None:
    """Ensure app/streamlit_app.py boots cleanly in offline mode."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4

