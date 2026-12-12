"""Automated UI smoke tests for the DeliverIQ Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
MODELS_PATH = PROJECT_ROOT / "models" / "model_selection.json"


@pytest.mark.skipif(not MODELS_PATH.exists(), reason="Trained models not present")
def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.tabs) == 3
    assert len(at.dataframe) >= 3

    # Test changing budget slider in Tab 1
    at.slider[0].set_value(10.0).run()
    assert not at.exception
