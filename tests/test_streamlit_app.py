"""Tests for the Streamlit TripMate frontend (offline UI guards + live UI-to-agent flow)."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import tripmate.agent.orchestrator as orchestrator_module

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "tripmate" / "app.py")


def test_streamlit_startup_error_displays_clean_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """When startup fails, the UI surfaces a clean startup error without crashing."""
    st.cache_resource.clear()

    def _failing_factory(*args, **kwargs):
        raise ValueError("Missing GOOGLE_API_KEY in test.")

    monkeypatch.setattr(orchestrator_module, "create_orchestrator", _failing_factory)

    at = AppTest.from_file(APP_PATH, default_timeout=15.0)
    at.run()
    assert not at.exception
    assert any("Missing GOOGLE_API_KEY in test." in err.value for err in at.error)

    at.chat_input[0].set_value("What is the weather in Tokyo in July?").run()
    assert not at.exception
    assert any("unavailable" in err.value.lower() for err in at.error)


def test_streamlit_validation_error_and_clear_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Submitting whitespace triggers validation_error warning and Clear resets chat."""
    from tripmate.agent.orchestrator import TripMateOrchestrator
    from tripmate.config import load_settings

    class _NoCallModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):  # pragma: no cover
            raise AssertionError("LLM must not be called for whitespace input.")

    settings = load_settings({}, load_dotenv_file=False)
    orch = TripMateOrchestrator(
        settings=settings,
        chat_model=_NoCallModel(),  # type: ignore[arg-type]
        tools=[],
    )
    st.cache_resource.clear()
    monkeypatch.setattr(orchestrator_module, "create_orchestrator", lambda *a, **kw: orch)

    at = AppTest.from_file(APP_PATH, default_timeout=15.0)
    at.run()
    assert not at.exception
    assert "TripMate Travel Assistant" in at.title[0].value

    at.chat_input[0].set_value("   ").run()
    assert not at.exception
    assert any("valid travel question" in w.value.lower() for w in at.warning)
    assert len(at.session_state["messages"]) == 2

    clear_btn = next(b for b in at.sidebar.button if b.label == "Clear conversation")
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["messages"] == []


@pytest.mark.live
def test_streamlit_live_end_to_end_example_chat_and_verbose_toggle() -> None:
    """Full live UI-to-agent workflow: example query -> multi-tool + trace -> toggle -> chat."""
    st.cache_resource.clear()

    at = AppTest.from_file(APP_PATH, default_timeout=45.0)
    at.run()
    assert not at.exception
    assert not at.error

    # Trigger multi-tool packing example via sidebar button.
    packing_btn = next(
        b for b in at.sidebar.button if "Bangkok July Packing" in b.label
    )
    packing_btn.click().run()
    assert not at.exception

    messages = at.session_state["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"

    response = messages[1]["response"]
    assert response.status == "ok"
    assert set(response.tools_called) == {
        "search_destination_guide",
        "get_weather_forecast",
    }
    # Verbose mode is enabled by default, so the trace expander must render.
    assert any("Reasoning & Tool Trace" in exp.label for exp in at.expander)

    # Disabling verbose mode hides the trace expander on rerun.
    at.sidebar.toggle[0].set_value(False).run()
    assert not at.exception
    assert not any("Reasoning & Tool Trace" in exp.label for exp in at.expander)

    # Submit an out-of-scope query via chat input.
    at.chat_input[0].set_value("Can you book my flight to Tokyo?").run()
    assert not at.exception
    messages = at.session_state["messages"]
    assert len(messages) == 4
    assert messages[3]["response"].status == "out_of_scope"
    assert messages[3]["response"].tools_called == []
