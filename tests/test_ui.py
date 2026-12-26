from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import rag

APP = Path(__file__).resolve().parents[1] / "app.py"
pytestmark = pytest.mark.ui


def test_missing_index():
    app = AppTest.from_file(APP).run()
    assert not app.exception
    assert "ingest.py" in app.error[0].value
    assert not app.chat_input


@pytest.fixture
def app(monkeypatch, pipe):
    monkeypatch.setattr(rag, "get_pipeline", lambda: pipe)
    view = AppTest.from_file(APP).run()
    assert not view.exception and view.info
    return view


def test_conversation(app, pipe):
    app.chat_input[0].set_value("Color?").run()
    assert not app.exception
    assert "Blue sky" in [item.value for item in app.markdown]
    assert any("sky.pdf (Page 1)" in item.value for item in app.markdown)
    assert app.session_state["chat_history"] == [("Color?", "Blue sky")]
    pipe.llm.invoke.return_value.content = "Explain sky"
    app.chat_input[0].set_value("Why?").run()
    assert len(app.chat_message) == 4 and len(app.expander) == 2
    assert "Color?" in pipe.llm.invoke.call_args.args[0]
    app.button[0].click().run()
    assert not app.exception and not app.chat_message
    assert app.session_state["chat_history"] == []


def test_failed_generation(app, pipe):
    pipe.llm.stream.side_effect = TimeoutError
    app.chat_input[0].set_value("Color?").run()
    assert not app.exception
    assert any("Streaming interrupted" in item.value for item in app.markdown)
    assert app.session_state["chat_history"] == []
