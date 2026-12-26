import subprocess
import sys
from dataclasses import replace

import pytest
from langchain_core.documents import Document

import rag

pytestmark = pytest.mark.unit


def test_safe_imports(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_FOLDER", str(tmp_path / "missing"))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
def guard(event, args):
    if event == 'socket.connect':
        raise AssertionError('unexpected connection')
sys.addaudithook(guard)
import rag, ingest
assert not set(sys.modules).intersection({
    'chromadb','langchain_ollama','sentence_transformers','rank_bm25','torch'
})
assert not rag._build_pipeline.cache_info().currsize
""",
        ],
        check=True,
        timeout=30,
    )


def test_text(cfg):
    assert rag._tokenize("A, B-2! a") == ["a", "b", "2", "a"]
    assert rag._format_history([]) == "(no previous conversation)"
    assert rag._format_history(
        [("old", "x"), ("new", "y")], replace(cfg, max_history_turns=1)
    ) == ("User: new\nAssistant: y")


def test_condense(pipe):
    history = [("color?", "blue")]
    assert rag.condense_question("why?", [], pipeline=pipe) == "why?"
    pipe.llm.invoke.assert_not_called()
    pipe.llm.invoke.return_value.content = " Why blue? "
    result = rag.get_context_and_sources("why?", history, pipeline=pipe)
    assert "Assistant: blue" in pipe.llm.invoke.call_args.args[0]
    assert result["standalone_question"] == "Why blue?"
    pipe.vector_db.similarity_search.assert_called_once_with("Why blue?", k=10)
    pipe.llm.invoke.return_value.content = " "
    assert rag.condense_question("why?", history, pipeline=pipe) == "why?"
    pipe.llm.invoke.side_effect = TimeoutError
    assert rag.condense_question("why?", history, pipeline=pipe) == "why?"


def test_merge_rank_and_sources(pipe):
    other = Document(page_content="Blue sky", metadata={"source": "sky.pdf", "page": 1})
    text = Document(page_content="long\nexcerpt here")
    pipe.vector_db.similarity_search.return_value = [other, text, pipe.chunks[0]]
    pipe.reranker.predict.return_value = [1, 3, 2]
    pipe.settings = replace(pipe.settings, final_k=2, source_excerpt_length=9)
    result = rag.get_context_and_sources("color", pipeline=pipe)
    pipe.reranker.predict.assert_called_once_with(
        [("color", "Blue sky"), ("color", "long\nexcerpt here"), ("color", "Blue sky")]
    )
    assert result["context"] == "long\nexcerpt here\n\nBlue sky"
    assert result["sources"] == [
        {"label": "Unknown (Page N/A)", "excerpt": "long..."},
        {"label": "sky.pdf (Page 1)", "excerpt": "Blue sky"},
    ]


def test_empty_and_errors(pipe):
    with pytest.raises(ValueError, match="empty"):
        rag.get_context_and_sources(" ")
    pipe.vector_db.similarity_search.return_value = []
    pipe.bm25_index.get_scores.return_value = []
    assert rag.get_context_and_sources("q", pipeline=pipe)["sources"] == []
    pipe.reranker.predict.assert_not_called()
    pipe.vector_db.similarity_search.side_effect = TimeoutError
    with pytest.raises(RuntimeError, match="Retrieval failed"):
        rag.get_context_and_sources("q", pipeline=pipe)


def test_stream(pipe):
    assert list(rag.stream_answer("q", "", pipeline=pipe)) == ["Blue", " sky"]
    assert "(no relevant context found)" in pipe.llm.stream.call_args.args[0]
    pipe.llm.stream.return_value = []
    with pytest.raises(RuntimeError, match="No response"):
        rag.ask_rag("q", pipeline=pipe)
    pipe.llm.stream.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        rag.ask_rag("q", pipeline=pipe)
