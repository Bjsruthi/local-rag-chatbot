import socket
from dataclasses import fields
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

import config
import rag


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch, request):
    for field in fields(config.Settings):
        monkeypatch.delenv(field.name.upper(), raising=False)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    if not request.node.get_closest_marker("local_model"):
        # Windows asyncio uses a loopback socket pair for Streamlit.
        for name in ("connect", "connect_ex"):
            original = getattr(socket.socket, name)

            def guarded(sock, address, method=original):
                if isinstance(address, tuple) and address[0] not in (
                    "127.0.0.1",
                    "::1",
                ):
                    raise AssertionError("External network disabled")
                return method(sock, address)

            monkeypatch.setattr(socket.socket, name, guarded)
    rag._build_pipeline.cache_clear()
    yield
    rag._build_pipeline.cache_clear()


@pytest.fixture
def cfg():
    return config.load_settings()


@pytest.fixture
def pipe(cfg):
    doc = Document(page_content="Blue sky", metadata={"source": "sky.pdf", "page": 0})
    p = rag.Pipeline(cfg, Mock(), Mock(), [doc], Mock(), Mock())
    p.vector_db.similarity_search.return_value = [doc]
    p.bm25_index.get_scores.return_value = [1]
    p.reranker.predict.return_value = [1]
    p.llm.stream.return_value = [
        Mock(content="Blue"),
        Mock(content=""),
        Mock(content=" sky"),
    ]
    return p
