import json
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

import ingest
import rag

pytestmark = pytest.mark.unit


def test_directory_errors(cfg):
    with pytest.raises(FileNotFoundError):
        ingest.load_documents(loader_factory=Mock())
    cfg.data_folder.mkdir()
    (cfg.data_folder / "notes.txt").touch()
    with pytest.raises(ValueError, match="No PDF"):
        ingest.load_documents(loader_factory=Mock())


def test_empty_content(cfg):
    with pytest.raises(ValueError, match="No extractable"):
        ingest.create_vector_db([Document(page_content=" ")])
    assert not cfg.db_folder.exists()


def test_chunking(cfg):
    doc = Document(page_content="abcdefghijkl", metadata={"page": 3})
    chunks = ingest.split_documents([doc], replace(cfg, chunk_size=7, chunk_overlap=2))
    assert [c.page_content for c in chunks] == ["abcdefg", "fghijkl"]
    assert all(c.metadata == doc.metadata for c in chunks)


def test_storage(tmp_path):
    docs = [Document(page_content="a\nb\u2603", metadata={"page": i}) for i in range(2)]
    with pytest.raises(FileNotFoundError):
        rag.load_chunks(tmp_path)
    ingest.save_chunks_for_bm25(docs, tmp_path)
    assert rag.load_chunks(tmp_path) == docs
    path = tmp_path / "chunks.jsonl"
    assert len(path.read_text(encoding="utf8").splitlines()) == 2
    path.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        rag.load_chunks(tmp_path)


def test_legacy_and_incomplete(cfg):
    root = cfg.db_folder
    root.mkdir()
    (root / "chunks.pkl").write_bytes(b"never load")
    with pytest.raises(FileNotFoundError, match="--rebuild"):
        rag.get_pipeline()
    folder = root / ".rag-index-test"
    folder.mkdir()
    (folder / "ready-1.json").touch()
    with pytest.raises(FileNotFoundError, match="chunks.jsonl"):
        rag.get_pipeline()


def test_cli_failure(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ingest.py"])
    with pytest.raises(SystemExit) as exc:
        ingest.main()
    assert exc.value.code == 1
