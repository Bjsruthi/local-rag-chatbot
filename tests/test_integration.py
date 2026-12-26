import sys
from unittest.mock import Mock

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import ingest
import rag

pytestmark = pytest.mark.integration


@pytest.fixture
def pdf(cfg):
    cfg.data_folder.mkdir()
    path = cfg.data_folder / "colors.PDF"
    writer = PdfWriter()
    for text in ("Blue sky", "Green forest", "Red apple"):
        page = writer.add_blank_page(width=200, height=200)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page["/Resources"][NameObject("/Font")] = DictionaryObject(
            {NameObject("/F1"): font}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode())
        page.replace_contents(stream)
    writer.write(str(path))
    return path


def test_pdf_discovery(pdf):
    (pdf.parent / "broken.pdf").write_bytes(b"invalid")
    assert [d.page_content.strip() for d in ingest.load_documents()] == [
        "Blue sky",
        "Green forest",
        "Red apple",
    ]
    pdf.unlink()
    with pytest.raises(ValueError, match="successfully loaded"):
        ingest.load_documents()


class Colors:
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float(word in text.lower()) for word in ("blue", "green", "red")]


def test_index_lifecycle(pdf, cfg, monkeypatch):
    import langchain_ollama

    models = Mock()
    models.CrossEncoder.return_value.predict.side_effect = lambda pairs: [
        float("sky" in text) for _, text in pairs
    ]
    llm = Mock()
    llm.stream.return_value = [Mock(content="Blue"), Mock(content=" sky")]
    monkeypatch.setitem(sys.modules, "sentence_transformers", models)
    monkeypatch.setattr(
        langchain_ollama, "OllamaEmbeddings", Mock(return_value=Colors())
    )
    monkeypatch.setattr(langchain_ollama, "ChatOllama", Mock(return_value=llm))
    monkeypatch.setattr(sys, "argv", ["ingest.py"])
    ingest.main()
    first = rag._check_db_exists()
    chunks = rag.load_chunks(first.parent)
    assert len(chunks) == 3
    with pytest.raises(ValueError, match="--rebuild"):
        ingest.create_vector_db(chunks)
    broken = Mock()
    broken.embed_documents.side_effect = RuntimeError("embedding failure")
    with pytest.raises(RuntimeError, match="embedding failure"):
        ingest.create_vector_db(chunks, embeddings=broken, rebuild=True)
    assert rag._check_db_exists() == first
    models.CrossEncoder.assert_not_called()
    pipe = rag.get_pipeline()
    assert rag.get_pipeline() is pipe
    models.CrossEncoder.assert_called_once_with(cfg.reranker_model)
    assert (
        pipe.vector_db.similarity_search("green", k=1)[0].page_content == "Green forest"
    )
    assert pipe.bm25_index.get_scores(["sky"]).argmax() == 0
    assert rag.hybrid_retrieve("green sky", k=1, fetch_k=1) == [chunks[0]]
    answer, sources = rag.ask_rag("green sky")
    assert answer == "Blue sky"
    assert sources[0]["label"] == f"{pdf.name} (Page 1)"
    assert "Blue sky" in llm.stream.call_args.args[0]
    second = ingest.create_vector_db(chunks, rebuild=True)
    assert second != first.parent and first.exists()
    new = rag.get_pipeline()
    assert new is not pipe
    assert len(new.vector_db.get(include=[])["ids"]) == len(chunks)
