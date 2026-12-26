import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

from config import load_settings


def load_documents(data_folder=None, loader_factory=None):
    folder = (
        Path(data_folder) if data_folder is not None else load_settings().data_folder
    )
    if loader_factory is None:
        from langchain_community.document_loaders import PyPDFLoader

        loader_factory = PyPDFLoader
    documents = []

    if not folder.is_dir():
        raise FileNotFoundError(
            f"Data folder '{folder}' does not exist. "
            f"Create it and add PDF files before running ingest."
        )

    pdf_files = sorted(
        f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise ValueError(
            f"No PDF files found in '{folder}'. Add at least one PDF and try again."
        )

    for file in pdf_files:
        path = str(folder / file)
        try:
            loader = loader_factory(path)
            documents.extend(loader.load())
            print(f"  ✓ Loaded {file}")
        except Exception as e:
            logging.getLogger(__name__).debug("PDF loading failed", exc_info=True)
            print(f"  ⚠️ Skipping {file} (failed to load): {e}")

    if not documents:
        raise ValueError(
            "No documents were successfully loaded. Check that your PDFs are not "
            "corrupted, empty, or password-protected."
        )

    return documents


def split_documents(documents, settings=None):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    cfg = settings or load_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
    )
    return splitter.split_documents(documents)


def save_chunks_for_bm25(chunks, directory):
    with (Path(directory) / "chunks.jsonl").open("x", encoding="utf-8") as out:
        for doc in chunks:
            record = {"page_content": doc.page_content, "metadata": doc.metadata}
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def create_vector_db(chunks, settings=None, *, embeddings=None, rebuild=False):
    """Publish a complete new index. Existing generations are never modified."""
    cfg = settings or load_settings()
    if not chunks or not any(doc.page_content.strip() for doc in chunks):
        raise ValueError("No extractable text found in PDFs.")
    root = cfg.db_folder
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()) and not rebuild:
        raise ValueError(
            "Database folder is not empty. Use python ingest.py --rebuild "
            "to create a separate index and retain existing files."
        )

    from langchain_chroma import Chroma

    if embeddings is None:
        from langchain_ollama import OllamaEmbeddings

        embeddings = OllamaEmbeddings(
            model=cfg.embedding_model, base_url=cfg.ollama_base_url
        )

    directory = Path(tempfile.mkdtemp(prefix=".rag-index-", dir=root))
    save_chunks_for_bm25(chunks, directory)
    store = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=str(directory)
    )
    if len(store.get(include=[])["ids"]) != len(chunks):
        raise RuntimeError("Incomplete vector index")
    manifest = {"embedding_model": cfg.embedding_model, "count": len(chunks)}
    pending = directory / "pending.json"
    pending.write_text(json.dumps(manifest), encoding="utf-8")
    pending.rename(directory / f"ready-{time.time_ns()}.json")
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Build a fresh index alongside existing data",
    )
    args = parser.parse_args()
    try:
        cfg = load_settings()
        documents = load_documents(cfg.data_folder)
        print(f"Loaded {len(documents)} pages")
        chunks = split_documents(documents, cfg)
        print(f"Created {len(chunks)} chunks")
        directory = create_vector_db(chunks, cfg, rebuild=args.rebuild)
        print(f"Database created successfully in {directory}")
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
