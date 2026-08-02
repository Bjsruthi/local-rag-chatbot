from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

import os
import pickle

DATA_FOLDER = "data"

DB_FOLDER = "db"

CHUNKS_PATH = os.path.join(DB_FOLDER, "chunks.pkl")

EMBEDDING_MODEL = "nomic-embed-text"


def load_documents():
    documents = []

    if not os.path.isdir(DATA_FOLDER):
        raise FileNotFoundError(
            f"Data folder '{DATA_FOLDER}' does not exist. "
            f"Create it and add PDF files before running ingest."
        )

    pdf_files = sorted(f for f in os.listdir(DATA_FOLDER) if f.endswith(".pdf"))

    if not pdf_files:
        raise ValueError(
            f"No PDF files found in '{DATA_FOLDER}'. Add at least one PDF and try again."
        )

    for file in pdf_files:
        path = os.path.join(DATA_FOLDER, file)
        try:
            loader = PyPDFLoader(path)
            documents.extend(loader.load())
            print(f"  ✓ Loaded {file}")
        except Exception as e:
            print(f"  ⚠️ Skipping {file} (failed to load): {e}")

    if not documents:
        raise ValueError(
            "No documents were successfully loaded. Check that your PDFs are not "
            "corrupted, empty, or password-protected."
        )

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    return splitter.split_documents(documents)


def create_vector_db(chunks):

    os.makedirs(DB_FOLDER, exist_ok=True)

    try:
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL
        )

        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_FOLDER
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to create vector database. Is Ollama running and is the "
            f"'{EMBEDDING_MODEL}' model pulled? (ollama pull {EMBEDDING_MODEL})\n"
            f"Original error: {e}"
        )


def save_chunks_for_bm25(chunks):
    """
    Persist the raw chunk objects to disk so rag.py can build a BM25
    keyword-search index at query time without re-parsing the PDFs.
    """
    os.makedirs(DB_FOLDER, exist_ok=True)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)


def main():

    try:
        print("Loading PDFs...")
        documents = load_documents()
        print(f"Loaded {len(documents)} pages")

        print("Splitting documents...")
        chunks = split_documents(documents)
        print(f"Created {len(chunks)} chunks")

        print("Generating embeddings...")
        create_vector_db(chunks)

        print("Saving chunks for BM25 keyword index...")
        save_chunks_for_bm25(chunks)

        print("\nDatabase created successfully!")

    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\n❌ Ingestion failed: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()