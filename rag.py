import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PureWindowsPath

from config import Settings, load_settings


@dataclass
class Pipeline:
    settings: Settings
    vector_db: object
    llm: object
    chunks: list
    bm25_index: object
    reranker: object


def _check_db_exists(settings=None):
    root = (settings or load_settings()).db_folder
    latest = max(
        root.glob(".rag-index-*/ready-*.json"), key=lambda p: p.name, default=None
    )
    if latest is None:
        if (root / "chunks.pkl").exists():
            raise FileNotFoundError(
                "Legacy pickle index. Restore source PDFs and run python ingest.py --rebuild."
            )
        raise FileNotFoundError(
            "No completed index. Run python ingest.py (use --rebuild for a nonempty folder)."
        )
    for name in ("chunks.jsonl", "chroma.sqlite3"):
        if not (latest.parent / name).is_file():
            raise FileNotFoundError(f"Missing {name}. Run python ingest.py --rebuild.")
    return latest


def load_chunks(directory):
    from langchain_core.documents import Document

    with (Path(directory) / "chunks.jsonl").open(encoding="utf-8") as source:
        return [Document(**json.loads(line)) for line in source]


@lru_cache(maxsize=1)
def _build_pipeline(cfg, manifest):
    from langchain_chroma import Chroma
    from langchain_ollama import ChatOllama, OllamaEmbeddings
    from rank_bm25 import BM25Okapi

    info = json.loads(manifest.read_text(encoding="utf-8"))
    chunks = load_chunks(manifest.parent)
    if (
        not chunks
        or info["count"] != len(chunks)
        or info["embedding_model"] != cfg.embedding_model
    ):
        raise ValueError(
            "Index does not match configuration. Run python ingest.py --rebuild."
        )
    embeddings = OllamaEmbeddings(
        model=cfg.embedding_model, base_url=cfg.ollama_base_url
    )
    store = Chroma(
        persist_directory=str(manifest.parent),
        embedding_function=embeddings,
        create_collection_if_not_exists=False,
    )
    if len(store.get(include=[])["ids"]) != len(chunks):
        raise ValueError("Incomplete index. Run python ingest.py --rebuild.")
    llm = ChatOllama(
        model=cfg.llm_model,
        base_url=cfg.ollama_base_url,
        temperature=cfg.llm_temperature,
    )
    bm25 = BM25Okapi([_tokenize(doc.page_content) for doc in chunks])
    from sentence_transformers import CrossEncoder

    return Pipeline(cfg, store, llm, chunks, bm25, CrossEncoder(cfg.reranker_model))


def get_pipeline(settings=None):
    cfg = settings or load_settings()
    return _build_pipeline(cfg, _check_db_exists(cfg))


def _tokenize(text: str):
    return re.findall(r"\w+", text.lower())


condense_prompt = """
Given the conversation history and a follow-up question, rewrite the
follow-up question as a standalone question that contains all necessary
context. If the follow-up question is already standalone, return it unchanged.
Respond with ONLY the rewritten question, nothing else.

Chat History:
{chat_history}

Follow-up Question:
{question}

Standalone Question:
"""

answer_prompt = """
You are an AI assistant answering questions about a set of documents.

Answer ONLY using the provided context. Use the chat history only to
understand what the user is referring to (e.g. pronouns like "it" or "that").

If the answer is not found in the context, reply exactly:
"I couldn't find the answer in the provided documents."

Chat History:
{chat_history}

Context:
{context}

Question:
{question}

Answer:
"""


def _format_history(chat_history, settings=None):
    """chat_history: list of (question, answer) tuples -> readable text block."""
    if not chat_history:
        return "(no previous conversation)"

    recent = chat_history[-(settings or load_settings()).max_history_turns :]
    lines = []
    for q, a in recent:
        lines.append(f"User: {q}")
        lines.append(f"Assistant: {a}")
    return "\n".join(lines)


def condense_question(question: str, chat_history: list, *, pipeline=None) -> str:
    """Rewrite a follow-up question into a standalone one, if needed."""
    if not chat_history:
        return question

    pipeline = pipeline or get_pipeline()
    try:
        prompt = condense_prompt.format(
            chat_history=_format_history(chat_history, pipeline.settings),
            question=question,
        )
        standalone = pipeline.llm.invoke(prompt).content.strip()
        return standalone if standalone else question
    except Exception:
        logging.getLogger(__name__).debug("Question condensation failed", exc_info=True)
        # If condensing fails for any reason, fall back to the raw question
        # rather than breaking retrieval entirely.
        return question


def _doc_key(doc):
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)


def hybrid_retrieve(query: str, k=None, fetch_k=None, *, pipeline=None):
    pipeline = pipeline or get_pipeline()
    k = pipeline.settings.final_k if k is None else k
    fetch_k = pipeline.settings.fetch_k if fetch_k is None else fetch_k

    # 1. Semantic search via Chroma
    vector_docs = pipeline.vector_db.similarity_search(query, k=fetch_k)

    # 2. Keyword search via BM25
    tokenized_query = _tokenize(query)
    bm25_scores = pipeline.bm25_index.get_scores(tokenized_query)
    top_bm25_idx = sorted(
        range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
    )[:fetch_k]
    bm25_docs = [pipeline.chunks[i] for i in top_bm25_idx]

    # 3. Merge + dedupe candidates from both retrievers
    merged = {}
    for doc in vector_docs + bm25_docs:
        merged[_doc_key(doc)] = doc
    candidates = list(merged.values())

    if not candidates:
        return []

    # 4. Cross-encoder reranking: scores each (query, chunk) pair directly,
    #    which is far more accurate than embedding-similarity alone.
    pairs = [(query, doc.page_content) for doc in candidates]
    scores = pipeline.reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, scores, strict=False), key=lambda pair: pair[1], reverse=True
    )
    return [doc for doc, score in ranked[:k]]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_context_and_sources(
    question: str, chat_history: list | None = None, *, pipeline=None
):
    """
    Runs the full retrieval pipeline (condense -> hybrid search -> rerank)
    and returns everything needed to generate + display an answer.
    """
    chat_history = chat_history or []

    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    pipeline = pipeline or get_pipeline()
    limit = pipeline.settings.source_excerpt_length
    standalone_question = condense_question(question, chat_history, pipeline=pipeline)

    try:
        docs = hybrid_retrieve(standalone_question, pipeline=pipeline)
    except Exception as e:
        raise RuntimeError("Retrieval failed. Check Ollama and the index.") from e

    context = "\n\n".join(doc.page_content for doc in docs)

    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        page_display = page + 1 if isinstance(page, int) else "N/A"
        excerpt = doc.page_content.strip().replace("\n", " ")
        if len(excerpt) > limit:
            excerpt = excerpt[:limit].rsplit(" ", 1)[0] + "..."
        sources.append(
            {
                "label": f"{PureWindowsPath(source).name} (Page {page_display})",
                "excerpt": excerpt,
            }
        )

    return {
        "standalone_question": standalone_question,
        "context": context,
        "sources": sources,
    }


def stream_answer(
    question: str, context: str, chat_history: list | None = None, *, pipeline=None
):
    """
    Generator that yields the answer token-by-token as it streams from Ollama.
    Kept separate from retrieval so the UI can show retrieval status, then
    switch to a live-typing answer.
    """
    chat_history = chat_history or []

    pipeline = pipeline or get_pipeline()
    final_prompt = answer_prompt.format(
        chat_history=_format_history(chat_history, pipeline.settings),
        context=context if context.strip() else "(no relevant context found)",
        question=question,
    )

    for chunk in pipeline.llm.stream(final_prompt):
        if chunk.content:
            yield chunk.content


def ask_rag(question: str, chat_history: list | None = None, *, pipeline=None):
    """Non-streaming convenience wrapper (used by the CLI test below)."""
    pipeline = pipeline or get_pipeline()
    result = get_context_and_sources(question, chat_history, pipeline=pipeline)
    answer = "".join(
        stream_answer(question, result["context"], chat_history, pipeline=pipeline)
    )
    if not answer.strip():
        raise RuntimeError("No response generated. Check the Ollama model.")
    return answer, result["sources"]


# Test
if __name__ == "__main__":
    history = []

    while True:
        question = input("\nAsk a question (type exit to quit): ")

        if question.lower() == "exit":
            break

        if not question.strip():
            continue

        try:
            answer, sources = ask_rag(question, history)
        except Exception as e:
            logging.getLogger(__name__).debug("CLI request failed", exc_info=True)
            print(f"\n❌ Error: {e}")
            continue

        print("\nAnswer:\n")
        print(answer)

        print("\nSources:")
        if sources:
            for src in sources:
                print("-", src["label"])
        else:
            print("(none)")

        history.append((question, answer))
