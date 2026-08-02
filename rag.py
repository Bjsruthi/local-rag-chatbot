import os
import re
import pickle

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

DB_FOLDER = "db"
CHUNKS_PATH = os.path.join(DB_FOLDER, "chunks.pkl")

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "mistral"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

FINAL_K = 3
FETCH_K = 10
MAX_HISTORY_TURNS = 4


def _check_db_exists():
    if not os.path.isdir(DB_FOLDER) or not os.listdir(DB_FOLDER):
        raise FileNotFoundError(
            f"Vector database not found in '{DB_FOLDER}'. "
            f"Run ingest.py first to build it."
        )
    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"'{CHUNKS_PATH}' not found. Re-run ingest.py (it now also saves "
            f"chunks needed for hybrid/BM25 search)."
        )


_check_db_exists()

# ---------------------------------------------------------------------------
# Load models / indexes once at import time
# ---------------------------------------------------------------------------

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

vector_db = Chroma(
    persist_directory=DB_FOLDER,
    embedding_function=embeddings
)

llm = ChatOllama(model=LLM_MODEL, temperature=0)

# --- BM25 keyword index (lexical / exact-term retrieval) -------------------
with open(CHUNKS_PATH, "rb") as f:
    _all_chunks = pickle.load(f)


def _tokenize(text: str):
    return re.findall(r"\w+", text.lower())


_bm25_corpus = [_tokenize(doc.page_content) for doc in _all_chunks]
bm25_index = BM25Okapi(_bm25_corpus)

# --- Cross-encoder reranker (scores query/chunk relevance directly) --------
reranker = CrossEncoder(RERANKER_MODEL)


condense_prompt = PromptTemplate.from_template(
    """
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
)

answer_prompt = PromptTemplate.from_template(
    """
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
)


def _format_history(chat_history):
    """chat_history: list of (question, answer) tuples -> readable text block."""
    if not chat_history:
        return "(no previous conversation)"

    recent = chat_history[-MAX_HISTORY_TURNS:]
    lines = []
    for q, a in recent:
        lines.append(f"User: {q}")
        lines.append(f"Assistant: {a}")
    return "\n".join(lines)


def condense_question(question: str, chat_history: list) -> str:
    """Rewrite a follow-up question into a standalone one, if needed."""
    if not chat_history:
        return question

    try:
        prompt = condense_prompt.format(
            chat_history=_format_history(chat_history),
            question=question
        )
        standalone = llm.invoke(prompt).content.strip()
        return standalone if standalone else question
    except Exception:
        # If condensing fails for any reason, fall back to the raw question
        # rather than breaking retrieval entirely.
        return question

def _doc_key(doc):
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)


def hybrid_retrieve(query: str, k: int = FINAL_K, fetch_k: int = FETCH_K):

    # 1. Semantic search via Chroma
    vector_docs = vector_db.similarity_search(query, k=fetch_k)

    # 2. Keyword search via BM25
    tokenized_query = _tokenize(query)
    bm25_scores = bm25_index.get_scores(tokenized_query)
    top_bm25_idx = sorted(
        range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
    )[:fetch_k]
    bm25_docs = [_all_chunks[i] for i in top_bm25_idx]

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
    scores = reranker.predict(pairs)

    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, score in ranked[:k]]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_context_and_sources(question: str, chat_history: list = None):
    """
    Runs the full retrieval pipeline (condense -> hybrid search -> rerank)
    and returns everything needed to generate + display an answer.
    """
    chat_history = chat_history or []

    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    standalone_question = condense_question(question, chat_history)

    try:
        docs = hybrid_retrieve(standalone_question)
    except Exception as e:
        raise RuntimeError(f"Retrieval failed: {e}")

    context = "\n\n".join(doc.page_content for doc in docs)

    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        page_display = page + 1 if isinstance(page, int) else "N/A"
        excerpt = doc.page_content.strip().replace("\n", " ")
        if len(excerpt) > 300:
            excerpt = excerpt[:300].rsplit(" ", 1)[0] + "..."
        sources.append({
            "label": f"{os.path.basename(source)} (Page {page_display})",
            "excerpt": excerpt
        })

    return {
        "standalone_question": standalone_question,
        "context": context,
        "sources": sources,
    }


def stream_answer(question: str, context: str, chat_history: list = None):
    """
    Generator that yields the answer token-by-token as it streams from Ollama.
    Kept separate from retrieval so the UI can show retrieval status, then
    switch to a live-typing answer.
    """
    chat_history = chat_history or []

    final_prompt = answer_prompt.format(
        chat_history=_format_history(chat_history),
        context=context if context.strip() else "(no relevant context found)",
        question=question
    )

    try:
        for chunk in llm.stream(final_prompt):
            if chunk.content:
                yield chunk.content
    except Exception as e:
        yield f"\n\n[Error while streaming response: {e}]"


def ask_rag(question: str, chat_history: list = None):
    """Non-streaming convenience wrapper (used by the CLI test below)."""
    result = get_context_and_sources(question, chat_history)
    answer = "".join(stream_answer(question, result["context"], chat_history))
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