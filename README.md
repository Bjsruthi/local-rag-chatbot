# 🤖 Local RAG Chatbot

A fully local chatbot that answers questions about your own PDF documents which is powered by open-source LLMs running on [Ollama](https://ollama.com), with no external API calls or data leaving your machine.

Ask a question, get a grounded answer with cited sources, and ask natural follow-up questions ("explain it simply") without repeating context as the assistant remembers the conversation.

---

## ✨ Features

- **Retrieval-Augmented Generation (RAG)** — answers are generated only from your ingested documents, not the model's general knowledge.
- **Hybrid retrieval** — combines BM25 keyword search with semantic vector search (ChromaDB), then reranks candidates with a cross-encoder (`ms-marco-MiniLM-L-6-v2`) for higher-precision context selection.
- **Conversational memory** — follow-up questions like *"explain it simply"* or *"what about page 2?"* are automatically rewritten into standalone questions using recent chat history before retrieval.
- **Streaming responses** — answers appear token-by-token in real time instead of waiting for the full response.
- **Source attribution** — every answer shows the exact document, page number, and excerpt it was grounded in.
- **100% local** — no OpenAI/Anthropic API key required. Runs entirely on your machine via Ollama.

---

## 📸 Demo

**1. Asking a question**
A question is answered using only the retrieved document context, streamed live, with the exact source page and excerpt shown below the answer.

<img width="1065" height="589" alt="image" src="https://github.com/user-attachments/assets/46b62b41-2858-4ca2-8d80-110901f2e4ad" />


**2. Follow-up question using memory**
A vague follow-up — *"explain it in simple terms"* — is automatically resolved against the previous question using conversational memory, so the assistant still knows "it" refers to the original topic without the user having to repeat it.

<img width="1057" height="742" alt="image" src="https://github.com/user-attachments/assets/e29e9815-cc72-41e7-a3b5-4d292488b704" />


---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| LLM | Mistral (via Ollama) |
| Embeddings | `nomic-embed-text` (via Ollama) |
| Vector store | ChromaDB |
| Keyword search | BM25 (`rank_bm25`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Orchestration | LangChain |
| UI | Streamlit |

---

## 🚀 Setup

### 1. Prerequisites
- Python 3.12
- [Ollama](https://ollama.com) installed and running

### 2. Pull the required Ollama models
```bash
ollama pull mistral
ollama pull nomic-embed-text
```

### 3. Clone and install
```bash
git clone https://github.com/Bjsruthi/local-rag-chatbot.git
cd local-rag-chatbot
pip install -r requirements.txt
```

For development, install `requirements-dev.txt` in your virtual environment.
Optionally copy `.env.example` to `.env` beside `config.py`. Process environment
variables take precedence. Relative paths resolve from the repository root.
The reranker may need an initial download before offline use.

### 4. Add your documents
Place PDF files into the `data/` folder.

### 5. Build the vector database
```bash
python ingest.py
```

For legacy `chunks.pkl` databases, restore the full source PDF collection to
`DATA_FOLDER` and run `python ingest.py --rebuild`. Pickles are never loaded.
Use the same command after changing documents, chunking or embedding models.
Each build uses a separate directory inside `DB_FOLDER`. Only the latest
completed index is selected. Earlier and unfinished builds remain on disk
and consume space. Restart the app after a rebuild.

### 6. Launch the chatbot
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
.
├── app.py              # Streamlit chat UI (streaming, memory, source display)
├── rag.py               # Retrieval pipeline: hybrid search, reranking, memory, streaming
├── ingest.py             # PDF loading, chunking, embedding, and BM25 index preparation
├── requirements.txt
├── data/                 # Your source PDFs (not committed)
└── db/                   # Generated vector DB + BM25 chunk store (not committed)
```
---

## Docker Compose on Windows

Use Docker Desktop in Linux container mode with Compose v2 or newer.
Allow roughly 20?25 GB free on Docker's disk and 16 GB system RAM with
8?10 GB available to Docker for Mistral. These are estimates. On smaller
machines consider a smaller local model and close other memory-heavy apps.

Run in PowerShell from the repository root. Compose reads model names and
tuning settings from the shell or optional project `.env`. Container paths
are fixed. Put PDFs in `./data` (create it first) or set `PDF_DIR` to an
existing directory. Only ingestion mounts this directory, read-only.

```powershell
docker compose config --quiet
docker compose build app
docker compose up -d --wait ollama
```

When ready to download models, run these commands once. Substitute your
configured Ollama model names if changed. The last command temporarily
enables network access for the reranker cache. Normal startup is offline
for Hugging Face.

```powershell
docker compose exec ollama ollama pull mistral
docker compose exec ollama ollama pull nomic-embed-text
docker compose run --rm --no-deps -e HF_HUB_OFFLINE=0 app python -c "from config import load_settings; from sentence_transformers import CrossEncoder; CrossEncoder(load_settings().reranker_model)"
```

Build the index and open http://localhost:8501 after startup.

```powershell
docker compose run --rm ingest
docker compose up -d --wait app
docker compose ps
```

The tools profile runs only when explicitly requested. A Linux directory
lock prevents the app and ingestion from opening the database concurrently.
For changed documents or embedding settings, use the complete PDF collection.

```powershell
docker compose stop app
docker compose run --rm ingest python ingest.py --rebuild
docker compose up -d app
```

After code changes use `docker compose up -d --build app`. Stop services
with `docker compose stop`. Named volumes hold Chroma, JSONL and generation
manifests (`database`), reranker files (`reranker`) and Ollama models
(`models`). The native `db/` remains separate. Previous generations consume
space. Keep the Compose project name stable and avoid `down -v` or volume
pruning, which can destroy indexes and models.

### Native Ollama alternative

Skip the Compose Ollama start and pull steps. Use the host's Ollama CLI
for model setup. Ensure Docker Desktop can reach the host service without
exposing it publicly. Stop the Compose Ollama service if already running.
Set the following in the same PowerShell session, cache the reranker as
above, and use `--no-deps` for all subsequent app and ingestion commands.

```powershell
$env:CONTAINER_OLLAMA_URL = "http://host.docker.internal:11434"
docker compose run --rm --no-deps ingest
docker compose up -d --no-deps app
```

### Container troubleshooting

- Check `docker compose logs app ollama`. A healthy Streamlit HTTP endpoint
  confirms the web process only. Check the UI, index and model availability
  separately. Ollama health checks its API, not installed models.
- For missing models check `docker compose exec ollama ollama list` and
  repeat the cache command with the app stopped. For a busy database,
  stop the app and wait for any ingestion to finish.
- For out-of-memory or disk errors, check Docker Desktop resource limits
  and disk image location. Free space or move the disk through Desktop
  settings before retrying. If port 8501 is occupied, stop the other UI.

## Automated tests

With the Python 3.12 virtual environment activated, run from the repository root

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m pytest --cov=config --cov=ingest --cov=rag --cov=app --cov-report=term-missing --cov-report=xml --cov-fail-under=80
```

The suite creates synthetic PDFs and temporary indexes. It needs no Ollama
server or model downloads. Coverage is written to `coverage.xml`.
Use `-m unit`, `-m integration` or `-m ui` to select a group.
The reserved `local_model` marker is excluded by default.

## Code quality

From the same environment, run these checks before committing, followed by
the default pytest command above.

```bash
python -m ruff check .
python -m ruff format --check .
```

Apply safe lint fixes with `python -m ruff check --fix .` and format files
with `python -m ruff format .`. Review the diff and rerun the checks.

Importing `PyPDFLoader` emits a package-wide deprecation warning from
`langchain-community`. PDF ingestion still works. A replacement needs to
preserve page text and metadata used for citations.

## Future Improvements

- Support for DOCX and TXT files
- Persistent chat history
- User authentication
- Multi-document collections

---

## License

This project is intended for learning and educational purposes.
