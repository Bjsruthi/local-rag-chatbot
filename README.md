# 🤖 Local RAG Chatbot

[![CI/CD](https://github.com/Bjsruthi/local-rag-chatbot/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/Bjsruthi/local-rag-chatbot/actions/workflows/ci.yaml)
[Published image on GHCR](https://github.com/users/Bjsruthi/packages/container/package/local-rag-chatbot)

Ask questions about your PDFs in Streamlit. [Ollama](https://ollama.com) runs generation and embeddings locally without a paid API. Initial package, image and model downloads require network access.

## Features and architecture

- **Ingestion** loads PDF pages, splits them into overlapping chunks and stores embeddings in ChromaDB alongside JSON Lines records for BM25.
- **Hybrid retrieval** rewrites follow-up questions using recent session history, combines semantic and keyword matches, removes duplicates and reranks candidates with MiniLM.
- **Answers** stream into the chat with filenames, page numbers and excerpts from the retrieved chunks. Check those excerpts to verify the answer.

## 📸 Demo

**1. Asking a question**
The chat displays retrieved excerpts below the streamed answer.

<img width="1065" height="589" alt="Answer and document sources" src="https://github.com/user-attachments/assets/46b62b41-2858-4ca2-8d80-110901f2e4ad" />


**2. Follow-up question using memory**
A vague follow-up — *"explain it in simple terms"* — is automatically resolved against the previous question using conversational memory, so the assistant still knows "it" refers to the original topic without the user having to repeat it.

<img width="1057" height="742" alt="Follow-up question using chat history" src="https://github.com/user-attachments/assets/e29e9815-cc72-41e7-a3b5-4d292488b704" />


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

## Local setup with Python 3.12

Run these PowerShell commands with native Ollama running. For Docker, skip the Python environment and use the Compose instructions from the repository root.

```powershell
git clone https://github.com/Bjsruthi/local-rag-chatbot.git
cd local-rag-chatbot
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull mistral
ollama pull nomic-embed-text
```

Optionally copy `.env.example` to `.env`. Shell variables take precedence.
Relative paths resolve from the repository root. The reranker downloads on first use.

### Ingest and launch

Create `data/`, add PDFs, then run

```powershell
python ingest.py
python -m streamlit run app.py
```

For legacy `chunks.pkl` databases, restore the full source PDF collection to
`DATA_FOLDER` and run `python ingest.py --rebuild`. Pickles are never loaded.
Use the same command after changing documents, chunking or embedding models.
Each build uses a separate directory inside `DB_FOLDER`. Only the latest
completed index is selected. Earlier and unfinished builds remain on disk
and consume space. Restart the app after a rebuild.

## Project structure

| Path | Purpose |
|---|---|
| `app.py`, `rag.py` | Chat UI, retrieval and generation |
| `config.py`, `.env.example` | Settings and sample values |
| `ingest.py`, `data/`, `db/` | Indexer, local PDFs and generated indexes |
| `tests/`, `pyproject.toml` | Tests, coverage and Ruff |
| `Dockerfile`, `container_entry.py` | CPU runtime and database lock |
| `compose.yaml`, `compose.prod.yaml` | Development stack and GHCR override |
| [ci.yaml](.github/workflows/ci.yaml) | Automated checks and image publication |

## Docker Compose on Windows

Use Docker Desktop with Linux containers and current Compose supporting `!reset`.
Run PowerShell from the repository root. Create `data/` and add PDFs or set
`PDF_DIR` to an existing folder. Ingestion mounts it read-only. Choose one
mode below and keep the same shell for the shared commands.

### Development from source

```powershell
$dc = @('compose', '-f', 'compose.yaml')
docker @dc config --quiet
docker @dc build app
```

### Manual deployment from GHCR

For limited RAM, optionally set `$env:LLM_MODEL = 'qwen2.5:0.5b'`, `$env:OLLAMA_CONTEXT_LENGTH = '2048'` and `$env:OLLAMA_KEEP_ALIVE = '5s'` before deployment.
Real end-to-end RAG with the published image peaked at approximately 1.52 GiB of sampled combined container memory in this configuration. Mistral remains the default.

```powershell
$dc = @('compose', '-f', 'compose.yaml', '-f', 'compose.prod.yaml')
$env:RAG_IMAGE = 'ghcr.io/bjsruthi/local-rag-chatbot:latest'
docker @dc --profile tools config --quiet
docker @dc pull app
```

Both app and ingestion use the same published image. The override removes
the local build. The commands below reuse the selected image.

### Start Ollama and prepare models (both modes)

Stop native Ollama before starting the container. With the app stopped,
download only missing models. Adjust the pull names for any custom settings
in `.env`. The reranker cache command temporarily enables Hugging Face downloads.

```powershell
docker @dc stop app
docker @dc up -d --wait ollama
docker @dc exec ollama ollama list
$llm = if ($env:LLM_MODEL) { $env:LLM_MODEL } else { 'mistral' }
docker @dc exec ollama ollama pull $llm
docker @dc exec ollama ollama pull nomic-embed-text
docker @dc run --rm --no-deps --pull never -e HF_HUB_OFFLINE=0 app python -c "from config import load_settings; from sentence_transformers import CrossEncoder; CrossEncoder(load_settings().reranker_model)"
```

### Ingest and run (both modes)

The app holds an exclusive database lock. Stop it before ingestion.
Run ingestion once for an empty database. Skip it for an existing compatible index.
For changed documents, chunking or embedding model, substitute
`docker @dc run --rm --no-deps --pull never ingest python ingest.py --rebuild`
with the complete PDF collection.

```powershell
docker @dc stop app
docker @dc run --rm --no-deps --pull never ingest
docker @dc up -d --no-build --pull never --wait app
docker @dc ps
```

Open [Streamlit](http://localhost:8501). Stop the stack with `docker @dc stop`.
For development changes, rebuild with `docker @dc build app` and repeat the app startup command.

### Storage and rollback

Named volumes preserve Chroma, JSONL and manifests (`database`), the reranker
(`reranker`) and Ollama models (`models`). Native `db/` stays separate.
Keep the project name stable and avoid `down -v` and volume pruning.

In the GHCR session, select a published commit tag instead of the moving
`latest` tag. Back up persistent data before switching versions.

```powershell
$env:RAG_IMAGE = 'ghcr.io/bjsruthi/local-rag-chatbot:sha-88f61b22de86d02a8667e54dc71bfaa16894e9b1'
docker @dc pull app
docker @dc up -d --no-build --pull never --wait app
```

To roll back, repeat with a distinct earlier published tag and compatible
persistent data. Switching images does not restore data. The example tag
was verified for deployment. Rollback between different releases was not tested.

### Native Ollama alternative

Skip the Compose Ollama start and pull steps. Use the host's Ollama CLI
for model setup. Ensure Docker Desktop can reach the host service without
exposing it publicly. Stop the Compose Ollama service if already running.
Set the following in the same PowerShell session, cache the reranker as
above, and use `--no-deps` for all subsequent app and ingestion commands.

```powershell
$env:CONTAINER_OLLAMA_URL = "http://host.docker.internal:11434"
docker @dc run --rm --no-deps --pull never ingest
docker @dc up -d --no-deps --no-build --pull never app
```

### Container troubleshooting

- Check `docker @dc logs app ollama`. A healthy Streamlit HTTP endpoint
  confirms the web process only. Check the UI, index and model availability
  separately. Ollama health checks its API, not installed models.
- For missing models check `docker @dc exec ollama ollama list` and
  repeat the cache command with the app stopped. For a busy database,
  stop the app and wait for any ingestion to finish.
- For out-of-memory or disk errors, check Docker Desktop resource limits
  and disk image location. Free space or move the disk through Desktop
  settings before retrying. If port 8501 is occupied, stop the other UI.

## GitHub Actions CI/CD

Pushes to `feature/**` and `main`, pull requests targeting `main` and manual
runs check dependencies, Ruff, pytest and the 80% coverage threshold.
CI then validates base Compose, builds the image and checks non-root
execution and Streamlit HTTP health. Only successful CI on a push to
`main` publishes `latest` and `sha-<full-commit-SHA>` to GHCR.
Deployment is manual.

## Automated tests

The 35-test suite previously achieved approximately 90.49% coverage.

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
