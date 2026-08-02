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
- Python 3.10+
- [Ollama](https://ollama.com) installed and running

### 2. Pull the required Ollama models
```bash
ollama pull mistral
ollama pull nomic-embed-text
```

### 3. Clone and install
```bash
git clone https://github.com/yourusername/local-rag-chatbot.git
cd local-rag-chatbot
pip install -r requirements.txt
```

### 4. Add your documents
Place PDF files into the `data/` folder.

### 5. Build the vector database
```bash
python ingest.py
```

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

## Future Improvements

- Support for DOCX and TXT files
- Persistent chat history
- Docker deployment
- User authentication
- Multi-document collections

---

## License

This project is intended for learning and educational purposes.
