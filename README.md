# Runbook RAG

An **Engineering Runbook & Architecture RAG Assistant** that answers technical questions strictly from indexed PDF and Markdown documentation, complete with inline citations, streaming responses, and a document management UI.

---

## Architecture & Tech Stack

- **Backend (`backend/`)**: FastAPI (`uvicorn`), Python 3.12
  - **Embeddings & Vector Store**: Ollama (`nomic-embed-text`) + ChromaDB (`runbook_chunks`, cosine similarity)
  - **Sparse Search**: `rank-bm25` (`BM25Okapi`)
  - **Hybrid Fusion & Reranking**: Reciprocal Rank Fusion (RRF, $k=60$) + FlashRank cross-encoder (`ms-marco-MiniLM-L-12-v2`) with a confidence threshold guardrail (`0.35`)
  - **LLM Generation**: Ollama (`llama3.2`) via the OpenAI-compatible API, streamed over Server-Sent Events (SSE)
- **Frontend (`frontend/`)**: Angular 22 (`runbook-ui`), served in production by Nginx (`frontend/nginx.conf`) with `/api/` reverse-proxied to the backend
- **Evaluation (`backend/eval.py`)**: Ragas (`ContextPrecision`, `Faithfulness`) using `qwen2.5:7b` as the evaluator model

---

## Key Features

- **Hybrid Retrieval**: Combines dense vector search (ChromaDB) and sparse keyword search (BM25) via RRF, then reranks candidates with FlashRank.
- **Hallucination Guardrail**: Short-circuits with *"No relevant documentation found in the indexed runbooks."* if the top reranked chunk falls below the minimum score threshold (`0.35`).
- **Inline Document Filtering**: Scope queries to a specific file using `@filename.pdf` or `@filename.md` in the prompt (or via `filter_doc`).
- **Streaming Citations**: Emits retrieved source chunks first, followed by token-by-token SSE streaming with bracketed citations (`[1]`, `[2]`).
- **Upload & Re-index**: Upload `.pdf` or `.md` files via `/api/ingest` to rebuild the ChromaDB and BM25 indexes on the fly.

---

## Project Structure

```text
runbook-rag/
├── docker-compose.yml        # Multi-container orchestration (backend + frontend)
├── backend/
│   ├── Dockerfile            # Python 3.12-slim API container
│   ├── requirements.txt      # Python dependencies
│   ├── main.py               # FastAPI app (/api/documents, /api/ingest, /api/chat)
│   ├── ingest.py             # PDF/MD chunking (800/150) -> ChromaDB + BM25 index
│   ├── retriever.py          # HybridRetriever (ChromaDB + BM25 + RRF + FlashRank)
│   ├── eval.py               # Ragas evaluation script
│   ├── eval_dataset.json     # Evaluation Q&A dataset
│   ├── data/                 # Source PDF / Markdown runbooks
│   └── storage/              # Persisted ChromaDB & bm25_index.pkl
└── frontend/
    ├── Dockerfile            # Multi-stage Node 22 build -> Nginx Alpine
    ├── nginx.conf            # SPA routing + /api/ reverse proxy to backend:8000
    ├── proxy.conf.json       # Local dev proxy for ng serve
    ├── package.json          # Angular 22 dependencies
    └── src/                  # Angular UI source
```

---

## Prerequisites

1. **Ollama** running locally on port `11434` with the required models pulled:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2
   # Optional (only needed for backend/eval.py):
   ollama pull qwen2.5:7b
   ```
2. **Docker & Docker Compose** (for containerized setup), or **Python 3.12** + **Node.js 22** (for local development).

---

## Running with Docker

From the project root:

```bash
docker compose up --build
```

- **Frontend UI**: http://localhost:4200
- **Backend API**: http://localhost:8000

`docker-compose.yml` mounts `./backend/data` and `./backend/storage` into the backend container and connects to Ollama on the host via `host.docker.internal:11434`.

To stop the containers:

```bash
docker compose down
```

---

## Running Locally (Development)

### 1. Backend

Activate the Python 3.12 virtual environment and start the FastAPI server:

```bash
cd backend
source .venv312/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

To manually (re)index files in `backend/data/`:

```bash
python ingest.py
```

To run the Ragas evaluation suite:

```bash
python eval.py
```

### 2. Frontend

In a separate terminal:

```bash
cd frontend
npx ng serve --proxy-config proxy.conf.json
```

Open http://localhost:4200 in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/documents` | List all indexed documents and chunk counts |
| `POST` | `/api/ingest` | Upload `.pdf` / `.md` files and rebuild indexes |
| `POST` | `/api/chat` | Stream RAG answer + citations via SSE (`query`, `filter_doc`, `top_k`) |
