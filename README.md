# Engineering RAG

An integrated, local-first experimentation platform for retrieval-augmented
generation over engineering documents. The repository implements the core
platform and selected Phase 2 upgrades from [IMPLEMENTATION.md](./IMPLEMENTATION.md).

## Current capabilities

- One FastAPI backend and React/Tailwind dashboard.
- Upload and parse PDF, DOCX, and UTF-8 TXT documents; scanned and low-text PDF
  pages use Tesseract OCR when available.
- Preserve extracted page, section, table-row, file metadata, and exact
  engineering values/units in stored chunks.
- Fixed-size and recursive character- or token-based chunking with size, unit,
  and overlap saved per document.
- Six selectable RAG modes: `bm25`, `dense`, `hybrid`, `rerank`, `graph`, and
  `agentic`.
- Ollama adapters configured for `nomic-embed-text` and `qwen2.5:7b`.
- Naive RAG prompts that require evidence-grounded answers and citations.
- SQLite persistence for documents, chunks, and model-specific embeddings.
- Document management, configurable chunking/retrieval, source display, and
  request timing in the chat dashboard.

## RAG modes

- `bm25`: keyword retrieval with engineering-reference normalization,
  section-heading evidence, and exact model-identifier filename scoping.
- `dense`: cosine-similarity retrieval over Ollama embeddings.
- `hybrid`: BM25 and dense results fused with Reciprocal Rank Fusion.
- `rerank`: hybrid candidate retrieval followed by a deterministic local
  lexical reranker.
- `graph`: lightweight engineering-identifier and numeric-unit entity overlap,
  with BM25 fallback; this is not a graph database.
- `agentic`: bounded deterministic routing across hybrid, dense, graph, and
  BM25 retrieval tools; this is not a free-form agent loop.

Dense vectors are generated and cached on the first dense query. BM25,
document ingestion, and the app itself do not require Ollama. Actual answer
generation always uses Ollama; the backend returns an explicit service error
if it is not running or the configured model is unavailable. No model output
or evaluation result is simulated.

## Prerequisites

- Python 3.13 (3.11+ supported by the selected dependencies).
- Node.js 20+ and npm.
- Ollama for model-backed dense retrieval and answer generation.

Install Ollama, then download the models:

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
```

Ollama should be reachable at `http://localhost:11434`. Configure a different
address or model IDs with `OLLAMA_BASE_URL`, `RAG_EMBEDDING_MODEL`, and
`RAG_GENERATION_MODEL`. `RAG_OLLAMA_TIMEOUT_SECONDS` configures the Ollama
request timeout in seconds (default: `600`) for both the application and
benchmark runner. Set it before starting the backend, for example:

```powershell
$env:RAG_OLLAMA_TIMEOUT_SECONDS = "600"
```

## Run locally

In PowerShell, from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m uvicorn app.main:app --app-dir backend --reload
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The API is at `http://localhost:8000` and its
interactive API reference is at `http://localhost:8000/docs`.

To store data outside the repository, set `RAG_DATA_DIR` to a local directory
before starting the backend. Uploaded files, SQLite records, chunks, and cached
embeddings are persisted there.

## Test

```powershell
python -m pytest backend\tests -q
```

Backend tests use a deterministic fake Ollama adapter only at the test boundary;
the application has no fake model path. The suite covers extraction, metadata
preservation, chunking, exact engineering token retrieval, cosine ranking,
document APIs, and explicit handling of unavailable Ollama.

## Current limitations

- OCR requires the Tesseract system binary and English language data. Upload
  reports a clear error if OCR is required but unavailable.
- Token chunking uses the `cl100k_base` tokenizer. Sentence-level, semantic,
  and structure-aware chunking remain future work.
- Dense search uses exact cosine scoring over persisted Ollama vectors; FAISS
  indexing is deferred.
- The reranker is lexical and deterministic, not yet a cross-encoder model.
- Graph RAG uses in-memory entity overlap over chunk text, not a graph database or relationship extraction service.
- Agentic RAG uses bounded routing rules and tool traces, not a free-form agent loop.
- Generation requires a running Ollama instance and the configured Qwen model.
- Advanced, Corrective, and Cross-encoder RAG remain future work.
