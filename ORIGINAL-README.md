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
- Nine selectable chunking strategies with per-document configuration and
  metadata.
- Six registered embedding models covering Ollama dense/Matryoshka, local
  dense Sentence Transformers, and learned sparse SPLADE embeddings.
- Thirteen selectable retrieval strategies, including BM25, dense, sparse,
  hybrid, reranking, MMR, self-query, multi-vector, ensemble, iterative,
  agentic, and graph retrieval.
- Ollama adapters configured for `nomic-embed-text` and `qwen2.5:7b`, plus an
  optional Gemini answer-generation provider.
- Naive RAG prompts that require evidence-grounded answers and citations.
- SQLite persistence for documents, chunks, and model-specific embeddings.
- A frozen 50-question evaluation set, a single-configuration answer baseline,
  and a retrieval-only matrix runner that reports metrics by question category.
- Document management, configurable chunking/retrieval, source display, and
  request timing in the chat dashboard.

## Chunking strategies

| Strategy | Behavior | Ollama required |
|---|---|---|
| `fixed` | Character- or token-sized windows; preserves table rows. | No |
| `recursive` | Splits hierarchically on paragraphs, lines, and sentences. | No |
| `sliding_window` | Fixed-size windows with configurable, typically heavy overlap. | No |
| `sentence` | Packs complete sentences within a size budget. | No |
| `structure_aware` | Uses section structure and preserves engineering tables. | No |
| `semantic` | Groups sentences by adjacent-sentence embedding similarity. | Yes |
| `parent_child` | Indexes smaller child chunks while retaining larger parent context. | No |
| `sentence_window` | Indexes sentences and expands hits to their neighboring sentence window. | No |
| `contextual` | Adds an Ollama-generated situating context to recursive chunks. | Yes, unless context mode is off |

Fixed, recursive, sliding-window, sentence, structure-aware, semantic,
parent-child, and contextual chunking support character or `cl100k_base` token
sizing. Sentence-window sizing is measured in sentences. Each strategy exposes
its own parameters in the UI and API.

## Embedding models

| Registry ID | Type | Default dimensions | Provider |
|---|---|---:|---|
| `ollama:nomic-embed-text` | Dense, Matryoshka | 768 (optional 128/256/512) | Ollama |
| `ollama:mxbai-embed-large` | Dense | 1024 | Ollama |
| `sentence-transformers/all-MiniLM-L6-v2` | Dense | 384 | Local Sentence Transformers |
| `sentence-transformers/all-mpnet-base-v2` | Dense | 768 | Local Sentence Transformers |
| `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` | Dense | 384 | Local Sentence Transformers |
| `naver/splade-cocondenser-ensembledistil` | Sparse | — | Local Transformers / SPLADE |

The local Sentence Transformers and SPLADE models are optional providers; their
runtime packages are not part of the minimal `backend/requirements.txt`.
Install the corresponding provider dependencies before selecting them. BGE
small is not currently registered as an embedding model; the BGE reranker is a
separate retrieval option.

## Retrieval strategies

- `bm25`: keyword retrieval with engineering-reference normalization,
  section-heading evidence, and exact model-identifier filename scoping.
- `dense`: cosine-similarity retrieval over the selected dense embedder.
- `sparse`: learned sparse SPLADE scoring.
- `hybrid`: BM25 and dense results fused with Reciprocal Rank Fusion.
- `dense_sparse`: dense and SPLADE rankings fused with RRF.
- `rerank`: hybrid candidates followed by lexical, cross-encoder, or Ollama
  reranking.
- `mmr`: maximal marginal relevance for diverse dense results.
- `self_query`: Ollama query interpretation with metadata filters.
- `multi_vector`: retrieves generated summaries/questions and returns parent
  chunks.
- `ensemble`: weighted score fusion across configured retrievers.
- `iterative`: bounded retrieval/reasoning steps using Ollama.
- `graph`: lightweight engineering-identifier and numeric-unit entity overlap,
  with BM25 fallback; this is not a graph database.
- `agentic`: bounded deterministic routing across hybrid, dense, graph, and
  BM25 retrieval tools; this is not a free-form agent loop.

Dense vectors are generated and cached on the first dense query. The app,
BM25, and non-Ollama chunkers do not require Ollama. The default Nomic
embeddings, semantic/contextual chunking, and Ollama-based retrieval options
do. Answer generation defaults to Ollama; it can instead use Gemini. Gemini
requests send the question and retrieved document excerpts to Google's API.

## Prerequisites

- Python 3.13 (3.11+ supported by the selected dependencies).
- Node.js 20+ and npm.
- Ollama for the default Nomic embeddings and Ollama-based retrieval/chunking.
- A Gemini API key only if using remote Gemini answer generation.

Install Ollama, then download the models:

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
```

Ollama should be reachable at `http://localhost:11434`. Configure a different
address or model IDs with `OLLAMA_BASE_URL`, `RAG_EMBEDDING_MODEL`, and
`RAG_GENERATION_MODEL`. `RAG_GENERATION_PROVIDER` selects `ollama` (default)
or `gemini`. For Gemini, set `GEMINI_API_KEY` locally and optionally set
`GEMINI_MODEL` (default: `gemini-helium`); never commit the key or paste it into
chat. The Gemini model is called through Google's Interactions API and limits
each answer to 512 output tokens. `RAG_OLLAMA_TIMEOUT_SECONDS` configures the Ollama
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

## Frozen evaluation

The v0.1 dataset has 50 frozen questions over ten source PDFs. The retrieval
matrix runner supports the registered chunkers and retrievers, but only
auto-selects embedding models already installed in Ollama. SPLADE and
retrieval strategies that make generation calls are explicitly recorded as
skipped; optional non-Ollama embedding providers are not downloaded.

Run the complete retrieval-only screen from PowerShell at the repository root:

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m benchmarks.retrieval_matrix `
  --dataset ..\evaluation_dataset\questions_v0.1.json `
  --source-dir ..\Engineering-RAG-Documents `
  --output ..\experiments\retrieval_matrix_results.json `
  --csv ..\experiments\retrieval_matrix_results.csv
```

This builds isolated temporary indexes and does not modify the live application
database. `--limit N` produces partial smoke-test output, not a complete result.
The answer-quality benchmark remains a separate stage; its existing runner is a
single local Qwen/Nomic baseline. The matrix's Recall@5, MRR, and nDCG@5 measure
retrieval relevance, not answer correctness.

## Test

```powershell
python -m pytest backend\tests -q
```

Backend tests use a deterministic fake Ollama adapter only at the test boundary;
Gemini tests also use a fake SDK client and make no live API requests. The suite
covers extraction, metadata preservation, chunking, exact engineering token
retrieval, cosine ranking, document APIs, and explicit handling of unavailable
providers.

## Troubleshooting

- OCR requires the Tesseract system binary and English language data. Upload
  reports a clear error if OCR is required but unavailable.
- If the backend reports `No module named 'tiktoken'`, install the declared
  backend dependencies with `python -m pip install -r backend\requirements.txt`.
- If startup reports `database disk image is malformed`, stop the backend and
  restore a verified SQLite backup or point `RAG_DATA_DIR` at a clean data
  directory. Do not overwrite the damaged database before preserving it.
- If Ollama appears unavailable, check `ollama list` and
  `http://localhost:11434/api/tags`; the app's health endpoint is
  `http://localhost:8000/api/health`. A CPU-only 7B generation model can take
  several minutes to answer even when Ollama is healthy.
- Token chunking uses the `cl100k_base` tokenizer.
- Dense search uses exact cosine scoring over persisted vectors; FAISS and
  Chroma vector-store adapters are also available.
- Cross-encoder reranking is supported but requires its optional local model
  dependencies and weights.
- Graph retrieval uses in-memory entity overlap over chunk text, not a graph
  database or relationship extraction service.
- Agentic RAG uses bounded routing rules and tool traces, not a free-form agent loop.
- Sentence Transformers and SPLADE need optional dependencies and model files.
- Ollama generation is the default. To use Gemini, set
  `RAG_GENERATION_PROVIDER=gemini` and configure `GEMINI_API_KEY` in the local
  environment before starting the backend.
- The frozen benchmark runner currently measures one local baseline; the staged
  retrieval matrix and Gemini answer-generation stage are not yet implemented.
- Advanced and Corrective RAG remain future work.
