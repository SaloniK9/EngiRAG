# IMPLEMENTATION.md
# Engineering RAG: A Modular and Configurable RAG Experimentation Platform

## 1. Project Overview

### Objective

Develop a modular Retrieval-Augmented Generation (RAG) platform specifically designed for engineering documents, technical manuals, standards, research papers, equipment datasheets and technical specifications.

The system should support multiple RAG configurations within one integrated application.

Users must be able to select different:
- Document chunking strategies.
- Embedding models.
- Retrieval algorithms.
- Reranking methods.
- RAG architectures.
- Evaluation methods.

The platform should allow users to compare configurations and determine which pipeline performs best for different types of engineering queries.

This is a research-oriented project focused on controlled experiments, measurable improvements, reproducibility and engineering-data accuracy.

**Core research question:**

Which RAG pipeline configuration performs best for engineering documents, under what conditions, and by how much compared with the baseline?

---

## 2. Technology Stack

| Component | Technology |
|---|---|
| Frontend | React + Tailwind CSS |
| Backend | Python + FastAPI |
| PDF Processing | PyMuPDF / Docling |
| LLM Runtime | Ollama; optional Gemini API generation |
| Generation Model | Qwen2.5 7B by default; configurable Gemini model |
| Embedding Model | nomic-embed-text |
| Additional Embeddings | `mxbai-embed-large`, MiniLM, MPNet, multi-QA MiniLM, SPLADE |
| Vector Stores | SQLite exact search, FAISS, Chroma |
| Keyword Retrieval | BM25 / rank-bm25 |
| Dense Retrieval | Sentence Transformers / Ollama |
| Hybrid Retrieval | BM25 + Dense using RRF - implemented |
| Reranking | Lexical, cross-encoder, and Ollama LLM rerankers |
| Evaluation | RAGAS + Custom Metrics |
| Experiment Tracking | CSV / JSON; MLflow optional |
| Deployment | Microsoft Azure |

Keep the implementation modular so individual technologies can be replaced without rewriting the complete application.

## 2.1 Implemented Retrieval Strategies

The application currently exposes these retrieval strategies:

- `bm25`: keyword retrieval with engineering-reference normalization.
- `dense`: cosine-similarity search using the selected dense embedder.
- `sparse`: learned sparse SPLADE retrieval.
- `hybrid`: BM25 and dense retrieval fused with Reciprocal Rank Fusion.
- `dense_sparse`: dense and SPLADE rankings fused with RRF.
- `rerank`: hybrid candidates followed by lexical, cross-encoder, or Ollama
  reranking.
- `mmr`: maximal marginal relevance over dense candidates.
- `self_query`: Ollama query interpretation and metadata filtering.
- `multi_vector`: searches generated summaries/questions and returns parent
  chunk text.
- `ensemble`: weighted score fusion across configured retrievers.
- `iterative`: bounded retrieval and Ollama reasoning steps.
- `agentic`: bounded deterministic routing to hybrid, dense, graph, and BM25 tools.
- `graph`: engineering identifier and numeric-unit entity overlap with BM25 fallback.

Graph retrieval is an in-memory entity-overlap index, not a graph database or a
relationship-extraction pipeline. These retrieval strategies do not imply that
all planned RAG architectures or evaluation workflows are complete.

---

## 3. Overall System Architecture

Implement the following integrated pipeline:

1. Document Upload
2. Document Parsing and Extraction
3. Text Preprocessing
4. Configurable Chunking
5. Embedding Generation
6. Indexing and Storage
7. Configurable Retrieval
8. Optional Reranking
9. RAG Architecture Selection
10. LLM Answer Generation
11. Engineering-Aware Validation
12. Evaluation and Experiment Tracking

The frontend should provide configuration controls for the pipeline.

All selected configurations must connect to actual backend implementations. Do not implement UI-only toggles.

---

## 4. Document Ingestion and Processing

Support the following document formats:

- PDF
- DOCX
- TXT

The system should extract:
- Text and paragraphs.
- Headings and subheadings.
- Tables and tabular specifications.
- Page numbers.
- Section information.
- Document metadata.
- Numerical values and measurement units.

Use PyMuPDF or Docling for document extraction.

Preserve document structure wherever possible.

Use OCR on pages with little or no extractable text. Surface missing OCR
executables or OCR failures instead of silently skipping scanned content, while
preserving page numbers and extracted engineering values.

### Important engineering-specific requirement

Engineering documents frequently contain tables, specifications, equations and numerical measurements.

Avoid flattening tables in a way that separates values from their corresponding labels, units or headings.

Each extracted document should retain:
- Document ID.
- Document name.
- Page number.
- Section heading.
- Content.
- Source location.

---

## 5. Chunking Module

The backend and configuration UI currently implement nine selectable
strategies. All use the common chunker interface and retain source metadata.

### A. Fixed-size Chunking
- Splits into character- or token-sized windows with configurable overlap.
- Keeps table rows together and persists `chunk_unit` (`chars` or `tokens`).

### B. Recursive Chunking
- Splits hierarchically on paragraphs, lines, and sentence boundaries before
  falling back to smaller spans.
- Supports character/token sizing and overlap.

### C. Sliding-window Chunking
- Builds fixed-size character/token windows with configurable overlap, commonly
  using a larger overlap than fixed-size chunking.

### D. Sentence Chunking
- Packs complete sentences within the configured size budget and preserves
  sentence boundaries where possible.

### E. Structure-aware Chunking
- Uses headings/sections and keeps engineering tables together.

### F. Semantic Chunking
- Groups adjacent sentences using cosine similarity between Ollama sentence
  embeddings, with a configurable threshold and maximum chunk size.
- Requires a running Ollama embedding model.

### G. Parent-child Chunking
- Splits parent sections into smaller indexed children and preserves parent
  text for retrieval context.

### H. Sentence-window Chunking
- Indexes individual sentences and expands matching results to a configurable
  neighboring sentence window.

### I. Contextual Chunking
- Uses recursive chunks and prepends an Ollama-generated situating context.
- Stores original chunk text separately; `context_prompt_mode=off` keeps raw
  text and avoids Ollama calls.

Chunk sizes use characters or the `cl100k_base` tokenizer where the strategy
supports size units. Sentence-window size is measured in sentences. Contextual
and semantic chunking require Ollama unless contextual mode is off.

### Implementation requirements

- All chunkers must follow a common interface.
- Each chunker must be independently testable.
- Chunk metadata must be preserved.
- The same document should be processable through different chunking strategies.
- Save the selected chunking configuration for each experiment.

---

## 6. Embedding Module

Implement a configurable embedding interface.

The registry currently provides these embedding models:

| Model ID | Type | Default dimensions | Notes |
|---|---|---:|---|
| `ollama:nomic-embed-text` | Dense, Matryoshka | 768 | Supports truncation to 128, 256, or 512 dimensions. |
| `ollama:mxbai-embed-large` | Dense | 1024 | Ollama-hosted dense embeddings. |
| `sentence-transformers/all-MiniLM-L6-v2` | Dense | 384 | Optional local Sentence Transformers provider. |
| `sentence-transformers/all-mpnet-base-v2` | Dense | 768 | Optional local Sentence Transformers provider. |
| `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` | Dense | 384 | Optional local Sentence Transformers provider. |
| `naver/splade-cocondenser-ensembledistil` | Sparse | — | Optional learned sparse vectors via Transformers. |

`BAAI/bge-small-en-v1.5` is not currently registered as an embedding model.
The BGE cross-encoder is a separate reranker option. Sentence Transformers and
SPLADE dependencies are optional and are not listed in the minimal backend
requirements.

Requirements:

- Allow users to select an embedding model.
- Generate embeddings for document chunks.
- Generate query embeddings using the same compatible model.
- Handle embedding dimensions correctly.
- Record model name and version.
- Re-index documents when the embedding model changes.
- Maintain separate indexes for incompatible embedding spaces.

Embedding generation should be reusable across retrieval configurations when the chunking and embedding configuration remains unchanged.

---

## 7. Retrieval Module

Implement four retrieval configurations.

### A. BM25 Retrieval

- Implement keyword-based sparse retrieval.
- Use rank-bm25 or an equivalent library.
- Support configurable top-K.
- Preserve exact technical terms and numerical tokens.

### B. Dense / Semantic Retrieval

- Use vector similarity search.
- Implement cosine similarity or another documented similarity metric.
- Use FAISS initially.
- Retrieve semantically relevant chunks even when query wording differs from the document.

### C. Hybrid Retrieval

Combine BM25 and dense retrieval.

Implement Reciprocal Rank Fusion (RRF).

Requirements:
- Retrieve candidates from both retrieval methods.
- Combine rankings using RRF.
- Remove duplicate chunks.
- Support configurable retrieval parameters.
- Preserve source metadata.

### D. Hybrid Retrieval with Reranking

- Retrieve candidate chunks using hybrid retrieval.
- Pass candidates through a cross-encoder reranker.
- Reorder chunks according to query-document relevance.
- Return the final top-K chunks.

Use BAAI/bge-reranker-base or an appropriate cross-encoder model.

Every retrieval method must implement a common interface.

---

## 8. RAG Architecture Module

Implement the following RAG architectures.

### A. Naive RAG

1. Receive user query.
2. Retrieve relevant chunks.
3. Pass retrieved context to the LLM.
4. Generate an answer grounded in retrieved evidence.
5. Display source citations.

### B. Advanced RAG

Implement:
- Query preprocessing.
- Query transformation or expansion where appropriate.
- Improved retrieval.
- Optional reranking.
- Context filtering.
- Context preparation.
- Grounded answer generation.

### C. Corrective RAG

Implement a retrieval evaluation and correction mechanism.

Expected workflow:

1. Receive the query.
2. Retrieve relevant documents.
3. Evaluate document relevance.
4. Detect insufficient or irrelevant retrieval results.
5. Trigger alternative retrieval or query reformulation when needed.
6. Retrieve improved evidence.
7. Generate the final response using validated context.

The system must identify when the available evidence is insufficient.

### D. Graph RAG (Experimental)

Implement as a separate experimental architecture.

Expected functionality:
- Extract entities and relationships from engineering documents.
- Construct a knowledge graph.
- Identify related entities.
- Retrieve relevant graph information.
- Combine graph-derived evidence with document retrieval.

Do not make Graph RAG a mandatory dependency for other RAG architectures.

---

## 9. Engineering-Aware Validation Module

This is a critical research component.

Engineering documents contain numerical values, units, symbols and measurements. Small differences can significantly change technical meaning.

Implement validation for:

- Numerical values.
- Measurement units.
- Decimal precision.
- Scientific notation.
- Mathematical symbols.
- Positive and negative values.
- Unit conversions.
- Engineering specifications.

### Example test cases

| Input | Expected distinction |
|---|---|
| 10 MPa | 10 megapascals |
| 10 mPa | 10 millipascals |
| 100 °C | Temperature value |
| 1000 °C | Different temperature |
| 5 mm | Millimetres |
| 5 cm | Centimetres |

Requirements:

1. Preserve original numerical values and units.
2. Do not silently interchange units.
3. Implement a numerical consistency checker.
4. Compare generated answer values with retrieved source evidence.
5. Flag unsupported or conflicting numerical claims.
6. Preserve the source page and section for verification.

Do not assume that similar numerical tokens represent equivalent engineering measurements.

---

## 10. Benchmarking and Evaluation Module

Create a frozen evaluation dataset containing approximately 50–100 questions.

### Dataset categories

Include:

1. Basic factual questions.
2. Multi-section questions.
3. Numerical and unit-sensitive questions.
4. Table-based questions.
5. Comparison questions.
6. Unanswerable questions.
7. Technical specification questions.

Each question should contain:

- Question ID.
- Question text.
- Expected answer.
- Relevant document ID.
- Relevant page or section.
- Ground-truth relevant chunks.
- Answerability label.
- Numerical/unit sensitivity label.

### A. Retrieval Metrics

Implement:

- Recall@K.
- Mean Reciprocal Rank (MRR).
- nDCG@K.

### B. Generation Metrics

Implement:

- Answer correctness.
- Faithfulness.
- Context relevance.

### C. System Metrics

Measure:

- Total response latency.
- Retrieval latency.
- Generation latency.
- Token usage.
- Estimated execution cost.

### Experimental methodology

Establish a baseline configuration.

Change one factor at a time while keeping all other variables fixed.

For every experiment:
- Record the complete configuration.
- Record metric values.
- Calculate absolute improvement over baseline.
- Calculate relative improvement over baseline.
- Calculate confidence intervals where appropriate.
- Store experiment results.
- Maintain reproducibility.

Never fabricate evaluation results or claim improvements without experimental evidence.

---

## 11. Hallucination Measurement Module

Implement at least one automated hallucination evaluation method.

Investigate:

- RAGAS faithfulness.
- LLM-as-a-judge.
- SelfCheckGPT-style consistency checking.
- Numerical and unit consistency validation.

Compare automated evaluation results against manually labelled answers.

Record:
- Supported claims.
- Unsupported claims.
- Incorrect numerical values.
- Incorrect units.
- Missing citations.
- Answers generated without sufficient evidence.

Provide a comparison between automated and manual evaluations.

---

## 12. Frontend Design

Build a professional research dashboard using React and Tailwind CSS.

### Page 1: Document Management

Features:
- Upload engineering documents.
- Display document information.
- Show processing status.
- Display chunk count.
- Display extracted metadata.
- Allow document removal and reprocessing.

### Page 2: RAG Configuration

Provide interactive configuration controls.

**Chunking Strategy**
- Fixed-size, recursive, sliding-window, sentence, structure-aware, semantic,
  parent-child, sentence-window, contextual.

**Embedding Model**
- `ollama:nomic-embed-text`, `ollama:mxbai-embed-large`.
- `sentence-transformers/all-MiniLM-L6-v2`,
  `sentence-transformers/all-mpnet-base-v2`,
  `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`.
- `naver/splade-cocondenser-ensembledistil` (learned sparse).

**Retrieval Strategy**
- BM25.
- Dense / Semantic.
- Hybrid.
- Hybrid + Reranker.

**RAG Architecture**
- Naive RAG.
- Advanced RAG.
- Corrective RAG.
- Graph RAG.

**Additional Parameters**
- Chunk size.
- Chunk overlap.
- Top-K.
- Similarity threshold.
- Reranking toggle.
- Embedding selection.
- LLM selection.

### Page 3: Document Chat

Features:
- Engineering-related query input.
- Generated answers.
- Retrieved source chunks.
- Source document name.
- Page and section references.
- Numerical evidence.
- Insufficient-evidence warnings.
- Retrieval latency.
- Generation latency.

### Page 4: Experiment Comparison

Allow comparison of different configurations.

Display:
- Retrieval metrics.
- Generation metrics.
- Latency.
- Cost.
- Baseline versus experimental results.
- Performance charts.
- Configuration details.

Provide filters for chunking, embedding, retrieval and RAG architecture.

### Page 5: Evaluation Dashboard

Features:
- Run the frozen evaluation dataset.
- Display Recall@K, MRR and nDCG.
- Display faithfulness and correctness.
- Display latency and cost.
- Display numerical validation results.
- Export experiment results to CSV.

---

## 13. Backend Architecture

Use Python and FastAPI.

Maintain independent modules inside one integrated backend.

Suggested structure:

```text
backend/
│
├── app/
│   ├── main.py
│   ├── config.py
│   │
│   ├── ingestion/
│   │   ├── parser.py
│   │   ├── preprocessing.py
│   │   └── metadata.py
│   │
│   ├── chunking/
│   │   ├── base.py
│   │   ├── fixed.py
│   │   ├── sentence.py
│   │   ├── recursive.py
│   │   ├── semantic.py
│   │   └── structure_aware.py
│   │
│   ├── embeddings/
│   │   ├── base.py
│   │   ├── ollama_embeddings.py
│   │   └── sentence_transformer.py
│   │
│   ├── retrieval/
│   │   ├── base.py
│   │   ├── bm25.py
│   │   ├── dense.py
│   │   ├── hybrid.py
│   │   └── reranker.py
│   │
│   ├── rag/
│   │   ├── base.py
│   │   ├── naive_rag.py
│   │   ├── advanced_rag.py
│   │   ├── corrective_rag.py
│   │   └── graph_rag.py
│   │
│   ├── validation/
│   │   ├── numeric_checker.py
│   │   └── unit_checker.py
│   │
│   ├── evaluation/
│   │   ├── retrieval_metrics.py
│   │   ├── generation_metrics.py
│   │   ├── hallucination.py
│   │   └── benchmark.py
│   │
│   ├── experiments/
│   │   ├── runner.py
│   │   └── logger.py
│   │
│   └── api/
│       ├── documents.py
│       ├── configuration.py
│       ├── chat.py
│       └── evaluation.py
│
├── tests/
├── evaluation_dataset/
├── requirements.txt
└── README.md
```

The frontend should be maintained in a separate directory within the same repository.

---

## 14. Testing Requirements

Implement unit tests for:

- All chunking strategies.
- Chunk metadata preservation.
- Embedding dimensions.
- BM25 ranking.
- Dense retrieval.
- Hybrid retrieval.
- RRF score fusion.
- Reranking.
- Retrieval metrics.
- Numerical validation.
- Unit validation.

Implement integration tests for:

- Document ingestion to indexing.
- Query to retrieval.
- Retrieval to generation.
- Corrective RAG fallback.
- End-to-end evaluation.

Include test cases for:
- Engineering tables.
- Missing units.
- Decimal values.
- Scientific notation.
- Unanswerable questions.
- Similar technical terms.
- Conflicting numerical specifications.

---

## 15. GitHub and Version Control

Maintain one integrated codebase and shared architecture.

Suggested branches:

- main: Stable integration.
- development: Ongoing integrated development.
- Feature branches: Temporary branches for individual changes when needed.

Requirements:
- No direct commits to main.
- Use pull requests.
- Review changes before merging.
- Maintain README documentation.
- Include tests with implementations.
- Avoid committing API keys, .env files, model weights and large datasets.
- Use .gitignore and environment variables.

Do not create separate disconnected implementations of the same RAG system.

---

## 16. Azure Integration

Prepare the application for Azure deployment.

Explore and practice:
- Azure compute resources.
- Azure Storage.
- Azure database or vector storage options.
- Application deployment.
- Environment variables and secrets.
- Budget alerts.
- Resource monitoring.
- Shutting down unused resources.

Keep Azure integration optional during initial local development.

The system must work locally before deployment.

---

## 17. Implementation Phases

Implement incrementally, but keep all phases integrated into the same application.

### Current implementation status

- The core document-to-chat pipeline, configuration UI, and initial Phase 2
  chunking/retrieval capabilities are implemented.
- Answer generation can use either Ollama or Gemini. Gemini credentials are
  read from the local `GEMINI_API_KEY` environment variable; tests use a mock
  client and no live Gemini request has been made.
- All nine chunking strategies and six embedding registry entries listed above
  are present in the backend and selectable through its configuration API.
- Optional Sentence Transformers and SPLADE models still require their
  provider packages and local model availability; model registry presence
  alone does not install those dependencies.
- A retrieval-only matrix runner now screens the frozen question set across
  supported chunking, available Ollama embedding, and retrieval combinations.
  It reports category-level Recall@5, MRR, nDCG@5, latency, and skipped
  configurations. The complete matrix has not yet been run.
- The answer-quality runner remains a single local Qwen/Nomic baseline; Gemini
  answer scoring and comparisons between the top retrieval configurations are
  pending a locally configured replacement API key.

### Immediate next step: run the staged frozen-set evaluation

1. Revoke the API key that was pasted into chat. Configure a replacement only
   in the local environment. Set `RAG_GENERATION_PROVIDER=gemini` and
   smoke-test one `/api/chat` request; Ollama remains needed for default Nomic
   embeddings and any Ollama-backed retrieval/chunking options.
2. Make Tesseract OCR available, then run the new retrieval matrix against all
   50 unchanged v0.1 questions. The full corpus currently fails ingestion on
   `01_LM358.pdf` page 50 without Tesseract. Record unsupported combinations
   and reasons rather than treating them as tested.
3. Generate answers with Gemini for the top 3–5 retrieval configurations, then
   report retrieval scores, lexical correctness/faithfulness proxies,
   numerical-unit checks, latency, and limitations separately. Do not treat
   lexical proxies as human-verified accuracy.

### Phase 1: Core Foundation — implemented

- [x] Repository and frontend/backend setup.
- [x] PDF, DOCX, and TXT ingestion.
- [x] Fixed-size and recursive chunking.
- [x] BM25 and dense retrieval.
- [x] Qwen2.5 generation, grounded Naive RAG, and document chat.

### Phase 2: Modular Pipeline — implemented

- [x] Sentence, semantic, structure-aware, sliding-window, parent-child,
  sentence-window, and contextual chunking.
- [x] Configurable embedding registry (Ollama dense/Matryoshka, local dense,
  and SPLADE sparse).
- [x] Hybrid retrieval using RRF and configurable rerankers.
- [x] Configuration dashboard.
- [x] Optional Gemini answer generation selected by environment configuration;
  live API verification is pending a safely configured local key.
- [ ] Install and verify optional Sentence Transformers, SPLADE, and
  cross-encoder runtime dependencies for the models that need them.

### Phase 3: Advanced RAG

- Advanced RAG.
- Corrective RAG.
- Evidence relevance checking.
- Numerical validation.
- Unit consistency checking.
- Source-grounded responses.

### Phase 4: Research Evaluation

- Frozen evaluation dataset v0.1.
- Recall@K.
- MRR.
- nDCG.
- Faithfulness.
- Answer correctness.
- Latency and cost.
- Experiment tracking.
- Configuration comparison dashboard.

### Phase 5: Research Extensions

- Graph RAG.
- Engineering knowledge graph.
- Additional hallucination detection methods.
- Automated versus manual evaluation comparison.
- Azure deployment.

---

## 18. Mandatory Development Rules

1. Build one integrated platform, not multiple disconnected applications.
2. Every configuration toggle must invoke a real backend implementation.
3. Implement actual algorithms, not UI placeholders.
4. Keep chunking, embedding, retrieval, reranking and generation independent.
5. Store configuration metadata for every experiment.
6. Ensure experiments are reproducible.
7. Change one experimental variable at a time for controlled comparisons.
8. Do not hardcode model responses or evaluation results.
9. Write understandable code with appropriate comments and documentation.
10. Add tests alongside every major module.
11. Handle unavailable models and insufficient evidence gracefully.
12. Preserve engineering numerical values and units.
13. Avoid unnecessary dependencies