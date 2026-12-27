# EngiRAG Full-Scale Retrieval Benchmark Report (v0.1 Corpus)

**Date:** 2026-12-23  
**Dataset:** `engineering-rag-frozen-v0.1` (version `0.1.0`, SHA-256 `f7a68ddb5ab11770b4aea9043ff957a9f35434b1286d3d8fea81ddb6b6363dc6`)  
**Runner:** [full_retrieval_study.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/benchmarks/full_retrieval_study.py)  
**Generation:** Disabled (`generate=False`; retrieval-focused phase)

---

## 1. Objective and Research Questions

This study expands EngiRAG's retrieval evaluation from the original 3-PDF / 17-question pilot (`15` scored) to the **complete frozen dataset of 50 questions across all 10 engineering PDFs (1,098 pages, 11,775 parsed segments)** while preserving the frozen dataset, ground-truth labels, live SQLite database, and prior pilot outputs.

Core research questions:
1. How do EngiRAG's **genuinely supported** chunking and retrieval strategies compare on the full 10-PDF engineering corpus (`Recall@5`, `MRR`, `NDCG@5`, with 95% bootstrap confidence intervals)?
2. How much does retrieval performance vary by **question category** (`basic_factual`, `numerical_unit`, `table_based`, `multi_section`, `comparison`, `unanswerable`) and by **source document size/type**?
3. What are the **accuracy vs. indexing/latency trade-offs** across chunkers and retrievers?
4. Do heuristic reranking, lexical fusion, query decomposition, or entity-graph retrieval consistently outperform plain BM25?
5. How do full-corpus results compare to the original **17-question pilot**, and what drives the observed gap?

---

## 2. Dataset Description and Question Distribution

All 10 source PDFs in `Engineering-RAG-Documents` were verified against the frozen manifest via `benchmarks.dataset.load_dataset()` (**0 missing, 0 extra, 10/10 SHA-256 and page-count matches**). The 7 previously uncached PDFs were parsed with `app.ingestion.parser.parse_document()` using Tesseract OCR (`C:\Program Files\Tesseract-OCR\tesseract.exe`) for low-text pages.

| PDF | Pages | Parsed Segments | Low-Text Pages (`<20` chars) | Total Questions | Answerable (Scored) | Unanswerable |
|---|---:|---:|---|---:|---:|---:|
| `01_LM358.pdf` | 68 | 703 | `[50, 66, 67]` | 5 | 5 | 0 |
| `02_L293D.pdf` | 19 | 140 | `[]` | 5 | 5 | 0 |
| `03_BMP280.pdf` | 49 | 353 | `[]` | 7 | 5 | 2 |
| `04_ADXL345.pdf` | 36 | 276 | `[]` | 5 | 5 | 0 |
| `05_NE555.pdf` | 39 | 510 | `[33, 34, 35]` | 5 | 4 | 1 |
| `06_ULN2003A.pdf` | 42 | 512 | `[34, 41]` | 5 | 5 | 0 |
| `07_STM32F103.pdf` | 114 | 932 | `[]` | 6 | 5 | 1 |
| `08_RP2040.pdf` | 642 | 7,747 | `[1, 642]` | 4 | 3 | 1 |
| `09_ESP32.pdf` | 78 | 568 | `[]` | 4 | 4 | 0 |
| `10_Siemens_S7_1200.pdf` | 11 | 34 | `[]` | 4 | 3 | 1 |
| **Total** | **1,098** | **11,775** | **10 pages across 4 PDFs** | **50** | **44** | **6** |

**Category counts:** `basic_factual`: 10 | `numerical_unit`: 10 | `table_based`: 8 | `multi_section`: 8 | `comparison`: 8 | `unanswerable`: 6 (excluded from retrieval denominators and explicitly recorded as `unscored_reason="unanswerable_no_gold_pages"`).

**Corpus dominance note:** `08_RP2040.pdf` alone accounts for **58.5% of pages (642/1,098)** and **65.8% of parsed segments (7,747/11,775)**, dramatically increasing lexical competition compared with the 3-PDF pilot (136 pages, 1,196 segments).

---

## 3. Experimental Setup and Configuration Matrix

### Common controlled settings
- **Top-k:** `5` (pages deduplicated after cutting to top-5 chunks, matching `study_engine.page_scores`)
- **Chunk size / overlap:** `1,000` / `150` characters (`unit="chars"`, `preserve_tables=True`)
- **Deviations (documented explicitly):**
  - `sliding_window`: run with `overlap=400` chars (at `150`, it closely mirrors `fixed`).
  - `parent_child`: `child=1,000`, `overlap=150`, `parent_size=3,000` chars.
  - `sentence_window`: `window_size=2` sentences (indexes individual sentences; 63,173 chunks).
- **Confidence intervals:** Deterministic question-level percentile bootstrap (`seed=20261105`, `bootstrap_samples=2000`) via `benchmarks.metrics.metric_summary`.
- **Caching:** Parsed PDF caches in `evaluation_dataset/<sha256>.json` (loaded in `72.05 ms` total). No live SQLite records were modified.

### Capability & evaluation status matrix

| Component | Status | Strategies / Details |
|---|---|---|
| **Evaluated chunkers (7/9)** | Completed | `fixed`, `recursive`, `structure_aware`, `sentence`, `sliding_window(1000/400)`, `parent_child(1000/150, p=3000)`, `sentence_window(w=2)` |
| **Deferred chunkers (2/9)** | Not run | `semantic` (requires per-sentence Ollama embeddings across 1,098 pages), `contextual` (requires LLM generation per chunk; generation disabled) |
| **Evaluated retrievers (15)** | Completed (59 configs total) | 5 core methods across all 7 chunkers (`BM25`, `TF-IDF`, `Lexical fusion`, `Page-first`, `Corrective retrieval`) + 8 additional methods on the 3 pilot chunkers (`MMR`, `Two-stage rerank`, `Feedback`, `Decomposition`, `Graph walk`, `Adaptive routing`, `BM25 + Lexical rerank`, `Library · Graph Entities`) |
| **Rank-equivalent (not duplicated)** | Documented | `Context window` and `Extractive compression` share identical anchor ranks with `BM25` |
| **Blocked by HTTP proxy (Ollama port 11434)** | Implemented in runner, not run in this session | `Dense`, `Hybrid fusion RRF`, `Dense/Hybrid + Lexical rerank`, `Dense MMR`, `Ensemble (0.3/0.7, 0.5/0.5)`, `Agentic Router`, Matryoshka `768/512/256/128d` with `ollama:nomic-embed-text` (local model confirmed installed via `ollama list`, but `http://localhost:11434/api/embed` returned `HTTP 403: Port 11434 not allowed for HTTP` in the agent execution environment) |
| **Unsupported (missing packages/models)** | Not run | `sentence-transformers/*`, `CrossEncoderReranker` (`sentence_transformers` not installed); `SPLADE`, `sparse`, `dense_sparse` (`torch`/`transformers` not installed); `faiss`, `chromadb` (not installed); `ollama:mxbai-embed-large` (not pulled); LLM-assisted query transforms (`HyDE`, `Query2doc`, `Rewrite-Retrieve-Read`, `Step-back`, `RAG-Fusion`, `Two-hop`, `self_query`, `multi_vector`, `iterative` — generation disabled) |

> **To execute the blocked neural/hybrid suite locally with cached embeddings:**
> ```powershell
> .\.venv\Scripts\python.exe backend\benchmarks\full_retrieval_study.py --mode neural --neural-chunkers fixed recursive structure_aware --prefix full_neural
> ```
> This reuses on-disk `.npz` caches under `experiments/cache/` so each chunker is embedded only once for all Matryoshka dimensions, hybrid, rerank, MMR, ensemble, and agentic router variants.

---

## 4. Complete Results Summary (Top 15 & Notable Bottom Configurations)

Full per-configuration results (`59` rows) are saved in [full_model_free_summary.csv](file:///c:/Users/salon/Downloads/EngiRAG/experiments/full_model_free_summary.csv) and [full_model_free_results.json](file:///c:/Users/salon/Downloads/EngiRAG/experiments/full_model_free_results.json). All metrics use `n = 44` scored answerable questions (`6` unanswerable tracked separately, `0` runtime errors).

### Top 15 configurations (sorted by NDCG@5)

| Rank | Chunker | Retrieval | Chunks | Recall@5 [95% CI] | MRR [95% CI] | NDCG@5 [95% CI] | Split (ms) | Build (ms) | Mean Query (ms) |
|---:|---|---|---:|---|---|---|---:|---:|---:|
| 1 | `structure_aware(1000/150)` | Page-first | 12,777 | 0.5114 [0.364, 0.659] | **0.4545** [0.322, 0.591] | **0.4496** [0.318, 0.579] | 540 | 6,714 | 168.9 |
| 2 | `sliding_window(1000/400)` | Page-first | 12,660 | 0.5114 [0.375, 0.659] | 0.4470 [0.318, 0.591] | 0.4481 [0.321, 0.589] | 1,635 | 6,067 | 156.9 |
| 3 | `sentence(1000/150)` | Page-first | 12,559 | 0.5114 [0.364, 0.659] | 0.4508 [0.318, 0.587] | 0.4466 [0.315, 0.577] | 1,351 | 5,831 | 176.5 |
| 4 | `recursive(1000/150)` | Lexical fusion | 12,668 | 0.5114 [0.375, 0.659] | 0.4337 [0.305, 0.570] | 0.4416 [0.316, 0.579] | 582 | 6,910 | 210.9 |
| 5 | `parent_child(1000/150,p=3000)` | Lexical fusion | 12,686 | 0.5114 [0.375, 0.659] | 0.4337 [0.305, 0.570] | 0.4416 [0.316, 0.579] | 1,586 | 6,206 | 220.7 |
| 6 | `fixed(1000/150)` | Page-first | 12,546 | 0.5114 [0.364, 0.659] | 0.4394 [0.307, 0.576] | 0.4415 [0.309, 0.573] | **109** | **1,810** | **67.9** |
| 7 | `recursive(1000/150)` | Feedback | 12,668 | 0.5114 [0.375, 0.659] | 0.4364 [0.310, 0.580] | 0.4385 [0.314, 0.573] | 582 | 4,696 | 411.5 |
| 8 | `recursive(1000/150)` | Decomposition | 12,668 | **0.5568** [0.420, 0.693] | 0.4182 [0.295, 0.548] | 0.4384 [0.320, 0.563] | 582 | 3,816 | 238.5 |
| 9 | `structure_aware(1000/150)` | Lexical fusion | 12,777 | 0.5114 [0.375, 0.659] | 0.4318 [0.307, 0.568] | 0.4382 [0.313, 0.570] | 540 | 6,222 | 215.3 |
| 10 | `sentence(1000/150)` | Lexical fusion | 12,559 | 0.5114 [0.375, 0.659] | 0.4318 [0.307, 0.568] | 0.4382 [0.313, 0.570] | 1,351 | 6,513 | 220.4 |
| 11 | `sliding_window(1000/400)` | Lexical fusion | 12,660 | 0.5000 [0.364, 0.648] | 0.4280 [0.303, 0.562] | 0.4333 [0.310, 0.568] | 1,635 | 7,207 | 219.0 |
| 12 | `recursive(1000/150)` | Two-stage rerank | 12,668 | 0.5227 [0.386, 0.670] | 0.4242 [0.301, 0.553] | 0.4328 [0.313, 0.560] | 582 | 6,396 | 220.7 |
| 13 | `fixed(1000/150)` | Lexical fusion | 12,546 | 0.5000 [0.364, 0.648] | 0.4261 [0.307, 0.557] | 0.4294 [0.309, 0.563] | 109 | 1,813 | 100.9 |
| 14 | `structure_aware(1000/150)` | Decomposition | 12,777 | 0.5227 [0.386, 0.670] | 0.4148 [0.286, 0.547] | 0.4287 [0.304, 0.558] | 540 | 4,820 | 242.2 |
| 15 | `recursive(1000/150)` | BM25 | 12,668 | 0.5455 [0.409, 0.682] | 0.4136 [0.290, 0.552] | 0.4280 [0.308, 0.556] | 582 | 4,378 | 143.1 |

### Pilot baseline configurations on full 10-PDF corpus

| Config | Recall@5 [95% CI] | MRR [95% CI] | NDCG@5 [95% CI] |
|---|---|---|---|
| `fixed__bm25` | 0.5114 [0.375, 0.648] | 0.3890 [0.272, 0.521] | 0.4022 [0.288, 0.528] |
| `recursive__bm25` | 0.5455 [0.409, 0.682] | 0.4136 [0.290, 0.552] | 0.4280 [0.308, 0.556] |
| `structure_aware__bm25` | 0.4886 [0.352, 0.636] | 0.4034 [0.282, 0.540] | 0.4040 [0.284, 0.533] |

### Bottom 5 configurations (negative results)

| Chunker | Retrieval | Chunks | Recall@5 | MRR | NDCG@5 |
|---|---|---:|---:|---:|---:|
| `sentence_window(w=2)` | Corrective retrieval | 63,173 | 0.4886 | 0.3152 | 0.3417 |
| `sentence_window(w=2)` | BM25 | 63,173 | 0.4091 | 0.3019 | 0.3130 |
| `fixed(1000/150)` | Library · Graph Entities | 12,546 | 0.0909 | 0.0758 | 0.0795 |
| `recursive(1000/150)` | Library · Graph Entities | 12,668 | 0.0909 | 0.0758 | 0.0795 |
| `structure_aware(1000/150)` | Library · Graph Entities | 12,777 | 0.0909 | 0.0758 | 0.0795 |

### Chunker comparison (mean over the 5 core retrievers)

| Chunker | Chunks | Split (ms) | Mean Recall@5 | Mean MRR | Mean NDCG@5 |
|---|---:|---:|---:|---:|---:|
| `recursive(1000/150)` | 12,668 | 582 | **0.5136** | **0.4130** | **0.4220** |
| `parent_child(1000/150,p=3000)` | 12,686 | 1,586 | **0.5136** | **0.4130** | **0.4220** |
| `sentence(1000/150)` | 12,559 | 1,351 | 0.5114 | 0.4126 | 0.4210 |
| `sliding_window(1000/400)` | 12,660 | 1,635 | 0.5068 | 0.4111 | 0.4201 |
| `structure_aware(1000/150)` | 12,777 | 540 | 0.5023 | 0.4115 | 0.4181 |
| `fixed(1000/150)` | 12,546 | **109** | 0.5091 | 0.3987 | 0.4119 |
| `sentence_window(w=2)` | 63,173 | 1,987 | 0.4682 | 0.3483 | 0.3637 |

**Key statistical note:** All 95% bootstrap CIs across the top 15 configurations overlap substantially (widths ~±0.12–0.15 on `n=44`). No single configuration can be declared statistically superior to the others on this sample alone.

---

## 5. Category-Wise and Document-Wise Comparisons

Complete tables are saved in [full_model_free_category.csv](file:///c:/Users/salon/Downloads/EngiRAG/experiments/full_model_free_category.csv) and [full_model_free_document.csv](file:///c:/Users/salon/Downloads/EngiRAG/experiments/full_model_free_document.csv).

### Best configuration per question category (by NDCG@5)

| Category | Scored `n` | Best Configuration | Recall@5 | MRR | NDCG@5 |
|---|---:|---|---:|---:|---:|
| `basic_factual` | 10 | `sentence_window(w=2)` + TF-IDF | 0.5500 | 0.6000 | 0.5613 |
| `numerical_unit` | 10 | `fixed(1000/150)` + Lexical fusion | 0.4000 | 0.4000 | 0.3920 |
| `table_based` | 8 | `fixed(1000/150)` + Page-first | **0.8750** | **0.7292** | **0.7664** |
| `multi_section` | 8 | `recursive(1000/150)` + Two-stage rerank | 0.6875 | 0.6042 | 0.5884 |
| `comparison` | 8 | `sentence_window(w=2)` + Lexical fusion | 0.6875 | 0.5104 | 0.5365 |
| `unanswerable` | 6 | N/A (generation disabled; abstention evaluated in Phase 2) | — | — | — |

### Document-wise performance: baseline vs. top NDCG vs. top Recall

| Source PDF | `n` | `fixed__bm25` R@5 / NDCG@5 | `structure_aware__page_first` R@5 / NDCG@5 | `recursive__decomposition` R@5 / NDCG@5 |
|---|---:|---|---|---|
| `01_LM358.pdf` (68 p) | 5 | 0.6000 / 0.5262 | **1.0000 / 0.9262** | **1.0000** / 0.8123 |
| `02_L293D.pdf` (19 p) | 5 | **0.9000** / 0.7068 | 0.8000 / **0.8292** | **0.9000** / 0.7068 |
| `03_BMP280.pdf` (49 p) | 5 | **0.8000** / 0.4897 | 0.4000 / 0.4000 | **0.8000 / 0.5635** |
| `04_ADXL345.pdf` (36 p) | 5 | 0.4000 / 0.3754 | 0.3000 / 0.3226 | **0.5000 / 0.4528** |
| `05_NE555.pdf` (39 p) | 4 | 0.2500 / 0.1077 | **0.7500 / 0.5000** | 0.0000 / 0.0000 |
| `06_ULN2003A.pdf` (42 p) | 5 | 0.5000 / 0.3774 | 0.2000 / 0.1262 | **0.6000 / 0.4839** |
| `07_STM32F103.pdf` (114 p) | 5 | **0.4000 / 0.4000** | 0.2000 / 0.2000 | **0.4000 / 0.4000** |
| `08_RP2040.pdf` (642 p) | 3 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| `09_ESP32.pdf` (78 p) | 4 | 0.3750 / 0.2217 | **0.5000 / 0.2827** | 0.3750 / 0.2016 |
| `10_Siemens_S7_1200.pdf` (11 p) | 3 | 0.6667 / 0.6667 | **1.0000 / 0.8770** | 0.6667 / 0.4623 |

---

## 6. Runtime and Computational-Cost Comparison

- **PDF cache load (all 10 PDFs):** `72.05 ms`
- **Fastest end-to-end strong performer:** `fixed(1000/150)` + `Page-first` — `split=109 ms`, `build=1,810 ms`, `mean_query=67.9 ms`, achieving `NDCG@5 = 0.4415` (within `0.008` of #1 while being **~2.5× faster** per query and **~5× faster** to split than `structure_aware`).
- **Most expensive chunker:** `sentence_window(w=2)` — `63,173` chunks (**5.0×** index size), `split=1,987 ms`, query latency `389–830 ms` (**4–12× slower** than `fixed`).
- **Slowest retrievers:** `Feedback` (`380–433 ms/query`), `Adaptive routing` (`271–340 ms/query`), and `Library · Graph Entities` (`684–833 ms/query`).

---

## 7. Best-Performing Configurations & Trade-Off Analysis

- **Best overall ranking quality (MRR & NDCG@5):** `structure_aware(1000/150)` + `Page-first` (`MRR=0.4545`, `NDCG@5=0.4496`, `R@5=0.5114`).
- **Best overall Recall@5:** `recursive(1000/150)` + `Decomposition` (`R@5=0.5568`, `MRR=0.4182`, `NDCG@5=0.4384`).
- **Best speed/quality Pareto pick:** `fixed(1000/150)` + `Page-first` (`R@5=0.5114`, `MRR=0.4394`, `NDCG@5=0.4415`, `67.9 ms/query`).
- **Does `Page-first` consistently help?** Yes! Across every single chunker (6 of 7), `Page-first` beat `BM25` on both `MRR` and `NDCG@5` (e.g., `structure_aware`: `0.4040 → 0.4496`), because aggregating chunks to the parent page before ranking suppresses fragment-level noise on tables and specs.
- **Does `Lexical fusion` (BM25 + TF-IDF RRF) help?** Consistently improves `MRR` and `NDCG@5` over both standalone `BM25` and `TF-IDF` on every chunker (e.g., `recursive`: `0.4280 → 0.4416`).
- **Does `BM25 + LexicalReranker` help?** **No** — it hurt Recall@5 and NDCG@5 on all 3 tested chunkers (`fixed`: `0.5114 → 0.4659`, `recursive`: `0.5455 → 0.4545`, `structure_aware`: `0.4886 → 0.4318`). Its hard-coded `+10*coverage ± 5 unit_adj` heuristic overrides BM25's IDF weighting across a 12,500-chunk multi-datasheet corpus.

---

## 8. Failure Analysis & Unexpected Findings

### 8 zero-recall questions (0.000 Recall@5 across ALL 59 model-free configs)

| Question ID | Category | Source PDF | Likely Root Cause |
|---|---|---|---|
| `ERAG-008` | `basic_factual` | `08_RP2040.pdf` | 642-page manual swamps BM25/TF-IDF with repeated `core`/`processor` terminology |
| `ERAG-015` | `numerical_unit` | `05_NE555.pdf` | Numerical/unit-heavy query lacking rare lexical anchors |
| `ERAG-016` | `numerical_unit` | `06_ULN2003A.pdf` | Shared voltage/current units across many datasheets |
| `ERAG-017` | `numerical_unit` | `07_STM32F103.pdf` | Large MCU datasheet (114 p) with repeated spec keywords |
| `ERAG-018` | `numerical_unit` | `08_RP2040.pdf` | 642-page manual dominance |
| `ERAG-035` | `multi_section` | `07_STM32F103.pdf` | Distributed evidence across sections diluted by other MCU pages |
| `ERAG-036` | `multi_section` | `08_RP2040.pdf` | 642-page manual dominance |
| `ERAG-041` | `comparison` | `06_ULN2003A.pdf` | Comparative wording without distinctive page-level anchors |

### Why `Library · Graph Entities` collapsed (`R@5 = 0.0909`)
`GraphRetriever` scores chunks by **raw unweighted entity-set overlap** (`len(query_entities & chunk_entities)`). On a 12,500+ chunk corpus, generic units/identifiers (`3V`, `5V`, `100mA`) match hundreds of irrelevant chunks from `RP2040`/`STM32`, burying the correct datasheet. Without IDF weighting or document scoping, this retriever is unsuitable for multi-datasheet search.

---

## 9. Comparison Against the Original 17-Question Pilot

| Configuration | Original Pilot (3 PDFs, `n=15`) R@5 / MRR / NDCG@5 | Pilot-Doc Subset in Full 10-PDF Index (`n=15`) R@5 / MRR / NDCG@5 | Full 10-PDF Benchmark (`n=44`) R@5 / MRR / NDCG@5 |
|---|---|---|---|
| `fixed__bm25` | 0.7000 / 0.6222 / 0.6321 | 0.7667 / 0.5300 / 0.5742 | 0.5114 / 0.3890 / 0.4022 |
| `recursive__bm25` | 0.7000 / 0.5889 / 0.6075 | 0.8333 / 0.5467 / 0.6030 | 0.5455 / 0.4136 / 0.4280 |
| `structure_aware__bm25` | 0.7000 / 0.5667 / 0.5995 | 0.7000 / 0.5167 / 0.5484 | 0.4886 / 0.4034 / 0.4040 |
| `structure_aware__page_first` | — | 0.7333 / **0.7667 / 0.7185** | 0.5114 / **0.4545 / 0.4496** |
| `recursive__decomposition` | — | **0.9000** / 0.6467 / 0.6942 | **0.5568** / 0.4182 / 0.4384 |

**Crucial insight:** The ~19-point Recall@5 drop (`0.7000 → 0.5114`) is **NOT** caused by corpus dilution on the original 3 PDFs (their subset Recall@5 inside the 10-PDF index is `0.70–0.90`!). It is caused by the **7 newly added PDFs**, particularly the **642-page `08_RP2040.pdf` manual**, `07_STM32F103.pdf`, and `numerical_unit` questions that share common units across datasheets.

---

## 10. Limitations, Threats to Validity & Recommendations

### Limitations
1. **Small sample size (`n = 44` scored questions, 3–5 per PDF, 8–10 per category):** 95% bootstrap CIs are wide (~±0.13) and overlap across top configs.
2. **Page-level binary relevance proxy:** Hits on a reference page count as relevant even if the exact supporting table cell or unit is missed.
3. **Neural/dense suite blocked in this session:** Local Ollama HTTP port `11434` returned `403: Port 11434 not allowed for HTTP` in the agent sandbox/proxy. Dense, hybrid (BM25 + Dense), Matryoshka, ensemble, and agentic router runs are ready to execute locally via the cached runner command in Section 3.
4. **Generation disabled:** Answer correctness, numerical-unit accuracy, faithfulness, and unanswerable abstention (`6` questions) are deferred to Phase 2.
5. **Single hardware/timing run:** Latencies reflect one sequential run on this machine; repeat runs are needed for variance estimates.

### Consolidated Recommendation Matrix

| Question / Document Characteristic | Recommended Configuration | Supporting Metrics | Limitations |
|---|---|---|---|
| **Overall best ranking (MRR / NDCG)** | `structure_aware(1000/150)` + `Page-first` | MRR `0.4545`, NDCG@5 `0.4496`, R@5 `0.5114` | CIs overlap top 15; struggles on `08_RP2040` (0.000) |
| **Overall best recall** | `recursive(1000/150)` + `Decomposition` | R@5 `0.5568` [0.420, 0.693], NDCG@5 `0.4384` | Weak on `05_NE555` (`0.000`) in this run |
| **Low-latency production baseline** | `fixed(1000/150)` + `Page-first` | NDCG@5 `0.4415`, `67.9 ms/query`, `109 ms` split | Slightly lower MRR (`0.4394` vs `0.4545`) |
| **Table-based questions** | `fixed(1000/150)` + `Page-first` | R@5 `0.8750`, MRR `0.7292`, NDCG@5 `0.7664` | Evaluated on `n=8` table questions |
| **Multi-section questions** | `recursive(1000/150)` + `Two-stage rerank` | R@5 `0.6875`, MRR `0.6042`, NDCG@5 `0.5884` | Needs semantic/hybrid check for `RP2040`/`STM32` |
| **Numerical / unit questions** | `fixed(1000/150)` + `Lexical fusion` | R@5 `0.4000`, NDCG@5 `0.3920` (still hard!) | Common units dilute lexical retrieval; avoid `Graph Entities` |
| **Basic factual / comparison (small units)** | `sentence_window(w=2)` + `TF-IDF` / `Lexical fusion` | `basic_factual` NDCG `0.5613`; `comparison` `0.5365` | 5× index size (`63k` chunks) & 4–12× slower queries |
| **Compact datasheets (11–68 p)** | `structure_aware(1000/150)` + `Page-first` | `1.000` R@5 on `LM358` & `S7-1200`; `1.000` MRR on `L293D` | Document-length sensitive |
| **Very large manuals (`RP2040`, 642 p)** | Document-scoped retrieval / **Hybrid BM25+Dense** (next step) | All 59 unscoped model-free configs scored `0.000` | Requires part-number/doc filter or dense+rerank |

### Recommended Next Steps
1. Run `backend\benchmarks\full_retrieval_study.py --mode neural --neural-chunkers fixed recursive structure_aware --prefix full_neural` from your local PowerShell to evaluate `nomic-embed-text` Dense, Hybrid RRF, Matryoshka (`768/512/256/128d`), Ensemble, Dense MMR, Lexical rerank, and Agentic Router (with `.npz` embedding caching).
2. Add **IDF weighting** or **part-number document pre-filtering** to `GraphRetriever` and tone down `LexicalReranker`'s `±5.0` unit penalty.
3. Once the top 3–5 retrieval pipelines are finalized (including hybrid), enable generation (`qwen2.5:7b` or Gemini) to score answer correctness, numerical-unit accuracy, faithfulness, and unanswerable abstention on the frozen 50-question set.
