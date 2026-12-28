# EngiRAG Complete Guide (Plain-English Walkthrough + Code & UI Map)

This guide explains **everything visible in the EngiRAG UI**, **every retrieval and chunking method (with plain-English analogies and formulas)**, **where chunks and experiments are stored**, **how evaluation works and why those metrics were chosen**, and **our key findings so far** — with exact file pointers side-by-side.

---

## 1. Why Are There So Many (34) Retrieval Techniques?

Because EngiRAG is a **research lab**, not a single fixed search box. In the UI dropdown, you see **34 options**, split into two groups:

| Group | Count | What It Is | Where It Lives |
|---|---:|---|---|
| **Research pipelines** | **21** | Clean, controlled implementations of classic & paper-inspired retrieval ideas (13 need **no AI model**, 8 need **Ollama**). Built for apples-to-apples experiments. | [pipelines.json](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/pipelines.json) · [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py) |
| **Document retrieval engines ("Library")** | **13** | Production-style retrieval strategies from the original document library (supports vector stores like SQLite exact, FAISS, Chroma when installed). | [library_methods.json](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/library_methods.json) · [shared_runner.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/shared_runner.py) · `backend/app/retrieval/` |

They overlap intentionally in concept (for example, both groups have a `BM25`, a `Dense`, and a `Hybrid`), so you can test **controlled research presets** *and* **full library engines** inside one interface.

---

## 2. All 21 Research Retrieval Techniques (Plain English + Formulas + Locations)

> **Notation used in formulas:** $q$ = query, $d$ = chunk/document, $K$ = top-K requested (usually 5), $N$ = total chunks, $\text{df}(t)$ = chunks containing term $t$, $\text{tf}(t,d)$ = times term $t$ appears in chunk $d$.

### A. Single-Pass Keyword (No Model Needed)

| Technique | Layman Analogy | Core Formula | Code Pointer |
|---|---|---|---|
| **BM25** | A super-smart Ctrl+F that rewards rare technical words (like `BMP280`), stops rewarding a word if it's spammed 50 times, and corrects for long vs. short chunks. | $\text{BM25}(q,d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t,d)(k_1+1)}{f(t,d)+k_1\left(1-b+b\frac{\|d\|}{\text{avgdl}}\right)}$ | [study_indexes.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_indexes.py#L48-L62) |
| **TF-IDF** | Turns every chunk into a word-weight checklist (rare words get bigger weights) and measures the angle between the question checklist and chunk checklist. | $\text{cos}(q,d) = \frac{q \cdot d}{\|q\|\|d\|}$, $w_{t,d} = \text{tf} \cdot \left(1 + \ln\frac{1+N}{1+\text{df}(t)}\right)$ | [study_indexes.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_indexes.py#L64-L87) |

### B. Ranking & Fusion (No Model Needed)

| Technique | Layman Analogy | Core Formula | Code Pointer |
|---|---|---|---|
| **Lexical fusion** | Asks **two keyword librarians** (BM25 and TF-IDF) for their rankings, then merges both lists fairly by position (not raw score, since scales differ). | **RRF:** $\text{score}(d) = \sum_{r \in \text{lists}} \frac{1}{60 + \text{rank}_r(d)}$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L35-L41), `#L231-L233` |
| **MMR (Maximal Marginal Relevance)** | Picks the best chunk first, then penalizes any next chunk that mostly repeats the exact same words — so your top 5 covers *different* useful facts. | $\text{util}(i) = 0.65\cdot\frac{s_i}{s_{\max}} - 0.35\cdot\max_{j \in S}\text{Jaccard}(i,j)$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L44-L63) |
| **Two-stage rerank** | Stage 1 (BM25) grabs a big shortlist (`max(30, 4K)` chunks). Stage 2 (TF-IDF cosine) re-orders that shortlist to put the cleanest matches on top. | Stage 1: BM25 shortlist → Stage 2: sort by TF-IDF $\cos(q,d)$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L237-L242) |

### C. Query Expansion / Splitting (No Model Needed)

| Technique | Layman Analogy | How It Works | Code Pointer |
|---|---|---|---|
| **Feedback (PRF)** | "Read the top 3 hits, borrow the 5 most distinctive words from them, add them to your question, and search again." (Pseudo-relevance feedback.) | Weight $= \text{count}(t) \cdot \ln\left(1 + \frac{N}{\text{df}(t)}\right)$; reruns BM25 with `q + q + top5`. | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L152-L162), `#L246-L250` |
| **Decomposition** | Splits a multi-part question on `and / vs / or / while / ; / ?` into up to 3 smaller sub-questions, searches each, and fuses their ranks with RRF. | Rule-based split → RRF over original + sub-queries. | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L182-L188), `#L267-L304` |

### D. Context & Granularity Shaping (No Model Needed)

| Technique | Layman Analogy | How It Works | Code Pointer |
|---|---|---|---|
| **Page-first** | First picks the **best whole pages** (top `min(3, K)`), then ranks the individual chunks **only inside those winning pages**. Stops scattered noise fragments! | Parent BM25 on concatenated pages → child BM25 within winning pages. | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L131-L145), `#L207-L216` |
| **Context window** | Finds the same top-K chunks as BM25, then attaches the **immediate neighbor chunk before & after** on the same page so you don't lose surrounding sentences. | Same anchor ranks as BM25; expands context ±1 same-page chunk. | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L313-L325) |
| **Extractive compression** | Same top-K chunks as BM25, but keeps only the **2 best-matching sentences** per chunk to save prompt space (risk: can drop a qualifier/unit). | Same anchor ranks as BM25; top-2 sentences by keyword overlap. | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L326-L340) |

### E. Graph & Rule-Based Routing (No Model Needed)

| Technique | Layman Analogy | Core Formula / Rule | Code Pointer |
|---|---|---|---|
| **Graph walk** | Connects chunks that share rare words (appearing in 2–12 chunks), starts at the top BM25 hits, and lets "relevance water" flow along those links for 8 steps. | **Personalized PageRank:** $m \leftarrow 0.3\,s + 0.7\,P^\top m$ (8 steps) | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L66-L94) |
| **Adaptive routing** | A simple traffic cop: sends compound questions to **Decomposition**, long questions (≥7 keywords) to **Feedback**, and simple ones to **BM25**. | Deterministic `if/elif/else` rule. | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L189-L195) |
| **Corrective retrieval** | Checks if any top-3 hit covers **60%+** of the question's keywords. If not, it does a local retry: mines feedback words, searches with TF-IDF, and fuses with BM25. | Coverage $= \frac{\|W_i \cap Q\|}{\|Q\|}$; retry if $< 0.60$. | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L254-L266) |

### F. Neural / Ollama-Assisted Presets (8 methods)

| Technique | Needs | Layman Analogy | Formula / Flow | Code Pointer |
|---|---|---|---|---|
| **Dense** | Embed (`nomic-embed-text`) | "Meaning librarian": converts chunks & question into 768-number fingerprints and picks the closest meaning. | $\text{sim}(q,d) = \hat{v}_q \cdot \hat{v}_d$ (exact cosine on unit vectors) | [study_indexes.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_indexes.py#L26-L42) |
| **Hybrid fusion** | Embed | Combines the **Keyword Librarian (BM25)** + **Meaning Librarian (Dense)** using RRF so each covers the other's blind spots! | $\text{RRF}(\text{BM25}, \text{Dense})$ with $k=60$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L234-L236) |
| **HyDE** | Embed + LLM | Asks the LLM to write a fake *example* answer first, embeds that fake answer to find real matching pages (the fake answer is **never** shown as evidence). | LLM(fake doc) → Dense search | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L198-L206) |
| **Query2doc** | LLM | Asks the LLM for a short pseudo-answer and pastes it onto the repeated original question for BM25. | $\text{BM25}(q + q + \text{pseudo})$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L223-L228) |
| **Rewrite-Retrieve-Read** | LLM | Rewrites a messy user question into a crisp search query preserving part numbers & units, then runs BM25. | $\text{BM25}(\text{rewrite}(q))$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L217-L222) |
| **Step-back** | LLM | Asks a broader "big-picture" version of the question and fuses its BM25 hits with the original query's BM25 hits. | $\text{RRF}(\text{BM25}(q), \text{BM25}(\text{broad}(q)))$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L270-L276) |
| **RAG-Fusion** | LLM | Asks the LLM for 3 alternative phrasings of the question, runs BM25 on all 4, and merges them with RRF. | $\text{RRF}(q, q_1, q_2, q_3)$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L288-L298) |
| **Two-hop** | LLM | Reads the first 2 hits, asks one follow-up question for missing evidence, searches again, and fuses both lists. | $\text{RRF}(\text{BM25}(q), \text{BM25}(\text{followup}))$ | [study_pipelines.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_pipelines.py#L277-L287) |

---

## 3. The 13 Library Retrieval Engines (`backend/app/retrieval/`)

These wrap the production document retrievers via [shared_runner.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/shared_runner.py):
- `bm25` (`bm25.py`), `dense` (`dense.py`), `hybrid` (`hybrid.py`), `mmr` (`mmr.py`), `ensemble` (`ensemble.py` — weighted normalized fusion), `rerank` (`post_retrieval.py` — lexical, cross-encoder, or LLM), `graph` (`graph.py` — **raw unweighted entity-set overlap** over part numbers & units; see Section 7 for why it scored poorly on 10 PDFs!), `agentic` (`options.py` — deterministic router).
- **Currently need optional packages not installed in `.venv`:** `sparse` & `dense_sparse` (SPLADE — needs `torch` + `transformers`), `cross_encoder` reranker (needs `sentence_transformers`).
- **Require LLM generation:** `self_query`, `multi_vector`, `iterative`.

---

## 4. All 9 Chunking Strategies (`backend/app/chunking/`)

| Strategy | Plain-English Description | File Pointer |
|---|---|---|
| **Fixed size** | Slices text every `N` chars/tokens with `overlap` (keeps table rows together). Fastest. | [fixed.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/fixed.py) |
| **Recursive** | Cuts at paragraphs → lines → sentences → characters to keep ideas intact. Great default. | [recursive.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/recursive.py) |
| **Sliding window** | Moves a sentence window forward with high overlap (e.g., 400 chars) so context rarely breaks. | [sliding_window.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/sliding_window.py) |
| **Sentence** | Packs whole sentences until the chunk hits `size`. | [sentence.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/sentence.py) |
| **Structure aware** | Respects headings/sections and keeps engineering tables grouped together. | [structure_aware.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/structure_aware.py) |
| **Parent-child** | Indexes smaller "child" chunks for sharp matching, returns bigger "parent" sections as evidence. | [parent_child.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/parent_child.py) |
| **Sentence window** | Indexes **one sentence per chunk**, then expands to neighboring sentences at search time (huge index: 63,173 chunks on 10 PDFs!). | [sentence_window.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/sentence_window.py) |
| **Semantic** | Uses Ollama embeddings to cut where the *topic* shifts (slow on 1,098 pages). | [semantic.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/semantic.py) |
| **Contextual** | Uses an LLM to prepend a mini-summary to every chunk before indexing (slow; requires generation). | [contextual.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/chunking/contextual.py) |

---

## 5. Where Everything Is Stored (Exact Disk Locations)

| What | Exact Location | Format / Purpose |
|---|---|---|
| **Original 10 PDFs** | `Engineering-RAG-Documents/` | Frozen source datasheets (`01_LM358.pdf` … `10_Siemens_S7_1200.pdf`, 1,098 pages). |
| **3 Pilot PDF copies** | `.app-data/uploads/` | Legacy pilot PDFs (`01_LM358`, `02_L293D`, `03_BMP280`). |
| **Parsed PDF caches (text + tables)** | `evaluation_dataset/<sha256>.json` | All 10 PDFs pre-parsed into `DocumentSegment` records (11,775 total). Loads in ~72 ms! |
| **Frozen 50-question benchmark** | [questions_v0.1.json](file:///c:/Users/salon/Downloads/EngiRAG/evaluation_dataset/questions_v0.1.json) | Questions, gold answers, gold PDF names & 1-based page numbers, category labels. |
| **Chunks during UI experiments** | **In-memory + snapshot inside** [rag.sqlite3](file:///c:/Users/salon/Downloads/EngiRAG/backend/data/rag.sqlite3) (`studies` table, zlib-compressed JSON) | Each experiment stores its own frozen snapshot (config, pages, chunks, top-K hits, metrics, timing, reviews) so deleting or editing live library docs never breaks old studies. |
| **Live Library docs/chunks** | [rag.sqlite3](file:///c:/Users/salon/Downloads/EngiRAG/backend/data/rag.sqlite3) (`documents` / `chunks` tables via [repository.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/storage/repository.py)) | Separate from experiment snapshots; starts empty unless you upload in **Library**. |
| **Dense embeddings (UI runs)** | **In-memory during the run** (not persisted to disk by `study_engine.py`) | Why re-running Dense in the UI takes ~44 minutes on all 10 PDFs each time! |
| **Dense embeddings (CLI runner)** | `experiments/cache/*.npz` | Cached compressed numpy matrices saved by [full_retrieval_study.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/benchmarks/full_retrieval_study.py). |
| **Structured benchmark outputs** | `experiments/full_model_free_*.{csv,json}` and `experiments/pilot-results.csv` | Machine-readable tables for all 59 model-free runs + pilot baseline. |
| **Reports & docs** | `docs/` | [full_benchmark_report.md](file:///c:/Users/salon/Downloads/EngiRAG/docs/full_benchmark_report.md), [dense_vs_bm25_recursive_report.md](file:///c:/Users/salon/Downloads/EngiRAG/docs/dense_vs_bm25_recursive_report.md), and this guide. |

---

## 6. UI-to-Code Map (Every Screen & Where to Find It)

| UI Tab / Feature | What You Do There | Frontend File | Backend File / Endpoint |
|---|---|---|---|
| **Experiments → Setup** | Pick **Full benchmark · 10 PDFs (50 questions)** or **Engineering pilot · 3 PDFs**, pick pipelines, chunking, `k`, toggle Ollama answers, click **Run**. | [Setup.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Setup.tsx) · [Options.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Options.tsx) · [model.ts](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/model.ts) | `POST /api/studies` in [studies.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/studies.py) → [study_engine.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_engine.py) |
| **Experiments → Overview / Standings** | Compare all pipelines side-by-side, filter by category, open any question, download CSV/JSON. | [Results.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Results.tsx) · [Standings.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Standings.tsx) | `GET /api/studies/{id}` in [studies.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/studies.py) |
| **Experiments → Evidence / Boundary map** | Inspect exact retrieved chunks, query trace, and **compare where two chunkers split the same page**. | [Splits.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Splits.tsx) · [BoundaryMap.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/BoundaryMap.tsx) | Snapshot inside `GET /api/studies/{id}` |
| **Experiments → Claim Review** | Manually mark generated claims as `supported / unsupported / contradicted / uncertain` or `abstained`. | [ReviewPanel.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/ReviewPanel.tsx) | `POST /api/studies/{id}/review/{side}/{n}` in [studies.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/studies.py) |
| **Documents** | Upload your own PDF/DOCX/TXT, inspect chunk sizes & sample IDF/TF-IDF/embedding weights. | [Workspace.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Workspace.tsx) · [IndexSamples.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/IndexSamples.tsx) | `POST /api/workspace` in [studies.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/studies.py) |
| **Chat** | Ask one live question against your selected pipeline & inspect the evidence and trace. | [Workspace.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Workspace.tsx) | `POST /api/workspace` |
| **Library** | Legacy persistent document manager (upload, re-chunk, stored indexes). | Main app (`frontend/src/`) | [main.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/main.py) · [repository.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/storage/repository.py) |
| **Experiments History sidebar** | Reopen, duplicate, cancel, or delete any saved study. | [Lab.tsx](file:///c:/Users/salon/Downloads/EngiRAG/frontend/src/lab/Lab.tsx) | `GET/DELETE /api/studies`, `POST /api/studies/{id}/cancel` |

---

## 7. Evaluation Metrics: Formulas & *Why* We Use Them

Implemented in [study_engine.py (`page_scores`)](file:///c:/Users/salon/Downloads/EngiRAG/backend/app/study_engine.py#L222-L240) and [metrics.py](file:///c:/Users/salon/Downloads/EngiRAG/backend/benchmarks/metrics.py):

| Metric | Formula | Why We Chose It |
|---|---|---|
| **Recall@K** | $\frac{\|\text{TopK unique pages} \cap \text{Gold pages}\|}{\|\text{Gold pages}\|}$ | Answers the most important RAG question: *"Did the right page even reach the LLM?"* If not, the LLM can't cite it. |
| **MRR** (Mean Reciprocal Rank) | $\frac{1}{\text{rank of FIRST gold page}}$ (or `0` if missed) | Tells you whether the right evidence landed at **#1** (`1.00`) vs buried at **#5** (`0.20`). |
| **NDCG@K** | $\text{DCG}@K = \sum_{i: p_i \in G} \frac{1}{\log_2(i+1)}$, divided by ideal DCG | Best single ranking metric when a question needs **multiple pages** (`multi_section` / `comparison`). |
| **95% Bootstrap CI** | 2,000 random resamples with replacement (`seed=20261105`), 2.5th & 97.5th percentiles | With only 44 scored questions, raw averages can fool you. Wide overlapping CIs stop us from declaring fake "winners." |
| **Why page-level relevance?** | All chunks on a gold PDF page count as relevant | Fair across *every* chunker — fixed, recursive, and sentence chunks produce completely different chunk IDs. |
| **Why exclude the 6 unanswerable questions from R@5/MRR/NDCG?** | Return `None` (unscored) | They have **no right page** in the PDFs. They exist to test **abstention** later when answer generation is ON. |

---

## 8. Key Observations From All Completed Experiments So Far

1. **Pilot (`17` Qs, `3` PDFs) vs Full (`50` Qs, `10` PDFs):**
   - `BM25` dropped from `0.70` Recall@5 on the pilot to `0.51–0.55` on the full corpus — **not** because the 3 pilot PDFs got lost (inside the 10-PDF index they still scored `0.77–0.90`), but because the **7 new PDFs are much harder**, especially **`08_RP2040.pdf` (642 pages = 58.5% of the whole corpus!)**.
2. **BM25 vs. Dense on `recursive(1000/150)` (`50` Qs, `10` PDFs, `c67db908`):**
   - **Practically tied overall:** BM25 (`R@5 = 0.5455`, `NDCG = 0.4280`, **`83.9 ms`/q**, **`0.79 s` build**) vs Dense (`R@5 = 0.5530`, `NDCG = 0.4228`, `2,183 ms`/q, **`43.8 min` build**).
   - **Mirror-image strengths (20/44 questions won by only one side!):**
     - **BM25 wins `table_based`** (`0.875` vs `0.500` R@5) and compact pin/rating sheets (`L293D`, `ULN2003A`, `STM32F103`).
     - **Dense wins `basic_factual`** (`0.700` vs `0.550`), **`comparison`** (`0.563` vs `0.313`), `05_NE555.pdf` (`1.000` vs `0.250`), and **`08_RP2040.pdf`** (`0.444` vs `0.000`).
3. **Across 59 model-free configurations ([full_benchmark_report.md](file:///c:/Users/salon/Downloads/EngiRAG/docs/full_benchmark_report.md)):**
   - **Best model-free ranking (MRR/NDCG):** `structure_aware` + **`Page-first`** (`MRR = 0.4545`, `NDCG = 0.4496`).
   - **Best model-free Recall@5:** `recursive` + **`Decomposition`** (`R@5 = 0.5568`).
   - **Fastest strong pick:** `fixed` + **`Page-first`** (`NDCG = 0.4415`, **`67.9 ms`/q**).
   - **`Page-first` and `Lexical fusion`** consistently beat standalone `BM25` and `TF-IDF`.
   - **What hurt performance:** `Library · Graph Entities` collapsed (`R@5 = 0.0909` — unweighted unit overlap drowned by `RP2040`), `BM25 + Lexical rerank` hurt all 3 chunkers, and `sentence_window(w=2)` blew up to **63,173 chunks** (5× slower, `BM25 R@5 = 0.4091`).
4. **Biggest takeaway:** **Hybrid retrieval (BM25 + Dense via RRF)** is the #1 high-value next test, because BM25 and Dense are individually ~55% Recall@5 yet solve **10 unique questions each**!
