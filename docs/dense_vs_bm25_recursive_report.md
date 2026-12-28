# BM25 vs. Dense Retrieval Over Recursive Chunking (Full 10-PDF / 50-Question Study)

**Study ID:** `c67db908cf964f0a8f642d2a9720b2ac`  
**Run Date:** `2026-12-27T15:00:57Z` (`status: complete`)  
**Engine:** `EngiRAG shared runner 3` (`backend/data/rag.sqlite3`)  
**Settings:** Recursive chunking (`1,000` characters, `150` character overlap) · `top-k = 5` · Generation **OFF** (`generate = false`)  
**Dense Embedding Model:** `nomic-embed-text` (`768` dimensions via local Ollama)  
**Corpus:** All 10 engineering PDFs (`1,098` pages · `11,775` parsed segments · `12,668` chunks)  
**Dataset:** `engineering-rag-frozen-v0.1` (`50` total questions: `44` answerable scored + `6` unanswerable excluded from retrieval scoring)

---

## 1. Plain-English Guide: How the 50-Question Evaluation Tests the 10 Documents

Think of EngiRAG like a **super-fast open-book exam** across a stack of **10 technical manuals** totaling **1,098 pages** (everything from an 11-page PLC overview to a massive 642-page microcontroller manual, the RP2040).

### Step 1: Chopp­ing the manuals into searchable cards (Recursive Chunking)
A search engine doesn't read a 642-page PDF all at once. First, EngiRAG slices all 10 PDFs into **12,668 small note cards ("chunks")**, each up to **1,000 characters** long, with a **150-character overlap** so sentences aren't accidentally cut in half across two cards.
- **Recursive** means it tries to cut cleanly at natural breaks first (paragraphs, then lines, then sentences) before falling back to hard cuts.
- Every card remembers **which PDF** and **which page number** it came from.

### Step 2: Two different "librarians" search those 12,668 cards
For each question, we ask two different search methods to hand back their **top 5 best cards**:
1. **BM25 (Keyword Librarian):** Looks for **exact word and number matches** — like a very smart Ctrl+F that cares most about rare, specific words (e.g., `600 mA`, `Cortex-M3`, `BMP280`).
2. **Dense / `nomic-embed-text` (Meaning Librarian):** First converts all 12,668 cards into numeric "meaning fingerprints" (768-number vectors). At question time, it converts your question into a fingerprint and picks the cards whose **meaning** is closest — even if the wording is different.

### Step 3: Checking the answer key (the 50 frozen questions)
We already know **which exact PDF and page(s)** hold the right answer for **44 answerable questions** across 5 types of real engineering tasks:
- **Basic factual (10 questions):** Straightforward "what is this chip / what does it do?" lookups.
- **Numerical / unit (10 questions):** Exact numbers and units like supply voltage (`3 V to 36 V`) or current (`600 mA`).
- **Table-based (8 questions):** Values tucked inside spec tables or pinout/rating tables.
- **Multi-section (8 questions):** Questions whose full answer spans more than one section or page.
- **Comparison (8 questions):** Questions comparing two modes, versions, or features.
- **Unanswerable (6 questions):** Trick questions whose answer is **not** in the PDFs at all. They have no "correct page," so they are **not** counted in the page-search scores below (later, when an AI answer generator is turned on, these 6 questions test whether the system honestly says *"I don't know"* instead of making something up).

> **Important:** In this experiment, **no AI answer was written yet.** We are grading *only* the librarians: *"Out of the 5 pages they pulled off the shelf, did they find the right page(s)?"*

### Step 4: What the three scores mean (0.00 to 1.00, higher is better)
- **Recall@5 (Did it find it at all?):** Fraction of the required gold pages that appeared anywhere in the top 5 results. If a question needs 2 pages and the librarian found 1, Recall@5 = `0.50`.
- **MRR — Mean Reciprocal Rank (How high up was the FIRST right page?):**
  - 1st place = `1.00`, 2nd = `0.50`, 3rd = `0.33`, 4th = `0.25`, 5th = `0.20`, missed = `0.00`.
- **NDCG@5 (Overall ranking quality):** Combines *both* how many right pages were found and how close to the top they were ranked.

---

## 2. Overall Results & Speed Comparison

| Metric | `recursive + BM25` | `recursive + Dense` (`nomic-embed-text`) | Winner / Difference |
|---|---:|---:|---|
| **Chunks indexed** | 12,668 | 12,668 | Identical split |
| **Index dimension** | 18,490 vocab terms | 768 dense floats | — |
| **Recall@5 [95% CI]** | 0.5455 [0.4091, 0.6818] | **0.5530** [0.4167, 0.6894] | Practical tie (+0.0075 Dense) |
| **MRR [95% CI]** | **0.4136** [0.2898, 0.5519] | 0.4023 [0.2913, 0.5190] | Practical tie (+0.0113 BM25) |
| **NDCG@5 [95% CI]** | **0.4280** [0.3081, 0.5556] | 0.4228 [0.3153, 0.5381] | Practical tie (+0.0052 BM25) |
| **Median Recall@5 / MRR / NDCG@5** | 0.7500 / 0.2500 / 0.4088 | 0.7500 / **0.3333** / **0.4653** | Dense ranks slightly higher at median |
| **Split time** | 0.24 s (243.7 ms) | 0.51 s (512.4 ms) | Fast for both |
| **Index build / embed time** | **0.79 s** (789.5 ms) | 2,630.15 s (**43.8 min**) | **BM25 is ~3,331× faster to build** |
| **Mean query latency** | **83.9 ms** | 2,183.1 ms (2.18 s) | **BM25 is ~26× faster per query** |
| **Median / p95 / Max query latency** | 96.8 / 153.8 / 169.5 ms | 2,181.8 / 2,220.2 / 2,239.6 ms | Dense is dominated by Ollama query embedding |
| **Mean context chars (top 5)** | 1,948.2 | 1,884.2 | Nearly identical |
| **Errors** | 0 / 50 | 0 / 50 | Clean full run |

**Bottom line:** Overall, BM25 and Dense are **statistically tied** (their 95% confidence intervals overlap almost completely), but **BM25 builds 3,331× faster and searches 26× faster**. Total study wall time was **46.4 minutes** (`2,785.5 s`), with **94.4%** of that time spent embedding the 12,668 chunks via Ollama.

---

## 3. Performance by Question Category

| Category | Scored `n` | BM25 R@5 [95% CI] | Dense R@5 [95% CI] | BM25 MRR | Dense MRR | BM25 NDCG@5 | Dense NDCG@5 | Clear Advantage |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`basic_factual`** | 10 | 0.5500 [0.250, 0.850] | **0.7000** [0.400, 1.000] | 0.3867 | **0.5333** | 0.4193 | **0.5762** | **Dense (+15.0 pts R@5, +15.7 pts NDCG)** |
| **`numerical_unit`** | 10 | 0.4000 [0.100, 0.700] | **0.4500** [0.150, 0.750] | **0.3500** | 0.2450 | **0.3551** | 0.2930 | Mixed (Dense slightly higher recall; BM25 ranks higher) |
| **`table_based`** | 8 | **0.8750** [0.625, 1.000] | 0.5000 [0.125, 0.875] | **0.5104** | 0.3333 | **0.5990** | 0.3750 | **BM25 (+37.5 pts R@5, +22.4 pts NDCG)** |
| **`multi_section`** | 8 | **0.6250** [0.312, 0.875] | 0.5417 [0.271, 0.812] | 0.4688 | **0.5104** | **0.4704** | 0.4558 | Mixed (slight BM25 recall edge; Dense MRR edge) |
| **`comparison`** | 8 | 0.3125 [0.062, 0.625] | **0.5625** [0.250, 0.875] | 0.3750 | **0.3958** | 0.3166 | **0.4080** | **Dense (+25.0 pts R@5, +9.1 pts NDCG)** |
| **`unanswerable`** | 6 | — | — | — | — | — | — | Unscored (no gold pages; abstention checked with LLM on) |

**What stands out in plain English:**
- **BM25 dominates tables (`0.875` vs `0.500` R@5).** Spec tables are full of short labels, part codes, and units — exact keyword matching thrives there.
- **Dense dominates factual overviews (`0.700` vs `0.550`) and comparisons (`0.563` vs `0.313`).** Those questions often phrase concepts differently from the datasheet text, so matching *meaning* wins.
- **Both struggle on `numerical_unit` (`0.40–0.45` R@5).** Numbers and units like `3.3 V`, `5 V`, or `100 mA` show up in *many* different datasheets, making it hard to pick the right page from a single question.

---

## 4. Performance by Source Document (All 10 PDFs)

| Source PDF (Total Qs) | Scored `n` | BM25 R@5 | Dense R@5 | BM25 MRR | Dense MRR | BM25 NDCG@5 | Dense NDCG@5 | Stronger Method |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `01_LM358.pdf` (5) | 5 | **0.8000** | 0.6000 | 0.5500 | **0.6000** | **0.6123** | 0.6000 | Slight BM25 recall |
| `02_L293D.pdf` (5) | 5 | **0.9000** | 0.5000 | **0.7000** | 0.3667 | **0.7068** | 0.3915 | **BM25 (+40.0 pts R@5)** |
| `03_BMP280.pdf` (7) | 5 | 0.8000 | 0.8000 | 0.3900 | **0.5667** | 0.4897 | **0.6262** | **Dense (better rank)** |
| `04_ADXL345.pdf` (5) | 5 | 0.5000 | 0.5000 | 0.6000 | **0.6400** | 0.4927 | 0.4927 | Tie |
| `05_NE555.pdf` (5) | 4 | 0.2500 | **1.0000** | 0.1250 | **0.3333** | 0.1577 | **0.4981** | **Dense (+75.0 pts R@5)** |
| `06_ULN2003A.pdf` (5) | 5 | **0.5000** | 0.2000 | **0.3667** | 0.2000 | **0.3774** | 0.2000 | **BM25 (+30.0 pts R@5)** |
| `07_STM32F103.pdf` (6) | 5 | **0.4000** | 0.2000 | **0.4000** | 0.1000 | **0.4000** | 0.1262 | **BM25 (+20.0 pts R@5)** |
| `08_RP2040.pdf` (4) | 3 | 0.0000 | **0.4444** | 0.0000 | **0.2778** | 0.0000 | **0.2654** | **Dense (only method to hit)** |
| `09_ESP32.pdf` (4) | 4 | 0.3750 | **0.5000** | 0.1667 | 0.1667 | 0.2016 | **0.2500** | Slight Dense recall |
| `10_Siemens_S7_1200.pdf` (4) | 3 | 0.6667 | **1.0000** | 0.6667 | **0.8333** | 0.6667 | **0.8770** | **Dense (+33.3 pts R@5)** |

**Big takeaway:** On the massive 642-page **`08_RP2040.pdf`** manual (58.5% of all pages), **BM25 got 0/3 right**, while **Dense broke through and found relevant pages (`0.4444` R@5)**. On **`05_NE555.pdf`**, Dense hit **4/4 (100%)** while BM25 hit only 1/4. Meanwhile, BM25 dominated `02_L293D.pdf`, `06_ULN2003A.pdf`, and `07_STM32F103.pdf`.

---

## 5. Head-to-Head Summary (All 44 Answerable Questions)

- **By Recall@5:** BM25 wins **10** · Dense wins **10** · Both hit (tie) **16** · Both miss (`0.00`) **8**
- **By MRR (first-hit rank):** BM25 wins **14** · Dense wins **14** · Tie **16**

That is an almost **perfect 50/50 split on different questions**: **20 out of 44 questions** were retrieved better by *one* method while missed or ranked lower by the other. **This is the strongest practical evidence in favor of testing Hybrid Retrieval (BM25 + Dense via RRF)** — combining both librarians lets you capture each one's strengths at the same time.

---

## 6. Complete Question-by-Question Results (All 50 Questions)

| ID | Category | Source PDF | Gold Page(s) | BM25 (R / M / N) | Dense (R / M / N) |
|---|---|---|---|---|---|
| `ERAG-001` | `basic_factual` | `01_LM358.pdf` | `[1]` | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `ERAG-002` | `basic_factual` | `02_L293D.pdf` | `[1]` | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `ERAG-003` | `basic_factual` | `03_BMP280.pdf` | `[1]` | **1.00** / 0.20 / 0.39 | 0.00 / 0.00 / 0.00 |
| `ERAG-004` | `basic_factual` | `04_ADXL345.pdf` | `[1]` | 0.00 / 0.00 / 0.00 | **1.00** / 1.00 / 1.00 |
| `ERAG-005` | `basic_factual` | `05_NE555.pdf` | `[1]` | 0.00 / 0.00 / 0.00 | **1.00** / 0.50 / 0.63 |
| `ERAG-006` | `basic_factual` | `06_ULN2003A.pdf` | `[1]` | **1.00** / 0.33 / 0.50 | 0.00 / 0.00 / 0.00 |
| `ERAG-007` | `basic_factual` | `07_STM32F103.pdf` | `[1]` | 1.00 / **1.00** / 1.00 | 1.00 / 0.50 / 0.63 |
| `ERAG-008` | `basic_factual` | `08_RP2040.pdf` | `[9]` | 0.00 / 0.00 / 0.00 | **1.00** / 0.33 / 0.50 |
| `ERAG-009` | `basic_factual` | `09_ESP32.pdf` | `[1, 3]` | **0.50** / 0.33 / 0.31 | 0.00 / 0.00 / 0.00 |
| `ERAG-010` | `basic_factual` | `10_Siemens_S7_1200.pdf` | `[2]` | 0.00 / 0.00 / 0.00 | **1.00** / 1.00 / 1.00 |
| `ERAG-011` | `numerical_unit` | `01_LM358.pdf` | `[1]` | 1.00 / 0.50 / 0.63 | 1.00 / **1.00** / 1.00 |
| `ERAG-012` | `numerical_unit` | `02_L293D.pdf` | `[1, 4]` | **1.00** / 1.00 / 0.92 | 0.00 / 0.00 / 0.00 |
| `ERAG-013` | `numerical_unit` | `03_BMP280.pdf` | `[2]` | 1.00 / **1.00** / 1.00 | 1.00 / 0.50 / 0.63 |
| `ERAG-014` | `numerical_unit` | `04_ADXL345.pdf` | `[1, 4]` | 0.00 / 0.00 / 0.00 | **0.50** / 0.20 / 0.24 |
| `ERAG-015` | `numerical_unit` | `05_NE555.pdf` | `[4]` | 0.00 / 0.00 / 0.00 | **1.00** / 0.25 / 0.43 |
| `ERAG-016` | `numerical_unit` | `06_ULN2003A.pdf` | `[14]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-017` | `numerical_unit` | `07_STM32F103.pdf` | `[1]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-018` | `numerical_unit` | `08_RP2040.pdf` | `[10]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-019` | `numerical_unit` | `09_ESP32.pdf` | `[3]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-020` | `numerical_unit` | `10_Siemens_S7_1200.pdf` | `[3]` | 1.00 / **1.00** / 1.00 | 1.00 / 0.50 / 0.63 |
| `ERAG-021` | `table_based` | `01_LM358.pdf` | `[3]` | **1.00** / 0.25 / 0.43 | 0.00 / 0.00 / 0.00 |
| `ERAG-022` | `table_based` | `02_L293D.pdf` | `[3]` | **1.00** / 0.25 / 0.43 | 0.00 / 0.00 / 0.00 |
| `ERAG-023` | `table_based` | `03_BMP280.pdf` | `[24]` | 1.00 / 0.25 / 0.43 | 1.00 / **1.00** / 1.00 |
| `ERAG-024` | `table_based` | `04_ADXL345.pdf` | `[3]` | **1.00** / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-025` | `table_based` | `05_NE555.pdf` | `[3]` | 0.00 / 0.00 / 0.00 | **1.00** / 0.33 / 0.50 |
| `ERAG-026` | `table_based` | `06_ULN2003A.pdf` | `[3]` | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `ERAG-027` | `table_based` | `07_STM32F103.pdf` | `[38]` | **1.00** / 1.00 / 1.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-028` | `table_based` | `09_ESP32.pdf` | `[11]` | 1.00 / 0.33 / 0.50 | 1.00 / 0.33 / 0.50 |
| `ERAG-029` | `multi_section` | `01_LM358.pdf` | `[1]` | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `ERAG-030` | `multi_section` | `02_L293D.pdf` | `[1, 4]` | 0.50 / 0.25 / 0.26 | 0.50 / **0.33** / 0.31 |
| `ERAG-031` | `multi_section` | `03_BMP280.pdf` | `[2]` | 1.00 / 0.50 / 0.63 | 1.00 / **1.00** / 1.00 |
| `ERAG-032` | `multi_section` | `04_ADXL345.pdf` | `[1, 3]` | **1.00** / 1.00 / 0.85 | 0.50 / 1.00 / 0.61 |
| `ERAG-033` | `multi_section` | `05_NE555.pdf` | `[1]` | 1.00 / **0.50** / 0.63 | 1.00 / 0.25 / 0.43 |
| `ERAG-034` | `multi_section` | `06_ULN2003A.pdf` | `[1, 3]` | **0.50** / 0.50 / 0.39 | 0.00 / 0.00 / 0.00 |
| `ERAG-035` | `multi_section` | `07_STM32F103.pdf` | `[1]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-036` | `multi_section` | `08_RP2040.pdf` | `[9, 11, 122]` | 0.00 / 0.00 / 0.00 | **0.33** / 0.50 / 0.30 |
| `ERAG-037` | `comparison` | `01_LM358.pdf` | `[1]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-038` | `comparison` | `02_L293D.pdf` | `[1, 4]` | 1.00 / **1.00** / 0.92 | 1.00 / 0.50 / 0.65 |
| `ERAG-039` | `comparison` | `03_BMP280.pdf` | `[2]` | 0.00 / 0.00 / 0.00 | **1.00** / 0.33 / 0.50 |
| `ERAG-040` | `comparison` | `04_ADXL345.pdf` | `[1, 3]` | 0.50 / 1.00 / 0.61 | 0.50 / 1.00 / 0.61 |
| `ERAG-041` | `comparison` | `06_ULN2003A.pdf` | `[1]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-042` | `comparison` | `09_ESP32.pdf` | `[11]` | 0.00 / 0.00 / 0.00 | **1.00** / 0.33 / 0.50 |
| `ERAG-043` | `comparison` | `10_Siemens_S7_1200.pdf` | `[3]` | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| `ERAG-044` | `comparison` | `07_STM32F103.pdf` | `[1, 104]` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `ERAG-045` | `unanswerable` | `03_BMP280.pdf` | `—` | Unscored (no gold page) | Unscored (no gold page) |
| `ERAG-046` | `unanswerable` | `07_STM32F103.pdf` | `—` | Unscored (no gold page) | Unscored (no gold page) |
| `ERAG-047` | `unanswerable` | `03_BMP280.pdf` | `—` | Unscored (no gold page) | Unscored (no gold page) |
| `ERAG-048` | `unanswerable` | `05_NE555.pdf` | `—` | Unscored (no gold page) | Unscored (no gold page) |
| `ERAG-049` | `unanswerable` | `08_RP2040.pdf` | `—` | Unscored (no gold page) | Unscored (no gold page) |
| `ERAG-050` | `unanswerable` | `10_Siemens_S7_1200.pdf` | `—` | Unscored (no gold page) | Unscored (no gold page) |

*(Note: The 8 questions missed by **both** BM25 and Dense are `ERAG-016`, `ERAG-017`, `ERAG-018`, `ERAG-019`, `ERAG-035`, `ERAG-037`, `ERAG-041`, and `ERAG-044` — concentrated in `numerical_unit` and `comparison`.)*

---

## 7. Key Takeaways & Next Step

1. **Neither BM25 nor Dense wins alone** — both land around `55%` Recall@5 and `0.42–0.43` NDCG@5 across the 10-PDF corpus.
2. **They fail on *different* questions:** BM25 wins tables (`0.875` vs `0.500`), Dense wins factual (`0.700` vs `0.550`), comparisons (`0.563` vs `0.313`), and giant manuals like `RP2040` (`0.444` vs `0.000`).
3. **Speed heavily favors BM25** when you can't afford a 44-minute embedding pass and 2.2-second query latency on local CPU/Ollama.
4. **Recommended next test:** Run **Hybrid fusion (BM25 + Dense RRF)** over the same recursive chunks (and cache the embeddings!) to test whether combining both librarians pushes Recall@5 well past `0.55`, then enable answer generation to evaluate the **6 unanswerable questions**, faithfulness, and exact numerical/unit accuracy.

