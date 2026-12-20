# EngiRAG • Research guide

## What the experiment compares

The 21 research presets retrieve source passages. The same editor also provides 13 library retrieval engines, listed in README.md. With **Use Ollama** enabled they pass their evidence through the chosen answer template. Turning it off isolates retrieval and context preparation. Some methods still need a language model to transform the query. The presets cover several families, including traditional retrieval controls and paper-inspired adaptations. This is a practical selection from a larger literature.

The [original RAG work](https://arxiv.org/abs/2005.11401) studied coupling a generator to external memory. The [survey by Gao et al.](https://arxiv.org/abs/2312.10997) organizes changes before, during and after retrieval. We use this separation to isolate where an engineering question succeeds or fails. Our runner uses independently configured components and a shared reader. It does not train a joint retriever and generator.

## Model-free retrieval

In the table, K is the requested number of final chunks. The standard shortlist has at most max(30, 4K) hits. All rank fusion uses one-based ranks with a smoothing constant of 60. Each list contributes 1 / (60 + rank) to each candidate it contains.

| Method | What the code does | Basis and scope |
| --- | --- | --- |
| BM25 | Score term frequency with saturation and document length normalization. | [Robertson and Zaragoza](https://doi.org/10.1561/1500000019). BM25Okapi from rank-bm25. |
| TF-IDF | Compare sparse word vectors with smoothed inverse document frequencies using cosine. | [Manning, Raghavan and Schütze](https://nlp.stanford.edu/IR-book/html/htmledition/scoring-term-weighting-and-the-vector-space-model-1.html). |
| Lexical fusion | Combine BM25 and TF-IDF ranked candidates. | [Cormack, Clarke and Buettcher](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf). Both inputs are lexical. |
| MMR | Pick useful passages while penalizing similarity to already picked passages. Relevance weight 0.65, Jaccard redundancy weight 0.35. | [Carbonell and Goldstein](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf). Similarity uses token sets. |
| Two-stage rerank | Use BM25 for recall, then reorder the shortlist by TF-IDF cosine. | [Nogueira and Cho](https://arxiv.org/abs/1901.04085) illustrate the two-stage design with BERT. This implementation uses a lightweight lexical scorer instead of BERT. |
| Feedback | Mine up to five specific terms from three initial hits, double the original query and rerun BM25. | [Pseudo-relevance feedback](https://nlp.stanford.edu/IR-book/pdf/irbookprint.pdf#page=203). A poor first pass may redirect the search. |
| Decomposition | Split on conjunctions or punctuation, search up to three parts and fuse their lists with the original. | [Press et al.](https://arxiv.org/abs/2210.03350) motivate breaking questions into parts. The local rule neither trains a decomposer nor answers intermediate questions. |
| Page-first | Rank concatenated page contents with BM25, retain up to three pages and rank their children by global BM25. Unpaged text uses eight-chunk blocks. | Inspired by the long-unit tradeoff in [LongRAG](https://arxiv.org/abs/2406.15319). No long-context model is assumed. Page-level evaluation can favor this grouping. |
| Context window | Retrieve short anchors and add an adjacent chunk on each side within the same page. | [Dense X Retrieval](https://arxiv.org/abs/2312.06648) studies retrieval granularity. This is an engineering variant for testing local context. |
| Extractive compression | Retain up to two high-overlap sentences per retrieved chunk in source order. | [RECOMP](https://arxiv.org/abs/2310.04408) uses learned compressors. Here lexical overlap provides a transparent baseline. Check for lost qualifiers, values or units. |
| Graph walk | Link passages through words occurring in 2–12 chunks. Seed by reciprocal BM25 rank and diffuse for eight iterations with a 30% restart probability. | Inspired by personalized PageRank in [HippoRAG](https://arxiv.org/abs/2405.14831). The graph contains chunks and lexical links. It lacks an LLM-extracted entity graph. |
| Adaptive routing | Route compound questions to decomposition, queries with seven or more distinct keywords to feedback and other queries to BM25. | [Adaptive-RAG](https://arxiv.org/abs/2403.14403) learns complexity. Our deterministic router always retrieves. |
| Corrective retrieval | When no top-three hit covers 60% of query keywords, expand locally and fuse TF-IDF and original BM25 results. | [CRAG](https://arxiv.org/abs/2401.15884) motivates correction. Our gate is heuristic and correction stays inside the selected corpus. No web fallback or learned evaluator. |

## Ollama-assisted retrieval

| Method | Model requirement | Actual behavior and source |
| --- | --- | --- |
| Dense | Embeddings | Normalize vectors and rank by exact cosine. [DPR](https://arxiv.org/abs/2004.04906) motivates semantic retrieval. The configured encoder is shared by passages and questions. |
| Hybrid fusion | Embeddings | Combine dense and BM25 ranking by [reciprocal rank fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf). |
| HyDE | Both models | Generate one hypothetical passage, then embed it as the search key. [Gao et al.](https://arxiv.org/abs/2212.10496). The generated passage never serves as evidence. |
| Query2doc | Language | Append a zero-shot hypothetical passage to the original question repeated twice for BM25. [Wang et al.](https://arxiv.org/abs/2303.07678) use few-shot expansion. |
| Rewrite-Retrieve-Read | Language | Prompt for a focused question preserving identifiers, then retrieve with BM25. [Ma et al.](https://arxiv.org/abs/2305.14283) also explore training the rewriter. Here it is prompted only. |
| Step-back | Language | Generate a more general engineering question, then fuse its results with the original query. An application of [step-back abstraction](https://arxiv.org/abs/2310.06117). |
| RAG-Fusion | Language | Generate up to three alternative query lines. Search distinct variants plus the original and combine their ranks. [Rackauckas](https://arxiv.org/abs/2402.03367). Inspect traces for drift. |
| Two-hop | Language | Give the first two match excerpts to a local model, request one follow-up search and fuse the two result lists. [IRCoT](https://arxiv.org/abs/2212.10509) motivates evidence-dependent retrieval. This bounded variant uses a follow-up question. |

Each query transformation is capped at 1,200 generated characters. Retrieved evidence always comes from the indexed sources. In Evidence, inspect the trace, matched text and submitted prompt separately. A matching reference page can still contain irrelevant passages. For technical claims review the exact supporting sentence and units.

## Interpreting the bundled pilot

Run `python backend/pilot_comparison.py` from the project root to reproduce [pilot-results.csv](experiments/pilot-results.csv). This script uses the same search implementation as the browser. It needs no model weights. Three PDFs, 17 questions, 13 retrieval configurations and K = 5 give 221 outcomes. The common recursive split used 1,000 characters and 150 requested overlap. The two unanswerable items have no gold pages. Page metrics average over the remaining 15 items.

- Page-first had 80.0% recall against 70.0% for BM25. The gap on this small pilot is a hypothesis worth testing on more documents. It is not an estimate of general accuracy.
- Lexical fusion matched BM25 recall but improved mean reciprocal rank from 0.589 to 0.647. Relevant pages tended to appear earlier.
- Extraction reduced average evidence from 2,416 to 540 characters. Neighbor expansion increased it to 5,549. These two pipelines keep the same anchor ranks. Test them with generation enabled to measure answer-level effects.
- Human unsupported rate excludes uncertain claims and unreviewed answers. A missing score never means zero hallucinations. Inspect answer coverage, incorrect abstentions and numerical units before drawing conclusions.

## Reproducibility and boundaries

Use the same split, K, corpus and generator for each retrieval comparison. The overall table intersects scored questions across pipelines with at least one page score in the selected category. Fully unavailable pipelines show dashes. The two-pipeline detail uses the corresponding pairwise intersection. Timing includes model-based query generation and context assembly, with final answer generation measured separately. Library methods include on-demand index work. Presets report index build time separately. Average context counts chunk text before formatting and prompt truncation. Repeated text counts each time it is included.

The neural paths were exercised with test doubles, so this package makes no neural quality claim. Complete model runs require locally available Ollama weights. Full-suite experiments can be long because every pipeline builds a fresh index. On the 17-question pilot, the 21 research presets request up to 357 final answers and the full catalog up to 578 final answers plus query-transform calls. Start with a pair or a single custom question.

Several papers require additional infrastructure or training. [Self-RAG](https://arxiv.org/abs/2310.11511) trains retrieval and reflection behavior, [RAPTOR](https://arxiv.org/abs/2401.18059) builds a recursive summary tree, and [GraphRAG](https://arxiv.org/abs/2404.16130) uses a graph and community summaries. These papers are further reading. The existing graph walk, page-first and corrective pipelines do not reproduce them.

## Interpretation of answer scores

The [RAGAS paper](https://arxiv.org/abs/2309.15217) discusses why retrieval quality and answer quality require separate checks. This application uses its own page metrics, claim labels and optional verifier outputs. Automated support averages scored answers. Manual unsupported rate pools reviewed factual claims and excludes uncertain claims and abstentions. Inspect the number of reviews and any failed questions before reporting a rate. Use the actual prompt when reviewing generated summaries or context truncation.
