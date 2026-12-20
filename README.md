# EngiRAG • Research workspace

Compare 2–34 configurations on the same sources, follow a metric back to a passage and inspect where each strategy split the text. The three bundled engineering PDFs and extracted pages are ready to use. Your live document library starts empty.

## Start on macOS or Linux

Open Terminal inside the extracted EngiRAG folder. Use Python 3.11 or 3.12. The setup downloads packages once.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements-core.txt
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. Stop with Control+C. Next time run just the activation and server commands. On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell, followed by the same pip and server commands.

The ZIP includes the built UI. Run a single server process for the local job queue. No Node setup or model is needed for the default experiment.

## First experiment

1. Leave the Engineering pilot selected. Choose **Model-free set · 13**, then **Run 13 pipelines**. This uses the same recursive split for each pipeline. For a quicker run, leave the default BM25 and TF-IDF pair selected.
2. On **Overview**, compare the full results table, select any two pipelines for detail, change category and open a question. Page scores use 15 labeled questions. The remaining two check abstention when generation is enabled.
3. In **Evidence**, open a ranked chunk and choose **Compare this page**. The boundary map shows uniquely located verbatim chunks. Select a colored segment to see the corresponding text and any matching passages in the other split. Repeated or reformatted text stays unmapped. The numbered lists below include all chunks.
4. Use **Duplicate** to try another configuration. To isolate retrieval, use the same splitting parameters on both sides and compare BM25 with TF-IDF.
5. **CSV** contains per-question metrics. **Full JSON** also includes source text, settings, answers, prompts and saved human reviews. Keep it private if the source material is sensitive.

## Move one pipeline between views

1. In **Documents**, upload up to 20 PDFs, DOCX files or UTF-8 text files. Select the primary file, then any additional files. You can also use the pilot. Choose a pipeline and click **Inspect split & index**. Select a bar to see a chunk and open the extracted page. Bar height represents character count on that page. For the research presets the first indexed item shows a sample of its IDF values, TF-IDF weights or dense coordinates. The library engines create their search indexes on demand.
2. In **Chat**, the same selection and settings remain active. Search evidence, expand a hit, compare its rank and context, and inspect the query trace. Turn on answer generation to review claims against the submitted prompt. Questions are independent. Chat keeps up to 20 turns in memory. Clearing history, reloading or opening another experiment pipeline replaces this session. Chat rebuilds a fresh split for each request, so model-generated indexing text can vary.
3. Select **Compare in Experiments**. The active pipeline becomes A and a lexical control becomes B. Change the pipeline or one parameter, add other configurations, then run. From setup or a completed comparison, **Open A in Chat** carries the settings and selected question back to the live workspace. The original sources must still be available to rerun.
4. **Library** retains the original editor for stored files, re-chunking, persistent index coverage and legacy tools. Upload creates a stored default split. Live previews and comparisons work independently from the original file. They use temporary indexes and leave the stored split unchanged.

Experiment snapshots include settings, file hashes, pages, chunks, answers and reviews. Removing a source does not remove saved experiments. Delete those separately. Local data defaults to backend/data.

### Scoring your own questions

Enter one question per line, up to 50. Leave the pilot question field empty to use its 17 built-in questions. Plain questions have timing and evidence but no reference-page scores. To score PDF retrieval, use the numbered file list below the box and one-based PDF pages. For example, with the bundled pilot use

```text
Which sensor measures pressure? || 3 || 1 || BMP280
What is the specified cost of a BMP280? || 3 || -
```

The fields are question, file number, comma-separated pages or a dash for unanswerable, and an optional reference answer. The example illustrates the format. Review your labels before drawing conclusions. Each question supports one reference file. Only the question goes to retrieval and generation. Use plain questions for DOCX and TXT. The runner rejects missing reference pages. Prompt ordering is applied after rank metrics are computed.

Read [RESEARCH.md](RESEARCH.md) for primary sources, differences from the published systems and a reproducible results table. The pipeline names in the app link to paper references through the setup panel. The full JSON contains query traces and extracted document text.

## Optional Ollama path

Choose **All 21 · Ollama** once both models are installed. Answer generation has a separate toggle. The model-free preset turns it off. The shared settings apply to every method in a preset. Edit one method to customize that split, or use **Apply A’s split to all** to restore a controlled comparison.

Start local Ollama and install the models you intend to use. Dense search uses `ollama pull nomic-embed-text`. Answer generation uses `ollama pull qwen2.5:7b`. The defaults are configurable through RAG_EMBEDDING_MODEL, RAG_GENERATION_MODEL and OLLAMA_BASE_URL. The shared workspace uses Ollama for generation. An optional Gemini configuration only affects the legacy Library tools. You can also select a local Sentence Transformers encoder for dense retrieval and semantic splitting. Keep the Ollama URL local for private data. Token-based operations may fetch the cl100k_base vocabulary on first use.

Enable **Use Ollama** to generate an answer per question per arm. Check the submitted prompt in Evidence, add one entry per factual claim and save before switching questions. Mark abstentions separately. Unsupported rate is (unsupported + contradicted) / assessed factual claims. Uncertain claims are excluded. A dash indicates no assessed claims. The rate reflects human labels against retrieved evidence. It cannot establish factual truth on its own.

## How the pilot works

The three PDF hashes are checked against evaluation_dataset/questions_v0.1.json. The cache next to that file avoids parsing PDFs on every run. Rebuild with `python backend/prepare_pilot.py` if necessary. Preserve the hidden .app-data/uploads folder when moving the project.

The selected pipelines run sequentially and independently. The lexical methods use case-folded engineering tokens and the full selected corpus. BM25 uses BM25Okapi. TF-IDF uses smoothed inverse document frequency and cosine similarity. The 21 research presets omit the legacy chat retriever's query-dependent filename filter. Dense search uses normalized vectors and exact cosine ranking. Each run builds fresh indexes. The saved snapshot contains the split text and ranked evidence, excluding the raw vector matrix.

Scores deduplicate pages in first-hit order after selecting K chunks. A reference page hit is a proxy for relevant evidence. Timing includes actual local search and any query embedding. Research presets time index construction separately. Library engines include on-demand indexing in search latency. Answer generation is timed separately. The 17-question pilot is separate from the 50-question benchmark.

## Editing and tests

For UI development use Node 20+ and run `cd frontend && npm ci && npm run dev` in a second terminal. Open http://localhost:5173. Use `npm run build` from frontend to refresh the UI served by Python. The original chat, chunk inspector, model comparison and optional vector adapters are retained. See ORIGINAL-README.md for their previous configuration.

To install optional vector stores and test dependencies use `python -m pip install -r backend/requirements.txt`. Run `python -m pytest backend/tests/test_shared_workspace.py backend/tests/test_studies.py backend/tests/test_study_pipelines.py -q` for the new runner or `python -m pytest backend/tests -q` for all tests. The original full-corpus hash test requires all ten exact benchmark PDFs in Engineering-RAG-Documents. Seven were absent in the supplied archive. Schema, counts and the three pilot hashes are always tested. The external ten-PDF hash check skips when its directory is absent. Supplying a partial directory fails the check. See ROADMAP.md for implementation status.

## Technique inventory

All three views use one pipeline editor and runner. The 34 menu choices consist of 21 research presets and 13 library engines. Several use the same underlying algorithm. Choosing a different model or parameter does not add a new architecture. Select the **Full catalog** only after checking optional dependencies. Start with one question if using neural models.

| Stage | Available choices |
| --- | --- |
| Chunking | Fixed, recursive, sliding window, sentence, structure-aware, semantic, parent-child, sentence window, contextual. Use character or token units. |
| Research retrieval | The 13 model-free and 8 model-assisted presets described in RESEARCH.md. |
| Library retrieval | BM25, dense, sparse SPLADE, BM25 + dense, dense + SPLADE, hybrid reranking, dense MMR, self-query, multi-vector, weighted ensemble, iterative, agentic router, entity graph. |
| Encoders | Nomic and mxbai via Ollama, three local Sentence Transformers models and SPLADE for sparse retrieval. Nomic supports dimension truncation. |
| Vector stores | Eligible library engines support exact SQLite cosine, FAISS and Chroma. Research dense presets use exact cosine in memory. |
| Query | Rewrite, multi-query, HyDE for vector pipelines, step-back, decomposition and compatible library routing. |
| Reranking and evidence | Lexical overlap, BGE cross-encoder, Ollama scorer, deduplication, sentence extraction or generated summaries, ranked or edge-weighted prompt order. |
| Answer and evaluation | Strict grounding, quotes or JSON. Automated HHEM or LLM judge, plus independent human claim review. |

For optional neural components install `python -m pip install sentence-transformers transformers torch sentencepiece` and the selected model weights. First use can download large files. Check the model licenses and machine requirements. FAISS and Chroma are in the full requirements file. IVF and PQ need enough training vectors. Individual failures appear in Evidence. If an entire pipeline has no scores it is excluded from the common set of questions. Inspect counts before comparing results.

The human unsupported-claim rate includes unsupported and contradicted claims, divided by assessed claims. Automated support is a separate model estimate. Neither verifies world knowledge. See [ROADMAP.md](ROADMAP.md) for limitations.
