# EngiRAG • Research workspace

Compare two pipelines on the same sources, follow a metric back to a passage and inspect where each strategy split the text. The three bundled engineering PDFs and extracted pages are ready to use. Your live document library starts empty.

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

1. Leave the Engineering pilot selected. Press **Run comparison**. Both arms retrieve five chunks with BM25. Only the splitting strategy changes.
2. On **Overview**, compare the two averages, change category and open a question. Page scores use 15 labeled questions. The remaining two check abstention when generation is enabled.
3. In **Evidence**, open a ranked chunk and choose **Compare this page**. The boundary map shows uniquely located verbatim chunks. Select a colored segment to see the corresponding text and any matching passages in the other split. Repeated or reformatted text stays unmapped. The numbered lists below include all chunks.
4. Use **Duplicate** to try another configuration. To isolate retrieval, use the same splitting parameters on both sides and compare BM25 with TF-IDF.
5. **CSV** contains per-question metrics. **Full JSON** also includes source text, settings, answers, prompts and saved human reviews. Keep it private if the source material is sensitive.

For custom questions, upload one PDF, DOCX or UTF-8 TXT file via **Documents & chat**. Return to **Experiments**, choose it as the source and type one question per line. The experiment splits the original file independently. Custom questions have no reference page scores. Removing a document or replacing its live split does not remove previous research snapshots. Delete individual experiments separately. Data defaults to backend/data.

## Optional Ollama path

Start local Ollama and install the models you intend to use. Dense search uses `ollama pull nomic-embed-text`. Answer generation uses `ollama pull qwen2.5:7b`. The defaults are configurable through RAG_EMBEDDING_MODEL, RAG_GENERATION_MODEL and OLLAMA_BASE_URL. The experiment runner uses Ollama for both model tasks, even if the separate chat is configured for Gemini. Keep the Ollama URL local for private data. Token-based operations may fetch the cl100k_base vocabulary on first use.

Enable **Use Ollama** to generate an answer per question per arm. Check the submitted prompt in Evidence, add one entry per factual claim and save before switching questions. Mark abstentions separately. Unsupported rate is (unsupported + contradicted) / assessed factual claims. Uncertain claims are excluded. A dash indicates no assessed claims. The rate reflects human labels against retrieved evidence. It cannot establish factual truth on its own.

## How the pilot works

The three PDF hashes are checked against evaluation_dataset/questions_v0.1.json. The cache next to that file avoids parsing PDFs on every run. Rebuild with `python backend/prepare_pilot.py` if necessary. Preserve the hidden .app-data/uploads folder when moving the project.

The two indexes run sequentially and independently. Both lexical methods use case-folded engineering tokens and the full selected corpus. BM25 uses BM25Okapi. TF-IDF uses smoothed inverse document frequency and cosine similarity. The experiment path omits the legacy chat retriever's query-dependent filename filter. Dense search uses normalized vectors and exact cosine ranking. Each run builds fresh indexes. The saved snapshot contains the split text and ranked evidence, excluding the raw vector matrix.

Scores deduplicate pages in first-hit order after selecting K chunks. A reference page hit is a proxy for relevant evidence. Timing includes actual local search and any query embedding. Index construction and generation are timed separately. The 17-question pilot is separate from the 50-question benchmark.

## Editing and tests

For UI development use Node 20+ and run `cd frontend && npm ci && npm run dev` in a second terminal. Open http://localhost:5173. Use `npm run build` from frontend to refresh the UI served by Python. The original chat, chunk inspector, model comparison and optional vector adapters are retained. See ORIGINAL-README.md for their previous configuration.

To install optional vector stores and test dependencies use `python -m pip install -r backend/requirements.txt`. Run `python -m pytest backend/tests/test_studies.py -q` for the new runner or `python -m pytest backend/tests -q` for all tests. The original full-corpus hash test requires all ten exact benchmark PDFs in Engineering-RAG-Documents. Seven were absent in the supplied archive. See ROADMAP.md for implementation status.
