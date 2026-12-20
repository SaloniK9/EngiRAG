# Implementation review

The research question determines the screen order. The first milestone is a reproducible multi-pipeline experiment. Researchers can now inspect its outcome even if the live library is changed. Separate document editing, hypothesis testing and review share the same application.

## Changes to the original plan

| Original direction | Decision in this build | Reason |
| --- | --- | --- |
| Split the entire legacy interface before adding experiments | Keep the existing workspace and extract new components under frontend/src/lab | Ship a working comparison without rewriting the older tools first |
| Save every live split as a separate index | Snapshot all experiment splits, text, settings and evidence per experiment in SQLite | Preserve past evidence without changing the legacy document schema |
| Draw a freely editable graph | Use a pipeline roster and a parameter editor with shared K and model policy | Expose the controlled variable and prevent invalid stage orders |
| Run a full benchmark first | Pilot with three hash-verified PDFs and 17 questions | Seven PDFs are absent. The original benchmark stays unchanged |
| Compare model scores directly | Compare reference-page retrieval, with ranks and evidence | Different search methods use different numerical scales |
| Compute hallucination from verifier scores | Record human claim labels and abstentions separately | Word overlap cannot determine whether an engineering claim is supported |
| Start with a scatter plot | Show actual chunks, exact-match page locations, build time and index size in terms or dimensions | A projection can be misleading when comparing incompatible embeddings |

## Multi-pipeline update

Run 2–34 configurations in one study. The roster, model requirements, ranking table, comparison pair, evidence traces, reviews and exports use the same ordered configuration list. The published research and limitations are summarized in RESEARCH.md. The 13-method pilot is included under experiments.

## Code map

| File | Purpose |
| --- | --- |
| frontend/src/lab/Lab.tsx and Setup.tsx | Configure, start, cancel, reopen, duplicate and delete runs |
| frontend/src/lab/Results.tsx and model.ts | Paired metrics, filters, question-level drill-down and downloads |
| frontend/src/lab/Splits.tsx and BoundaryMap.tsx | Side-by-side split inspection anchored to a page |
| frontend/src/lab/ReviewPanel.tsx | Manual evidence assessment with an abstention option |
| backend/app/studies.py | FastAPI endpoints, SQLite history and a single job thread |
| backend/app/pipelines.json and study_pipelines.py | Shared method descriptions, research links, retrieval logic and traces |
| backend/app/study_engine.py | Pilot loading, splitting, indexing, retrieval, generation and page scoring |
| backend/tests/test_studies.py | Isolation, persistence, cancel, custom queries and simulated model checks |
| frontend/src/lab/Workspace.tsx and Options.tsx | Shared document inspection, chat and advanced settings |
| frontend/src/lab/IndexSamples.tsx | Weight samples, cosine and reranking positions |
| backend/app/shared_runner.py and study_options.py | Isolated document engines, encoder settings, query transforms and answer verification |
| backend/tests/test_shared_workspace.py | Shared catalog, labels, missing dependencies, duplicate names, ranking and review |

## Limits and further work

- A saved experiment preserves its text and results. Live previews rebuild from source and have no standalone version history. Unique exact matches can be highlighted. Repeated or reformatted text may have no reliable highlight.
- The pilot covers 17 questions, and custom page labels support a single reference file per question. Broader benchmarking needs the complete original corpus. Repeat runs manually to study timing variance.
- The bounded research adaptations are described in RESEARCH.md. Fully trained Self-RAG, RAPTOR trees, community-summary GraphRAG, ColBERT, FLARE, multimodal search and OCR are outside this build.
- Model quality needs real weights and human review. A verifier can miss errors or flag supported statements. Generated compression can change source meaning.
- Cancellation is checked between operations. A running model call may take time to return. Interrupted experiments can be duplicated. The local queue handles one experiment at a time.
