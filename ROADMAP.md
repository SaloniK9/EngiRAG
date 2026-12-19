# Implementation review

The research question determines the screen order. The first milestone is a reproducible two-arm experiment. Researchers can now inspect its outcome even if the live library is changed. Separate document editing, hypothesis testing and review share the same application.

## Changes to the original plan

| Original direction | Decision in this build | Reason |
| --- | --- | --- |
| Split the entire legacy interface before adding experiments | Keep the existing workspace and extract new components under frontend/src/lab | Ship a working comparison without rewriting the older tools first |
| Save every live split as a separate index | Snapshot both splits, text, settings and evidence per experiment in SQLite | Preserve past evidence without changing the legacy document schema |
| Draw a freely editable graph | Use two parameter forms with shared K and model policy | Expose the controlled variable and prevent invalid stage orders |
| Run a full benchmark first | Pilot with three hash-verified PDFs and 17 questions | Seven PDFs are absent. The original benchmark stays unchanged |
| Compare model scores directly | Compare reference-page retrieval, with ranks and evidence | Different search methods use different numerical scales |
| Compute hallucination from verifier scores | Record human claim labels and abstentions separately | Word overlap cannot determine whether an engineering claim is supported |
| Start with a scatter plot | Show actual chunks, exact-match page locations, build time and index size in terms or dimensions | A projection can be misleading when comparing incompatible embeddings |

## Code map

| File | Purpose |
| --- | --- |
| frontend/src/lab/Lab.tsx and Setup.tsx | Configure, start, cancel, reopen, duplicate and delete runs |
| frontend/src/lab/Results.tsx and model.ts | Paired metrics, filters, question-level drill-down and downloads |
| frontend/src/lab/Splits.tsx and BoundaryMap.tsx | Side-by-side split inspection anchored to a page |
| frontend/src/lab/ReviewPanel.tsx | Manual evidence assessment with an abstention option |
| backend/app/studies.py | FastAPI endpoints, SQLite history and a single job thread |
| backend/app/study_engine.py | Pilot loading, splitting, indexing, retrieval, generation and page scoring |
| backend/tests/test_studies.py | Isolation, persistence, cancel, custom queries and simulated model checks |

## Remaining implementation order

1. Instrument source offsets during parsing and splitting. Replace the unique-text fallback where possible. Add unit tests for repeated table headers, overlapping Unicode ranges and generated prefixes.
2. Generalize saved splits into reusable document revisions. Incrementally extract the older chat and upload controls. Carry version IDs through retrieval, reranking and post-processing before offering these in the comparison forms.
3. Add custom multi-document datasets with validated page annotations. Support multiple arms and randomized repeats, matched confidence intervals and explicit cold versus warm timing. Require the complete original source set for the full benchmark.
4. Connect automated claim suggestions as a separately labeled series. Add numerical unit review, evidence anchoring, abstention accuracy and reviewer disagreement. Verify against real local models and a human-labeled test set.
5. Add vector-space analysis only for compatible embeddings. Expose selected dimensions, memory and cache provenance. Provide a data table alongside the plot.
6. Extend interruption recovery to resume missing outcomes. A stopped run currently retains available partial data and can be duplicated. A process restart marks unfinished runs interrupted. Generation checkpoints are retained between questions. One model request in progress cannot be interrupted immediately.

The experiment editor currently offers four character-based splitters and three search methods. Other legacy strategies remain available in Documents & chat. The human review metric appears after generation and manual review. Full automatic hallucination detection, a draggable graph and full-corpus experiments remain future work.
