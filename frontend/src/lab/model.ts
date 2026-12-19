export type Pipeline = {
  strategy: string;
  size: number;
  overlap: number;
  index: string;
};
export type Config = {
  name: string;
  arms: Pipeline[];
  k: number;
  generate: boolean;
  document: string;
  questions: string;
};
export const defaults: Config = {
  name: "Chunking comparison",
  document: "",
  questions: "",
  generate: false,
  k: 5,
  arms: ["fixed", "recursive"].map((strategy) => ({
    strategy,
    size: 1000,
    overlap: 150,
    index: "BM25",
  })),
};
export const strategies: Record<string, string> = {
  fixed: "Fixed size",
  recursive: "Recursive",
  sentence: "Sentence",
  structure_aware: "Structure aware",
};
export type Passage = {
  doc: string;
  page: number | null;
  text: string;
  heading?: string;
};
export type Question = {
  id: string;
  question: string;
  category: string;
  source_document: string;
  source_pages: number[];
  expected_answer: string;
  answerability: string;
};
export type Row = {
  hits: { i: number; score: number }[];
  metrics: { recall: number; mrr: number; ndcg: number } | null;
  ms?: number;
  answer?: string;
  prompt?: string;
  error?: string;
  generation_ms?: number;
};
export type Arm = {
  chunks: Passage[];
  rows: Row[];
  split_ms: number;
  build_ms: number;
  dimension: number;
};
export type Snapshot = {
  arms: Arm[];
  questions: Question[];
  pages: Passage[];
  generator: string | null;
  embedder: string | null;
  wall_ms: number;
};
export type Claim = { text: string; verdict: string; evidence: string };
export type Review = { abstained: boolean; claims: Claim[] };
export type Summary = {
  id: string;
  name: string;
  created: string;
  stage: string;
  status: string;
};
export type Study = Summary & {
  config: Config;
  snapshot: Snapshot | null;
  reviews: Record<string, Review>;
};
export const pct = (n: number) =>
  Number.isFinite(n) ? (100 * n).toFixed(1) + "%" : "—";
export const avg = (numbers: number[]) =>
  numbers.reduce((a, b) => a + b, 0) / numbers.length;
export const ms = (n: number) =>
  Number.isFinite(n) ? n.toFixed(2) + " ms" : "—";
export const pageName = (p: Passage) =>
  p.doc + (p.page == null ? "" : " · p. " + p.page);
export function download(study: Study, csv = false) {
  const rows: unknown[][] = [
    [
      "pipeline",
      "question_id",
      "answerability",
      "page_recall",
      "page_mrr",
      "page_ndcg",
      "retrieval_ms",
      "generation_ms",
      "error",
    ],
  ];
  const s = study.snapshot;
  s?.arms.forEach((a, i) =>
    a.rows.forEach((r, j) =>
      rows.push([
        "AB"[i],
        s.questions[j].id,
        s.questions[j].answerability,
        r.metrics?.recall,
        r.metrics?.mrr,
        r.metrics?.ndcg,
        r.ms,
        r.generation_ms,
        !!r.error,
      ]),
    ),
  );
  const data = csv
    ? rows.map((row) => row.join(",")).join("\r\n")
    : JSON.stringify(study, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([data], { type: csv ? "text/csv" : "application/json" }),
  );
  link.download = "engirag-" + study.id.slice(0, 8) + (csv ? ".csv" : ".json");
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}
