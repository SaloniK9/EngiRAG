import library from "../../../backend/app/library_methods.json";
export function libraryId(name: string) {
  return (library as Record<string, { id: string }>)[name]?.id;
}
export type Mode = "Experiments" | "Documents" | "Chat" | "Library";
import catalog from "../../../backend/app/pipelines.json";
export const methods: Record<
  string,
  { description: string; paper: string; need: string; group: string }
> = { ...catalog, ...library };
export const names = Object.keys(catalog);
export const local = names.filter((n) => methods[n].need === "none");
export const letter = (i: number) =>
  (i >= 26 ? "A" : "") + String.fromCharCode(65 + (i % 26));
export const modelLabel: Record<string, string> = {
  none: "No model",
  embed: "Embedding model",
  generate: "Language model",
  both: "Embedding + language model",
};
export type Pipeline = {
  num_queries?: number;
  max_sub_queries?: number;
  dense_weight?: number;
  fetch_k?: number;
  preserve_tables?: boolean;
  context_prompt_mode?: string;
  parent_size?: number;
  unit?: string;
  window?: number;
  embedding?: string;
  dimensions?: number;
  backend?: string;
  faiss?: string;
  diversity?: number;
  steps?: number;
  transform?: string;
  deduplicate?: boolean;
  compressor?: string;
  budget?: number;
  ordering?: string;
  template?: string;
  temperature?: number;
  context_limit?: number;
  verifier?: string;
  min_support?: number;
  strategy: string;
  reranker?: string;
  threshold?: number;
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
  additional_documents?: string[];
  questions: string;
};
export const defaults: Config = {
  name: "Retrieval comparison",
  document: "__full__",
  questions: "",
  generate: false,
  k: 5,
  arms: ["BM25", "TF-IDF"].map((index) => ({
    strategy: "recursive",
    size: 1000,
    overlap: 150,
    index,
  })),
};
export const strategies: Record<string, string> = {
  fixed: "Fixed size",
  semantic: "Semantic",
  sliding_window: "Sliding window",
  parent_child: "Parent-child",
  sentence_window: "Sentence window",
  contextual: "Contextual",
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
  verification?: {
    verifier_used: string;
    faithfulness_score: number | null;
    flagged_claims: string[];
    warning?: string;
  };
  structured?: unknown;
  quotes?: unknown[];
  truncated?: boolean;
  stages?: Record<string, number>;
  models?: object;
  index?: object;
  rerank_ms?: number;
  trace?: string[];
  context_chars?: number;
  hits: {
    before_rank?: number;
    rank?: number;
    first_score?: number;
    i: number;
    score: number;
    context?: string;
    neighbors?: number[];
  }[];
  metrics: { recall: number; mrr: number; ndcg: number } | null;
  ms?: number;
  answer?: string;
  prompt?: string;
  error?: string;
  generation_ms?: number;
};
export type Arm = {
  samples?: Record<
    string,
    { kind: string; rows: [string, number][]; cosine?: number }
  >;
  error?: string;
  lazy_index?: boolean;
  chunks: Passage[];
  rows: Row[];
  split_ms: number;
  build_ms: number;
  dimension: number;
  indexes?: Record<string, number>;
};
export type Snapshot = {
  sources: { name: string; sha256: string }[];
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
      "arm",
      "pipeline",
      "reranker",
      "threshold",
      "split",
      "unit",
      "encoder",
      "store",
      "query_transform",
      "compression",
      "ordering",
      "template",
      "verifier",
      "auto_faithfulness",
      "size",
      "overlap",
      "top_k",
      "context_chars",
      "assessed",
      "unsupported",
      "abstained",
      "question_id",
      "answerability",
      "page_recall",
      "page_mrr",
      "page_ndcg",
      "retrieval_ms",
      "generation_ms",
      "rerank_ms",
      "unsupported_rate",
      "error",
    ],
  ];
  const s = study.snapshot;
  s?.arms.forEach((a, i) =>
    a.rows.forEach((r, j) => {
      const arm = study.config.arms[i];
      const review = study.reviews[i + "-" + j];
      const claims = review?.claims.filter((c) => c.verdict !== "uncertain");
      return rows.push([
        letter(i),
        arm.index,
        arm.reranker ?? "none",
        arm.strategy === "semantic" ? (arm.threshold ?? 0.75) : "",
        arm.strategy,
        arm.unit ?? "chars",
        arm.embedding ?? "",
        arm.backend ?? "",
        arm.transform ?? "none",
        arm.compressor ?? "none",
        arm.ordering ?? "descending",
        arm.template ?? "strict_grounded",
        r.verification?.verifier_used ?? "",
        r.verification?.faithfulness_score,
        arm.size,
        arm.overlap,
        study.config.k,
        r.context_chars,
        claims?.length,
        claims?.filter((c) => c.verdict !== "supported").length,
        review?.abstained,
        s.questions[j].id,
        s.questions[j].answerability,
        r.metrics?.recall,
        r.metrics?.mrr,
        r.metrics?.ndcg,
        r.ms,
        r.generation_ms,
        r.rerank_ms,
        claims?.length
          ? claims.filter((c) => c.verdict !== "supported").length /
            claims.length
          : "",
        !!r.error,
      ]);
    }),
  );
  const data = csv
    ? rows
        .map((row) =>
          row
            .map((value) => {
              const text = String(value ?? "");
              return /[",\r\n]/.test(text)
                ? '"' + text.replaceAll('"', '""') + '"'
                : text;
            })
            .join(","),
        )
        .join("\r\n")
    : JSON.stringify(study, null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([data], { type: csv ? "text/csv" : "application/json" }),
  );
  link.download = "engirag-" + study.id.slice(0, 8) + (csv ? ".csv" : ".json");
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}
