import { Pipeline, Config, methods, libraryId } from "./model";
import { DocumentRecord } from "../api";

export function Sources({
  c,
  docs,
  update,
}: {
  c: Config;
  docs: DocumentRecord[];
  update: (v: Partial<Config>) => void;
}) {
  const more = c.additional_documents ?? [];
  const others = docs.filter((d) => d.id !== c.document);
  if (!others.length || !c.document) return null;
  return (
    <details>
      <summary>Additional documents · {more.length}</summary>
      {others.map((d) => (
        <label className="line" key={d.id}>
          <input
            type="checkbox"
            checked={more.includes(d.id)}
            onChange={(e) =>
              update({
                additional_documents: e.target.checked
                  ? [...more, d.id]
                  : more.filter((i) => i !== d.id),
              })
            }
          />
          {d.name}
        </label>
      ))}
    </details>
  );
}
export function Options({
  arm,
  update,
}: {
  arm: Pipeline;
  update: (v: Partial<Pipeline>) => void;
}) {
  const id = libraryId(arm.index);
  const dense = ["embed", "both"].includes(methods[arm.index].need);
  const vector =
    id && dense && !["mmr", "multi_vector", "iterative"].includes(id);
  function select(
    label: string,
    key: keyof Pipeline,
    items: string[],
    initial = items[0],
  ) {
    return (
      <label>
        {label}
        <select
          value={String(arm[key] ?? initial)}
          onChange={(e) => update({ [key]: e.target.value })}
        >
          {items.map((k) => (
            <option key={k} value={k}>
              {k.replaceAll("_", " ") || "Configured default"}
            </option>
          ))}
        </select>
      </label>
    );
  }
  function number(
    label: string,
    key: keyof Pipeline,
    value: number,
    min: number,
    max: number,
    step = 1,
  ) {
    return (
      <label>
        {label}
        <input
          type="number"
          min={min}
          max={max}
          step={step}
          required
          value={Number(arm[key] ?? value)}
          onChange={(e) => update({ [key]: +e.target.value })}
        />
      </label>
    );
  }
  return (
    <>
      {arm.strategy === "structure_aware" && (
        <label className="line">
          <input
            type="checkbox"
            checked={arm.preserve_tables ?? true}
            onChange={(e) => update({ preserve_tables: e.target.checked })}
          />
          Preserve detected tables
        </label>
      )}
      {arm.strategy === "contextual" &&
        select("Indexing prompt", "context_prompt_mode", [
          "summary",
          "detailed",
        ])}
      {arm.strategy === "parent_child" && (
        <label>
          Parent size · defaults to 3× child size
          <input
            type="number"
            min={arm.size + 1}
            max={50000}
            placeholder={String(arm.size * 3)}
            value={arm.parent_size ?? ""}
            onChange={(e) =>
              update({ parent_size: +e.target.value || undefined })
            }
          />
        </label>
      )}
      {arm.strategy === "sentence_window" &&
        number("Neighbor sentences per side", "window", 2, 1, 10)}
      {id === "sparse" || id === "dense_sparse" ? (
        <p>
          SPLADE uses naver/splade-cocondenser-ensembledistil. Requires local
          Transformers and Torch.
        </p>
      ) : null}
      {(dense || arm.strategy === "semantic") && (
        <details open>
          <summary>Embedding & index</summary>
          <div className="stack">
            {select("Dense encoder", "embedding", [
              "",
              "ollama:nomic-embed-text",
              "ollama:mxbai-embed-large",
              "sentence-transformers/all-MiniLM-L6-v2",
              "sentence-transformers/all-mpnet-base-v2",
              "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
            ])}
            {arm.embedding === "ollama:nomic-embed-text" && (
              <label>
                Matryoshka dimensions
                <select
                  value={arm.dimensions ?? ""}
                  onChange={(e) =>
                    update({ dimensions: +e.target.value || undefined })
                  }
                >
                  <option value="">Default</option>
                  {[128, 256, 512, 768].map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
            )}
            {vector &&
              select("Vector store", "backend", [
                "sqlite_exact",
                "faiss",
                "chroma",
              ])}
            {vector &&
              arm.backend === "faiss" &&
              select("FAISS index", "faiss", ["flat", "hnsw", "ivf", "pq"])}
            {id === "mmr" &&
              number("Relevance weight", "diversity", 0.5, 0, 1, 0.05)}
            {id === "mmr" &&
              number("Candidate pool · at least K", "fetch_k", 20, 1, 200)}
            {id === "ensemble" &&
              number(
                "Dense weight · remainder goes to BM25",
                "dense_weight",
                0.7,
                0,
                1,
                0.05,
              )}
            {id === "iterative" && number("Maximum steps", "steps", 2, 1, 5)}
            {arm.embedding?.startsWith("sentence") && (
              <p>
                Install sentence-transformers and the selected model locally.
              </p>
            )}
            {vector && arm.backend && arm.backend !== "sqlite_exact" && (
              <p>
                Requires full dependencies. IVF and PQ need enough training
                vectors.
              </p>
            )}
          </div>
        </details>
      )}
      <details>
        <summary>Query & context</summary>
        <div className="stack">
          {select("Query transformation", "transform", [
            "none",
            "rewrite",
            "multi_query",
            ...(dense ? ["hyde"] : []),
            "step_back",
            "decomposition",
            ...(id && id !== "sparse" ? ["routing"] : []),
          ])}
          {arm.transform === "multi_query" &&
            number("Query variants", "num_queries", 3, 2, 5)}
          {arm.transform === "decomposition" &&
            number("Maximum subquestions", "max_sub_queries", 3, 2, 4)}
          {select("Compression", "compressor", [
            "none",
            "extractive",
            "summarize",
          ])}
          {arm.compressor &&
            arm.compressor !== "none" &&
            number("Compression budget · tokens", "budget", 1500, 100, 16000)}
          {select("Evidence ordering", "ordering", [
            "descending",
            "lost_in_middle",
          ])}
          <label className="line">
            <input
              type="checkbox"
              checked={!!arm.deduplicate}
              onChange={(e) => update({ deduplicate: e.target.checked })}
            />
            Remove duplicate evidence
          </label>
        </div>
      </details>
      <details>
        <summary>Answer & verification</summary>
        <div className="stack">
          <p>Applied when answer generation is enabled.</p>
          {select("Answer format", "template", [
            "strict_grounded",
            "citations_with_quotes",
            "structured_json",
          ])}
          {number("Temperature", "temperature", 0, 0, 2, 0.1)}
          {number(
            "Context budget · tokens",
            "context_limit",
            4096,
            1024,
            32768,
          )}
          {select("Automated evaluator", "verifier", [
            "none",
            "llm_judge",
            "hhem",
          ])}
          {arm.verifier &&
            arm.verifier !== "none" &&
            number("Minimum support", "min_support", 0.5, 0, 1, 0.05)}
          {arm.verifier === "hhem" && (
            <p>Requires the optional HHEM model and Transformers.</p>
          )}
        </div>
      </details>
    </>
  );
}
