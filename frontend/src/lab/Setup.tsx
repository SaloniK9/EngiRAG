import { useState } from "react";
import { DocumentRecord } from "../api";
import { Config, Pipeline, strategies } from "./model";

function PipelineCard({
  arm,
  side,
  change,
}: {
  arm: Pipeline;
  side: number;
  change: (v: Pipeline) => void;
}) {
  const update = (v: Partial<Pipeline>) => change({ ...arm, ...v });
  return (
    <fieldset className={"paper arm side" + side}>
      <div className="line">
        <b className="badge">{"AB"[side]}</b>
        <h3>{side ? "Variant" : "Baseline"}</h3>
        <svg width="76" height="24" aria-hidden="true" className="ml-auto">
          {[0, 1, 2].map((i) => (
            <g key={i}>
              {[0, 1, 2].map((j) => (
                <rect
                  key={j}
                  x={i * 26}
                  y={j * 8}
                  width={
                    arm.strategy === "fixed" ? 22 : 10 + ((i * 7 + j * 5) % 13)
                  }
                  height="5"
                  rx="1"
                  fill="currentColor"
                  opacity={0.9 - j * 0.22}
                />
              ))}
            </g>
          ))}
        </svg>
      </div>
      <label>
        Chunking strategy
        <select
          value={arm.strategy}
          onChange={(e) => update({ strategy: e.target.value })}
        >
          {Object.entries(strategies).map(([id, label]) => (
            <option key={id} value={id}>
              {label}
            </option>
          ))}
        </select>
      </label>
      <div className="twocol">
        <label>
          Size · characters
          <input
            required
            type="number"
            min={80}
            max={4000}
            value={arm.size || ""}
            onChange={(e) => update({ size: +e.target.value })}
          />
        </label>
        <label>
          Overlap · characters
          <input
            required
            type="number"
            min={0}
            max={Math.floor(arm.size * 0.8)}
            value={arm.overlap}
            onChange={(e) => update({ overlap: +e.target.value })}
          />
        </label>
      </div>
      <label>
        Retrieval
        <select
          value={arm.index}
          onChange={(e) => update({ index: e.target.value })}
        >
          <option>BM25</option>
          <option>TF-IDF</option>
          <option value="Dense">Dense · Ollama</option>
        </select>
      </label>
    </fieldset>
  );
}

export function Setup({
  initial,
  docs,
  disabled,
  start,
  openDocs,
}: {
  initial: Config;
  docs: DocumentRecord[];
  disabled: boolean;
  start: (c: Config) => void;
  openDocs: () => void;
}) {
  const [c, set] = useState(initial);
  const update = (v: Partial<Config>) => set({ ...c, ...v });
  const differences = (Object.keys(c.arms[0]) as (keyof Pipeline)[]).filter(
    (k) => c.arms[0][k] !== c.arms[1][k],
  );
  const count = c.document
    ? c.questions.split("\n").filter((q) => q.trim()).length
    : 17;
  const needsModel = c.generate || c.arms.some((a) => a.index === "Dense");
  return (
    <form
      className="stack"
      onSubmit={(e) => {
        e.preventDefault();
        start(c);
      }}
    >
      <div className="line spread">
        <div>
          <small>NEW EXPERIMENT</small>
          <h1>Compare pipelines</h1>
        </div>
        <button
          className="action"
          disabled={
            disabled ||
            !count ||
            !c.name.trim() ||
            (!!c.document && !docs.some((d) => d.id === c.document))
          }
        >
          Run comparison <span>→</span>
        </button>
      </div>
      <section className="paper stack">
        <div className="setupgrid">
          <label>
            Study name
            <input
              required
              maxLength={80}
              value={c.name}
              onChange={(e) => update({ name: e.target.value })}
            />
          </label>
          <label>
            Source
            <select
              value={c.document}
              onChange={(e) => update({ document: e.target.value })}
            >
              <option value="">Engineering pilot · 3 PDFs</option>
              {docs.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Top K
            <input
              required
              type="number"
              min={1}
              max={10}
              value={c.k || ""}
              onChange={(e) => update({ k: +e.target.value })}
            />
          </label>
        </div>
        {c.document ? (
          <label>
            One question per line · retrieval only scores latency without
            reference labels
            <textarea
              required
              rows={3}
              value={c.questions}
              onChange={(e) => update({ questions: e.target.value })}
            />
          </label>
        ) : (
          <div className="line spread">
            <p>
              LM358, L293D and BMP280 · 15 answerable questions and 2 abstention
              checks
            </p>
            <button type="button" className="link" onClick={openDocs}>
              Upload your own ↗︎
            </button>
          </div>
        )}
      </section>
      <div className="twocol">
        {c.arms.map((a, i) => (
          <PipelineCard
            key={i}
            side={i}
            arm={a}
            change={(newArm) =>
              update({ arms: c.arms.map((v, j) => (i === j ? newArm : v)) })
            }
          />
        ))}
      </div>
      <section className="paper stack">
        <div className="line spread">
          <h3>Generate answers</h3>
          <label className="line">
            <input
              type="checkbox"
              checked={c.generate}
              onChange={(e) => update({ generate: e.target.checked })}
            />
            Use Ollama
          </label>
        </div>
        <p>
          {c.generate
            ? "Use the same grounded prompt and model for both arms. Review each claim against the submitted evidence."
            : "Retrieval only. Compare ranked evidence, page coverage and timing without generating answers."}
        </p>
        <div className="line spread foot">
          <b>
            {count * 2} outcomes ·{" "}
            {needsModel ? "Ollama required" : "No model required"}
          </b>
          <p>
            {differences.length
              ? "Varies by " +
                differences
                  .map((k) => (k === "index" ? "retrieval" : k))
                  .join(", ")
              : "Identical pipelines · repeatability check"}
          </p>
        </div>
      </section>
    </form>
  );
}
