import { Options, Sources } from "./Options";
import { useState } from "react";
import { DocumentRecord } from "../api";
import {
  Config,
  Pipeline,
  strategies,
  methods,
  letter,
  names,
  local,
  modelLabel,
  libraryId,
} from "./model";

export function PipelineCard({
  arm,
  side,
  remove,
  change,
  live,
}: {
  arm: Pipeline;
  side: number;
  live?: boolean;
  remove?: () => void;
  change: (v: Pipeline) => void;
}) {
  const update = (v: Partial<Pipeline>) =>
    change({
      ...arm,
      ...v,
      ...(v.embedding !== undefined ? { dimensions: undefined } : {}),
    });
  return (
    <fieldset className={"paper arm side" + side}>
      <div className="line">
        <b className="badge">{letter(side)}</b>
        <h3>{live ? "Pipeline settings" : side ? "Variant" : "Baseline"}</h3>
        {remove && (
          <button type="button" className="link ml-auto" onClick={remove}>
            Remove
          </button>
        )}
      </div>
      <label>
        Retrieval pipeline
        <select
          value={arm.index}
          onChange={(e) =>
            update({
              index: e.target.value,
              backend: "sqlite_exact",
              transform: "none",
              embedding: "",
            })
          }
        >
          <optgroup label="Research pipelines">
            {names.map((n) => (
              <option key={n}>{n}</option>
            ))}
          </optgroup>
          <optgroup label="Document retrieval engines">
            {Object.keys(methods)
              .filter((k) => !names.includes(k))
              .map((k) => (
                <option key={k}>{k}</option>
              ))}
          </optgroup>
        </select>
      </label>
      <div>
        <p>{methods[arm.index].description}</p>
        <div className="line spread methodNote">
          <span>
            {libraryId(arm.index) === "sparse"
              ? "SPLADE model"
              : modelLabel[methods[arm.index].need]}
          </span>
          {methods[arm.index].paper && (
            <a href={methods[arm.index].paper} target="_blank" rel="noreferrer">
              Research reference ↗︎
            </a>
          )}
        </div>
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
      {arm.strategy === "semantic" && (
        <label>
          Cosine similarity threshold
          <input
            type="number"
            min={0.01}
            max={1}
            step={0.01}
            value={arm.threshold ?? 0.75}
            onChange={(e) => update({ threshold: +e.target.value })}
          />
        </label>
      )}
      {arm.strategy === "contextual" && (
        <p>
          One Ollama call per chunk. Generated text is used for indexing only.
        </p>
      )}
      {arm.strategy === "parent_child" && (
        <p>Search child chunks and return the matching parent as evidence.</p>
      )}

      <label>
        Additional reranking
        <select
          value={arm.reranker ?? "none"}
          onChange={(e) => update({ reranker: e.target.value })}
        >
          <option value="none">
            {libraryId(arm.index) === "rerank" ? "Default · lexical" : "None"}
          </option>
          <option value="lexical">Lexical overlap</option>
          <option value="cross_encoder">BGE cross-encoder</option>
          <option value="llm">LLM · Ollama</option>
        </select>
      </label>
      {arm.reranker === "cross_encoder" && (
        <p>
          Requires sentence-transformers and BAAI/bge-reranker-base weights.
        </p>
      )}
      <label>
        Split unit
        <select
          value={arm.unit ?? "chars"}
          onChange={(e) => update({ unit: e.target.value })}
        >
          <option value="chars">Characters</option>
          <option value="tokens">Tokens</option>
        </select>
      </label>
      <div className="twocol">
        <label>
          Size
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
          Overlap
          <input
            required
            type="number"
            min={0}
            max={Math.min(2000, Math.floor(arm.size * 0.8))}
            value={arm.overlap}
            onChange={(e) => update({ overlap: +e.target.value })}
          />
        </label>
      </div>
      <Options arm={arm} update={update} />
    </fieldset>
  );
}

export function Setup({
  initial,
  docs,
  disabled,
  start,
  openDocs,
  send,
}: {
  initial: Config;
  docs: DocumentRecord[];
  disabled: boolean;
  start: (c: Config) => void;
  openDocs: () => void;
  send: (c: Config) => void;
}) {
  const [edit, setEdit] = useState(0);
  const [c, set] = useState(initial);
  const update = (v: Partial<Config>) => set({ ...c, ...v });
  const differences = (
    Array.from(
      new Set(c.arms.flatMap((a) => Object.keys(a))),
    ) as (keyof Pipeline)[]
  ).filter((k) => c.arms.some((a) => c.arms[0][k] !== a[k]));
  const isBuiltin = !c.document || c.document === "__full__";
  const count =
    !isBuiltin || c.questions.trim()
      ? c.questions.split("\n").filter((q) => q.trim()).length
      : c.document === "__full__"
        ? 50
        : 17;
  const needsModel =
    c.generate ||
    c.arms.some(
      (a) =>
        ["generate", "both"].includes(methods[a.index].need) ||
        ((["embed", "both"].includes(methods[a.index].need) ||
          a.strategy === "semantic") &&
          !a.embedding?.startsWith("sentence-transformers/")) ||
        (a.transform && a.transform !== "none") ||
        a.compressor === "summarize" ||
        a.strategy === "contextual" ||
        a.reranker === "llm",
    );
  const optional = c.arms.some(
    (a) =>
      ["dense_sparse", "sparse"].includes(libraryId(a.index)) ||
      a.reranker === "cross_encoder" ||
      a.embedding?.startsWith("sentence-transformers/") ||
      (c.generate && a.verifier === "hhem"),
  );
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
            (!isBuiltin && !docs.some((d) => d.id === c.document))
          }
        >
          Run {c.arms.length} pipelines <span>→</span>
        </button>
      </div>
      {(needsModel || optional) && (
        <p className="modelWarning">
          {needsModel &&
            "Start Ollama with the selected models. Query transforms and some retrieval methods use models even with answers off. "}
          {optional &&
            "Install the optional neural packages and weights for the selected methods. "}
          Missing dependencies are reported per pipeline.
        </p>
      )}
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
              onChange={(e) =>
                update({ document: e.target.value, additional_documents: [] })
              }
            >
              <option value="__full__">
                Full benchmark · 10 PDFs (50 questions)
              </option>
              <option value="">Engineering pilot · 3 PDFs (17 questions)</option>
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
        <Sources docs={docs} c={c} update={update} />
        {isBuiltin && (
          <div className="line spread">
            <p>
              {c.questions.trim()
                ? c.document === "__full__"
                  ? "Custom questions · clear to restore the 50-question benchmark"
                  : "Custom pilot questions · clear to restore the 17-question benchmark"
                : c.document === "__full__"
                  ? "44 labeled questions and 6 abstention checks across all 10 PDFs"
                  : "15 labeled questions and 2 abstention checks across 3 pilot PDFs"}
            </p>
            <button type="button" className="link" onClick={openDocs}>
              Upload your own ↗︎
            </button>
          </div>
        )}
        <details open={!isBuiltin || !!c.questions.trim()}>
          <summary>{!isBuiltin ? "Questions" : "Use custom questions"}</summary>
          <div className="stack">
            <label>
              One question per line · up to 50
              <textarea
                required={!isBuiltin}
                rows={3}
                maxLength={12000}
                value={c.questions}
                onChange={(e) => update({ questions: e.target.value })}
              />
            </label>
            <p>
              Optional PDF scoring format · Question || file number || pages ||
              reference answer
            </p>
            <p>
              Example · Which sensor measures pressure? || 3 || 1,2 || BMP280
            </p>
            <p>
              Use a dash for unanswerable instead of page numbers. Plain
              questions have no page scores. Only the question goes to the
              pipeline.
            </p>
            <p>
              {(!isBuiltin
                ? [c.document, ...(c.additional_documents ?? [])].map(
                    (id) =>
                      docs.find((d) => d.id === id)?.name ?? "Missing source",
                  )
                : c.document === "__full__"
                  ? [
                      "LM358",
                      "L293D",
                      "BMP280",
                      "ADXL345",
                      "NE555",
                      "ULN2003A",
                      "STM32F103",
                      "RP2040",
                      "ESP32",
                      "Siemens S7-1200",
                    ]
                  : ["LM358", "L293D", "BMP280"]
              )
                .map((n, i) => i + 1 + ". " + n)
                .join(" · ")}
            </p>
          </div>
        </details>
      </section>
      <div className="line spread">
        <h3>{c.arms.length} pipelines</h3>
        <div className="line">
          <button
            className="lab-secondary"
            type="button"
            onClick={() =>
              update({
                arms: local.map((index) => ({
                  ...c.arms[0],
                  backend: "sqlite_exact",
                  transform: "none",
                  compressor: "none",
                  embedding: "",
                  dimensions: undefined,
                  verifier: "none",
                  index,
                  reranker: "none",
                  strategy: ["semantic", "contextual"].includes(
                    c.arms[0].strategy,
                  )
                    ? "recursive"
                    : c.arms[0].strategy,
                })),
                generate: false,
              })
            }
          >
            Model-free set · {local.length}
          </button>
          <button
            className="lab-secondary"
            type="button"
            onClick={() =>
              update({
                arms: names.map((index) => ({
                  ...c.arms[0],
                  backend: "sqlite_exact",
                  transform: "none",
                  index,
                })),
              })
            }
          >
            All {names.length} · Ollama
          </button>
          <button
            type="button"
            className="lab-secondary"
            onClick={() => {
              setEdit(0);
              update({
                arms: Object.keys(methods).map((index) => ({
                  ...c.arms[0],
                  backend: "sqlite_exact",
                  transform: "none",
                  embedding: "",
                  dimensions: undefined,
                  index,
                })),
              });
            }}
          >
            Full catalog · {Object.keys(methods).length}
          </button>
          <button
            type="button"
            disabled={c.arms.length >= Object.keys(methods).length}
            className="link"
            onClick={() =>
              update({
                arms: [
                  ...c.arms,
                  {
                    ...c.arms[0],
                    backend: "sqlite_exact",
                    transform: "none",
                    embedding: "",
                    dimensions: undefined,
                    index: Object.keys(methods).find(
                      (n) => !c.arms.some((a) => a.index === n),
                    )!,
                  },
                ],
              })
            }
          >
            ＋ Add pipeline
          </button>
        </div>
      </div>
      <p className="setHint">
        Sets replace the list using A’s split. The model-free set resets
        reranking and replaces model-based splitting with recursive. The
        model-free set turns off answer generation. Research links describe the
        underlying methods. Local adaptations are documented in RESEARCH.md.
      </p>
      {c.arms.length > 2 && (
        <div className="line spread">
          <label className="line">
            Edit pipeline
            <select
              className="auto"
              value={Math.min(edit, c.arms.length - 1)}
              onChange={(e) => setEdit(+e.target.value)}
            >
              {c.arms.map((a, i) => (
                <option value={i} key={i}>
                  {letter(i)} · {a.index}
                </option>
              ))}
            </select>
          </label>
          <button
            className="link"
            type="button"
            onClick={() => {
              const {
                strategy,
                size,
                overlap,
                threshold,
                unit,
                window,
                parent_size,
                preserve_tables,
                context_prompt_mode,
              } = c.arms[0];
              update({
                arms: c.arms.map((a) => ({
                  ...a,
                  strategy,
                  size,
                  overlap,
                  threshold,
                  unit,
                  window,
                  parent_size,
                  preserve_tables,
                  context_prompt_mode,
                })),
              });
            }}
          >
            Apply A’s split to all
          </button>
        </div>
      )}
      <div className="line">
        {c.arms.slice(0, 2).map((a, i) => (
          <button
            key={i}
            type="button"
            className="link"
            onClick={() => send({ ...c, arms: [a] })}
          >
            Open {letter(i)} in Chat ↗
          </button>
        ))}
        {c.arms.length > 2 && edit > 1 && edit < c.arms.length && (
          <button
            type="button"
            className="link"
            onClick={() => send({ ...c, arms: [c.arms[edit]] })}
          >
            Open {letter(edit)} in Chat ↗
          </button>
        )}
      </div>
      <div className="twocol items-start">
        {c.arms.length > 2 && (
          <div className="paper roster">
            <small>SELECT A PIPELINE TO EDIT</small>
            {c.arms.map((a, i) => (
              <button
                type="button"
                key={i}
                aria-pressed={i === Math.min(edit, c.arms.length - 1)}
                onClick={() => setEdit(i)}
              >
                <b>{letter(i)}</b>
                <span>{a.index}</span>
                <span>
                  {methods[a.index].need === "none"
                    ? strategies[a.strategy]
                    : modelLabel[methods[a.index].need]}
                </span>
              </button>
            ))}
          </div>
        )}
        {c.arms.map(
          (a, i) =>
            (c.arms.length === 2 ||
              i === Math.min(edit, c.arms.length - 1)) && (
              <PipelineCard
                key={i}
                side={i}
                arm={a}
                remove={
                  c.arms.length > 2
                    ? () => {
                        setEdit(0);
                        update({ arms: c.arms.filter((_, j) => i !== j) });
                      }
                    : undefined
                }
                change={(newArm) =>
                  update({ arms: c.arms.map((v, j) => (i === j ? newArm : v)) })
                }
              />
            ),
        )}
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
            ? "Each pipeline uses its own prompt settings with the same answer model. Review each claim against the submitted evidence."
            : "Retrieval only. Compare ranked evidence, page coverage and timing without generating answers."}
        </p>
        <div className="line spread foot">
          <b>
            {count * c.arms.length} outcomes ·{" "}
            {needsModel
              ? "Ollama required"
              : optional
                ? "Local models required"
                : "No model required"}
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
