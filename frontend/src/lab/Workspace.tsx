import { useState } from "react";
import { api, DocumentRecord, request } from "../api";
import {
  Config,
  Snapshot,
  Mode,
  ms,
  pageName,
  Row,
  Arm,
  Review,
  pct,
} from "./model";
import { PipelineCard } from "./Setup";
import { ReviewPanel } from "./ReviewPanel";
import { IndexSamples, HitScores } from "./IndexSamples";
import { Sources } from "./Options";

export function Assessment({ row }: { row: Row }) {
  const v = row.verification;
  return (
    <>
      {row.stages && (
        <details>
          <summary>Index and stage timings</summary>
          {Object.entries(row.stages).map(([k, v]) => (
            <p key={k}>
              {k.replaceAll("_", " ")} · {ms(v)}
            </p>
          ))}
          <pre>
            {JSON.stringify({ models: row.models, index: row.index }, null, 2)}
          </pre>
        </details>
      )}
      {row.truncated && (
        <p>Only part of the retrieved evidence fit the prompt.</p>
      )}
      {v && (
        <section className="foot stack">
          <b>
            Automated support · {v.verifier_used} ·{" "}
            {v.faithfulness_score?.toFixed(3) ?? "Unscored"}
          </b>
          {v.warning && <p>{v.warning}</p>}
          {v.flagged_claims.map((claim, i) => (
            <p key={i}>Flagged · {claim}</p>
          ))}
        </section>
      )}
      {!!(row.structured || row.quotes?.length) && (
        <details>
          <summary>Structured output and quotes</summary>
          <pre>{JSON.stringify(row.structured ?? row.quotes, null, 2)}</pre>
        </details>
      )}
    </>
  );
}

function PageInspector({ snap }: { snap: Snapshot }) {
  const [page, setPage] = useState(0);
  const [choice, pick] = useState(0);
  const source = snap.pages[page];
  const arm = snap.arms[0];
  const pieces = arm.chunks.filter(
    (c) => c.doc === source.doc && c.page === source.page,
  );
  const maximum = Math.max(1, ...pieces.map((c) => c.text.length));
  const current = pieces[choice];
  const start = current ? source.text.indexOf(current.text) : -1;
  const unique = start >= 0 && source.text.indexOf(current.text, start + 1) < 0;
  return (
    <section className="paper stack">
      <div className="line spread">
        <h3>{arm.chunks.length} chunks</h3>
        <p>
          Split {ms(arm.split_ms)} ·{" "}
          {arm.lazy_index
            ? "Search index built at query time"
            : "Index " + ms(arm.build_ms)}
        </p>
      </div>
      {!!Object.keys(arm.indexes ?? {}).length && (
        <p>
          {Object.entries(arm.indexes ?? {})
            .map(
              ([key, n]) =>
                key +
                " · " +
                n +
                " " +
                (key === "Dense" ? "dimensions" : "terms"),
            )
            .join(" / ")}
        </p>
      )}
      <IndexSamples arm={arm} />
      <label>
        Source page
        <select
          value={page}
          onChange={(e) => {
            setPage(+e.target.value);
            pick(0);
          }}
        >
          {snap.pages.map((v, i) => (
            <option key={i} value={i}>
              {pageName(v)}
            </option>
          ))}
        </select>
      </label>
      <div className="profile">
        {pieces.map((p, i) => (
          <button
            key={i}
            type="button"
            title={"Chunk " + (i + 1)}
            aria-pressed={choice === i}
            onClick={() => pick(i)}
            style={{
              height: Math.max(8, (p.text.length / maximum) * 100) + "%",
            }}
          >
            {i + 1}
          </button>
        ))}
      </div>
      {current && (
        <>
          <b>
            Chunk {choice + 1} of {pieces.length} ·{" "}
            {Array.from(current.text).length} characters
          </b>
          <pre>{current.text}</pre>
        </>
      )}
      <details>
        <summary>
          Extracted page{" "}
          {unique ? "· exact match highlighted" : "· no unique verbatim match"}
        </summary>
        <pre>
          {unique ? (
            <>
              {source.text.slice(0, start)}
              <mark>{current.text}</mark>
              {source.text.slice(start + current.text.length)}
            </>
          ) : (
            source.text
          )}
        </pre>
      </details>
    </section>
  );
}

type Turn = {
  id: string;
  question: string;
  method: string;
  row: Row;
  chunks: Arm["chunks"];
};
function TurnView({ turn }: { turn: Turn }) {
  const { row, chunks } = turn;
  const [review, save] = useState<Review>();
  const assessed =
    review?.claims.filter((c) => c.verdict !== "uncertain") ?? [];
  return (
    <article className="paper stack">
      <small>{turn.method}</small>
      <h3>{turn.question}</h3>
      {row.error && <p role="alert">{row.error}</p>}
      {row.answer && (
        <>
          <ReviewPanel
            row={row}
            existing={review}
            save={async (r) => save(r)}
          />
          <p>
            Unsupported claims ·{" "}
            {pct(
              assessed.filter((c) => c.verdict !== "supported").length /
                assessed.length,
            )}{" "}
            · {assessed.length} assessed. Chat reviews last for this session.
            Use Experiments for permanent reviews.
          </p>
        </>
      )}
      <Assessment row={row} />
      <p>
        {row.hits.length} matches · {ms(row.ms!)} search{" "}
        {row.generation_ms != null
          ? " · " + ms(row.generation_ms) + " generation"
          : ""}
      </p>
      {!row.hits.length && !row.error && (
        <p>No matching passages. Try a different query or pipeline.</p>
      )}
      {row.hits.map((hit, i) => (
        <details key={i} open={!row.answer && i === 0}>
          <summary>
            S{i + 1} · {pageName(chunks[i])} · {hit.score.toFixed(4)}
          </summary>
          <HitScores hit={hit} slot={i} />
          <pre>{hit.context ?? chunks[i].text}</pre>
          {hit.context !== undefined && hit.context !== chunks[i].text && (
            <details>
              <summary>Original match</summary>
              <pre>{chunks[i].text}</pre>
            </details>
          )}
        </details>
      ))}
      {row.trace && (
        <details>
          <summary>Retrieval trace</summary>
          <ol className="trace">
            {row.trace.map((t, i) => (
              <li key={i}>{t}</li>
            ))}
          </ol>
        </details>
      )}
      {row.prompt && !row.answer && (
        <details>
          <summary>Submitted prompt</summary>
          <pre>{row.prompt}</pre>
        </details>
      )}
    </article>
  );
}
type Props = {
  docs: DocumentRecord[];
  mode: Mode;
  initial: Config;
  go: (m: Mode) => void;
  compare: (c: Config) => void;
  refresh: () => Promise<void>;
};
export function Workspace({
  docs,
  mode,
  initial,
  go,
  compare,
  refresh,
}: Props) {
  const [c, set] = useState(initial);
  const [busy, wait] = useState(false);
  const [error, warn] = useState("");
  const [snap, show] = useState<Snapshot>();
  const [turns, remember] = useState<Turn[]>([]);
  const [question, ask] = useState(
    initial.questions.split("\n")[0].split("||")[0].trim(),
  );
  const arm = c.arms[0],
    inspect = mode === "Documents";
  const update = (v: Partial<Config>) => {
    set((old) => ({ ...old, ...v }));
    show(undefined);
    warn("");
  };
  async function upload(files: File[]) {
    wait(true);
    warn("");
    const added: string[] = [];
    try {
      for (const file of files) {
        const form = new FormData();
        form.append("file", file);
        const info = await api.upload(form);
        added.push(info.document.id);
      }
    } catch (e) {
      warn(String(e));
    } finally {
      if (added.length) {
        await refresh();
        set((old) => ({
          ...old,
          document: added[0],
          additional_documents: added.slice(1),
        }));
        show(undefined);
      }
      wait(false);
    }
  }
  async function run() {
    if (busy) return;
    warn("");
    wait(true);
    try {
      const data = await request<Snapshot>("/api/workspace", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...c,
          inspect_only: inspect,
          questions: inspect ? "" : question.trim(),
          generate: !inspect && c.generate,
        }),
      });
      show(data);
      if (!inspect) {
        const row = data.arms[0].rows[0];
        remember((old) =>
          [
            {
              id: crypto.randomUUID(),
              question,
              method:
                arm.index +
                " · " +
                arm.strategy +
                " · " +
                data.sources.map((s) => s.name).join(", "),
              row,
              chunks: row.hits.map((h) => data.arms[0].chunks[h.i]),
            },
            ...old,
          ].slice(0, 20),
        );
        if (!row.error) ask("");
      }
    } catch (e) {
      warn(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <form
      className="lab live"
      onSubmit={(e) => {
        e.preventDefault();
        run();
      }}
    >
      <fieldset disabled={busy} className="stack">
        <PipelineCard
          arm={arm}
          side={0}
          live
          change={(v) => update({ arms: [v] })}
        />
      </fieldset>
      <div className="stack">
        <div className="line spread">
          <div>
            <small>SHARED WORKSPACE</small>
            <h1>{inspect ? "Inspect documents" : "Ask a question"}</h1>
          </div>
          <button
            type="button"
            className="lab-secondary"
            onClick={() =>
              compare({
                ...c,
                questions: (question || turns[0]?.question || "")
                  .replace(/\s+/g, " ")
                  .trim(),
                arms: [
                  arm,
                  {
                    ...arm,
                    index: arm.index === "TF-IDF" ? "BM25" : "TF-IDF",
                    backend: "sqlite_exact",
                    transform: "none",
                  },
                ],
              })
            }
          >
            Compare in Experiments →
          </button>
        </div>
        <fieldset className="paper stack" disabled={busy}>
          <label>
            Source
            <select
              value={c.document}
              onChange={(e) =>
                update({ document: e.target.value, additional_documents: [] })
              }
            >
              <option value="">Engineering pilot · 3 PDFs</option>
              {docs.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          </label>
          <Sources docs={docs} c={c} update={update} />
          {inspect ? (
            <>
              <label>
                Upload PDF, DOCX or TXT
                <input
                  type="file"
                  accept=".txt,.pdf,.docx"
                  multiple
                  onChange={(e) => {
                    const list = Array.from(e.target.files ?? []);
                    e.target.value = "";
                    if (list.length) void upload(list);
                  }}
                />
              </label>
              <p>
                Preview a fresh split without replacing stored chunks. Manage
                stored chunks and indexes in Library.
              </p>
            </>
          ) : (
            <>
              <label>
                Question
                <textarea
                  rows={3}
                  required
                  maxLength={600}
                  placeholder="What does the BMP280 measure?"
                  value={question}
                  onChange={(e) => ask(e.target.value)}
                />
              </label>
              <div className="line spread">
                <label>
                  Top K
                  <input
                    type="number"
                    min={1}
                    max={10}
                    required
                    value={c.k || ""}
                    onChange={(e) => update({ k: +e.target.value })}
                  />
                </label>
                <label className="line">
                  <input
                    type="checkbox"
                    checked={c.generate}
                    onChange={(e) => update({ generate: e.target.checked })}
                  />
                  Generate answer with Ollama
                </label>
              </div>
              <p>
                Questions run independently. With generation off, search returns
                ranked passages and a trace.
              </p>
            </>
          )}
          <div className="line spread">
            <button
              type="submit"
              className="action"
              disabled={!inspect && !question.trim()}
            >
              {busy
                ? "Working…"
                : inspect
                  ? "Inspect split & index"
                  : c.generate
                    ? "Send question"
                    : "Search evidence"}
            </button>
            <button
              type="button"
              className="link"
              onClick={() => go(inspect ? "Chat" : "Documents")}
            >
              {inspect
                ? "Ask about these documents"
                : "Inspect the same sources"}{" "}
              →
            </button>
          </div>
        </fieldset>
        {error && (
          <p className="paper" role="alert">
            {error}
          </p>
        )}
        {inspect && snap && (
          <PageInspector key={JSON.stringify(c)} snap={snap} />
        )}
        {!inspect && turns.length > 0 && (
          <>
            <button type="button" className="link" onClick={() => remember([])}>
              Clear history
            </button>
            {turns.map((t) => (
              <TurnView key={t.id} turn={t} />
            ))}
          </>
        )}
      </div>
    </form>
  );
}
