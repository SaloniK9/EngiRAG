import { HitScores } from "./IndexSamples";
import { Assessment } from "./Workspace";
import { Config } from "./model";
import { Standings } from "./Standings";
import { letter, methods } from "./model";
import { useState } from "react";
import { request } from "../api";
import {
  Study,
  Snapshot,
  Review,
  pct,
  avg,
  ms,
  pageName,
  strategies,
} from "./model";
import { Splits } from "./Splits";
import { ReviewPanel } from "./ReviewPanel";

export function Results({
  study,
  snap,
  refresh,
  send,
}: {
  study: Study;
  snap: Snapshot;
  send: (c: Config) => void;
  refresh: (reviews: Study["reviews"]) => void;
}) {
  const [view, setView] = useState("Overview");
  const [page, setPage] = useState(0);
  const [index, select] = useState(0);
  const [filter, setFilter] = useState("All");
  const [pair, choose] = useState([0, 1]);
  const questions = snap.questions;
  const arms = pair.map((i) => snap.arms[i]);
  const config = {
    ...study.config,
    arms: pair.map((i) => study.config.arms[i]),
  };
  const q = questions[index];
  const categories = ["All", ...new Set(questions.map((q) => q.category))];
  const ids = questions
    .map((_, i) => i)
    .filter((i) => filter === "All" || questions[i].category === filter);
  const paired = ids.filter((j) => arms.every((a) => a.rows[j]?.metrics));
  const open = (i: number) => {
    select(i);
    setView("Evidence");
  };
  const summaries = arms.map((arm, i) => {
    const rows = ids.map((j) => arm.rows[j]);
    const reviews = ids
      .map((j) => study.reviews[pair[i] + "-" + j])
      .filter(Boolean);
    const claims = reviews.flatMap((r) => r.claims);
    const assessed = claims.filter((c) => c.verdict !== "uncertain");
    const unsupported = assessed.filter(
      (c) => c.verdict !== "supported",
    ).length;
    const times = rows
      .flatMap((r) => (r.ms === undefined ? [] : [r.ms]))
      .sort((a, b) => a - b);
    const score = (m: "recall" | "mrr" | "ndcg") =>
      avg(paired.map((j) => arm.rows[j].metrics![m]));
    return {
      recall: score("recall"),
      mrr: score("mrr"),
      ndcg: score("ndcg"),
      times,
      errors: rows.filter((r) => r.error).length,
      reviews: reviews.length,
      assessed: assessed.length,
      unsupported,
      uncertain: claims.length - assessed.length,
      abstentions: reviews.filter((r) => r.abstained).length,
    };
  });
  return (
    <div className="stack">
      {(snap.generator || snap.embedder) && (
        <p>
          {[
            snap.generator ? "Language model · " + snap.generator : "",
            snap.embedder ? "Embeddings · " + snap.embedder : "",
          ]
            .filter(Boolean)
            .join("    /    ")}
        </p>
      )}
      <nav className="views">
        {["Overview", "Splits & index", "Evidence"].map((v) => (
          <button key={v} aria-pressed={view === v} onClick={() => setView(v)}>
            {v}
          </button>
        ))}
      </nav>
      {view === "Overview" && (
        <>
          {" "}
          <div className="line spread">
            <p>
              {ids.length} questions in selection · Top {config.k} chunks
            </p>
            <select
              aria-label="Category"
              className="auto"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            >
              {categories.map((c) => (
                <option value={c} key={c}>
                  {c.replaceAll("_", " ")}
                </option>
              ))}
            </select>
          </div>
          <Standings
            study={study}
            snap={snap}
            ids={ids}
            pair={pair}
            choose={choose}
          />
        </>
      )}
      <div className="twocol">
        {pair.map((id, slot) => (
          <label key={slot}>
            {slot ? "Compare with" : "Reference pipeline"}
            <select
              value={id}
              onChange={(e) => {
                const next = +e.target.value;
                choose(
                  next === pair[1 - slot]
                    ? [pair[1], pair[0]]
                    : pair.map((v, j) => (j === slot ? next : v)),
                );
              }}
            >
              {study.config.arms.map((a, i) => (
                <option key={i} value={i}>
                  {letter(i)} · {a.index} · {strategies[a.strategy]}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      {view === "Overview" && (
        <>
          {paired.length > 0 && (
            <section className="paper line spread">
              <div>
                <small>
                  {letter(pair[1])} − {letter(pair[0])} · {paired.length} PAIRED
                  QUESTIONS
                </small>
                <h3>
                  {((summaries[1].recall - summaries[0].recall) * 100).toFixed(
                    1,
                  )}{" "}
                  percentage points of recall
                </h3>
              </div>
              <p>
                {
                  paired.filter(
                    (j) =>
                      arms[1].rows[j].metrics!.recall >
                      arms[0].rows[j].metrics!.recall,
                  ).length
                }{" "}
                improved ·{" "}
                {
                  paired.filter(
                    (j) =>
                      arms[1].rows[j].metrics!.recall ===
                      arms[0].rows[j].metrics!.recall,
                  ).length
                }{" "}
                tied ·{" "}
                {
                  paired.filter(
                    (j) =>
                      arms[1].rows[j].metrics!.recall <
                      arms[0].rows[j].metrics!.recall,
                  ).length
                }{" "}
                declined
              </p>
            </section>
          )}
          <div className="twocol">
            {summaries.map((s, i) => (
              <section className={"paper stack side" + i} key={i}>
                <div className="line">
                  <b className="badge">{letter(pair[i])}</b>
                  <h3>
                    {strategies[config.arms[i].strategy]} ·{" "}
                    {config.arms[i].index}{" "}
                    {config.arms[i].reranker &&
                    config.arms[i].reranker !== "none"
                      ? " · " + config.arms[i].reranker
                      : ""}
                  </h3>
                </div>
                <button
                  className="link"
                  onClick={() =>
                    send({
                      ...config,
                      arms: [config.arms[i]],
                      questions: q.question,
                    })
                  }
                >
                  Open {letter(pair[i])} in Chat ↗
                </button>
                {arms[i].error && <p role="alert">{arms[i].error}</p>}
                <div className="line spread">
                  <p>Page recall @{config.k}</p>
                  <strong className="big">{pct(s.recall)}</strong>
                </div>
                <div className="meter">
                  <div
                    style={{
                      width: pct(s.recall) === "—" ? "0" : pct(s.recall),
                    }}
                  />
                </div>
                <div className="line spread">
                  <p>Size / overlap</p>
                  <b>
                    {config.arms[i].size} / {config.arms[i].overlap}{" "}
                    {config.arms[i].unit ?? "chars"}
                  </b>
                </div>
                <div className="line spread">
                  <p>MRR / nDCG</p>
                  <b>
                    {paired.length
                      ? s.mrr.toFixed(3) + " / " + s.ndcg.toFixed(3)
                      : "—"}
                  </b>
                </div>
                <div className="line spread">
                  <p>Search p50 / p95</p>
                  <b>
                    {ms(s.times[Math.ceil(s.times.length * 0.5) - 1])} /{" "}
                    {ms(s.times[Math.ceil(s.times.length * 0.95) - 1])}
                  </b>
                </div>
                <p>
                  {s.times.length} timed searches · {s.errors} outcomes with
                  errors
                </p>
                {config.generate && (
                  <div className="foot stack">
                    <div className="line spread">
                      <b>Unsupported claims</b>
                      <b>{pct(s.unsupported / s.assessed)}</b>
                    </div>
                    <p>
                      {s.unsupported} of {s.assessed} assessed · {s.uncertain}{" "}
                      uncertain · {s.reviews} answers reviewed · {s.abstentions}{" "}
                      abstentions
                    </p>
                  </div>
                )}
              </section>
            ))}
          </div>
          <section className="paper stack">
            <div className="line spread">
              <h3>Question breakdown</h3>
              <p>{ids.length} questions</p>
            </div>
            <div className="qline muted">
              <span>Select a question to inspect evidence</span>
              <b>{letter(pair[0])}</b>
              <b>{letter(pair[1])}</b>
            </div>
            {ids.map((j) => (
              <button key={j} className="qline" onClick={() => open(j)}>
                <span>{questions[j].question}</span>
                {arms.map((a, i) => (
                  <b key={i}>
                    {a.rows[j].metrics
                      ? pct(a.rows[j].metrics!.recall)
                      : a.rows[j].error
                        ? "Error"
                        : "—"}
                    {a.rows[j].metrics && a.rows[j].error ? " *" : ""}
                  </b>
                ))}
              </button>
            ))}
            <details>
              <summary>How to read the scores</summary>
              <p>
                After selecting K chunks, repeated document pages count once in
                first-hit order. Recall is the share of reference pages
                retrieved. MRR uses the first relevant page and nDCG rewards
                early relevant pages. These are macro averages across paired,
                labeled questions. Unanswerable and unlabeled questions have no
                page score. An asterisk marks a generation error after
                successful retrieval.
              </p>
              <p>
                Library search times include on-demand index work. Answer
                generation is timed separately. Percentiles use nearest ranks.
                Small samples are noisy. The human unsupported rate includes
                contradicted and unsupported claims divided by assessed claims.
                Uncertain claims are excluded. No review means no rate.
              </p>
            </details>
          </section>
        </>
      )}
      {view === "Splits & index" && (
        <Splits
          snap={{ ...snap, arms }}
          config={config}
          initial={page}
          pair={pair}
        />
      )}
      <div className="stack" hidden={view !== "Evidence"}>
        <section className="paper stack">
          <label>
            Question
            <select value={index} onChange={(e) => select(+e.target.value)}>
              {questions.map((v, i) => (
                <option key={i} value={i}>
                  {i + 1}. {v.question}
                </option>
              ))}
            </select>
          </label>
          <h3>{q.question}</h3>
          <p>
            {q.source_document} ·{" "}
            {q.source_pages.length
              ? "Reference pages " + q.source_pages.join(", ")
              : q.answerability}
          </p>
          {q.expected_answer && (
            <details key={index}>
              <summary>Reference answer</summary>
              <p>{q.expected_answer}</p>
            </details>
          )}
        </section>
        <div className="twocol items-start">
          {arms.map((arm, i) => {
            const row = arm.rows[index];
            return (
              <section
                key={pair[i] + "-" + index}
                className={"paper stack side" + i}
              >
                <div className="line">
                  <b className="badge">{letter(pair[i])}</b>
                  <h3>
                    {strategies[config.arms[i].strategy]} ·{" "}
                    {config.arms[i].index}{" "}
                    {config.arms[i].reranker &&
                    config.arms[i].reranker !== "none"
                      ? " · " + config.arms[i].reranker
                      : ""}
                  </h3>
                </div>
                <p>{methods[config.arms[i].index].description}</p>
                {row.trace && (
                  <details open>
                    <summary>Retrieval trace</summary>
                    <ol className="trace">
                      {row.trace.map((v, j) => (
                        <li key={j}>{v}</li>
                      ))}
                    </ol>
                    <p>
                      Assembled evidence · {row.context_chars ?? "—"} characters
                    </p>
                  </details>
                )}
                <Assessment row={row} />
                {row.error && <p role="alert">{row.error}</p>}
                {row.answer && (
                  <ReviewPanel
                    row={row}
                    existing={study.reviews[pair[i] + "-" + index]}
                    save={async (review: Review) => {
                      const reviews = await request<Study["reviews"]>(
                        "/api/studies/" +
                          study.id +
                          "/review/" +
                          pair[i] +
                          "/" +
                          index,
                        {
                          method: "POST",
                          headers: { "Content-Type": "application/json" },
                          body: JSON.stringify(review),
                        },
                      );
                      refresh(reviews);
                    }}
                  />
                )}
                <p>
                  {row.hits.length} results · {ms(row.ms!)} search{" "}
                  {row.generation_ms != null
                    ? " · " + ms(row.generation_ms) + " generation"
                    : ""}
                </p>
                {row.hits.map((h, n) => {
                  const c = arm.chunks[h.i];
                  const correct =
                    c.doc === q.source_document &&
                    q.source_pages.includes(c.page!);
                  return (
                    <details key={n} open={n === 0}>
                      <summary>
                        S{n + 1} · {pageName(c)}{" "}
                        {correct ? " · ✓ reference" : ""}
                      </summary>
                      <p>
                        Chunk #{h.i + 1} · score {h.score.toFixed(4)}
                      </p>
                      <HitScores hit={h} slot={n} />
                      {h.context !== undefined ? (
                        <>
                          <p>Reader context before token limit</p>
                          <pre>{h.context}</pre>
                          <details>
                            <summary>Original match</summary>
                            <pre>{c.text}</pre>
                          </details>
                        </>
                      ) : (
                        <pre>{c.text}</pre>
                      )}
                      <button
                        className="link"
                        onClick={() => {
                          setPage(
                            snap.pages.findIndex(
                              (p) => p.doc === c.doc && p.page === c.page,
                            ),
                          );
                          setView("Splits & index");
                        }}
                      >
                        Compare this page ↗︎
                      </button>
                    </details>
                  );
                })}
              </section>
            );
          })}
        </div>
      </div>
    </div>
  );
}
