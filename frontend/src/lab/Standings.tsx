import { useState } from "react";
import { avg, letter, ms, pct, Snapshot, Study } from "./model";

type Props = {
  study: Study;
  snap: Snapshot;
  ids: number[];
  pair: number[];
  choose: (p: number[]) => void;
};
export function Standings({ study, snap, ids, pair, choose }: Props) {
  const [sort, order] = useState("recall");
  const scored = snap.arms.filter((a) => ids.some((i) => a.rows[i]?.metrics));
  const shared = ids.filter(
    (i) => scored.length > 0 && scored.every((a) => a.rows[i]?.metrics),
  );
  const stats = snap.arms.map((a, i) => {
    const rows = ids.map((j) => a.rows[j]);
    const times = rows
      .flatMap((r) => (r.ms === undefined ? [] : [r.ms]))
      .sort((a, b) => a - b);
    const claims = ids
      .flatMap((j) => study.reviews[i + "-" + j]?.claims ?? [])
      .filter((c) => c.verdict !== "uncertain");
    const score = (key: "recall" | "mrr" | "ndcg") =>
      avg(shared.map((j) => a.rows[j].metrics?.[key] ?? NaN));
    return {
      i,
      auto: avg(
        rows.flatMap((r) =>
          r.verification?.faithfulness_score == null
            ? []
            : [r.verification.faithfulness_score],
        ),
      ),
      recall: score("recall"),
      mrr: score("mrr"),
      ndcg: score("ndcg"),
      latency: times[Math.ceil(times.length / 2) - 1],
      chars: avg(
        rows.flatMap((r) => (r.context_chars == null ? [] : [r.context_chars])),
      ),
      errors: rows.filter((r) => r.error).length,
      unsupported: claims.filter((c) => c.verdict !== "supported").length,
      assessed: claims.length,
    };
  });
  if (sort === "recall")
    stats.sort(
      (a, b) =>
        (Number.isFinite(b.recall) ? b.recall : -1) -
          (Number.isFinite(a.recall) ? a.recall : -1) || b.mrr - a.mrr,
    );
  if (sort === "latency")
    stats.sort((a, b) => (a.latency ?? Infinity) - (b.latency ?? Infinity));
  return (
    <section className="paper stack standings">
      <div className="line spread">
        <h3>All pipelines · {stats.length}</h3>
        <select
          className="auto"
          aria-label="Ranking order"
          value={sort}
          onChange={(e) => order(e.target.value)}
        >
          <option value="recall">Highest recall</option>
          <option value="latency">Lowest search latency</option>
          <option value="input">Setup order</option>
        </select>
      </div>
      <p>
        {shared.length
          ? shared.length +
            " labeled questions shared by " +
            scored.length +
            " scored pipelines. Ties use MRR."
          : "No shared page labels for this selection."}{" "}
        Select a name to compare against {letter(pair[0])}.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead>
            <tr>
              <th>Pipeline</th>
              <th>Recall @{study.config.k}</th>
              <th>MRR</th>
              <th>nDCG</th>
              <th>Search p50</th>
              <th>Avg chars</th>
              {study.config.generate && (
                <>
                  <th>Auto support</th>
                  <th>Unsupported claims</th>
                </>
              )}
              <th>Errors</th>
            </tr>
          </thead>
          <tbody>
            {stats.map((s) => (
              <tr key={s.i} className={pair.includes(s.i) ? "selected" : ""}>
                <td>
                  <button
                    className="link"
                    disabled={s.i === pair[0]}
                    onClick={() => choose([pair[0], s.i])}
                  >
                    <b>{letter(s.i)}</b>
                    {study.config.arms[s.i].index}
                  </button>
                </td>
                <td>
                  {pct(s.recall)}
                  {Number.isFinite(s.recall) && (
                    <div className="meter">
                      <div style={{ width: pct(s.recall) }} />
                    </div>
                  )}
                </td>
                <td>{Number.isFinite(s.recall) ? s.mrr.toFixed(3) : "—"}</td>
                <td>{Number.isFinite(s.recall) ? s.ndcg.toFixed(3) : "—"}</td>
                <td>{ms(s.latency)}</td>
                <td>{Number.isFinite(s.chars) ? Math.round(s.chars) : "—"}</td>
                {study.config.generate && (
                  <>
                    <td>{pct(s.auto)}</td>
                    <td>
                      {s.assessed
                        ? pct(s.unsupported / s.assessed) +
                          " (" +
                          s.unsupported +
                          "/" +
                          s.assessed +
                          ")"
                        : "—"}
                    </td>
                  </>
                )}
                <td>{s.errors}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Average characters count the assembled evidence before the reader’s
        token limit. Search includes query transformations and context
        selection. Library methods include on-demand indexing. Page scores do
        not measure generated answer quality.
      </p>
    </section>
  );
}
