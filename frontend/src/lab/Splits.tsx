import { IndexSamples } from "./IndexSamples";
import { letter } from "./model";
import { BoundaryMap } from "./BoundaryMap";
import { useState } from "react";
import { Config, Snapshot, ms, pageName, strategies } from "./model";

export function Splits({
  snap,
  config,
  initial,
  pair,
}: {
  snap: Snapshot;
  config: Config;
  initial: number;
  pair: number[];
}) {
  const [page, setPage] = useState(initial);
  const source = snap.pages[page];
  const groups = snap.arms.map((arm) =>
    arm.chunks
      .map((c, i) => ({ ...c, i }))
      .filter((c) => c.doc === source.doc && c.page === source.page),
  );
  const max = Math.max(
    1,
    ...groups.flat().map((c) => Array.from(c.text).length),
  );
  return (
    <div className="stack">
      <div className="twocol">
        {snap.arms.map((arm, i) => (
          <section key={i} className={"paper stack side" + i}>
            <div className="line">
              <b className="badge">{letter(pair[i])}</b>
              <h3>
                {strategies[config.arms[i].strategy]} · {config.arms[i].index}
              </h3>
            </div>
            <div className="line spread">
              {arm.error && <p role="alert">{arm.error}</p>}
              <p>Split · {arm.chunks.length} chunks</p>
              <b>{ms(arm.split_ms)}</b>
            </div>
            <div className="line spread">
              <p>
                Build ·{" "}
                {arm.lazy_index
                  ? "Temporary corpus · search index built on query"
                  : arm.indexes && Object.keys(arm.indexes).length
                    ? Object.entries(arm.indexes)
                        .map(
                          ([name, n]) =>
                            name +
                            " " +
                            n +
                            (name === "Dense" ? "d" : " terms"),
                        )
                        .join(" + ")
                    : arm.dimension || "—"}
              </p>
              <b>{ms(arm.build_ms)}</b>
            </div>
            <div className="line spread">
              <p>
                {config.arms[i].size} {config.arms[i].unit ?? "chars"} ·{" "}
                {config.arms[i].overlap} requested overlap
              </p>
            </div>
            <IndexSamples arm={arm} />
          </section>
        ))}
      </div>
      <section className="paper stack">
        <label>
          Source page
          <select value={page} onChange={(e) => setPage(+e.target.value)}>
            {snap.pages.map((s, i) => (
              <option value={i} key={i}>
                {pageName(s)}
              </option>
            ))}
          </select>
        </label>
        <BoundaryMap
          key={"map" + page + ":" + pair.join("-")}
          source={source}
          groups={groups}
          pair={pair}
        />
        <details key={page}>
          <summary>Read extracted source text</summary>
          <pre>{source.text}</pre>
        </details>
        <p>
          The length bars below share a scale. The longest chunk here has {max}{" "}
          characters.
        </p>
      </section>
      <div className="twocol" key={"page" + page}>
        {groups.map((group, i) => (
          <section className={"paper stack side" + i} key={i}>
            <div className="line">
              <b className="badge">{letter(pair[i])}</b>
              <h3>{group.length} chunks on this page</h3>
            </div>
            {group.map((c) => (
              <details key={c.i} open={group.length === 1}>
                <summary>
                  #{c.i + 1} · {Array.from(c.text).length} characters
                  <div className="meter">
                    <div
                      style={{
                        width: (100 * Array.from(c.text).length) / max + "%",
                      }}
                    />
                  </div>
                </summary>
                <pre>{c.text}</pre>
              </details>
            ))}
          </section>
        ))}
      </div>
    </div>
  );
}
