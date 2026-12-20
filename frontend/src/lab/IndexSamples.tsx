import { Arm, Row } from "./model";

export function IndexSamples({ arm }: { arm: Arm }) {
  return (
    <>
      {Object.entries(arm.samples ?? {}).map(([name, s]) => (
        <details key={name}>
          <summary>{name} · inspect first indexed item</summary>
          <p>{s.kind}</p>
          <div className="weights">
            {s.rows.map(([term, x]) => (
              <div key={term}>
                <b>{term}</b>
                <div className="meter">
                  <div
                    style={{
                      width:
                        (100 * Math.abs(x)) /
                          Math.max(1e-8, ...s.rows.map((r) => Math.abs(r[1]))) +
                        "%",
                      background: x < 0 ? "#bb6228" : undefined,
                    }}
                  />
                </div>
                <span>{x.toFixed(4)}</span>
              </div>
            ))}
          </div>
          {s.cosine != null && (
            <p>
              Cosine similarity · first and second items · {s.cosine.toFixed(4)}
            </p>
          )}
        </details>
      ))}
    </>
  );
}

export function HitScores({
  hit,
  slot,
}: {
  hit: Row["hits"][number];
  slot: number;
}) {
  return (
    <>
      {hit.before_rank != null && (
        <p>
          Candidate #{hit.before_rank} · {hit.first_score?.toFixed(4)} →
          retrieval rank #{hit.rank ?? slot + 1} · {hit.score.toFixed(4)}
        </p>
      )}
      {hit.rank != null && (
        <p>
          Retrieval rank #{hit.rank} · prompt position {slot + 1}
        </p>
      )}
    </>
  );
}
