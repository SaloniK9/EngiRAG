import { useState } from "react";
import { Review, Row } from "./model";

export function ReviewPanel({
  row,
  existing,
  save,
}: {
  row: Row;
  existing?: Review;
  save: (r: Review) => Promise<void>;
}) {
  const [draft, set] = useState<Review>(
    existing ?? { abstained: false, claims: [] },
  );
  const [busy, setBusy] = useState(false);
  const [message, notify] = useState(existing ? "Review saved" : "");
  function edit(next: Review) {
    set(next);
    notify("Unsaved changes");
  }
  return (
    <div className="stack">
      <div className="answer">{row.answer}</div>
      <details>
        <summary>View submitted prompt and evidence</summary>
        <pre>{row.prompt}</pre>
      </details>
      <h3>Human review</h3>
      <label className="line">
        <input
          type="checkbox"
          checked={draft.abstained}
          onChange={(e) => edit({ ...draft, abstained: e.target.checked })}
        />
        Answer abstained
      </label>
      {!draft.abstained && (
        <>
          <p>
            Record every factual claim separately. Compare it with the submitted
            evidence.
          </p>
          {draft.claims.map((claim, i) => {
            const change = (key: string, value: string) =>
              edit({
                ...draft,
                claims: draft.claims.map((v, j) =>
                  i === j ? { ...v, [key]: value } : v,
                ),
              });
            return (
              <div key={i} className="stack foot">
                <label>
                  Claim {i + 1}
                  <textarea
                    value={claim.text}
                    onChange={(e) => change("text", e.target.value)}
                  />
                </label>
                <select
                  aria-label="Verdict"
                  value={claim.verdict}
                  onChange={(e) => change("verdict", e.target.value)}
                >
                  {[
                    "supported",
                    "unsupported",
                    "contradicted",
                    "uncertain",
                  ].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
                <input
                  placeholder="Source label or reasoning"
                  aria-label="Evidence note"
                  value={claim.evidence}
                  onChange={(e) => change("evidence", e.target.value)}
                />
                <button
                  type="button"
                  className="link"
                  onClick={() =>
                    edit({
                      ...draft,
                      claims: draft.claims.filter((_, j) => i !== j),
                    })
                  }
                >
                  Remove claim
                </button>
              </div>
            );
          })}
          <button
            type="button"
            className="lab-secondary"
            onClick={() =>
              edit({
                ...draft,
                claims: [
                  ...draft.claims,
                  { text: "", verdict: "uncertain", evidence: "" },
                ],
              })
            }
          >
            + Add claim
          </button>
        </>
      )}
      <button
        type="button"
        className="action"
        disabled={
          busy ||
          (!draft.abstained &&
            (!draft.claims.length || draft.claims.some((c) => !c.text.trim())))
        }
        onClick={async () => {
          setBusy(true);
          try {
            await save(
              draft.abstained ? { abstained: true, claims: [] } : draft,
            );
            notify("Review saved");
          } catch (e) {
            notify(String(e));
          } finally {
            setBusy(false);
          }
        }}
      >
        Save review
      </button>
      <p role="status">{message}</p>
    </div>
  );
}
