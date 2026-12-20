import { letter } from "./model";
import { useState } from "react";
import { Passage } from "./model";

type Piece = Passage & { i: number };

// Map only unique, verbatim passages. A repeated heading is ambiguous.
function locate(text: string, pieces: Piece[]) {
  return pieces.flatMap((c) => {
    const start = text.indexOf(c.text);
    if (start < 0 || !c.text || text.indexOf(c.text, start + 1) !== -1)
      return [];
    return [{ i: c.i, start, end: start + c.text.length }];
  });
}

export function BoundaryMap({
  source,
  groups,
  pair,
}: {
  source: Passage;
  groups: Piece[][];
  pair: number[];
}) {
  const spans = groups.map((g) => locate(source.text, g));
  const [choice, pick] = useState({ arm: 0, slot: 0 });
  const selected = spans[choice.arm][choice.slot];
  const text = source.text;
  const intersecting = selected
    ? spans[1 - choice.arm].filter(
        (c) => c.start < selected.end && c.end > selected.start,
      )
    : [];
  return (
    <div className="stack">
      <h3>Boundary map</h3>
      <p>
        Choose a segment to locate it on the page. Gaps indicate text without a
        unique exact match. Stacked segments share text.
      </p>
      {spans.map((group, i) => (
        <div className={"side" + i} key={i}>
          <div className="line">
            <b className="badge">{letter(pair[i])}</b>
            <div className="track">
              {group.map((span, j) => (
                <button
                  key={span.i}
                  aria-label={
                    "Show " + letter(pair[i]) + " chunk " + (span.i + 1)
                  }
                  title={"Chunk " + (span.i + 1)}
                  aria-pressed={selected === span}
                  style={{
                    left: (100 * span.start) / text.length + "%",
                    width: (100 * (span.end - span.start)) / text.length + "%",
                    top: (j % 2) * 20,
                  }}
                  onClick={() => pick({ arm: i, slot: j })}
                />
              ))}
            </div>
          </div>
          <p>
            {group.length} of {groups[i].length} chunks mapped
          </p>
        </div>
      ))}
      {selected && (
        <div className={"side" + choice.arm}>
          <p>
            {letter(pair[choice.arm])} #{selected.i + 1} overlaps{" "}
            {intersecting.length
              ? intersecting
                  .map((c) => letter(pair[1 - choice.arm]) + " #" + (c.i + 1))
                  .join(", ")
              : "no mapped chunk in the other pipeline"}
            .
          </p>
          <pre>
            {text.slice(Math.max(0, selected.start - 90), selected.start)}
            <mark>{text.slice(selected.start, selected.end)}</mark>
            {text.slice(selected.end, selected.end + 90)}
          </pre>
        </div>
      )}
    </div>
  );
}
