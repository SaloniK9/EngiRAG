import { useEffect, useState } from "react";
import { api, Coverage, DocumentRecord, StoredChunk } from "./api";

export default function Inspector({ documents }: { documents: DocumentRecord[] }) {
  const [id, setId] = useState("");
  const [revision, setRevision] = useState(0);
  const doc = documents.find(d => d.id === id) ?? documents[0];
  if (!doc) return <div className="my-auto py-12 text-center">
    <h2 className="text-xl font-semibold">Explore your first document</h2>
    <p className="mt-2 text-sm text-slate-600">Choose a file and a splitting strategy in Documents to see the resulting chunks here.</p>
  </div>;

  return <div className="inspector">
    <div className="flex items-end gap-3">
      <label className="field-label min-w-0 flex-1">Source document
        <select className="control" value={doc.id} onChange={e => setId(e.target.value)}>
          {documents.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}
        </select>
      </label>
      <button className="quiet" onClick={() => setRevision(r => r + 1)}>Refresh</button>
    </div>
    <ChunkView key={doc.id + revision} doc={doc} />
  </div>;
}

function ChunkView({ doc }: { doc: DocumentRecord }) {
  const [chunks, setChunks] = useState<StoredChunk[]>([]);
  const [coverage, setCoverage] = useState<Coverage[]>([]);
  const [status, setStatus] = useState("Reading chunks…");
  const [index, setIndex] = useState(0);

  useEffect(() => {
    let active = true;
    setStatus("Reading chunks…");
    Promise.all([api.chunks(doc.id), api.coverage(doc.id)]).then(([rows, counts]) => {
      if (!active) return;
      setChunks(rows);
      setCoverage(counts);
      setIndex(0);
      setStatus(rows.length ? "" : "No chunks found. Try another splitting strategy.");
    }).catch(error => {
      if (active) setStatus(error.message + " · Select Refresh to retry.");
    });
    return () => { active = false; };
  }, [doc]);

  if (status) return <p role="status" className="py-8 text-sm">{status}</p>;
  const current = chunks[index];
  const start = Math.floor(index / 20) * 20;
  const visible = chunks.slice(start, start + 20);
  const max = Math.max(1, ...visible.map(c => c.content.length));
  return <>
    <div className="mt-6 flex flex-wrap items-baseline justify-between gap-2">
      <h2 className="text-xl font-semibold">Chunk distribution</h2>
      <span className="text-sm text-slate-600">{doc.chunking_strategy.replaceAll("_", " ")} · {chunks.length} chunks</span>
    </div>
    <p className="mt-1 text-xs text-slate-600">Chunks {start + 1}–{start + visible.length} · Tallest bar in view = {max} characters</p>
    <div className="bars" aria-label="Chunk lengths">
      {visible.map((chunk, i) => {
        const label = `Chunk ${start + i + 1}, ${chunk.content.length} characters`;
        return <button key={chunk.id} aria-label={label} title={label}
          aria-pressed={index === start + i} onClick={() => setIndex(start + i)}>
          <span style={{ height: Math.max(3, 100 * chunk.content.length / max) + "%" }} />
        </button>;
      })}
    </div>
    <input aria-label="Go to chunk" type="range" min={1} max={chunks.length} value={index + 1}
      onChange={e => setIndex(Number(e.target.value) - 1)} className="w-full accent-indigo-600" />
    <div className="my-3 flex flex-wrap items-center gap-2">
      <h3 className="mr-auto text-sm font-semibold" aria-live="polite">Chunk {index + 1} of {chunks.length}</h3>
      <button className="quiet" disabled={!index} onClick={() => setIndex(index - 1)}>← Previous</button>
      <button className="quiet" disabled={index === chunks.length - 1} onClick={() => setIndex(index + 1)}>Next →</button>
    </div>
    <article className="excerpt" key={current.id} tabIndex={0}>
      <p className="mb-3 text-xs font-semibold text-indigo-800">
        {current.page_number != null && `Page ${current.page_number} · `}{current.content.length} characters {current.section_heading && " · " + current.section_heading}
      </p>
      {current.content}
      {current.parent_content && <details className="mt-4"><summary className="cursor-pointer font-semibold">Parent context</summary>{current.parent_content}</details>}
    </article>
    <h3 className="mt-6 font-semibold">Cached embeddings</h3>
    {!coverage.length && <p className="mt-1 text-sm text-slate-600">No vectors cached for this document. Run dense retrieval, then return here to check coverage.</p>}
    {coverage.map(row => <div className="mt-2 text-sm" key={row.model + ":" + row.target_dimensions}>
      {row.model} · {row.target_dimensions || "Default"} dimensions · {row.total} / {chunks.length} chunks
      <progress className="block w-full accent-indigo-600" max={chunks.length} value={row.total} aria-label={row.model} />
    </div>)}
  </>;
}
