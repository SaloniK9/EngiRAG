import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  api,
  ChatResponse,
  ChunkingStrategy,
  ChunkUnit,
  DocumentRecord,
  Health,
  ParamValue,
  RechunkPayload,
  StrategyPreset,
} from "./api";

type Message = {
  role: "user" | "assistant";
  text: string;
  response?: ChatResponse;
};

const FALLBACK_STRATEGIES: StrategyPreset[] = [
  {
    id: "fixed",
    label: "Fixed size",
    description:
      "Splits text into fixed character or token windows (~15% default overlap) while keeping table rows intact.",
    requires_ollama: false,
    supports_unit: true,
    parameters: ["chunk_size", "chunk_overlap"],
    defaults: {
      chars: { chunk_size: 1000, chunk_overlap: 150 },
      tokens: { chunk_size: 256, chunk_overlap: 50 },
    },
    fields: [
      { name: "chunk_size", label: "Chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
      { name: "chunk_overlap", label: "Overlap", type: "integer", min: 0, max: 9999, unit_aware: true },
    ],
  },
  {
    id: "recursive",
    label: "Recursive",
    description:
      "Splits hierarchically on paragraphs, lines, and sentences before falling back to smaller spans.",
    requires_ollama: false,
    supports_unit: true,
    parameters: ["chunk_size", "chunk_overlap"],
    defaults: {
      chars: { chunk_size: 1500, chunk_overlap: 150 },
      tokens: { chunk_size: 512, chunk_overlap: 50 },
    },
    fields: [
      { name: "chunk_size", label: "Chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
      { name: "chunk_overlap", label: "Overlap", type: "integer", min: 0, max: 9999, unit_aware: true },
    ],
  },
  {
    id: "sliding_window",
    label: "Sliding window",
    description:
      "Uses a 50% heavy-overlap window over sentences or tokens for maximum cross-boundary continuity.",
    requires_ollama: false,
    supports_unit: true,
    parameters: ["chunk_size", "chunk_overlap"],
    defaults: {
      chars: { chunk_size: 1500, chunk_overlap: 750 },
      tokens: { chunk_size: 512, chunk_overlap: 256 },
    },
    fields: [
      { name: "chunk_size", label: "Chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
      { name: "chunk_overlap", label: "Overlap", type: "integer", min: 0, max: 9999, unit_aware: true },
    ],
  },
  {
    id: "sentence",
    label: "Sentence",
    description:
      "Packs complete sentences within the size budget without splitting mid-sentence; overlap defaults to 0.",
    requires_ollama: false,
    supports_unit: true,
    parameters: ["chunk_size", "chunk_overlap"],
    defaults: {
      chars: { chunk_size: 1500, chunk_overlap: 0 },
      tokens: { chunk_size: 512, chunk_overlap: 0 },
    },
    fields: [
      { name: "chunk_size", label: "Chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
      { name: "chunk_overlap", label: "Overlap", type: "integer", min: 0, max: 9999, unit_aware: true },
    ],
  },
  {
    id: "structure_aware",
    label: "Structure-aware",
    description:
      "Splits along headings and sections with no overlap required and keeps engineering tables intact.",
    requires_ollama: false,
    supports_unit: true,
    parameters: ["max_chunk_size", "preserve_tables"],
    defaults: {
      chars: { max_chunk_size: 2000, preserve_tables: true },
      tokens: { max_chunk_size: 512, preserve_tables: true },
    },
    fields: [
      { name: "max_chunk_size", label: "Max chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
      { name: "preserve_tables", label: "Preserve tables intact", type: "boolean", unit_aware: false },
    ],
  },
  {
    id: "semantic",
    label: "Semantic (Ollama)",
    description:
      "Embeds sentences via Ollama and splits where cosine similarity drops below threshold; no overlap required.",
    requires_ollama: true,
    supports_unit: true,
    parameters: ["similarity_threshold", "max_chunk_size"],
    defaults: {
      chars: { similarity_threshold: 0.75, max_chunk_size: 2000 },
      tokens: { similarity_threshold: 0.75, max_chunk_size: 512 },
    },
    fields: [
      {
        name: "similarity_threshold",
        label: "Similarity threshold (0 < t <= 1)",
        type: "number",
        min: 0.01,
        max: 1.0,
        step: 0.05,
        unit_aware: false,
      },
      { name: "max_chunk_size", label: "Max chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
    ],
  },
  {
    id: "parent_child",
    label: "Parent-child",
    description:
      "Indexes small child chunks for precision and returns larger parent chunks for full context.",
    requires_ollama: false,
    supports_unit: true,
    parameters: ["parent_chunk_size", "child_chunk_size", "child_overlap"],
    defaults: {
      chars: { parent_chunk_size: 3000, child_chunk_size: 750, child_overlap: 75 },
      tokens: { parent_chunk_size: 1024, child_chunk_size: 256, child_overlap: 25 },
    },
    fields: [
      { name: "parent_chunk_size", label: "Parent chunk size", type: "integer", min: 2, max: 50000, unit_aware: true },
      { name: "child_chunk_size", label: "Child chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
      { name: "child_overlap", label: "Child overlap", type: "integer", min: 0, max: 9999, unit_aware: true },
    ],
  },
  {
    id: "sentence_window",
    label: "Sentence window",
    description:
      "Indexes individual sentences and expands retrieved hits by surrounding sentence window size.",
    requires_ollama: false,
    supports_unit: false,
    parameters: ["window_size"],
    defaults: {
      chars: { window_size: 2 },
      tokens: { window_size: 2 },
    },
    fields: [
      { name: "window_size", label: "Window size (sentences)", type: "integer", min: 1, max: 20, unit_aware: false },
    ],
  },
  {
    id: "contextual",
    label: "Contextual (Ollama)",
    description:
      "Prepends an Ollama-generated context summary to each chunk while keeping raw text stored.",
    requires_ollama: true,
    supports_unit: true,
    parameters: ["chunk_size", "chunk_overlap", "context_prompt_mode"],
    defaults: {
      chars: { chunk_size: 1500, chunk_overlap: 150, context_prompt_mode: "summary" },
      tokens: { chunk_size: 512, chunk_overlap: 50, context_prompt_mode: "summary" },
    },
    fields: [
      { name: "chunk_size", label: "Chunk size", type: "integer", min: 1, max: 10000, unit_aware: true },
      { name: "chunk_overlap", label: "Overlap", type: "integer", min: 0, max: 9999, unit_aware: true },
      {
        name: "context_prompt_mode",
        label: "Context prompt mode",
        type: "select",
        options: [
          { value: "summary", label: "Short summary (Ollama)" },
          { value: "detailed", label: "Technical detail (Ollama)" },
          { value: "off", label: "Disabled (raw only)" },
        ],
        unit_aware: false,
      },
    ],
  },
];

function validateStrategyParams(
  preset: StrategyPreset,
  values: Record<string, ParamValue>,
): string | null {
  if (preset.id === "sentence_window") {
    const windowSize = Number(values.window_size);
    if (!Number.isInteger(windowSize) || windowSize < 1 || windowSize > 20) {
      return "Window size must be an integer between 1 and 20 sentences.";
    }
    return null;
  }

  if (preset.id === "structure_aware") {
    const maxSize = Number(values.max_chunk_size);
    if (!Number.isInteger(maxSize) || maxSize < 1 || maxSize > 10000) {
      return "Max chunk size must be between 1 and 10000.";
    }
    return null;
  }

  if (preset.id === "semantic") {
    const threshold = Number(values.similarity_threshold);
    const maxSize = Number(values.max_chunk_size);
    if (Number.isNaN(threshold) || threshold <= 0 || threshold > 1) {
      return "Similarity threshold must be greater than 0.0 and at most 1.0.";
    }
    if (!Number.isInteger(maxSize) || maxSize < 1 || maxSize > 10000) {
      return "Max chunk size must be between 1 and 10000.";
    }
    return null;
  }

  if (preset.id === "parent_child") {
    const parentSize = Number(values.parent_chunk_size);
    const childSize = Number(values.child_chunk_size);
    const childOverlap = Number(values.child_overlap);
    if (!Number.isInteger(parentSize) || parentSize < 2 || parentSize > 50000) {
      return "Parent chunk size must be between 2 and 50000.";
    }
    if (!Number.isInteger(childSize) || childSize < 1 || childSize > 10000) {
      return "Child chunk size must be between 1 and 10000.";
    }
    if (childSize >= parentSize) {
      return "Child chunk size must be smaller than parent chunk size.";
    }
    if (!Number.isInteger(childOverlap) || childOverlap < 0 || childOverlap >= childSize) {
      return "Child overlap must be between 0 and child chunk size - 1.";
    }
    return null;
  }

  const size = Number(values.chunk_size);
  const overlap = Number(values.chunk_overlap);
  if (!Number.isInteger(size) || size < 1 || size > 10000) {
    return "Chunk size must be between 1 and 10000.";
  }
  if (!Number.isInteger(overlap) || overlap < 0 || overlap >= size) {
    return "Overlap must be between 0 and chunk size - 1.";
  }
  return null;
}

function formatUnitHint(preset: StrategyPreset): string {
  if (!preset.supports_unit) {
    return "Indexes individual sentences; window size is measured in sentences.";
  }
  const chars = preset.defaults.chars;
  const tokens = preset.defaults.tokens;
  if (preset.id === "parent_child") {
    return `Recommended: ${tokens.parent_chunk_size}/${tokens.child_chunk_size} tokens or ${chars.parent_chunk_size}/${chars.child_chunk_size} chars.`;
  }
  if (preset.id === "structure_aware" || preset.id === "semantic") {
    return `Recommended max size: ${tokens.max_chunk_size} tokens or ${chars.max_chunk_size} chars.`;
  }
  return `Recommended: ${tokens.chunk_size} tokens (${tokens.chunk_overlap} overlap) or ${chars.chunk_size} chars (${chars.chunk_overlap} overlap).`;
}

function formatDocumentSummary(document: DocumentRecord): string {
  const params = document.chunking_params ?? {};
  if (document.chunking_strategy === "sentence_window") {
    return `${document.chunk_count} chunks · sentence_window · window ±${params.window_size ?? 2} sentences`;
  }
  if (document.chunking_strategy === "parent_child") {
    return `${document.chunk_count} chunks · parent_child · parent ${params.parent_chunk_size ?? "-"} / child ${params.child_chunk_size ?? document.chunk_size} ${document.chunk_unit}`;
  }
  if (document.chunking_strategy === "semantic") {
    return `${document.chunk_count} chunks · semantic · max ${params.max_chunk_size ?? document.chunk_size} ${document.chunk_unit} · threshold ${params.similarity_threshold ?? 0.75}`;
  }
  if (document.chunking_strategy === "structure_aware") {
    return `${document.chunk_count} chunks · structure_aware · max ${params.max_chunk_size ?? document.chunk_size} ${document.chunk_unit}${params.preserve_tables === false ? " · split tables" : " · preserve tables"}`;
  }
  if (document.chunking_strategy === "contextual") {
    return `${document.chunk_count} chunks · contextual (${params.context_prompt_mode ?? "summary"}) · ${document.chunk_size} ${document.chunk_unit}`;
  }
  return `${document.chunk_count} chunks · ${document.chunking_strategy} · ${document.chunk_size} ${document.chunk_unit} (${document.chunk_overlap} overlap)`;
}

function App() {
  const [strategies, setStrategies] = useState<StrategyPreset[]>(FALLBACK_STRATEGIES);
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [loadError, setLoadError] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [rechunkingId, setRechunkingId] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [chunking, setChunking] = useState<ChunkingStrategy>("fixed");
  const [chunkUnit, setChunkUnit] = useState<ChunkUnit>("chars");
  const [paramValues, setParamValues] = useState<Record<string, ParamValue>>({
    ...FALLBACK_STRATEGIES[0].defaults.chars,
  });
  const [retrieval, setRetrieval] = useState<
    "bm25" | "dense" | "hybrid" | "rerank" | "agentic" | "graph"
  >("bm25");
  const [topK, setTopK] = useState(5);
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);

  const selectedPreset = useMemo(
    () =>
      strategies.find((item) => item.id === chunking) ??
      FALLBACK_STRATEGIES[0],
    [strategies, chunking],
  );

  const validationError = useMemo(
    () => validateStrategyParams(selectedPreset, paramValues),
    [selectedPreset, paramValues],
  );

  const refresh = useCallback(async () => {
    try {
      const [documentList, runtime, strategyList] = await Promise.all([
        api.documents(),
        api.health(),
        api.chunkingStrategies().catch(() => FALLBACK_STRATEGIES),
      ]);
      setDocuments(documentList);
      setHealth(runtime);
      if (strategyList.length > 0) {
        setStrategies(strategyList);
      }
      setLoadError("");
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : "Could not load the app.");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  function handleStrategyChange(nextStrategy: ChunkingStrategy) {
    const preset =
      strategies.find((item) => item.id === nextStrategy) ??
      FALLBACK_STRATEGIES.find((item) => item.id === nextStrategy) ??
      selectedPreset;
    setChunking(nextStrategy);
    setParamValues({ ...preset.defaults[chunkUnit] });
  }

  function handleUnitChange(nextUnit: ChunkUnit) {
    if (nextUnit === chunkUnit) return;
    setChunkUnit(nextUnit);
    const nextDefaults = selectedPreset.defaults[nextUnit];
    setParamValues((current) => {
      const updated: Record<string, ParamValue> = { ...nextDefaults };
      for (const field of selectedPreset.fields) {
        if (!field.unit_aware && field.name in current) {
          updated[field.name] = current[field.name];
        }
      }
      return updated;
    });
  }

  function updateFieldValue(name: string, value: ParamValue) {
    setParamValues((current) => ({ ...current, [name]: value }));
  }

  async function uploadDocument(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || validationError) return;
    const formElement = event.currentTarget;
    setUploading(true);
    setLoadError("");
    const form = new FormData();
    form.set("file", file);
    form.set("chunking_strategy", chunking);
    form.set("chunk_unit", chunkUnit);
    for (const field of selectedPreset.fields) {
      const value = paramValues[field.name];
      if (value !== undefined) {
        form.set(field.name, String(value));
      }
    }
    try {
      await api.upload(form);
      setFile(null);
      formElement.reset();
      await refresh();
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : "Document upload failed.");
    } finally {
      setUploading(false);
    }
  }

  async function rechunkDocument(document: DocumentRecord) {
    if (validationError || rechunkingId) return;
    setRechunkingId(document.id);
    setLoadError("");
    const payload: RechunkPayload = {
      chunking_strategy: chunking,
      chunk_unit: chunkUnit,
    };
    for (const field of selectedPreset.fields) {
      const value = paramValues[field.name];
      if (value !== undefined) {
        payload[field.name] = value;
      }
    }
    try {
      await api.rechunk(document.id, payload);
      await refresh();
    } catch (error) {
      setLoadError(
        error instanceof Error ? error.message : "Document re-chunking failed.",
      );
    } finally {
      setRechunkingId(null);
    }
  }

  async function removeDocument(document: DocumentRecord) {
    if (!window.confirm(`Remove "${document.name}" and its indexed chunks?`)) return;
    try {
      await api.remove(document.id);
      await refresh();
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : "Document removal failed.");
    }
  }

  async function sendQuery(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = query.trim();
    if (!question || busy) return;
    setMessages((current) => [...current, { role: "user", text: question }]);
    setQuery("");
    setBusy(true);
    try {
      const response = await api.chat({
        query: question,
        retrieval_strategy: retrieval,
        top_k: topK,
      });
      setMessages((current) => [
        ...current,
        { role: "assistant", text: response.answer, response },
      ]);
    } catch (error) {
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          text: error instanceof Error ? error.message : "The request failed.",
        },
      ]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-5">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center rounded-xl bg-indigo-600 text-lg font-bold text-white">
              E
            </div>
            <div>
              <p className="text-sm font-bold tracking-wide">ENGINEERING RAG</p>
              <p className="text-xs text-slate-500">Research workspace · Phase 2</p>
            </div>
          </div>
          <div
            className={`flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-semibold ${
              health?.ollama.available
                ? "bg-emerald-50 text-emerald-700"
                : "bg-amber-50 text-amber-800"
            }`}
            title={health?.ollama.error ?? "Ollama is available"}
          >
            <span className="h-2 w-2 rounded-full bg-current" />
            Ollama {health?.ollama.available ? "connected" : "not connected"}
          </div>
        </div>
      </header>

      <div className="mx-auto grid max-w-7xl gap-6 px-6 py-8 lg:grid-cols-[350px_minmax(0,1fr)]">
        <aside className="space-y-6">
          <section className="panel">
            <div className="mb-5">
              <p className="eyebrow">KNOWLEDGE BASE</p>
              <h1 className="mt-1 text-xl font-bold">Documents</h1>
              <p className="mt-1 text-sm text-slate-500">
                Upload manuals and specifications to index them locally.
              </p>
            </div>
            <form className="space-y-4" onSubmit={uploadDocument}>
              <label className="field-label">
                Document file
                <input
                  className="file-input"
                  type="file"
                  accept=".pdf,.docx,.txt"
                  required
                  onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                />
              </label>

              <label className="field-label">
                Chunking strategy
                <select
                  className="control"
                  value={chunking}
                  onChange={(event) =>
                    handleStrategyChange(event.target.value as ChunkingStrategy)
                  }
                >
                  {strategies.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.label}
                    </option>
                  ))}
                </select>
                <span className="text-[11px] font-normal leading-snug text-slate-500">
                  {selectedPreset.description}
                </span>
              </label>

              {selectedPreset.requires_ollama &&
                !(
                  chunking === "contextual" &&
                  paramValues.context_prompt_mode === "off"
                ) &&
                health &&
                !health.ollama.available && (
                  <p className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                    This strategy requires a running Ollama service.
                  </p>
                )}

              {selectedPreset.supports_unit && (
                <div className="field-label">
                  <span>Chunk unit</span>
                  <div
                    className="grid grid-cols-2 gap-1 rounded-lg border border-slate-200 bg-slate-100 p-1"
                    role="group"
                    aria-label="Chunk unit"
                  >
                    {(["chars", "tokens"] as const).map((unit) => (
                      <button
                        key={unit}
                        type="button"
                        className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                          chunkUnit === unit
                            ? "bg-white text-indigo-700 shadow-sm"
                            : "text-slate-600 hover:text-slate-900"
                        }`}
                        onClick={() => handleUnitChange(unit)}
                      >
                        {unit === "chars" ? "Characters" : "Tokens"}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="space-y-3">
                {selectedPreset.fields.map((field) => {
                  const value =
                    paramValues[field.name] ??
                    selectedPreset.defaults[chunkUnit][field.name];
                  const labelText = field.unit_aware
                    ? `${field.label} (${chunkUnit})`
                    : field.label;

                  if (field.type === "boolean") {
                    return (
                      <label
                        key={field.name}
                        className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700"
                      >
                        <span>{labelText}</span>
                        <input
                          type="checkbox"
                          className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                          checked={Boolean(value)}
                          onChange={(event) =>
                            updateFieldValue(field.name, event.target.checked)
                          }
                        />
                      </label>
                    );
                  }

                  if (field.type === "select") {
                    return (
                      <label key={field.name} className="field-label">
                        {labelText}
                        <select
                          className="control"
                          value={String(value ?? "")}
                          onChange={(event) =>
                            updateFieldValue(field.name, event.target.value)
                          }
                        >
                          {(field.options ?? []).map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </label>
                    );
                  }

                  return (
                    <label key={field.name} className="field-label">
                      {labelText}
                      <input
                        className="control"
                        type="number"
                        min={field.min}
                        max={field.max}
                        step={field.step ?? 1}
                        value={Number(value ?? 0)}
                        onChange={(event) =>
                          updateFieldValue(field.name, Number(event.target.value))
                        }
                      />
                    </label>
                  );
                })}
              </div>

              <p className="text-[11px] leading-snug text-slate-400">
                {formatUnitHint(selectedPreset)}
              </p>

              {validationError && (
                <p className="text-xs text-rose-700">{validationError}</p>
              )}

              <button
                className="primary-button w-full"
                type="submit"
                disabled={!file || uploading || Boolean(validationError)}
              >
                {uploading ? "Processing document..." : "Upload and index"}
              </button>
            </form>
          </section>

          <section className="panel">
            <div className="mb-4 flex items-end justify-between">
              <div>
                <p className="eyebrow">INDEX</p>
                <h2 className="mt-1 text-lg font-bold">Your library</h2>
              </div>
              <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-600">
                {documents.length} files
              </span>
            </div>
            {documents.length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-300 px-4 py-6 text-center text-sm text-slate-500">
                No documents yet. Upload a PDF, DOCX, or TXT file to begin.
              </div>
            ) : (
              <ul className="space-y-3">
                {documents.map((document) => (
                  <li
                    className="rounded-lg border border-slate-200 p-3"
                    key={document.id}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <p className="break-all text-sm font-semibold">{document.name}</p>
                      <div className="flex shrink-0 items-center gap-2">
                        <button
                          className="text-xs font-medium text-indigo-700 hover:text-indigo-900 disabled:opacity-50"
                          type="button"
                          title="Re-chunk using the selected chunking configuration"
                          disabled={
                            Boolean(validationError) || rechunkingId === document.id
                          }
                          onClick={() => void rechunkDocument(document)}
                        >
                          {rechunkingId === document.id ? "Re-chunking..." : "Re-chunk"}
                        </button>
                        <button
                          className="text-xs font-medium text-rose-700 hover:text-rose-900"
                          type="button"
                          onClick={() => void removeDocument(document)}
                        >
                          Remove
                        </button>
                      </div>
                    </div>
                    <p className="mt-2 text-xs text-slate-500">
                      {formatDocumentSummary(document)}
                    </p>
                    {document.metadata.ocr_warning && (
                      <p className="mt-2 text-xs text-amber-800">
                        {document.metadata.ocr_warning}
                      </p>
                    )}
                    {document.metadata.title && (
                      <p className="mt-1 truncate text-xs text-slate-500">
                        {document.metadata.title}
                      </p>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </section>
          {health && (
            <section className="panel text-xs text-slate-600">
              <p className="eyebrow">LOCAL MODELS</p>
              <p className="mt-2">
                Embeddings:{" "}
                <span className="font-semibold">{health.configured_models.embedding}</span>
              </p>
              <p className="mt-1">
                Generation:{" "}
                <span className="font-semibold">{health.configured_models.generation}</span>
              </p>
              {!health.ollama.available && (
                <p className="mt-3 leading-relaxed text-amber-800">
                  Start Ollama and pull both models to enable dense retrieval and
                  answer generation.
                </p>
              )}
            </section>
          )}
        </aside>

        <section className="panel flex min-h-[720px] flex-col">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 pb-5">
            <div>
              <p className="eyebrow">DOCUMENT ASSISTANT</p>
              <h2 className="mt-1 text-xl font-bold">Engineering chat</h2>
              <p className="mt-1 text-sm text-slate-500">
                Answers are generated from retrieved document evidence.
              </p>
            </div>
            <div className="flex gap-2">
              <label className="field-label min-w-36">
                Retrieval
                <select
                  className="control"
                  value={retrieval}
                  onChange={(event) =>
                    setRetrieval(
                      event.target.value as
                        | "bm25"
                        | "dense"
                        | "hybrid"
                        | "rerank"
                        | "agentic"
                        | "graph",
                    )
                  }
                >
                  <option value="bm25">BM25</option>
                  <option value="dense">Dense · Ollama</option>
                  <option value="hybrid">Hybrid · RRF</option>
                  <option value="rerank">Hybrid + reranking</option>
                  <option value="agentic">Agentic router</option>
                  <option value="graph">Graph entities</option>
                </select>
              </label>
              <label className="field-label w-24">
                Top K
                <input
                  className="control"
                  type="number"
                  min={1}
                  max={20}
                  value={topK}
                  onChange={(event) => setTopK(Number(event.target.value))}
                />
              </label>
            </div>
          </div>

          {loadError && (
            <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
              {loadError}
            </div>
          )}

          <div className="flex-1 space-y-5 overflow-y-auto py-6">
            {messages.length === 0 ? (
              <div className="grid h-full min-h-72 place-items-center text-center">
                <div className="max-w-sm">
                  <div className="mx-auto grid h-12 w-12 place-items-center rounded-2xl bg-indigo-50 text-xl text-indigo-700">
                    +
                  </div>
                  <h3 className="mt-4 font-semibold">Ask your documents</h3>
                  <p className="mt-2 text-sm leading-relaxed text-slate-500">
                    Try a specification question, such as “What is the maximum
                    operating pressure?” Sources and page references appear with
                    every answer.
                  </p>
                </div>
              </div>
            ) : (
              messages.map((message, index) => (
                <article
                  className={
                    message.role === "user" ? "ml-auto max-w-[85%]" : "mr-auto max-w-[95%]"
                  }
                  key={`${message.role}-${index}`}
                >
                  <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-400">
                    {message.role === "user" ? "You" : "Engineering RAG"}
                  </p>
                  <div
                    className={
                      message.role === "user"
                        ? "whitespace-pre-wrap rounded-2xl rounded-tr-sm bg-indigo-600 px-4 py-3 text-sm leading-relaxed text-white"
                        : "whitespace-pre-wrap rounded-2xl rounded-tl-sm bg-slate-100 px-4 py-3 text-sm leading-relaxed text-slate-800"
                    }
                  >
                    {message.text}
                  </div>
                  {message.response && (
                    <div className="mt-3 space-y-3">
                      <div className="flex flex-wrap gap-2 text-xs text-slate-500">
                        <span className="rounded bg-slate-100 px-2 py-1">
                          Retrieve {message.response.timings_ms.retrieval} ms
                        </span>
                        <span className="rounded bg-slate-100 px-2 py-1">
                          Generate {message.response.timings_ms.generation} ms
                        </span>
                        <span className="rounded bg-slate-100 px-2 py-1">
                          {message.response.retrieval_strategy.toUpperCase()}
                        </span>
                        {message.response.agent_trace.length > 0 && (
                          <span className="rounded bg-violet-50 px-2 py-1 text-violet-700">
                            Agent: {message.response.agent_trace.join(" → ")}
                          </span>
                        )}
                      </div>
                      {message.response.sources.map((source) => (
                        <details
                          className="rounded-xl border border-slate-200 bg-white"
                          key={source.chunk_id}
                        >
                          <summary className="cursor-pointer px-3 py-2 text-xs font-semibold text-indigo-800">
                            [{source.source_id}] {source.document_name}
                            {source.page_number ? ` · page ${source.page_number}` : ""}
                            {source.section_heading ? ` · ${source.section_heading}` : ""}
                          </summary>
                          <div className="space-y-2 border-t border-slate-100 px-3 py-3 text-xs leading-relaxed text-slate-600">
                            <p className="whitespace-pre-wrap">{source.content}</p>
                            {source.matched_content && (
                              <p className="rounded bg-slate-50 px-2 py-1.5 text-[11px] text-slate-500">
                                Matched span: {source.matched_content}
                              </p>
                            )}
                          </div>
                        </details>
                      ))}
                    </div>
                  )}
                </article>
              ))
            )}
            {busy && (
              <p className="text-sm text-slate-500" role="status">
                Retrieving evidence and generating an answer...
              </p>
            )}
          </div>

          <form className="border-t border-slate-100 pt-5" onSubmit={sendQuery}>
            <label className="sr-only" htmlFor="question">
              Ask an engineering question
            </label>
            <div className="flex items-end gap-3">
              <textarea
                className="min-h-12 flex-1 resize-y rounded-xl border border-slate-300 px-4 py-3 text-sm outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100"
                id="question"
                placeholder="Ask a question about your engineering documents..."
                rows={2}
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                disabled={busy || documents.length === 0}
              />
              <button
                className="primary-button h-12"
                type="submit"
                disabled={busy || !query.trim() || documents.length === 0}
              >
                Send
              </button>
            </div>
            <p className="mt-2 text-xs text-slate-400">
              Verify critical engineering values against the cited source.
            </p>
          </form>
        </section>
      </div>
    </main>
  );
}

export default App;
