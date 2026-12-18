const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export type ChunkingStrategy =
  | "fixed"
  | "recursive"
  | "sentence"
  | "structure_aware"
  | "sliding_window"
  | "semantic"
  | "parent_child"
  | "sentence_window"
  | "contextual";

export type ChunkUnit = "chars" | "tokens";
export type ParamValue = number | boolean | string;

export interface StrategyFieldSchema {
  name: string;
  label: string;
  type: "integer" | "number" | "boolean" | "select";
  min?: number;
  max?: number;
  step?: number;
  unit_aware: boolean;
  options?: { value: string; label: string }[];
}

export interface StrategyPreset {
  id: ChunkingStrategy;
  label: string;
  description: string;
  requires_ollama: boolean;
  supports_unit: boolean;
  parameters: string[];
  defaults: {
    chars: Record<string, ParamValue>;
    tokens: Record<string, ParamValue>;
  };
  fields: StrategyFieldSchema[];
}

export interface DocumentRecord {
  id: string;
  name: string;
  created_at: string;
  metadata: Record<string, string>;
  segment_count: number;
  chunk_count: number;
  chunking_strategy: ChunkingStrategy;
  chunk_unit: ChunkUnit;
  chunk_size: number;
  chunk_overlap: number;
  chunking_params?: Record<string, ParamValue>;
}

export interface Health {
  status: string;
  ollama: {
    available: boolean;
    models: string[];
    error: string | null;
  };
  configured_models: {
    embedding: string;
    generation: string;
  };
}

export interface ChatResponse {
  answer: string;
  retrieval_strategy: "bm25" | "dense" | "hybrid" | "rerank" | "agentic" | "graph";
  models: { embedding: string | null; generation: string };
  agent_trace: string[];
  sources: {
    source_id: string;
    chunk_id: string;
    document_id: string;
    document_name: string;
    page_number: number | null;
    section_heading: string | null;
    source_location: string;
    content: string;
    parent_id?: string | null;
    raw_content?: string | null;
    matched_content?: string | null;
    score: number;
  }[];
  timings_ms: { retrieval: number; generation: number; total: number };
}

export interface RechunkPayload {
  chunking_strategy: ChunkingStrategy;
  chunk_unit: ChunkUnit;
  [key: string]: ParamValue | undefined;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      message = body.detail ?? message;
    } catch {
      // Keep the HTTP status message when the server response is not JSON.
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Health>("/api/health"),
  chunkingStrategies: () => request<StrategyPreset[]>("/api/chunking/strategies"),
  documents: () => request<DocumentRecord[]>("/api/documents"),
  upload: (form: FormData) =>
    request<{ document: DocumentRecord }>("/api/documents", {
      method: "POST",
      body: form,
    }),
  rechunk: (id: string, payload: RechunkPayload) =>
    request<{ document: DocumentRecord }>(
      `/api/documents/${encodeURIComponent(id)}/rechunk`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),
  remove: (id: string) =>
    request<void>(`/api/documents/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  chat: (payload: {
    query: string;
    retrieval_strategy: "bm25" | "dense" | "hybrid" | "rerank" | "agentic" | "graph";
    top_k: number;
  }) =>
    request<ChatResponse>("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
