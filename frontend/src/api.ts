const API_URL = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? "http://localhost:8000" : "");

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
export type RetrievalStrategy =
  | "bm25"
  | "dense"
  | "sparse"
  | "hybrid"
  | "dense_sparse"
  | "rerank"
  | "mmr"
  | "self_query"
  | "multi_vector"
  | "ensemble"
  | "iterative"
  | "agentic"
  | "graph";

export type RerankerOption = "none" | "lexical" | "cross_encoder" | "llm";
export type CompressorOption = "none" | "extractive" | "summarize";
export type OrderingOption = "descending" | "lost_in_middle";
export type PromptTemplateId =
  | "strict_grounded"
  | "citations_with_quotes"
  | "structured_json";
export type FaithfulnessVerifierId = "none" | "hhem" | "llm_judge";

export interface PromptTemplateInfo {
  id: PromptTemplateId;
  label: string;
  description: string;
  is_default: boolean;
}

export interface FaithfulnessVerifierInfo {
  id: FaithfulnessVerifierId;
  label: string;
  description: string;
  requires_ollama: boolean;
  supports_threshold: boolean;
  model_id?: string;
  is_default: boolean;
}

export interface GenerationOptionsResponse {
  prompt_templates: PromptTemplateInfo[];
  generation_models: string[];
  default_generation_model: string;
  parameters: {
    temperature: { min: number; max: number; step: number; default: number };
    context_window_tokens: { min: number; max: number; step: number; default: number };
    faithfulness_threshold: { min: number; max: number; step: number; default: number };
  };
  faithfulness_verifiers: FaithfulnessVerifierInfo[];
}

export interface RetrievalStrategyInfo {
  id: RetrievalStrategy;
  label: string;
  description: string;
  requires_embeddings: boolean;
  requires_ollama: boolean;
  parameters: string[];
  defaults: Record<string, unknown>;
}

export interface PostRetrievalOptionItem {
  id: string;
  label: string;
  description: string;
  requires_ollama?: boolean;
  default_model?: string;
  models?: string[];
}

export interface RetrievalOptionsResponse {
  retrieval_strategies: RetrievalStrategyInfo[];
  post_retrieval: {
    rerankers: PostRetrievalOptionItem[];
    compressors: PostRetrievalOptionItem[];
    orderings: PostRetrievalOptionItem[];
    defaults: {
      reranker: RerankerOption;
      rerank_model: string;
      compressor: CompressorOption;
      max_context_tokens: number;
      deduplicate: boolean;
      ordering: OrderingOption;
    };
  };
}

export interface EmbeddingModelInfo {
  id: string;
  label: string;
  provider: string;
  embedding_type: "dense" | "matryoshka" | "sparse" | "multi_vector" | "multimodal";
  default_dimensions: number | null;
  supports_matryoshka: boolean;
  allowed_dimensions: number[] | null;
  is_default: boolean;
  description: string;
}

export interface IndexTuningField {
  name: string;
  label: string;
  type: "integer";
  min: number;
  max: number;
  default: number;
}

export interface FaissIndexTypeInfo {
  id: "flat" | "hnsw" | "ivf" | "pq";
  label: string;
  description: string;
  parameters: string[];
  defaults: Record<string, number>;
  fields: IndexTuningField[];
}

export interface VectorBackendInfo {
  id: string;
  label: string;
  description: string;
  is_default: boolean;
  supports_metadata_filtering: boolean;
  filter_fields: string[];
  default_index_type: string | null;
  index_types: FaissIndexTypeInfo[];
}

export interface MetadataFilters {
  doc_ids?: string[] | null;
  file_names?: string[] | null;
  section?: string | null;
  page_range?: [number, number] | null;
}

export interface QueryTransformInfo {
  id: string;
  label: string;
  description: string;
  requires_ollama: boolean;
  supports_bm25: boolean;
  is_default: boolean;
  parameters: string[];
  defaults: Record<string, number>;
  fields: IndexTuningField[];
}

export interface QueryTransformTrace {
  original_query: string;
  strategy: string;
  queries: string[];
  routed_mode: string | null;
  metadata: Record<string, unknown>;
}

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

export interface SourceItem {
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
  before_rank?: number;
  after_rank?: number;
  before_score?: number;
}

export interface IndexResponseInfo {
  backend: string;
  index_type: string | null;
  params: Record<string, number>;
  supports_metadata_filtering: boolean;
  filters: MetadataFilters | null;
}

export interface PostRetrievalResponseInfo {
  reranker: string;
  rerank_model: string | null;
  compressor: string;
  max_context_tokens: number;
  deduplicate: boolean;
  ordering: string;
}

export interface StructuredKeyValue {
  label: string;
  value: string;
  unit?: string | null;
  citation?: string | null;
}

export interface StructuredGenerationPayload {
  answer: string;
  key_values: StructuredKeyValue[];
  citations: string[];
  gaps: string[];
}

export interface GenerationQuote {
  source_id: string;
  quote: string;
  verified_verbatim: string;
}

export interface GenerationResponseInfo {
  prompt_template: PromptTemplateId;
  generation_model: string;
  temperature: number;
  context_window_tokens: number;
  structured_data?: StructuredGenerationPayload | null;
  quotes?: GenerationQuote[];
  truncated_context?: boolean;
}

export interface VerificationSentenceScore {
  sentence: string;
  score: number;
  supported: boolean;
}

export interface VerificationResponseInfo {
  faithfulness_score: number | null;
  is_grounded: boolean | null;
  verifier_used: FaithfulnessVerifierId;
  faithfulness_threshold?: number | null;
  flagged_claims: string[];
  sentence_scores?: VerificationSentenceScore[];
  warning?: string | null;
  verification_latency_ms: number;
}

export interface RetrieveResponse {
  retrieval_strategy: RetrievalStrategy;
  requested_retrieval_strategy?: RetrievalStrategy;
  models: {
    embedding: string | null;
    embedding_type?: string | null;
    target_dimensions?: number | null;
    sparse_embedding?: string | null;
  };
  index?: IndexResponseInfo;
  query_transform?: QueryTransformTrace;
  post_retrieval?: PostRetrievalResponseInfo;
  agent_trace: string[];
  sources: SourceItem[];
  timings_ms: {
    query_transform?: number;
    retrieval: number;
    index_lookup?: number;
    rerank?: number;
    compression?: number;
  };
}

export interface ChatResponse {
  answer: string;
  retrieval_strategy: RetrievalStrategy;
  requested_retrieval_strategy?: RetrievalStrategy;
  models: {
    embedding: string | null;
    embedding_type?: string | null;
    target_dimensions?: number | null;
    sparse_embedding?: string | null;
    generation: string;
  };
  index?: IndexResponseInfo;
  query_transform?: QueryTransformTrace;
  post_retrieval?: PostRetrievalResponseInfo;
  generation?: GenerationResponseInfo;
  verification?: VerificationResponseInfo;
  agent_trace: string[];
  sources: SourceItem[];
  timings_ms: {
    query_transform?: number;
    retrieval: number;
    index_lookup?: number;
    rerank?: number;
    compression?: number;
    generation: number;
    verification?: number;
    total: number;
  };
}

export interface RechunkPayload {
  chunking_strategy: ChunkingStrategy;
  chunk_unit: ChunkUnit;
  [key: string]: ParamValue | undefined;
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      const detail=body.detail as unknown;
      message=Array.isArray(detail)?detail.map(d=>d.loc.slice(1).join(" · ")+" — "+d.msg).join(" "):String(detail??message);
    } catch {
      // Keep the HTTP status message when the server response is not JSON.
    }
    throw new Error(message);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export interface StoredChunk {
  id: string;
  content: string;
  section_heading: string | null;
  page_number: number | null;
  parent_content: string | null;
}
export interface Coverage {
  model: string;
  target_dimensions: number;
  total: number;
}

export const api = {
  chunks: (id: string) => request<StoredChunk[]>(`/api/documents/${encodeURIComponent(id)}/chunks`),
  coverage: (id: string) => request<Coverage[]>(`/api/documents/${encodeURIComponent(id)}/coverage`),
  health: () => request<Health>("/api/health"),
  chunkingStrategies: () => request<StrategyPreset[]>("/api/chunking/strategies"),
  embeddingModels: () => request<EmbeddingModelInfo[]>("/api/embeddings/models"),
  indexBackends: () => request<VectorBackendInfo[]>("/api/indexes/backends"),
  queryTransformStrategies: () =>
    request<QueryTransformInfo[]>("/api/query-transforms/strategies"),
  retrievalOptions: () => request<RetrievalOptionsResponse>("/api/retrieval/options"),
  generationOptions: () => request<GenerationOptionsResponse>("/api/generation/options"),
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
  retrieve: (payload: {
    query: string;
    retrieval_strategy: RetrievalStrategy;
    top_k: number;
    embedding_model?: string;
    target_dimensions?: number | null;
    sparse_model?: string | null;
    vector_backend?: string;
    index_type?: string | null;
    index_params?: Record<string, number>;
    filters?: MetadataFilters | null;
    query_transform?: string;
    transform_params?: Record<string, number>;
    retrieval_params?: Record<string, unknown>;
    reranker?: RerankerOption;
    rerank_model?: string;
    compressor?: CompressorOption;
    max_context_tokens?: number;
    deduplicate?: boolean;
    ordering?: OrderingOption;
    prompt_template?: PromptTemplateId;
    generation_model?: string;
    temperature?: number;
    context_window_tokens?: number;
    faithfulness_verifier?: FaithfulnessVerifierId;
    faithfulness_threshold?: number | null;
  }) =>
    request<RetrieveResponse>("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  chat: (payload: {
    query: string;
    retrieval_strategy: RetrievalStrategy;
    top_k: number;
    embedding_model?: string;
    target_dimensions?: number | null;
    sparse_model?: string | null;
    vector_backend?: string;
    index_type?: string | null;
    index_params?: Record<string, number>;
    filters?: MetadataFilters | null;
    query_transform?: string;
    transform_params?: Record<string, number>;
    retrieval_params?: Record<string, unknown>;
    reranker?: RerankerOption;
    rerank_model?: string;
    compressor?: CompressorOption;
    max_context_tokens?: number;
    deduplicate?: boolean;
    ordering?: OrderingOption;
    prompt_template?: PromptTemplateId;
    generation_model?: string;
    temperature?: number;
    context_window_tokens?: number;
    faithfulness_verifier?: FaithfulnessVerifierId;
    faithfulness_threshold?: number | null;
  }) =>
    request<ChatResponse>("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
