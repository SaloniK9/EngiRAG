import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  api,
  ChatResponse,
  ChunkingStrategy,
  ChunkUnit,
  CompressorOption,
  DocumentRecord,
  EmbeddingModelInfo,
  FaithfulnessVerifierId,
  GenerationOptionsResponse,
  Health,
  MetadataFilters,
  OrderingOption,
  ParamValue,
  PromptTemplateId,
  QueryTransformInfo,
  RechunkPayload,
  RerankerOption,
  RetrieveResponse,
  RetrievalOptionsResponse,
  RetrievalStrategy,
  StrategyPreset,
  VectorBackendInfo,
} from "./api";

type Message = {
  role: "user" | "assistant";
  text: string;
  response?: ChatResponse;
};

type ComparePreset = {
  key: string;
  label: string;
  embeddingModel: string;
  targetDimensions: number | null;
  retrievalStrategy: RetrievalStrategy;
  embeddingType: string;
};

type CompareResult = {
  preset: ComparePreset;
  status: "ok" | "error";
  response?: RetrieveResponse;
  error?: string;
};

const FALLBACK_RETRIEVAL_OPTIONS: RetrievalOptionsResponse = {
  retrieval_strategies: [
    {
      id: "bm25",
      label: "BM25",
      description: "Exact keyword & engineering identifier/unit lexical ranking.",
      requires_embeddings: false,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
    {
      id: "dense",
      label: "Dense",
      description: "Vector cosine similarity over the active embedding model and vector store.",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
    {
      id: "sparse",
      label: "Sparse · SPLADE",
      description: "Learned sparse term-weight dot-product scoring (SPLADE).",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
    {
      id: "hybrid",
      label: "Hybrid · BM25 + Embed (RRF)",
      description: "Reciprocal Rank Fusion combining BM25 lexical and vector similarity.",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
    {
      id: "dense_sparse",
      label: "Hybrid · Dense + SPLADE (RRF)",
      description: "Reciprocal Rank Fusion combining dense embeddings with SPLADE sparse vectors.",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
    {
      id: "rerank",
      label: "Hybrid + Reranking",
      description:
        "Retrieves hybrid candidates and reranks with the selected reranker (lexical, cross-encoder, or LLM).",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
    {
      id: "mmr",
      label: "MMR (Diverse Dense)",
      description:
        "Maximal Marginal Relevance balancing query relevance against inter-chunk diversity.",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: ["fetch_k", "lambda_mult"],
      defaults: { fetch_k: 20, lambda_mult: 0.5 },
    },
    {
      id: "self_query",
      label: "Self-Query (Filter + Semantic)",
      description:
        "Uses Ollama to extract metadata filters (file, section, pages) and a clean semantic query.",
      requires_embeddings: true,
      requires_ollama: true,
      parameters: [],
      defaults: {},
    },
    {
      id: "multi_vector",
      label: "Multi-Vector (Summary/QA)",
      description:
        "Searches concise chunk summaries & questions while returning full parent chunk text.",
      requires_embeddings: true,
      requires_ollama: true,
      parameters: [],
      defaults: {},
    },
    {
      id: "ensemble",
      label: "Ensemble (Weighted)",
      description:
        "Weighted normalized score fusion across configurable retrievers (bm25, dense, sparse).",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: ["ensemble_retrievers", "ensemble_weights"],
      defaults: { ensemble_retrievers: ["bm25", "dense"], ensemble_weights: [0.3, 0.7] },
    },
    {
      id: "iterative",
      label: "Iterative (IRCoT)",
      description:
        "Interleaves retrieval with Ollama reasoning steps to issue follow-up queries.",
      requires_embeddings: true,
      requires_ollama: true,
      parameters: ["max_steps"],
      defaults: { max_steps: 2 },
    },
    {
      id: "agentic",
      label: "Agentic Router",
      description:
        "Bounded deterministic router across hybrid, dense, graph, and BM25 retrieval tools.",
      requires_embeddings: true,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
    {
      id: "graph",
      label: "Graph Entities",
      description: "Engineering identifier and numeric-unit entity overlap with BM25 fallback.",
      requires_embeddings: false,
      requires_ollama: false,
      parameters: [],
      defaults: {},
    },
  ],
  post_retrieval: {
    rerankers: [
      { id: "none", label: "None", description: "Keep retriever ranking directly." },
      {
        id: "lexical",
        label: "Lexical (unit-aware)",
        description: "Deterministic lexical coverage boost with strict unit/number priority.",
      },
      {
        id: "cross_encoder",
        label: "Cross-Encoder",
        description: "Neural cross-encoder relevance scoring (e.g., BAAI/bge-reranker-base).",
        default_model: "BAAI/bge-reranker-base",
        models: ["BAAI/bge-reranker-base", "BAAI/bge-reranker-large"],
      },
      {
        id: "llm",
        label: "LLM Reranker (Ollama)",
        description: "Scores candidate relevance via Ollama.",
        requires_ollama: true,
      },
    ],
    compressors: [
      { id: "none", label: "None", description: "Pass full retrieved chunk text." },
      {
        id: "extractive",
        label: "Extractive (sentence filter)",
        description: "Selects top-scoring sentences within max_context_tokens.",
      },
      {
        id: "summarize",
        label: "Summarize (Ollama)",
        description: "Condenses noisy chunks via Ollama while preserving units.",
        requires_ollama: true,
      },
    ],
    orderings: [
      { id: "descending", label: "Descending score", description: "Highest score first." },
      {
        id: "lost_in_middle",
        label: "Lost in the middle",
        description: "Best chunks at start and end of context.",
      },
    ],
    defaults: {
      reranker: "none",
      rerank_model: "BAAI/bge-reranker-base",
      compressor: "none",
      max_context_tokens: 1500,
      deduplicate: false,
      ordering: "descending",
    },
  },
};

const FALLBACK_QUERY_TRANSFORMS: QueryTransformInfo[] = [
  {
    id: "none",
    label: "None (pass-through)",
    description: "Searches the original user query directly without LLM transformation.",
    requires_ollama: false,
    supports_bm25: true,
    is_default: true,
    parameters: [],
    defaults: {},
    fields: [],
  },
  {
    id: "rewrite",
    label: "Query Rewrite",
    description:
      "Clarifies technical phrasing via Ollama while preserving exact model IDs, numbers, and units.",
    requires_ollama: true,
    supports_bm25: true,
    is_default: false,
    parameters: [],
    defaults: {},
    fields: [],
  },
  {
    id: "multi_query",
    label: "Multi-Query (RAG-Fusion)",
    description:
      "Generates multiple query paraphrases and fuses their retrieved rankings with RRF.",
    requires_ollama: true,
    supports_bm25: true,
    is_default: false,
    parameters: ["num_queries"],
    defaults: { num_queries: 3 },
    fields: [
      {
        name: "num_queries",
        label: "Num queries",
        type: "integer",
        min: 2,
        max: 5,
        default: 3,
      },
    ],
  },
  {
    id: "hyde",
    label: "HyDE (Hypothetical Doc)",
    description:
      "Generates a technical hypothetical passage to embed and match against vector indexes.",
    requires_ollama: true,
    supports_bm25: false,
    is_default: false,
    parameters: [],
    defaults: {},
    fields: [],
  },
  {
    id: "step_back",
    label: "Step-Back Prompting",
    description:
      "Adds one broader conceptual question alongside the specific query and fuses both.",
    requires_ollama: true,
    supports_bm25: true,
    is_default: false,
    parameters: [],
    defaults: {},
    fields: [],
  },
  {
    id: "decomposition",
    label: "Query Decomposition",
    description:
      "Splits multi-hop questions into independent sub-questions and merges retrieved evidence.",
    requires_ollama: true,
    supports_bm25: true,
    is_default: false,
    parameters: ["max_sub_queries"],
    defaults: { max_sub_queries: 3 },
    fields: [
      {
        name: "max_sub_queries",
        label: "Max sub-questions",
        type: "integer",
        min: 2,
        max: 4,
        default: 3,
      },
    ],
  },
  {
    id: "routing",
    label: "Query Routing",
    description:
      "Classifies the query and dispatches to bm25, dense, or hybrid retrieval automatically.",
    requires_ollama: true,
    supports_bm25: true,
    is_default: false,
    parameters: [],
    defaults: {},
    fields: [],
  },
];

const FALLBACK_GENERATION_OPTIONS: GenerationOptionsResponse = {
  prompt_templates: [
    {
      id: "strict_grounded",
      label: "Strict Grounded",
      description:
        "Answers strictly from retrieved context, preserving exact numbers/units and stating gaps explicitly.",
      is_default: true,
    },
    {
      id: "citations_with_quotes",
      label: "Citations + Verbatim Quotes",
      description:
        "Includes inline [S#] citations plus a list of verbatim excerpts from retrieved chunks.",
      is_default: false,
    },
    {
      id: "structured_json",
      label: "Structured JSON",
      description:
        "Returns schema-validated JSON containing answer, key_values (value/unit), citations, and gaps.",
      is_default: false,
    },
  ],
  generation_models: ["qwen2.5:7b"],
  default_generation_model: "qwen2.5:7b",
  parameters: {
    temperature: { min: 0, max: 1, step: 0.05, default: 0.1 },
    context_window_tokens: { min: 512, max: 32768, step: 256, default: 4096 },
    faithfulness_threshold: { min: 0, max: 1, step: 0.05, default: 0.5 },
  },
  faithfulness_verifiers: [
    {
      id: "none",
      label: "None (skip check)",
      description: "Skips post-generation verification for lowest latency.",
      requires_ollama: false,
      supports_threshold: false,
      is_default: true,
    },
    {
      id: "hhem",
      label: "HHEM-2.1-Open (Local)",
      description:
        "Local Vectara hallucination evaluation model scoring context-answer consistency (0.0–1.0).",
      requires_ollama: false,
      supports_threshold: true,
      model_id: "vectara/hallucination_evaluation_model",
      is_default: false,
    },
    {
      id: "llm_judge",
      label: "LLM Judge (Ollama)",
      description:
        "Uses Ollama to evaluate claim-by-claim support against retrieved evidence and flag unsupported claims.",
      requires_ollama: true,
      supports_threshold: true,
      is_default: false,
    },
  ],
};

const FALLBACK_VECTOR_BACKENDS: VectorBackendInfo[] = [
  {
    id: "sqlite_exact",
    label: "SQLite Exact Cosine",
    description:
      "Default backward-compatible exact cosine scan over persisted SQLite chunk_embeddings.",
    is_default: true,
    supports_metadata_filtering: true,
    filter_fields: ["doc_ids", "file_names", "section", "page_range"],
    default_index_type: null,
    index_types: [],
  },
  {
    id: "faiss",
    label: "FAISS Local Index",
    description:
      "Disk-persisted FAISS ANN/exact index under RAG_DATA_DIR/indexes/, namespaced per model and dimensions.",
    is_default: false,
    supports_metadata_filtering: true,
    filter_fields: ["doc_ids", "file_names", "section", "page_range"],
    default_index_type: "flat",
    index_types: [
      {
        id: "flat",
        label: "Flat (IndexFlatIP)",
        description: "Exact inner-product scan over L2-normalized vectors (100% recall).",
        parameters: [],
        defaults: {},
        fields: [],
      },
      {
        id: "hnsw",
        label: "HNSW (IndexHNSWFlat)",
        description: "Hierarchical Navigable Small World graph for fast ANN search.",
        parameters: ["M", "efSearch"],
        defaults: { M: 32, efSearch: 64 },
        fields: [
          { name: "M", label: "Graph degree (M)", type: "integer", min: 2, max: 128, default: 32 },
          { name: "efSearch", label: "efSearch", type: "integer", min: 1, max: 2000, default: 64 },
        ],
      },
      {
        id: "ivf",
        label: "IVF (IndexIVFFlat)",
        description: "Inverted file partitioning into nlist clusters, probing nprobe clusters.",
        parameters: ["nlist", "nprobe"],
        defaults: { nlist: 16, nprobe: 4 },
        fields: [
          { name: "nlist", label: "Clusters (nlist)", type: "integer", min: 1, max: 65536, default: 16 },
          { name: "nprobe", label: "Probes (nprobe)", type: "integer", min: 1, max: 65536, default: 4 },
        ],
      },
      {
        id: "pq",
        label: "IVFPQ (IndexIVFPQ)",
        description: "Product-quantized inverted index (falls back to flat on small corpora).",
        parameters: ["nlist", "nprobe", "m_subquantizers"],
        defaults: { nlist: 16, nprobe: 4, m_subquantizers: 8 },
        fields: [
          { name: "nlist", label: "Clusters (nlist)", type: "integer", min: 1, max: 65536, default: 16 },
          { name: "nprobe", label: "Probes (nprobe)", type: "integer", min: 1, max: 65536, default: 4 },
          {
            name: "m_subquantizers",
            label: "Subquantizers (m)",
            type: "integer",
            min: 1,
            max: 256,
            default: 8,
          },
        ],
      },
    ],
  },
  {
    id: "chroma",
    label: "Chroma Embedded Vector DB",
    description:
      "Local-first embedded Chroma vector database persisted under RAG_DATA_DIR/vector_db/ with native metadata filtering.",
    is_default: false,
    supports_metadata_filtering: true,
    filter_fields: ["doc_ids", "file_names", "section", "page_range"],
    default_index_type: null,
    index_types: [],
  },
];

const FALLBACK_EMBEDDING_MODELS: EmbeddingModelInfo[] = [
  {
    id: "ollama:nomic-embed-text",
    label: "Ollama · nomic-embed-text",
    provider: "ollama",
    embedding_type: "matryoshka",
    default_dimensions: 768,
    supports_matryoshka: true,
    allowed_dimensions: [128, 256, 512, 768],
    is_default: true,
    description:
      "Matryoshka dense embeddings (768d default; truncatable to 128/256/512/768d for faster search and smaller storage).",
  },
  {
    id: "ollama:mxbai-embed-large",
    label: "Ollama · mxbai-embed-large",
    provider: "ollama",
    embedding_type: "dense",
    default_dimensions: 1024,
    supports_matryoshka: false,
    allowed_dimensions: null,
    is_default: false,
    description:
      "High-capacity Ollama dense embeddings (1024d; stronger semantic recall at higher compute/storage cost).",
  },
  {
    id: "sentence-transformers/all-MiniLM-L6-v2",
    label: "Local · all-MiniLM-L6-v2",
    provider: "sentence-transformers",
    embedding_type: "dense",
    default_dimensions: 384,
    supports_matryoshka: false,
    allowed_dimensions: null,
    is_default: false,
    description:
      "Lightweight local dense embeddings (384d; fast CPU encoding with lower nuance on complex specs).",
  },
  {
    id: "sentence-transformers/all-mpnet-base-v2",
    label: "Local · all-mpnet-base-v2",
    provider: "sentence-transformers",
    embedding_type: "dense",
    default_dimensions: 768,
    supports_matryoshka: false,
    allowed_dimensions: null,
    is_default: false,
    description:
      "Balanced local dense embeddings (768d; higher accuracy than MiniLM with slower CPU encoding).",
  },
  {
    id: "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    label: "Local · multi-qa-MiniLM-L6-cos-v1",
    provider: "sentence-transformers",
    embedding_type: "dense",
    default_dimensions: 384,
    supports_matryoshka: false,
    allowed_dimensions: null,
    is_default: false,
    description:
      "QA-tuned local dense embeddings (384d; optimized for asymmetric question-to-passage matching).",
  },
  {
    id: "naver/splade-cocondenser-ensembledistil",
    label: "Local · SPLADE (sparse)",
    provider: "transformers",
    embedding_type: "sparse",
    default_dimensions: null,
    supports_matryoshka: false,
    allowed_dimensions: null,
    is_default: false,
    description:
      "Learned sparse term-weight embeddings (SPLADE; combines exact engineering token matching with learned expansion).",
  },
];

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
  const [embeddingModels, setEmbeddingModels] = useState<EmbeddingModelInfo[]>(
    FALLBACK_EMBEDDING_MODELS,
  );
  const [vectorBackends, setVectorBackends] = useState<VectorBackendInfo[]>(
    FALLBACK_VECTOR_BACKENDS,
  );
  const [queryTransforms, setQueryTransforms] = useState<QueryTransformInfo[]>(
    FALLBACK_QUERY_TRANSFORMS,
  );
  const [retrievalOptions, setRetrievalOptions] = useState<RetrievalOptionsResponse>(
    FALLBACK_RETRIEVAL_OPTIONS,
  );
  const [generationOptions, setGenerationOptions] =
    useState<GenerationOptionsResponse>(FALLBACK_GENERATION_OPTIONS);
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
  const [retrieval, setRetrieval] = useState<RetrievalStrategy>("bm25");
  const [embeddingModel, setEmbeddingModel] = useState<string>("ollama:nomic-embed-text");
  const [targetDimensions, setTargetDimensions] = useState<number | null>(null);
  const [vectorBackend, setVectorBackend] = useState<string>("sqlite_exact");
  const [faissIndexType, setFaissIndexType] = useState<"flat" | "hnsw" | "ivf" | "pq">("flat");
  const [indexParams, setIndexParams] = useState<Record<string, number>>({});
  const [queryTransform, setQueryTransform] = useState<string>("none");
  const [transformParams, setTransformParams] = useState<Record<string, number>>({});
  const [mmrFetchK, setMmrFetchK] = useState<number>(20);
  const [mmrLambdaMult, setMmrLambdaMult] = useState<number>(0.5);
  const [ensembleRetrievers, setEnsembleRetrievers] = useState<string[]>(["bm25", "dense"]);
  const [ensembleWeightMap, setEnsembleWeightMap] = useState<Record<string, number>>({
    bm25: 0.3,
    dense: 0.7,
    sparse: 0.5,
  });
  const [iterativeMaxSteps, setIterativeMaxSteps] = useState<number>(2);
  const [reranker, setReranker] = useState<RerankerOption>("none");
  const [rerankModel, setRerankModel] = useState<string>("BAAI/bge-reranker-base");
  const [compressor, setCompressor] = useState<CompressorOption>("none");
  const [maxContextTokens, setMaxContextTokens] = useState<number>(1500);
  const [deduplicate, setDeduplicate] = useState<boolean>(false);
  const [ordering, setOrdering] = useState<OrderingOption>("descending");
  const [promptTemplate, setPromptTemplate] =
    useState<PromptTemplateId>("strict_grounded");
  const [generationModel, setGenerationModel] = useState<string>("qwen2.5:7b");
  const [temperature, setTemperature] = useState<number>(0.1);
  const [contextWindowTokens, setContextWindowTokens] = useState<number>(4096);
  const [faithfulnessVerifier, setFaithfulnessVerifier] =
    useState<FaithfulnessVerifierId>("none");
  const [faithfulnessThreshold, setFaithfulnessThreshold] = useState<number>(0.5);
  const [filterDocId, setFilterDocId] = useState<string>("");
  const [filterSection, setFilterSection] = useState<string>("");
  const [filterPageStart, setFilterPageStart] = useState<string>("");
  const [filterPageEnd, setFilterPageEnd] = useState<string>("");
  const [topK, setTopK] = useState(5);
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [workspaceTab, setWorkspaceTab] = useState<"chat" | "compare">("chat");
  const [compareQuery, setCompareQuery] = useState("");
  const [compareTopK, setCompareTopK] = useState(5);
  const [selectedCompareKeys, setSelectedCompareKeys] = useState<string[]>([
    "ollama:nomic-embed-text::768",
    "ollama:nomic-embed-text::256",
    "sentence-transformers/all-MiniLM-L6-v2::default",
  ]);
  const [comparing, setComparing] = useState(false);
  const [compareResults, setCompareResults] = useState<CompareResult[]>([]);

  const selectedPreset = useMemo(
    () =>
      strategies.find((item) => item.id === chunking) ??
      FALLBACK_STRATEGIES[0],
    [strategies, chunking],
  );

  const selectedEmbeddingInfo = useMemo(
    () =>
      embeddingModels.find((item) => item.id === embeddingModel) ??
      embeddingModels[0] ??
      FALLBACK_EMBEDDING_MODELS[0],
    [embeddingModels, embeddingModel],
  );

  const selectedVectorBackendInfo = useMemo(
    () =>
      vectorBackends.find((item) => item.id === vectorBackend) ??
      vectorBackends[0] ??
      FALLBACK_VECTOR_BACKENDS[0],
    [vectorBackends, vectorBackend],
  );

  const selectedFaissIndexInfo = useMemo(
    () =>
      selectedVectorBackendInfo.index_types.find((item) => item.id === faissIndexType) ??
      selectedVectorBackendInfo.index_types[0] ??
      null,
    [selectedVectorBackendInfo, faissIndexType],
  );

  const selectedQueryTransformInfo = useMemo(
    () =>
      queryTransforms.find((item) => item.id === queryTransform) ??
      queryTransforms[0] ??
      FALLBACK_QUERY_TRANSFORMS[0],
    [queryTransforms, queryTransform],
  );

  const selectedRetrievalInfo = useMemo(
    () =>
      retrievalOptions.retrieval_strategies.find((item) => item.id === retrieval) ??
      FALLBACK_RETRIEVAL_OPTIONS.retrieval_strategies[0],
    [retrievalOptions, retrieval],
  );

  const selectedPromptTemplateInfo = useMemo(
    () =>
      generationOptions.prompt_templates.find((item) => item.id === promptTemplate) ??
      FALLBACK_GENERATION_OPTIONS.prompt_templates[0],
    [generationOptions, promptTemplate],
  );

  const selectedVerifierInfo = useMemo(
    () =>
      generationOptions.faithfulness_verifiers.find(
        (item) => item.id === faithfulnessVerifier,
      ) ?? FALLBACK_GENERATION_OPTIONS.faithfulness_verifiers[0],
    [generationOptions, faithfulnessVerifier],
  );

  const activeFilters = useMemo<MetadataFilters | null>(() => {
    const docIds = filterDocId ? [filterDocId] : null;
    const section = filterSection.trim() ? filterSection.trim() : null;
    let pageRange: [number, number] | null = null;
    const startNum = filterPageStart.trim() ? Number(filterPageStart.trim()) : null;
    const endNum = filterPageEnd.trim() ? Number(filterPageEnd.trim()) : null;
    if (startNum !== null || endNum !== null) {
      const start = startNum ?? 1;
      const end = endNum ?? start;
      if (Number.isInteger(start) && Number.isInteger(end) && start >= 1 && end >= start) {
        pageRange = [start, end];
      }
    }
    if (!docIds && !section && !pageRange) return null;
    return { doc_ids: docIds, section, page_range: pageRange };
  }, [filterDocId, filterSection, filterPageStart, filterPageEnd]);

  const comparePresets = useMemo<ComparePreset[]>(() => {
    const presets: ComparePreset[] = [];
    for (const model of embeddingModels) {
      if (model.supports_matryoshka && Array.isArray(model.allowed_dimensions)) {
        for (const dim of model.allowed_dimensions) {
          presets.push({
            key: `${model.id}::${dim}`,
            label: `${model.label} (${dim}d)`,
            embeddingModel: model.id,
            targetDimensions: dim,
            retrievalStrategy: "dense",
            embeddingType: model.embedding_type,
          });
        }
      } else {
        presets.push({
          key: `${model.id}::default`,
          label: model.default_dimensions
            ? `${model.label} (${model.default_dimensions}d)`
            : model.label,
          embeddingModel: model.id,
          targetDimensions: null,
          retrievalStrategy: model.embedding_type === "sparse" ? "sparse" : "dense",
          embeddingType: model.embedding_type,
        });
      }
    }
    const defaultDense =
      embeddingModels.find((item) => item.is_default) ?? embeddingModels[0];
    const hasSparse = embeddingModels.some((item) => item.embedding_type === "sparse");
    if (defaultDense && hasSparse) {
      presets.push({
        key: `${defaultDense.id}::dense_sparse`,
        label: `${defaultDense.label} + SPLADE (RRF)`,
        embeddingModel: defaultDense.id,
        targetDimensions: null,
        retrievalStrategy: "dense_sparse",
        embeddingType: "dense+sparse",
      });
    }
    return presets;
  }, [embeddingModels]);

  const validationError = useMemo(
    () => validateStrategyParams(selectedPreset, paramValues),
    [selectedPreset, paramValues],
  );

  const refresh = useCallback(async () => {
    try {
      const [
        documentList,
        runtime,
        strategyList,
        modelList,
        backendList,
        transformList,
        retOptions,
        genOptions,
      ] = await Promise.all([
        api.documents(),
        api.health(),
        api.chunkingStrategies().catch(() => FALLBACK_STRATEGIES),
        api.embeddingModels().catch(() => FALLBACK_EMBEDDING_MODELS),
        api.indexBackends().catch(() => FALLBACK_VECTOR_BACKENDS),
        api.queryTransformStrategies().catch(() => FALLBACK_QUERY_TRANSFORMS),
        api.retrievalOptions().catch(() => FALLBACK_RETRIEVAL_OPTIONS),
        api.generationOptions().catch(() => FALLBACK_GENERATION_OPTIONS),
      ]);
      setDocuments(documentList);
      setHealth(runtime);
      if (strategyList.length > 0) {
        setStrategies(strategyList);
      }
      if (modelList.length > 0) {
        setEmbeddingModels(modelList);
      }
      if (backendList.length > 0) {
        setVectorBackends(backendList);
      }
      if (transformList.length > 0) {
        setQueryTransforms(transformList);
      }
      if (retOptions && retOptions.retrieval_strategies?.length > 0) {
        setRetrievalOptions(retOptions);
      }
      if (genOptions && genOptions.prompt_templates?.length > 0) {
        setGenerationOptions(genOptions);
        if (genOptions.default_generation_model) {
          setGenerationModel((current) =>
            current ? current : genOptions.default_generation_model,
          );
        }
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

  function handleRetrievalChange(nextRetrieval: RetrievalStrategy) {
    setRetrieval(nextRetrieval);
    if (nextRetrieval === "rerank" && reranker === "none") {
      setReranker("lexical");
    }
    if (nextRetrieval === "bm25" && queryTransform === "hyde") {
      setQueryTransform("none");
      setTransformParams({});
    }
    if (nextRetrieval === "mmr" && selectedEmbeddingInfo.embedding_type === "sparse") {
      const denseModel =
        embeddingModels.find((m) => m.is_default && m.embedding_type !== "sparse") ??
        embeddingModels.find((m) => m.embedding_type !== "sparse");
      if (denseModel) {
        setEmbeddingModel(denseModel.id);
        setTargetDimensions(null);
      }
    }
    if (nextRetrieval === "sparse") {
      const sparseModel = embeddingModels.find((m) => m.embedding_type === "sparse");
      if (sparseModel) {
        setEmbeddingModel(sparseModel.id);
        setTargetDimensions(null);
      }
      setVectorBackend("sqlite_exact");
      setIndexParams({});
    } else if (
      nextRetrieval === "dense_sparse" &&
      selectedEmbeddingInfo.embedding_type === "sparse"
    ) {
      const denseModel =
        embeddingModels.find((m) => m.is_default && m.embedding_type !== "sparse") ??
        embeddingModels.find((m) => m.embedding_type !== "sparse");
      if (denseModel) {
        setEmbeddingModel(denseModel.id);
        setTargetDimensions(null);
      }
    }
  }

  function handleVectorBackendChange(nextBackend: string) {
    setVectorBackend(nextBackend);
    if (nextBackend !== "faiss") {
      setIndexParams({});
    } else {
      const backendSpec =
        vectorBackends.find((item) => item.id === "faiss") ?? FALLBACK_VECTOR_BACKENDS[1];
      const nextType = (backendSpec.default_index_type ?? "flat") as
        | "flat"
        | "hnsw"
        | "ivf"
        | "pq";
      setFaissIndexType(nextType);
      const typeSpec = backendSpec.index_types.find((item) => item.id === nextType);
      setIndexParams({ ...(typeSpec?.defaults ?? {}) });
    }
  }

  function handleFaissIndexTypeChange(nextType: "flat" | "hnsw" | "ivf" | "pq") {
    setFaissIndexType(nextType);
    const typeSpec = selectedVectorBackendInfo.index_types.find(
      (item) => item.id === nextType,
    );
    setIndexParams({ ...(typeSpec?.defaults ?? {}) });
  }

  function handleQueryTransformChange(nextTransform: string) {
    setQueryTransform(nextTransform);
    const spec = queryTransforms.find((item) => item.id === nextTransform);
    setTransformParams({ ...(spec?.defaults ?? {}) });
  }

  function toggleEnsembleRetriever(name: string) {
    setEnsembleRetrievers((current) => {
      if (current.includes(name)) {
        if (current.length <= 1) return current;
        return current.filter((item) => item !== name);
      }
      return [...current, name];
    });
  }

  function toggleComparePreset(key: string) {
    setSelectedCompareKeys((current) =>
      current.includes(key)
        ? current.filter((item) => item !== key)
        : [...current, key],
    );
  }

  async function runComparison(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const question = compareQuery.trim();
    const chosen = comparePresets.filter((preset) =>
      selectedCompareKeys.includes(preset.key),
    );
    if (!question || chosen.length === 0 || comparing) return;
    setComparing(true);
    setCompareResults([]);
    try {
      const outcomes = await Promise.all(
        chosen.map(async (preset): Promise<CompareResult> => {
          try {
            const response = await api.retrieve({
              query: question,
              retrieval_strategy: preset.retrievalStrategy,
              top_k: compareTopK,
              embedding_model: preset.embeddingModel,
              target_dimensions: preset.targetDimensions,
              ...(preset.embeddingType !== "sparse"
                ? {
                    vector_backend: vectorBackend,
                    ...(vectorBackend === "faiss"
                      ? { index_type: faissIndexType, index_params: indexParams }
                      : {}),
                  }
                : {}),
              ...(activeFilters ? { filters: activeFilters } : {}),
            });
            return { preset, status: "ok", response };
          } catch (error) {
            return {
              preset,
              status: "error",
              error: error instanceof Error ? error.message : "Retrieval failed.",
            };
          }
        }),
      );
      setCompareResults(outcomes);
    } finally {
      setComparing(false);
    }
  }

  function handleEmbeddingModelChange(nextModelId: string) {
    setEmbeddingModel(nextModelId);
    const info = embeddingModels.find((item) => item.id === nextModelId);
    if (!info?.supports_matryoshka) {
      setTargetDimensions(null);
    } else if (
      targetDimensions !== null &&
      info.allowed_dimensions &&
      !info.allowed_dimensions.includes(targetDimensions)
    ) {
      setTargetDimensions(null);
    }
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
      const retrievalParamsPayload: Record<string, unknown> =
        retrieval === "mmr"
          ? { fetch_k: mmrFetchK, lambda_mult: mmrLambdaMult }
          : retrieval === "ensemble"
            ? {
                ensemble_retrievers: ensembleRetrievers,
                ensemble_weights: ensembleRetrievers.map(
                  (name) => ensembleWeightMap[name] ?? 0.5,
                ),
              }
            : retrieval === "iterative"
              ? { max_steps: iterativeMaxSteps }
              : {};

      const response = await api.chat({
        query: question,
        retrieval_strategy: retrieval,
        top_k: topK,
        query_transform: queryTransform,
        ...(selectedQueryTransformInfo.parameters.length > 0
          ? { transform_params: transformParams }
          : {}),
        ...(Object.keys(retrievalParamsPayload).length > 0
          ? { retrieval_params: retrievalParamsPayload }
          : {}),
        reranker,
        ...(reranker === "cross_encoder" ? { rerank_model: rerankModel } : {}),
        compressor,
        max_context_tokens: maxContextTokens,
        deduplicate,
        ordering,
        prompt_template: promptTemplate,
        generation_model: generationModel.trim() || generationOptions.default_generation_model,
        temperature,
        context_window_tokens: contextWindowTokens,
        faithfulness_verifier: faithfulnessVerifier,
        ...(faithfulnessVerifier !== "none"
          ? { faithfulness_threshold: faithfulnessThreshold }
          : {}),
        ...(retrieval !== "bm25" || queryTransform === "routing"
          ? {
              embedding_model: embeddingModel,
              target_dimensions: selectedEmbeddingInfo.supports_matryoshka
                ? targetDimensions
                : null,
              vector_backend:
                selectedEmbeddingInfo.embedding_type === "sparse"
                  ? "sqlite_exact"
                  : vectorBackend,
              ...(selectedEmbeddingInfo.embedding_type !== "sparse" &&
              vectorBackend === "faiss"
                ? { index_type: faissIndexType, index_params: indexParams }
                : {}),
            }
          : {}),
        ...(activeFilters ? { filters: activeFilters } : {}),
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

  const showEmbeddingSelector = retrieval !== "bm25" || queryTransform === "routing";
  const showMatryoshkaDims =
    showEmbeddingSelector &&
    selectedEmbeddingInfo.supports_matryoshka &&
    Array.isArray(selectedEmbeddingInfo.allowed_dimensions);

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
                Active embedding:{" "}
                <span className="font-semibold">
                  {retrieval === "bm25" ? "None (BM25 lexical)" : selectedEmbeddingInfo.id}
                </span>
                {showMatryoshkaDims && targetDimensions
                  ? ` (${targetDimensions}d)`
                  : ""}
              </p>
              <p className="mt-1">
                Generation:{" "}
                <span className="font-semibold">{health.configured_models.generation}</span>
              </p>
              {!health.ollama.available && (
                <p className="mt-3 leading-relaxed text-amber-800">
                  Start Ollama and pull models to enable Ollama embeddings and answer
                  generation.
                </p>
              )}
            </section>
          )}
        </aside>

        <section className="panel flex min-h-[720px] flex-col">
          <div className="space-y-3 border-b border-slate-100 pb-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <p className="eyebrow">DOCUMENT ASSISTANT</p>
                <div className="mt-1 flex flex-wrap items-center gap-3">
                  <h2 className="text-xl font-bold">
                    {workspaceTab === "chat"
                      ? "Engineering chat"
                      : "Embedding comparison"}
                  </h2>
                  <div
                    className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5"
                    role="tablist"
                    aria-label="Workspace mode"
                  >
                    <button
                      type="button"
                      role="tab"
                      aria-selected={workspaceTab === "chat"}
                      className={`rounded-md px-3 py-1 text-xs font-semibold transition ${
                        workspaceTab === "chat"
                          ? "bg-white text-indigo-700 shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                      onClick={() => setWorkspaceTab("chat")}
                    >
                      Chat
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={workspaceTab === "compare"}
                      className={`rounded-md px-3 py-1 text-xs font-semibold transition ${
                        workspaceTab === "compare"
                          ? "bg-white text-indigo-700 shadow-sm"
                          : "text-slate-600 hover:text-slate-900"
                      }`}
                      onClick={() => setWorkspaceTab("compare")}
                    >
                      Compare models
                    </button>
                  </div>
                </div>
                <p className="mt-1 text-sm text-slate-500">
                  {workspaceTab === "chat"
                    ? "Answers are generated from retrieved document evidence."
                    : "Run retrieval side-by-side across embedding models and Matryoshka dimensions."}
                </p>
              </div>
              {workspaceTab === "chat" && (
                <div className="flex flex-wrap gap-2">
                  <label className="field-label min-w-48">
                    Retrieval
                    <select
                      className="control"
                      value={retrieval}
                      onChange={(event) =>
                        handleRetrievalChange(event.target.value as RetrievalStrategy)
                      }
                    >
                      {retrievalOptions.retrieval_strategies.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <span className="text-[11px] font-normal leading-snug text-slate-500">
                      {selectedRetrievalInfo.description}
                    </span>
                  </label>

                  {showEmbeddingSelector && (
                    <label className="field-label min-w-52">
                      Embedding model
                      <select
                        className="control"
                        value={embeddingModel}
                        onChange={(event) => handleEmbeddingModelChange(event.target.value)}
                      >
                        {embeddingModels.map((model) => (
                          <option
                            key={model.id}
                            value={model.id}
                            disabled={
                              retrieval === "dense_sparse" &&
                              model.embedding_type === "sparse"
                            }
                          >
                            {model.label}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}

                  {showMatryoshkaDims && (
                    <label className="field-label w-32">
                      Dimensions
                      <select
                        className="control"
                        value={targetDimensions ?? ""}
                        onChange={(event) =>
                          setTargetDimensions(
                            event.target.value ? Number(event.target.value) : null,
                          )
                        }
                      >
                        <option value="">
                          Default ({selectedEmbeddingInfo.default_dimensions}d)
                        </option>
                        {(selectedEmbeddingInfo.allowed_dimensions ?? []).map((dim) => (
                          <option key={dim} value={dim}>
                            {dim}d
                          </option>
                        ))}
                      </select>
                    </label>
                  )}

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

                  {showEmbeddingSelector &&
                    selectedEmbeddingInfo.embedding_type !== "sparse" && (
                      <label className="field-label min-w-48">
                        Vector store / index
                        <select
                          className="control"
                          value={vectorBackend}
                          onChange={(event) =>
                            handleVectorBackendChange(event.target.value)
                          }
                        >
                          {vectorBackends.map((backend) => (
                            <option key={backend.id} value={backend.id}>
                              {backend.label}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}

                  {showEmbeddingSelector &&
                    selectedEmbeddingInfo.embedding_type !== "sparse" &&
                    vectorBackend === "faiss" && (
                      <label className="field-label min-w-44">
                        FAISS index type
                        <select
                          className="control"
                          value={faissIndexType}
                          onChange={(event) =>
                            handleFaissIndexTypeChange(
                              event.target.value as "flat" | "hnsw" | "ivf" | "pq",
                            )
                          }
                        >
                          {selectedVectorBackendInfo.index_types.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}

                  {showEmbeddingSelector &&
                    selectedEmbeddingInfo.embedding_type !== "sparse" &&
                    vectorBackend === "faiss" &&
                    selectedFaissIndexInfo?.fields.map((field) => (
                      <label key={field.name} className="field-label w-32">
                        {field.label}
                        <input
                          className="control"
                          type="number"
                          min={field.min}
                          max={field.max}
                          value={indexParams[field.name] ?? field.default}
                          onChange={(event) =>
                            setIndexParams((current) => ({
                              ...current,
                              [field.name]: Number(event.target.value),
                            }))
                          }
                        />
                      </label>
                    ))}

                  <label className="field-label min-w-48">
                    Query transform
                    <select
                      className="control"
                      value={queryTransform}
                      onChange={(event) =>
                        handleQueryTransformChange(event.target.value)
                      }
                    >
                      {queryTransforms.map((item) => (
                        <option
                          key={item.id}
                          value={item.id}
                          disabled={retrieval === "bm25" && !item.supports_bm25}
                        >
                          {item.label}
                        </option>
                      ))}
                    </select>
                    <span className="text-[11px] font-normal leading-snug text-slate-500">
                      {selectedQueryTransformInfo.description}
                    </span>
                  </label>

                  {selectedQueryTransformInfo.fields.map((field) => {
                    const currentVal =
                      transformParams[field.name] ?? field.default;
                    return (
                      <label key={field.name} className="field-label w-40">
                        {field.label}: {currentVal}
                        <input
                          className="mt-2 h-2 w-full cursor-pointer accent-indigo-600"
                          type="range"
                          min={field.min}
                          max={field.max}
                          step={1}
                          value={currentVal}
                          onChange={(event) =>
                            setTransformParams((current) => ({
                              ...current,
                              [field.name]: Number(event.target.value),
                            }))
                          }
                        />
                      </label>
                    );
                  })}

                  {retrieval === "mmr" && (
                    <>
                      <label className="field-label w-32">
                        Fetch K
                        <input
                          className="control"
                          type="number"
                          min={1}
                          max={200}
                          value={mmrFetchK}
                          onChange={(event) => setMmrFetchK(Number(event.target.value))}
                        />
                      </label>
                      <label className="field-label w-44">
                        Lambda ({mmrLambdaMult.toFixed(2)})
                        <input
                          className="mt-2 h-2 w-full cursor-pointer accent-indigo-600"
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={mmrLambdaMult}
                          onChange={(event) =>
                            setMmrLambdaMult(Number(event.target.value))
                          }
                        />
                      </label>
                    </>
                  )}

                  {retrieval === "iterative" && (
                    <label className="field-label w-40">
                      Max IRCoT steps: {iterativeMaxSteps}
                      <input
                        className="mt-2 h-2 w-full cursor-pointer accent-indigo-600"
                        type="range"
                        min={1}
                        max={5}
                        step={1}
                        value={iterativeMaxSteps}
                        onChange={(event) =>
                          setIterativeMaxSteps(Number(event.target.value))
                        }
                      />
                    </label>
                  )}
                </div>
              )}
            </div>

            {workspaceTab === "chat" && retrieval === "ensemble" && (
              <div className="flex flex-wrap items-center gap-4 rounded-xl border border-indigo-200 bg-indigo-50/50 p-3 text-xs">
                <span className="font-semibold text-indigo-900">Ensemble weights:</span>
                {(["bm25", "dense", "sparse"] as const).map((name) => {
                  const enabled = ensembleRetrievers.includes(name);
                  const weight = ensembleWeightMap[name] ?? 0.5;
                  return (
                    <div key={name} className="flex items-center gap-2">
                      <label className="flex items-center gap-1.5 font-semibold text-slate-700">
                        <input
                          type="checkbox"
                          className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600"
                          checked={enabled}
                          onChange={() => toggleEnsembleRetriever(name)}
                        />
                        {name.toUpperCase()}
                      </label>
                      {enabled && (
                        <>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            className="w-24 accent-indigo-600"
                            value={weight}
                            onChange={(event) =>
                              setEnsembleWeightMap((current) => ({
                                ...current,
                                [name]: Number(event.target.value),
                              }))
                            }
                          />
                          <span className="w-8 font-mono text-slate-600">
                            {weight.toFixed(2)}
                          </span>
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {workspaceTab === "chat" && (
              <div className="grid gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 sm:grid-cols-2 lg:grid-cols-5">
                <label className="field-label">
                  Post-retrieval reranker
                  <select
                    className="control"
                    value={reranker}
                    onChange={(event) =>
                      setReranker(event.target.value as RerankerOption)
                    }
                  >
                    {retrievalOptions.post_retrieval.rerankers.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.label}
                      </option>
                    ))}
                  </select>
                </label>

                {reranker === "cross_encoder" && (
                  <label className="field-label">
                    Cross-encoder model
                    <select
                      className="control"
                      value={rerankModel}
                      onChange={(event) => setRerankModel(event.target.value)}
                    >
                      <option value="BAAI/bge-reranker-base">BAAI/bge-reranker-base</option>
                      <option value="BAAI/bge-reranker-large">BAAI/bge-reranker-large</option>
                    </select>
                  </label>
                )}

                <label className="field-label">
                  Context compression
                  <select
                    className="control"
                    value={compressor}
                    onChange={(event) =>
                      setCompressor(event.target.value as CompressorOption)
                    }
                  >
                    {retrievalOptions.post_retrieval.compressors.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.label}
                      </option>
                    ))}
                  </select>
                </label>

                {compressor !== "none" && (
                  <label className="field-label">
                    Max context tokens
                    <input
                      className="control"
                      type="number"
                      min={100}
                      max={16000}
                      step={50}
                      value={maxContextTokens}
                      onChange={(event) =>
                        setMaxContextTokens(Number(event.target.value))
                      }
                    />
                  </label>
                )}

                <label className="field-label">
                  Context ordering
                  <select
                    className="control"
                    value={ordering}
                    onChange={(event) =>
                      setOrdering(event.target.value as OrderingOption)
                    }
                  >
                    {retrievalOptions.post_retrieval.orderings.map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.label}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex items-end gap-2 pb-2 text-xs font-semibold text-slate-700">
                  <input
                    type="checkbox"
                    className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                    checked={deduplicate}
                    onChange={(event) => setDeduplicate(event.target.checked)}
                  />
                  Deduplicate chunks
                </label>
              </div>
            )}

            {workspaceTab === "chat" && (
              <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 p-3">
                <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
                  <label className="field-label">
                    Generation template
                    <select
                      className="control"
                      value={promptTemplate}
                      onChange={(event) =>
                        setPromptTemplate(event.target.value as PromptTemplateId)
                      }
                    >
                      {generationOptions.prompt_templates.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="field-label">
                    Generation model
                    <input
                      className="control"
                      list="generation-models-list"
                      type="text"
                      value={generationModel}
                      onChange={(event) => setGenerationModel(event.target.value)}
                      placeholder={generationOptions.default_generation_model}
                    />
                    <datalist id="generation-models-list">
                      {generationOptions.generation_models.map((model) => (
                        <option key={model} value={model} />
                      ))}
                    </datalist>
                  </label>

                  <label className="field-label">
                    Temperature ({temperature.toFixed(2)})
                    <input
                      type="range"
                      min={generationOptions.parameters.temperature.min}
                      max={generationOptions.parameters.temperature.max}
                      step={generationOptions.parameters.temperature.step}
                      value={temperature}
                      onChange={(event) =>
                        setTemperature(Number(event.target.value))
                      }
                      className="mt-2 h-2 w-full accent-indigo-600"
                    />
                  </label>

                  <label className="field-label">
                    Hallucination check
                    <select
                      className="control"
                      value={faithfulnessVerifier}
                      onChange={(event) =>
                        setFaithfulnessVerifier(
                          event.target.value as FaithfulnessVerifierId,
                        )
                      }
                    >
                      {generationOptions.faithfulness_verifiers.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.label}
                        </option>
                      ))}
                    </select>
                  </label>

                  {faithfulnessVerifier !== "none" ? (
                    <label className="field-label">
                      Faithfulness threshold
                      <input
                        className="control"
                        type="number"
                        min={0}
                        max={1}
                        step={0.05}
                        value={faithfulnessThreshold}
                        onChange={(event) =>
                          setFaithfulnessThreshold(Number(event.target.value))
                        }
                      />
                    </label>
                  ) : (
                    <label className="field-label">
                      Context tokens
                      <input
                        className="control"
                        type="number"
                        min={generationOptions.parameters.context_window_tokens.min}
                        max={generationOptions.parameters.context_window_tokens.max}
                        step={generationOptions.parameters.context_window_tokens.step}
                        value={contextWindowTokens}
                        onChange={(event) =>
                          setContextWindowTokens(Number(event.target.value))
                        }
                      />
                    </label>
                  )}
                </div>
                <p className="text-[11px] text-slate-500">
                  <span className="font-semibold text-slate-700">Template:</span>{" "}
                  {selectedPromptTemplateInfo.description}
                  {" · "}
                  <span className="font-semibold text-slate-700">Check:</span>{" "}
                  {selectedVerifierInfo.description}
                </p>
              </div>
            )}

            <div className="grid gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 sm:grid-cols-4">
              <label className="field-label">
                Filter document
                <select
                  className="control"
                  value={filterDocId}
                  onChange={(event) => setFilterDocId(event.target.value)}
                >
                  <option value="">All documents</option>
                  {documents.map((doc) => (
                    <option key={doc.id} value={doc.id}>
                      {doc.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field-label">
                Filter section
                <input
                  className="control"
                  type="text"
                  placeholder="e.g., Operating Conditions"
                  value={filterSection}
                  onChange={(event) => setFilterSection(event.target.value)}
                />
              </label>
              <label className="field-label">
                Page from
                <input
                  className="control"
                  type="number"
                  min={1}
                  placeholder="Min"
                  value={filterPageStart}
                  onChange={(event) => setFilterPageStart(event.target.value)}
                />
              </label>
              <label className="field-label">
                Page to
                <input
                  className="control"
                  type="number"
                  min={1}
                  placeholder="Max"
                  value={filterPageEnd}
                  onChange={(event) => setFilterPageEnd(event.target.value)}
                />
              </label>
            </div>

            {workspaceTab === "chat" && showEmbeddingSelector && (
              <p className="text-xs text-slate-500">
                <span className="mr-2 rounded bg-slate-100 px-1.5 py-0.5 font-semibold uppercase text-slate-700">
                  {selectedEmbeddingInfo.embedding_type}
                </span>
                {selectedEmbeddingInfo.description}
                {retrieval === "dense_sparse"
                  ? " Fused via RRF with naver/splade-cocondenser-ensembledistil."
                  : ""}
                {selectedEmbeddingInfo.embedding_type !== "sparse"
                  ? ` · Index: ${selectedVectorBackendInfo.label}${
                      vectorBackend === "faiss" ? ` (${faissIndexType})` : ""
                    }`
                  : ""}
              </p>
            )}
          </div>

          {loadError && (
            <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
              {loadError}
            </div>
          )}

          {workspaceTab === "compare" ? (
            <div className="flex flex-1 flex-col gap-5 py-6">
              <form className="space-y-4 rounded-xl border border-slate-200 bg-slate-50 p-4" onSubmit={runComparison}>
                <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_110px_auto]">
                  <label className="field-label">
                    Comparison query
                    <input
                      className="control"
                      type="text"
                      placeholder="e.g., What is the VCC2 supply voltage range?"
                      value={compareQuery}
                      onChange={(event) => setCompareQuery(event.target.value)}
                      disabled={comparing || documents.length === 0}
                    />
                  </label>
                  <label className="field-label">
                    Top K
                    <input
                      className="control"
                      type="number"
                      min={1}
                      max={20}
                      value={compareTopK}
                      onChange={(event) => setCompareTopK(Number(event.target.value))}
                    />
                  </label>
                  <div className="flex items-end">
                    <button
                      className="primary-button h-[38px] whitespace-nowrap"
                      type="submit"
                      disabled={
                        comparing ||
                        !compareQuery.trim() ||
                        selectedCompareKeys.length === 0 ||
                        documents.length === 0
                      }
                    >
                      {comparing ? "Running..." : "Compare retrieval"}
                    </button>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-slate-600">
                    Select models &amp; Matryoshka dimensions ({selectedCompareKeys.length} selected)
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {comparePresets.map((preset) => {
                      const active = selectedCompareKeys.includes(preset.key);
                      return (
                        <button
                          key={preset.key}
                          type="button"
                          onClick={() => toggleComparePreset(preset.key)}
                          className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                            active
                              ? "border-indigo-600 bg-indigo-50 text-indigo-700"
                              : "border-slate-200 bg-white text-slate-600 hover:border-slate-300"
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </form>

              {compareResults.length === 0 ? (
                <div className="grid flex-1 min-h-56 place-items-center rounded-xl border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500">
                  {documents.length === 0
                    ? "Upload a document first to compare embedding retrieval across models."
                    : "Select two or more models/dimensions above and run a query to compare retrieval latency and top-ranked chunks."}
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="overflow-x-auto rounded-xl border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-500">
                        <tr>
                          <th className="px-3 py-2 font-semibold">Model / Config</th>
                          <th className="px-3 py-2 font-semibold">Type</th>
                          <th className="px-3 py-2 font-semibold">Dims</th>
                          <th className="px-3 py-2 font-semibold">Index Lookup</th>
                          <th className="px-3 py-2 font-semibold">Retrieval Latency</th>
                          <th className="px-3 py-2 font-semibold">Top Hit Score</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white">
                        {compareResults.map((item) => (
                          <tr key={item.preset.key}>
                            <td className="px-3 py-2 font-semibold text-slate-800">
                              {item.preset.label}
                            </td>
                            <td className="px-3 py-2 uppercase text-slate-600">
                              {item.preset.embeddingType}
                            </td>
                            <td className="px-3 py-2 text-slate-600">
                              {item.preset.targetDimensions ??
                                (item.preset.embeddingType === "sparse" ? "sparse" : "default")}
                            </td>
                            <td className="px-3 py-2 text-slate-600">
                              {item.status === "ok" && item.response?.timings_ms.index_lookup !== undefined
                                ? `${item.response.timings_ms.index_lookup} ms`
                                : "-"}
                            </td>
                            <td className="px-3 py-2 font-medium text-slate-800">
                              {item.status === "ok" && item.response
                                ? `${item.response.timings_ms.retrieval} ms`
                                : "Error"}
                            </td>
                            <td className="px-3 py-2 text-slate-600">
                              {item.status === "ok" && item.response?.sources[0]
                                ? item.response.sources[0].score.toFixed(4)
                                : item.error ?? "-"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="grid gap-4 md:grid-cols-2">
                    {compareResults.map((item) => (
                      <div
                        key={item.preset.key}
                        className="flex flex-col rounded-xl border border-slate-200 bg-white p-4"
                      >
                        <div className="mb-3 flex items-center justify-between gap-2 border-b border-slate-100 pb-2">
                          <div>
                            <h3 className="text-sm font-bold text-slate-800">
                              {item.preset.label}
                            </h3>
                            <p className="text-[11px] text-slate-500">
                              {item.preset.embeddingModel}
                            </p>
                          </div>
                          {item.status === "ok" && item.response ? (
                            <span className="rounded-full bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-indigo-700">
                              {item.response.timings_ms.retrieval} ms
                            </span>
                          ) : (
                            <span className="rounded-full bg-rose-50 px-2.5 py-1 text-xs font-semibold text-rose-700">
                              Unavailable
                            </span>
                          )}
                        </div>

                        {item.status === "error" ? (
                          <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                            {item.error}
                          </p>
                        ) : (
                          <ol className="space-y-2">
                            {(item.response?.sources ?? []).map((source) => (
                              <li
                                key={source.chunk_id}
                                className="rounded-lg border border-slate-100 bg-slate-50 p-2.5 text-xs"
                              >
                                <div className="flex items-center justify-between gap-2 font-semibold text-slate-700">
                                  <span>
                                    [{source.source_id}] {source.document_name}
                                    {source.page_number ? ` · p.${source.page_number}` : ""}
                                  </span>
                                  <span className="font-mono text-[11px] text-indigo-700">
                                    {source.score.toFixed(4)}
                                  </span>
                                </div>
                                <p className="mt-1 line-clamp-3 whitespace-pre-wrap text-slate-600">
                                  {source.content}
                                </p>
                              </li>
                            ))}
                          </ol>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <>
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
                        {message.response.timings_ms.query_transform !== undefined &&
                          message.response.query_transform?.strategy !== "none" && (
                            <span className="rounded bg-amber-50 px-2 py-1 text-amber-800">
                              Transform {message.response.timings_ms.query_transform} ms
                            </span>
                          )}
                        {message.response.timings_ms.index_lookup !== undefined && (
                          <span className="rounded bg-slate-100 px-2 py-1">
                            Index lookup {message.response.timings_ms.index_lookup} ms
                          </span>
                        )}
                        {message.response.timings_ms.rerank !== undefined &&
                          message.response.timings_ms.rerank > 0 && (
                            <span className="rounded bg-slate-100 px-2 py-1">
                              Rerank {message.response.timings_ms.rerank} ms
                            </span>
                          )}
                        {message.response.timings_ms.compression !== undefined &&
                          message.response.timings_ms.compression > 0 && (
                            <span className="rounded bg-slate-100 px-2 py-1">
                              Compress {message.response.timings_ms.compression} ms
                            </span>
                          )}
                        <span className="rounded bg-slate-100 px-2 py-1">
                          Generate {message.response.timings_ms.generation} ms
                        </span>
                        {message.response.verification &&
                          message.response.verification.verifier_used !== "none" && (
                            <>
                              <span className="rounded bg-slate-100 px-2 py-1">
                                Verify {message.response.verification.verification_latency_ms} ms
                              </span>
                              {message.response.verification.faithfulness_score !== null && (
                                <span
                                  className={
                                    message.response.verification.is_grounded === false
                                      ? "rounded bg-rose-100 px-2 py-1 font-semibold text-rose-800"
                                      : message.response.verification.faithfulness_score >=
                                          Math.min(
                                            1,
                                            (message.response.verification.faithfulness_threshold ??
                                              0.5) + 0.15,
                                          )
                                        ? "rounded bg-emerald-100 px-2 py-1 font-semibold text-emerald-800"
                                        : "rounded bg-amber-100 px-2 py-1 font-semibold text-amber-800"
                                  }
                                >
                                  Faithfulness{" "}
                                  {message.response.verification.faithfulness_score.toFixed(2)} ·{" "}
                                  {message.response.verification.verifier_used}
                                  {message.response.verification.is_grounded === false
                                    ? " (Low)"
                                    : " (Grounded)"}
                                </span>
                              )}
                            </>
                          )}
                        {message.response.generation && (
                          <span className="rounded bg-slate-100 px-2 py-1">
                            {message.response.generation.prompt_template} · T=
                            {message.response.generation.temperature.toFixed(2)}
                          </span>
                        )}
                        <span className="rounded bg-slate-100 px-2 py-1">
                          {message.response.retrieval_strategy.toUpperCase()}
                        </span>
                        {message.response.index && (
                          <span className="rounded bg-emerald-50 px-2 py-1 text-emerald-700">
                            {message.response.index.backend}
                            {message.response.index.index_type
                              ? `:${message.response.index.index_type}`
                              : ""}
                          </span>
                        )}
                        {message.response.models.embedding && (
                          <span className="rounded bg-indigo-50 px-2 py-1 text-indigo-700">
                            {message.response.models.embedding}
                            {message.response.models.target_dimensions
                              ? ` (${message.response.models.target_dimensions}d)`
                              : ""}
                          </span>
                        )}
                        {message.response.models.sparse_embedding && (
                          <span className="rounded bg-indigo-50 px-2 py-1 text-indigo-700">
                            + {message.response.models.sparse_embedding}
                          </span>
                        )}
                        {message.response.agent_trace.length > 0 && (
                          <span className="rounded bg-violet-50 px-2 py-1 text-violet-700">
                            Agent: {message.response.agent_trace.join(" → ")}
                          </span>
                        )}
                      </div>
                      {message.response.verification &&
                        message.response.verification.verifier_used !== "none" &&
                        (message.response.verification.is_grounded === false ||
                          message.response.verification.flagged_claims.length > 0) && (
                          <div
                            className={
                              message.response.verification.is_grounded === false
                                ? "rounded-xl border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs text-rose-900"
                                : "rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-900"
                            }
                            role="alert"
                          >
                            <p className="font-semibold">
                              {message.response.verification.warning ??
                                "Verification flagged unsupported or uncertain claims."}
                            </p>
                            {message.response.verification.flagged_claims.length > 0 && (
                              <ul className="mt-1.5 list-disc space-y-1 pl-5">
                                {message.response.verification.flagged_claims.map(
                                  (claim, claimIndex) => (
                                    <li key={`${claimIndex}-${claim}`}>{claim}</li>
                                  ),
                                )}
                              </ul>
                            )}
                          </div>
                        )}

                      {message.response.generation?.prompt_template ===
                        "structured_json" &&
                        message.response.generation.structured_data && (
                          <div className="space-y-2 rounded-xl border border-indigo-200 bg-indigo-50/40 p-3 text-xs">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-semibold text-indigo-900">
                                Structured Specification Output
                              </span>
                              {message.response.generation.structured_data.citations
                                .length > 0 && (
                                <span className="font-mono text-[11px] text-indigo-700">
                                  Citations:{" "}
                                  {message.response.generation.structured_data.citations.join(
                                    ", ",
                                  )}
                                </span>
                              )}
                            </div>
                            {message.response.generation.structured_data.key_values
                              .length > 0 && (
                              <div className="overflow-x-auto rounded-lg border border-indigo-100 bg-white">
                                <table className="w-full text-left text-xs">
                                  <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                                    <tr>
                                      <th className="px-2.5 py-1.5">Parameter</th>
                                      <th className="px-2.5 py-1.5">Value</th>
                                      <th className="px-2.5 py-1.5">Unit</th>
                                      <th className="px-2.5 py-1.5">Source</th>
                                    </tr>
                                  </thead>
                                  <tbody className="divide-y divide-slate-100">
                                    {message.response.generation.structured_data.key_values.map(
                                      (kv, kvIdx) => (
                                        <tr key={`${kv.label}-${kvIdx}`}>
                                          <td className="px-2.5 py-1.5 font-medium text-slate-800">
                                            {kv.label}
                                          </td>
                                          <td className="px-2.5 py-1.5 font-mono text-slate-900">
                                            {kv.value}
                                          </td>
                                          <td className="px-2.5 py-1.5 font-mono text-indigo-700">
                                            {kv.unit ?? "—"}
                                          </td>
                                          <td className="px-2.5 py-1.5 text-slate-500">
                                            {kv.citation ?? "—"}
                                          </td>
                                        </tr>
                                      ),
                                    )}
                                  </tbody>
                                </table>
                              </div>
                            )}
                            {message.response.generation.structured_data.gaps.length >
                              0 && (
                              <div className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-2 text-amber-900">
                                <span className="font-semibold">Gaps:</span>{" "}
                                {message.response.generation.structured_data.gaps.join(
                                  " · ",
                                )}
                              </div>
                            )}
                          </div>
                        )}

                      {message.response.generation?.prompt_template ===
                        "citations_with_quotes" &&
                        message.response.generation.quotes &&
                        message.response.generation.quotes.length > 0 && (
                          <div className="space-y-1.5 rounded-xl border border-emerald-200 bg-emerald-50/50 p-3 text-xs">
                            <p className="font-semibold text-emerald-900">
                              Verbatim Supporting Quotes
                            </p>
                            {message.response.generation.quotes.map((item, qIdx) => (
                              <div
                                key={`${item.source_id}-${qIdx}`}
                                className="rounded-lg border border-emerald-200/70 bg-white px-2.5 py-2"
                              >
                                <div className="mb-1 flex items-center justify-between gap-2">
                                  <span className="font-mono font-semibold text-emerald-800">
                                    [{item.source_id}]
                                  </span>
                                  <span
                                    className={
                                      item.verified_verbatim === "true"
                                        ? "rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800"
                                        : "rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800"
                                    }
                                  >
                                    {item.verified_verbatim === "true"
                                      ? "Exact quote match"
                                      : "Unverified excerpt"}
                                  </span>
                                </div>
                                <blockquote className="border-l-2 border-emerald-400 pl-2.5 italic text-slate-700">
                                  “{item.quote}”
                                </blockquote>
                              </div>
                            ))}
                          </div>
                        )}

                      {message.response.query_transform &&
                        message.response.query_transform.strategy !== "none" && (
                          <details className="rounded-xl border border-amber-200 bg-amber-50/60">
                            <summary className="cursor-pointer px-3 py-2 text-xs font-semibold text-amber-900">
                              Query Trace · {message.response.query_transform.strategy}
                              {message.response.query_transform.routed_mode
                                ? ` → ${message.response.query_transform.routed_mode.toUpperCase()}`
                                : ` (${message.response.query_transform.queries.length} ${
                                    message.response.query_transform.queries.length === 1
                                      ? "query"
                                      : "queries"
                                  })`}
                            </summary>
                            <div className="space-y-2 border-t border-amber-200/70 px-3 py-3 text-xs text-slate-700">
                              <p>
                                <span className="font-semibold">Original:</span>{" "}
                                {message.response.query_transform.original_query}
                              </p>
                              {message.response.query_transform.routed_mode && (
                                <p>
                                  <span className="font-semibold">Routed mode:</span>{" "}
                                  {message.response.query_transform.routed_mode}
                                  {typeof message.response.query_transform.metadata
                                    .routing_reason === "string" &&
                                  message.response.query_transform.metadata
                                    .routing_reason
                                    ? ` — ${message.response.query_transform.metadata.routing_reason}`
                                    : ""}
                                </p>
                              )}
                              {typeof message.response.query_transform.metadata
                                .hypothetical_document === "string" ? (
                                <div>
                                  <p className="font-semibold">
                                    Hypothetical passage (HyDE):
                                  </p>
                                  <p className="mt-1 whitespace-pre-wrap rounded-lg border border-amber-200 bg-white p-2 text-slate-700">
                                    {
                                      message.response.query_transform.metadata
                                        .hypothetical_document
                                    }
                                  </p>
                                </div>
                              ) : (
                                <div>
                                  <p className="font-semibold">Executed queries:</p>
                                  <ul className="mt-1 list-disc space-y-1 pl-5">
                                    {message.response.query_transform.queries.map(
                                      (item, qIndex) => (
                                        <li key={`${qIndex}-${item}`}>{item}</li>
                                      ),
                                    )}
                                  </ul>
                                </div>
                              )}
                            </div>
                          </details>
                        )}
                      {message.response.sources.map((source) => (
                        <details
                          className="rounded-xl border border-slate-200 bg-white"
                          key={source.chunk_id}
                        >
                          <summary className="cursor-pointer px-3 py-2 text-xs font-semibold text-indigo-800">
                            [{source.source_id}] {source.document_name}
                            {source.page_number ? ` · page ${source.page_number}` : ""}
                            {source.section_heading ? ` · ${source.section_heading}` : ""}
                            {source.before_rank !== undefined &&
                            source.after_rank !== undefined &&
                            source.before_rank !== source.after_rank
                              ? ` · rank #${source.before_rank} → #${source.after_rank}`
                              : ""}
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
            </>
          )}
        </section>
      </div>
    </main>
  );
}

export default App;
