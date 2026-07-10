/**
 * API client for the Mentorship backend.
 */

export type Citation = {
  id: string;
  source: string;
  title?: string | null;
  chapter_title?: string | null;
  page?: number | null;
  timestamp?: string | null;
  speaker?: string | null;
  excerpt?: string | null;
  score?: number | null;
};

export type RetrievedChunk = {
  chunk: {
    id: string;
    text: string;
    source: string;
    source_type: string;
    title?: string | null;
    chapter_title?: string | null;
    page?: number | null;
    speaker?: string | null;
    is_primary_speaker: boolean;
  };
  score: number;
  bm25_score?: number | null;
  dense_score?: number | null;
  rerank_score?: number | null;
  retrieval_methods: string[];
};

export type ChatResponse = {
  answer: string;
  citations: string[];
  grounded: boolean;
  confidence: number;
  retrieved_sources: Citation[];
  retrieved_chunks: RetrievedChunk[];
  fallback: boolean;
};

export type IndexStats = {
  total_chunks: number;
  youtube_chunks: number;
  book_chunks: number;
  primary_speaker_chunks: number;
  sources: Array<{
    source: string;
    source_type: string;
    chunks: number;
    title?: string;
  }>;
};

export type HealthResponse = {
  status: string;
  indexed: boolean;
  total_chunks: number;
  mentor_name: string;
  style_figure: string;
};

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed: ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export function getHealth() {
  return request<HealthResponse>("/api/health");
}

export function getSources() {
  return request<IndexStats>("/api/sources");
}

export function sendChat(message: string, history: Array<{ role: string; content: string }>) {
  return request<ChatResponse>("/api/chat", {
    method: "POST",
    body: JSON.stringify({ message, history }),
  });
}

export type LlmChatResponse = {
  answer: string;
};

export function sendLlmChat(message: string, history: Array<{ role: string; content: string }>) {
  return request<LlmChatResponse>("/api/llm/chat", {
    method: "POST",
    body: JSON.stringify({ message, history }),
  });
}
