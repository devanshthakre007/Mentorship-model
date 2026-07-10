from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


SourceType = Literal["youtube", "book", "official", "other"]


class DocumentChunk(BaseModel):
    id: str
    text: str
    source: str
    source_type: SourceType = "other"
    title: Optional[str] = None
    chapter_title: Optional[str] = None
    page: Optional[int] = None
    page_end: Optional[int] = None
    timestamp: Optional[str] = None
    summary: Optional[str] = None
    quotes: list[str] = Field(default_factory=list)
    speaker: Optional[str] = None
    speaker_confidence: Optional[float] = None
    is_primary_speaker: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    score: float
    bm25_score: Optional[float] = None
    dense_score: Optional[float] = None
    rerank_score: Optional[float] = None
    retrieval_methods: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    id: str
    source: str
    title: Optional[str] = None
    chapter_title: Optional[str] = None
    page: Optional[int] = None
    timestamp: Optional[str] = None
    speaker: Optional[str] = None
    excerpt: Optional[str] = None
    score: Optional[float] = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list)
    top_k: Optional[int] = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    grounded: bool
    confidence: float
    retrieved_sources: list[Citation]
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    fallback: bool = False


class IndexStats(BaseModel):
    total_chunks: int
    youtube_chunks: int
    book_chunks: int
    primary_speaker_chunks: int
    sources: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    indexed: bool
    total_chunks: int
    mentor_name: str
    style_figure: str


class LlmChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list)


class LlmChatResponse(BaseModel):
    answer: str
