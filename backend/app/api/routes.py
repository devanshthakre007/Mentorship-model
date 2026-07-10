from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.config import get_settings
from app.generation import MentorGenerator
from app.generation.plain_llm import PlainLLMChat
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IndexStats,
    LlmChatRequest,
    LlmChatResponse,
)
from app.retrieval import HybridRetriever

logger = logging.getLogger(__name__)
router = APIRouter()

_retriever: Optional[HybridRetriever] = None
_generator: Optional[MentorGenerator] = None
_plain_llm: Optional[PlainLLMChat] = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        settings = get_settings()
        _retriever = HybridRetriever(settings)
        if not _retriever.load():
            logger.warning("No index on disk; building on startup (this can take a while)...")
            _retriever.build(force_reload=True)
    return _retriever


def get_generator() -> MentorGenerator:
    global _generator
    if _generator is None:
        _generator = MentorGenerator(get_settings())
    return _generator


def get_plain_llm() -> PlainLLMChat:
    global _plain_llm
    if _plain_llm is None:
        _plain_llm = PlainLLMChat(get_settings())
    return _plain_llm


class RebuildRequest(BaseModel):
    force_reload: bool = Field(default=True)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    retriever = None
    indexed = False
    total = 0
    try:
        retriever = get_retriever()
        indexed = retriever.ready
        total = len(retriever.chunks)
    except Exception:  # noqa: BLE001
        indexed = False
    return HealthResponse(
        status="ok",
        indexed=indexed,
        total_chunks=total,
        mentor_name=settings.mentor_name,
        style_figure=settings.style_figure,
    )


@router.get("/sources", response_model=IndexStats)
def sources() -> IndexStats:
    retriever = get_retriever()
    return retriever.stats()


@router.post("/index/rebuild", response_model=IndexStats)
def rebuild_index(body: RebuildRequest) -> IndexStats:
    retriever = get_retriever()
    try:
        return retriever.build(force_reload=body.force_reload)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Index rebuild failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, include_chunks: bool = Query(default=False)) -> ChatResponse:
    settings = get_settings()
    retriever = get_retriever()
    generator = get_generator()
    if not retriever.ready:
        raise HTTPException(status_code=503, detail="Index not ready")

    top_k = req.top_k or settings.rerank_top_k
    try:
        hits = retriever.retrieve(req.message, top_k=top_k)
        response = generator.generate(req.message, hits, history=req.history)
        if not include_chunks:
            response.retrieved_chunks = []
        return response
    except Exception as exc:  # noqa: BLE001
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/llm/chat", response_model=LlmChatResponse)
def llm_chat(req: LlmChatRequest) -> LlmChatResponse:
    try:
        answer = get_plain_llm().chat(req.message, history=req.history)
        return LlmChatResponse(answer=answer)
    except Exception as exc:  # noqa: BLE001
        logger.exception("LLM chat failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/search")
def search(q: str = Query(..., min_length=1), top_k: int = 8):
    retriever = get_retriever()
    rewritten = retriever.rewrite(q)
    hits = retriever.retrieve(q, top_k=top_k)
    return {
        "query": q,
        "rewritten": {
            "corrected": rewritten.corrected,
            "search_query": rewritten.search_query,
            "corrections": rewritten.corrections,
            "expansions": rewritten.expansions,
        },
        "results": [
            {
                "id": h.chunk.id,
                "source": h.chunk.source,
                "score": h.score,
                "rerank_score": h.rerank_score,
                "bm25_score": h.bm25_score,
                "dense_score": h.dense_score,
                "methods": h.retrieval_methods,
                "excerpt": h.chunk.text[:300],
                "speaker": h.chunk.speaker,
                "is_primary_speaker": h.chunk.is_primary_speaker,
            }
            for h in hits
        ],
    }
