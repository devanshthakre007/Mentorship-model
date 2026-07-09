from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import Settings, get_settings
from app.loaders import DocumentLoader
from app.models.schemas import DocumentChunk, IndexStats, RetrievedChunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.dense_index import DenseIndex
from app.retrieval.query_rewrite import RewrittenQuery, rewrite_query
from app.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Modular hybrid retrieval:
      BM25 + dense -> merge/dedupe -> cross-encoder rerank
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.bm25 = BM25Index()
        self.dense = DenseIndex(self.settings)
        self.reranker = Reranker(self.settings)
        self.chunks: list[DocumentChunk] = []
        self.ready = False

    @property
    def index_paths(self) -> dict[str, Path]:
        base = self.settings.index_dir
        return {
            "bm25": base / "bm25.pkl",
            "dense": base / "dense",
            "meta": base / "index_meta.json",
            "processed": self.settings.processed_dir / "chunks.jsonl",
        }

    def build(self, force_reload: bool = False) -> IndexStats:
        loader = DocumentLoader(self.settings)
        processed = self.index_paths["processed"]
        if processed.exists() and not force_reload:
            self.chunks = loader.load_processed(processed)
            logger.info("Loaded processed chunks: %s", len(self.chunks))
        else:
            self.chunks = loader.load_all()
            loader.save_processed(self.chunks, processed)

        # Prefer primary-speaker knowledge; keep a small amount of context from others.
        primary = [c for c in self.chunks if c.is_primary_speaker]
        secondary = [c for c in self.chunks if not c.is_primary_speaker]
        # Cap secondary noise.
        indexed = primary + secondary[: max(50, len(primary) // 20)]
        self.chunks = indexed

        self.bm25.build(self.chunks)
        self.dense.build(self.chunks)
        self._persist()
        self.ready = True
        return self.stats()

    def load(self) -> bool:
        paths = self.index_paths
        if not paths["bm25"].exists() or not (paths["dense"] / "embeddings.npy").exists():
            return False
        self.bm25.load(paths["bm25"])
        self.dense.load(paths["dense"])
        self.chunks = self.bm25.chunks
        self.ready = True
        logger.info("Hybrid index loaded (%s chunks)", len(self.chunks))
        return True

    def _persist(self) -> None:
        paths = self.index_paths
        self.bm25.save(paths["bm25"])
        self.dense.save(paths["dense"])
        meta = {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "total_chunks": len(self.chunks),
            "embedding_backend": (
                "local" if self.settings.use_local_embeddings or not self.settings.openai_api_key else "openai"
            ),
            "style_figure": self.settings.style_figure,
        }
        with open(paths["meta"], "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def merge_candidates(
        self,
        bm25_hits: list[RetrievedChunk],
        dense_hits: list[RetrievedChunk],
        limit: int,
    ) -> list[RetrievedChunk]:
        merged: dict[str, RetrievedChunk] = {}
        for hit in bm25_hits + dense_hits:
            cid = hit.chunk.id
            if cid not in merged:
                merged[cid] = hit
            else:
                existing = merged[cid]
                methods = list(dict.fromkeys(existing.retrieval_methods + hit.retrieval_methods))
                merged[cid] = RetrievedChunk(
                    chunk=existing.chunk,
                    score=max(existing.score, hit.score),
                    bm25_score=existing.bm25_score if existing.bm25_score is not None else hit.bm25_score,
                    dense_score=existing.dense_score if existing.dense_score is not None else hit.dense_score,
                    retrieval_methods=methods,
                )
        # Prefer items found by both methods.
        ranked = sorted(
            merged.values(),
            key=lambda x: (len(x.retrieval_methods), x.score),
            reverse=True,
        )
        return ranked[:limit]

    def rewrite(self, query: str) -> RewrittenQuery:
        return rewrite_query(query)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        if not self.ready:
            raise RuntimeError("Retriever not ready. Build or load the index first.")

        rewritten = rewrite_query(query)
        search_q = rewritten.search_query
        # Rerank against the corrected question (not synonym soup) for better precision.
        rerank_q = rewritten.corrected or query

        top_k = top_k or self.settings.rerank_top_k
        bm25_hits = self.bm25.search(search_q, top_k=self.settings.bm25_top_k)
        dense_hits = self.dense.search(search_q, top_k=self.settings.dense_top_k)

        # If the raw typo query still helps BM25 somehow, merge a smaller pass too.
        if rewritten.corrections and rewritten.original.lower() != search_q.lower():
            bm25_raw = self.bm25.search(query, top_k=max(10, self.settings.bm25_top_k // 3))
            dense_raw = self.dense.search(rewritten.corrected, top_k=max(10, self.settings.dense_top_k // 3))
            bm25_hits = self.merge_candidates(bm25_hits, bm25_raw, limit=self.settings.bm25_top_k)
            dense_hits = self.merge_candidates(dense_hits, dense_raw, limit=self.settings.dense_top_k)

        merged = self.merge_candidates(bm25_hits, dense_hits, limit=self.settings.merge_top_k)
        reranked = self.reranker.rerank(rerank_q, merged, top_k=top_k)

        self._log_retrieval(query, bm25_hits, dense_hits, reranked, rewritten=rewritten)
        return reranked

    def _log_retrieval(
        self,
        query: str,
        bm25_hits: list[RetrievedChunk],
        dense_hits: list[RetrievedChunk],
        final: list[RetrievedChunk],
        rewritten: Optional[RewrittenQuery] = None,
    ) -> None:
        log_path = self.settings.logs_dir / "retrieval.jsonl"
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "rewritten": None
            if rewritten is None
            else {
                "corrected": rewritten.corrected,
                "search_query": rewritten.search_query,
                "corrections": rewritten.corrections,
                "expansions": rewritten.expansions,
            },
            "bm25_ids": [{"id": h.chunk.id, "score": h.bm25_score} for h in bm25_hits[:15]],
            "dense_ids": [{"id": h.chunk.id, "score": h.dense_score} for h in dense_hits[:15]],
            "final": [
                {
                    "id": h.chunk.id,
                    "score": h.score,
                    "rerank_score": h.rerank_score,
                    "methods": h.retrieval_methods,
                    "source": h.chunk.source,
                }
                for h in final
            ],
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def stats(self) -> IndexStats:
        sources: dict[str, dict] = {}
        for c in self.chunks:
            key = c.source
            if key not in sources:
                sources[key] = {
                    "source": c.source,
                    "source_type": c.source_type,
                    "chunks": 0,
                    "title": c.title,
                }
            sources[key]["chunks"] += 1
        return IndexStats(
            total_chunks=len(self.chunks),
            youtube_chunks=sum(1 for c in self.chunks if c.source_type == "youtube"),
            book_chunks=sum(1 for c in self.chunks if c.source_type == "book"),
            primary_speaker_chunks=sum(1 for c in self.chunks if c.is_primary_speaker),
            sources=sorted(sources.values(), key=lambda s: s["chunks"], reverse=True),
        )
