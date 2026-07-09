from __future__ import annotations

import logging
import re
from typing import Optional

from app.config import Settings, get_settings
from app.models.schemas import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)

FRAMEWORK_CUES = (
    "framework",
    "value equation",
    "grand slam",
    "lead magnet",
    "money model",
    "ltv",
    "cac",
    "constraint",
    "offer",
    "advertising",
    "upsell",
    "continuity",
    "guarantee",
    "core four",
    "attraction offer",
)


def chunk_quality_score(chunk: DocumentChunk) -> float:
    """
    Intrinsic chunk quality in ~[0, 1].
    Prefers primary-speaker teaching, books, quotes, and framework density.
    """
    text = (chunk.text or "").strip()
    if not text:
        return 0.0

    n = len(text)
    # Prefer mid-length teaching chunks; penalize tiny fragments / huge dumps
    if n < 80:
        length = 0.25
    elif n < 200:
        length = 0.55
    elif n <= 1800:
        length = 1.0
    elif n <= 3500:
        length = 0.7
    else:
        length = 0.45

    lower = text.lower()
    cue_hits = sum(1 for c in FRAMEWORK_CUES if c in lower)
    cue = min(1.0, cue_hits / 4.0)

    primary = 1.0 if chunk.is_primary_speaker else 0.25
    book = 1.0 if chunk.source_type == "book" else 0.65
    quotes = 1.0 if chunk.quotes else 0.7
    summary_kind = 0.85 if (chunk.metadata or {}).get("kind") == "summary" else 1.0

    # Speaker confidence soft signal
    conf = chunk.speaker_confidence if chunk.speaker_confidence is not None else 0.7
    conf = max(0.0, min(1.0, conf))

    score = (
        0.28 * length
        + 0.22 * cue
        + 0.20 * primary
        + 0.12 * book
        + 0.08 * quotes
        + 0.05 * conf
        + 0.05 * summary_kind
    )
    return round(max(0.0, min(1.0, score)), 4)


class Reranker:
    """Cross-encoder reranker with chunk-quality blend + lexical fallback."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._model = None
        self._failed = False
        self.quality_weight = 0.18

    def _get_model(self):
        if self._failed or not self.settings.use_local_reranker:
            return None
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                logger.info("Loading reranker: %s", self.settings.local_reranker_model)
                try:
                    self._model = CrossEncoder(
                        self.settings.local_reranker_model,
                        local_files_only=True,
                    )
                except TypeError:
                    self._model = CrossEncoder(self.settings.local_reranker_model)
                except Exception:
                    self._model = CrossEncoder(self.settings.local_reranker_model)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reranker unavailable, using hybrid fallback: %s", exc)
                self._failed = True
                return None
        return self._model

    def _blend(self, relevance: float, cand: RetrievedChunk) -> float:
        q = chunk_quality_score(cand.chunk)
        # Cross-encoder scores are roughly [-10, 10]; keep relevance dominant.
        return float(relevance) + self.quality_weight * (q * 4.0)

    @staticmethod
    def _fallback_score(query: str, cand: RetrievedChunk) -> float:
        q_terms = set(re.findall(r"[a-z0-9$%]+", query.lower()))
        text = cand.chunk.text.lower()
        text_terms = set(re.findall(r"[a-z0-9$%]+", text))
        overlap = len(q_terms & text_terms) / max(len(q_terms), 1)

        phrase_bonus = 0.0
        q_lower = query.lower().strip()
        if len(q_lower) > 8 and q_lower in text:
            phrase_bonus += 0.25

        method_bonus = 0.12 if len(cand.retrieval_methods) > 1 else 0.0
        quality = chunk_quality_score(cand.chunk)

        base = cand.score
        if base > 1.5:
            base = base / (base + 1.0)
        return 0.40 * base + 0.30 * overlap + phrase_bonus + method_bonus + 0.20 * quality

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 8) -> list[RetrievedChunk]:
        if not candidates:
            return []

        model = self._get_model()
        if model is not None:
            pairs = [[query, c.chunk.text] for c in candidates]
            scores = model.predict(pairs)
            ranked = sorted(
                (
                    (cand, self._blend(float(score), cand), float(score))
                    for cand, score in zip(candidates, scores)
                ),
                key=lambda x: x[1],
                reverse=True,
            )
            results: list[RetrievedChunk] = []
            for cand, blended, raw in ranked[:top_k]:
                methods = list(dict.fromkeys(cand.retrieval_methods + ["rerank"]))
                results.append(
                    RetrievedChunk(
                        chunk=cand.chunk,
                        score=blended,
                        bm25_score=cand.bm25_score,
                        dense_score=cand.dense_score,
                        rerank_score=blended,
                        retrieval_methods=methods,
                    )
                )
            return results

        scored: list[RetrievedChunk] = []
        for cand in candidates:
            blended = self._fallback_score(query, cand)
            methods = list(dict.fromkeys(cand.retrieval_methods + ["rerank_fallback"]))
            scored.append(
                RetrievedChunk(
                    chunk=cand.chunk,
                    score=blended,
                    bm25_score=cand.bm25_score,
                    dense_score=cand.dense_score,
                    rerank_score=blended,
                    retrieval_methods=methods,
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]
