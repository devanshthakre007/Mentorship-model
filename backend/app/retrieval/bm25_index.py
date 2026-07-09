from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from app.models.schemas import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9$%]+", text.lower())


class BM25Index:
    def __init__(self):
        self.chunks: list[DocumentChunk] = []
        self.tokenized: list[list[str]] = []
        self.bm25: Optional[BM25Okapi] = None

    def build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.tokenized = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized)
        logger.info("BM25 index built over %s chunks", len(chunks))

    def search(self, query: str, top_k: int = 40) -> list[RetrievedChunk]:
        if not self.bm25 or not self.chunks:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        if len(scores) == 0:
            return []
        top_idx = np.argsort(scores)[::-1][:top_k]
        results: list[RetrievedChunk] = []
        max_score = float(scores[top_idx[0]]) if len(top_idx) else 1.0
        max_score = max(max_score, 1e-9)
        for i in top_idx:
            score = float(scores[i])
            if score <= 0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(i)],
                    score=score / max_score,
                    bm25_score=score,
                    retrieval_methods=["bm25"],
                )
            )
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"chunks": [c.model_dump() for c in self.chunks]}, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        chunks = [DocumentChunk.model_validate(c) for c in payload["chunks"]]
        self.build(chunks)
