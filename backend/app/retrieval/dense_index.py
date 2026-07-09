from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from app.config import Settings, get_settings
from app.models.schemas import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)


class DenseIndex:
    """
    Dense / semantic retrieval.

    Backends (in order of preference when configured):
      1. OpenAI embeddings (if API key and use_local_embeddings=False)
      2. sentence-transformers (optional)
      3. TF-IDF + cosine similarity (always available fallback)
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.chunks: list[DocumentChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.backend: str = "tfidf"
        self._st_model = None
        self._openai = None

    def _try_sentence_transformers(self):
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local embedding model: %s", self.settings.local_embedding_model)
            # Prefer local cache to avoid network hangs in sandboxed / offline envs.
            try:
                self._st_model = SentenceTransformer(
                    self.settings.local_embedding_model,
                    local_files_only=True,
                )
            except Exception:
                self._st_model = SentenceTransformer(self.settings.local_embedding_model)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("sentence-transformers unavailable (%s); using TF-IDF dense path", exc)
            return False

    def _get_openai(self):
        if self._openai is None:
            from openai import OpenAI

            if not self.settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY required for OpenAI embeddings")
            self._openai = OpenAI(
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url or None,
            )
        return self._openai

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.backend == "openai":
            client = self._get_openai()
            all_vecs: list[list[float]] = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                resp = client.embeddings.create(model=self.settings.embedding_model, input=batch)
                ordered = sorted(resp.data, key=lambda d: d.index)
                all_vecs.extend([d.embedding for d in ordered])
            arr = np.asarray(all_vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
            return arr / norms

        if self.backend == "sentence-transformers":
            assert self._st_model is not None
            vectors = self._st_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=len(texts) > 100,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return np.asarray(vectors, dtype=np.float32)

        # TF-IDF path uses fitted vectorizer
        assert self.vectorizer is not None
        matrix = self.vectorizer.transform(texts)
        dense = matrix.astype(np.float32).toarray()
        return normalize(dense, norm="l2", axis=1)

    def build(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        texts = [c.text for c in chunks]

        use_openai = bool(self.settings.openai_api_key) and not self.settings.use_local_embeddings
        if use_openai:
            self.backend = "openai"
            logger.info("Embedding %s chunks with OpenAI...", len(texts))
            self.embeddings = self.embed_texts(texts)
        elif self._try_sentence_transformers():
            self.backend = "sentence-transformers"
            logger.info("Embedding %s chunks with sentence-transformers...", len(texts))
            self.embeddings = self.embed_texts(texts)
        else:
            self.backend = "tfidf"
            logger.info("Building TF-IDF dense index over %s chunks...", len(texts))
            self.vectorizer = TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
            )
            matrix = self.vectorizer.fit_transform(texts)
            self.embeddings = normalize(matrix.astype(np.float32).toarray(), norm="l2", axis=1)

        logger.info("Dense index ready: backend=%s shape=%s", self.backend, self.embeddings.shape)

    def search(self, query: str, top_k: int = 40) -> list[RetrievedChunk]:
        if self.embeddings is None or not self.chunks:
            return []

        if self.backend == "tfidf":
            assert self.vectorizer is not None
            q = normalize(self.vectorizer.transform([query]).astype(np.float32).toarray(), norm="l2")[0]
        else:
            q = self.embed_texts([query])[0]

        scores = self.embeddings @ q
        top_idx = np.argsort(scores)[::-1][:top_k]
        results: list[RetrievedChunk] = []
        for i in top_idx:
            score = float(scores[i])
            if score <= 0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(i)],
                    score=score,
                    dense_score=score,
                    retrieval_methods=["dense"],
                )
            )
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if self.embeddings is None:
            raise RuntimeError("No embeddings to save")
        np.save(directory / "embeddings.npy", self.embeddings)
        meta = {
            "backend": self.backend,
            "chunks": [c.model_dump() for c in self.chunks],
        }
        with open(directory / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)
        if self.backend == "tfidf" and self.vectorizer is not None:
            import pickle

            with open(directory / "tfidf.pkl", "wb") as f:
                pickle.dump(self.vectorizer, f)

    def load(self, directory: Path) -> None:
        with open(directory / "chunks.json", encoding="utf-8") as f:
            payload = json.load(f)

        # Backward compatible with older list-only format
        if isinstance(payload, list):
            self.chunks = [DocumentChunk.model_validate(c) for c in payload]
            self.backend = "tfidf"
        else:
            self.backend = payload.get("backend", "tfidf")
            self.chunks = [DocumentChunk.model_validate(c) for c in payload["chunks"]]

        self.embeddings = np.load(directory / "embeddings.npy")
        if self.backend == "tfidf":
            import pickle

            tfidf_path = directory / "tfidf.pkl"
            if tfidf_path.exists():
                with open(tfidf_path, "rb") as f:
                    self.vectorizer = pickle.load(f)
            else:
                # Rebuild vectorizer from texts if missing
                self.vectorizer = TfidfVectorizer(
                    max_features=50000,
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                )
                self.vectorizer.fit([c.text for c in self.chunks])
        elif self.backend == "sentence-transformers":
            self._try_sentence_transformers()

        logger.info("Loaded dense index: backend=%s vectors=%s", self.backend, len(self.chunks))
