#!/usr/bin/env python3
"""Build processed chunks + hybrid retrieval indexes."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.retrieval import HybridRetriever  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Index mentor knowledge base")
    parser.add_argument("--force", action="store_true", help="Reload raw JSON and rebuild")
    parser.add_argument("--local-embeddings", action="store_true", help="Force local ST embeddings")
    args = parser.parse_args()

    settings = get_settings()
    if args.local_embeddings:
        settings.use_local_embeddings = True

    print(f"YouTube dir: {settings.youtube_dir}")
    print(f"Books dir:   {settings.books_dir}")
    print(f"Index dir:   {settings.index_dir}")
    print(f"Embeddings:  {'local' if settings.use_local_embeddings or not settings.openai_api_key else 'openai'}")

    retriever = HybridRetriever(settings)
    stats = retriever.build(force_reload=args.force)
    print("\nIndex complete:")
    print(f"  total chunks:   {stats.total_chunks}")
    print(f"  youtube chunks: {stats.youtube_chunks}")
    print(f"  book chunks:    {stats.book_chunks}")
    print(f"  primary speaker:{stats.primary_speaker_chunks}")
    print(f"  unique sources: {len(stats.sources)}")


if __name__ == "__main__":
    main()
