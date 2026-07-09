from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Iterable, Optional

from app.config import Settings, get_settings
from app.loaders.speaker import attribute_speaker, detect_conversation_mode
from app.models.schemas import DocumentChunk

logger = logging.getLogger(__name__)


def _slug(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:max_len] or "untitled").rstrip("_")


def _stable_id(*parts: str) -> str:
    raw = "#".join(parts)
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return f"{'#'.join(parts)}#{digest}"


def _chunk_paragraphs(
    paragraphs: list[dict],
    *,
    group_size: int,
    overlap: int,
) -> list[tuple[int, int, str]]:
    """Merge consecutive paragraphs into overlapping windows."""
    texts = [(p.get("paragraph", i + 1), (p.get("text") or "").strip()) for i, p in enumerate(paragraphs)]
    texts = [(idx, t) for idx, t in texts if t]
    if not texts:
        return []

    chunks: list[tuple[int, int, str]] = []
    step = max(1, group_size - overlap)
    i = 0
    while i < len(texts):
        window = texts[i : i + group_size]
        start_idx = window[0][0]
        end_idx = window[-1][0]
        merged = " ".join(t for _, t in window)
        chunks.append((start_idx, end_idx, merged))
        if i + group_size >= len(texts):
            break
        i += step
    return chunks


class DocumentLoader:
    """Load YouTube + book JSON into normalized DocumentChunk records."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    def load_all(self) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        chunks.extend(self.load_books())
        chunks.extend(self.load_youtube())
        logger.info(
            "Loaded %s chunks (%s books, %s youtube)",
            len(chunks),
            sum(1 for c in chunks if c.source_type == "book"),
            sum(1 for c in chunks if c.source_type == "youtube"),
        )
        return chunks

    def load_books(self) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        books_dir = self.settings.books_dir
        if not books_dir.exists():
            logger.warning("Books directory missing: %s", books_dir)
            return chunks

        for path in sorted(books_dir.glob("*.json")):
            try:
                chunks.extend(self._load_book_file(path))
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed loading book %s: %s", path.name, exc)
        return chunks

    def load_youtube(self) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        yt_dir = self.settings.youtube_dir
        if not yt_dir.exists():
            logger.warning("YouTube directory missing: %s", yt_dir)
            return chunks

        # Prefer dedicated books/ folder; skip book-named duplicates in YT dir.
        book_names = {p.name for p in self.settings.books_dir.glob("*.json")} if self.settings.books_dir.exists() else set()

        for path in sorted(yt_dir.glob("*.json")):
            if path.name in book_names:
                continue
            # Skip book-like files accidentally placed in YT folder.
            if path.name.startswith("$100M") or "ACQUISITION.COM" in path.name:
                # Still allow if it looks like a transcript (has content paragraphs only)
                try:
                    with open(path, encoding="utf-8") as f:
                        probe = json.load(f)
                    if "chapters" in probe:
                        continue
                except Exception:  # noqa: BLE001
                    continue
            try:
                chunks.extend(self._load_youtube_file(path))
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed loading youtube %s: %s", path.name, exc)
        return chunks

    def _load_book_file(self, path: Path) -> list[DocumentChunk]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        document_id = data.get("document_id") or _slug(path.stem)
        title = data.get("title") or path.stem
        author = data.get("author")
        chunks: list[DocumentChunk] = []

        for chapter in data.get("chapters") or []:
            chapter_id = chapter.get("chapter_id") or "ch"
            chapter_title = chapter.get("chapter_title")
            chapter_summary = chapter.get("summary")

            # Index chapter summary as its own high-signal chunk.
            if chapter_summary:
                cid = f"{document_id}#{chapter_id}#summary"
                chunks.append(
                    DocumentChunk(
                        id=cid,
                        text=chapter_summary,
                        source=title,
                        source_type="book",
                        title=title,
                        chapter_title=chapter_title,
                        summary=chapter_summary,
                        speaker="Alex Hormozi",
                        speaker_confidence=1.0,
                        is_primary_speaker=True,
                        metadata={"author": author, "file": path.name, "kind": "summary"},
                    )
                )

            for section in chapter.get("sections") or []:
                section_id = section.get("section_id") or "sec"
                text = (section.get("text") or "").strip()
                if not text:
                    continue
                quotes = section.get("quotes") or []
                page = section.get("page_start")
                page_end = section.get("page_end")
                # Enrich text with quotes when present.
                if quotes:
                    quote_block = "\n".join(f'Quote: {q}' for q in quotes if q)
                    full_text = f"{text}\n\n{quote_block}".strip()
                else:
                    full_text = text

                cid = f"{document_id}#{chapter_id}#{section_id}"
                chunks.append(
                    DocumentChunk(
                        id=cid,
                        text=full_text,
                        source=title,
                        source_type="book",
                        title=title,
                        chapter_title=chapter_title,
                        page=page,
                        page_end=page_end,
                        summary=chapter_summary,
                        quotes=[q for q in quotes if q],
                        speaker="Alex Hormozi",
                        speaker_confidence=1.0,
                        is_primary_speaker=True,
                        metadata={"author": author, "file": path.name, "kind": "section"},
                    )
                )
        return chunks

    def _load_youtube_file(self, path: Path) -> list[DocumentChunk]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        # Book-shaped JSON accidentally in YT folder.
        if isinstance(data, dict) and "chapters" in data:
            return self._load_book_file(path)

        title = (data.get("title") if isinstance(data, dict) else None) or path.stem
        language = data.get("language") if isinstance(data, dict) else None
        content = data.get("content") if isinstance(data, dict) else data
        if not isinstance(content, list):
            return []

        para_texts = [(p.get("text") or "") for p in content if isinstance(p, dict)]
        mode = detect_conversation_mode(title, para_texts)
        video_slug = _slug(title)
        windows = _chunk_paragraphs(
            [p for p in content if isinstance(p, dict)],
            group_size=self.settings.chunk_paragraphs,
            overlap=self.settings.chunk_overlap,
        )

        chunks: list[DocumentChunk] = []
        for start_p, end_p, text in windows:
            speaker, confidence, is_primary = attribute_speaker(
                text=text,
                title=title,
                mode=mode,
                paragraph_index=start_p,
            )
            # Soft-filter: keep guest turns only if they still look like knowledge
            # transfer; otherwise skip low-confidence non-primary turns.
            if mode == "interview" and not is_primary and confidence < 0.35:
                continue

            cid = f"yt_{video_slug}#p{start_p}-{end_p}"
            chunks.append(
                DocumentChunk(
                    id=cid,
                    text=text,
                    source=title,
                    source_type="youtube",
                    title=title,
                    timestamp=f"paragraph_{start_p}",
                    speaker=speaker,
                    speaker_confidence=confidence,
                    is_primary_speaker=is_primary,
                    metadata={
                        "file": path.name,
                        "language": language,
                        "conversation_mode": mode,
                        "paragraph_start": start_p,
                        "paragraph_end": end_p,
                        "kind": "transcript",
                    },
                )
            )
        return chunks

    def save_processed(self, chunks: Iterable[DocumentChunk], path: Optional[Path] = None) -> Path:
        out = path or (self.settings.processed_dir / "chunks.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with open(out, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(chunk.model_dump_json() + "\n")
                count += 1
        logger.info("Wrote %s processed chunks to %s", count, out)
        return out

    def load_processed(self, path: Optional[Path] = None) -> list[DocumentChunk]:
        src = path or (self.settings.processed_dir / "chunks.jsonl")
        if not src.exists():
            return []
        chunks: list[DocumentChunk] = []
        with open(src, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chunks.append(DocumentChunk.model_validate_json(line))
        return chunks
