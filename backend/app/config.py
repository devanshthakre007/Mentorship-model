from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = ROOT / "Transcription-youtube-json"
    youtube_dir: Path = ROOT / "Transcription-youtube-json" / "AlexHormozi"
    books_dir: Path = ROOT / "Transcription-youtube-json" / "books"
    processed_dir: Path = ROOT / "data" / "processed"
    index_dir: Path = ROOT / "data" / "indexes"
    logs_dir: Path = ROOT / "data" / "logs"

    # Mentor identity (style-inspired, not impersonation)
    mentor_name: str = "Strategic Mentor"
    style_figure: str = "Alex Hormozi"
    persona_slug: str = "alex_hormozi"

    # Retrieval
    bm25_top_k: int = 40
    dense_top_k: int = 40
    merge_top_k: int = 60
    rerank_top_k: int = 8
    min_grounding_score: float = -0.5
    chunk_paragraphs: int = 3
    chunk_overlap: int = 1

    # Models
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    local_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_local_embeddings: bool = False
    use_local_reranker: bool = True

    # Server
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001"
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    return settings
