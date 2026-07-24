from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)

    app_name: str = "PaperMind"
    app_env: str = "development"
    app_debug: bool = True
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    api_v1_prefix: str = "/api/v1"

    database_url: str = "sqlite:///./data/papermind.db"
    jwt_secret_key: str = "replace-me-in-env"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    data_dir: str = "./data"
    raw_data_dir: str = "./data/raw"
    processed_data_dir: str = "./data/processed"
    faiss_index_dir: str = "./data/faiss_index"
    upload_data_dir: str = "./data/uploads"
    eval_data_dir: str = "./data/eval"
    cache_dir: str = "./data/cache"
    max_upload_mb: int = 20

    vector_db: str = "faiss"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_target_tokens: int = 500
    chunk_overlap_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    retrieval_top_k: int = 20
    rerank_top_k: int = 5
    graph_similarity_threshold: float = 0.55

    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    groq_model: str = "llama-3.3-70b-versatile"
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 900
    llm_fallback_to_ollama: bool = True
    eval_llm_provider: str = "ollama"
    cache_ttl_seconds: int = 7200


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    for path_str in [
        settings.data_dir,
        settings.raw_data_dir,
        settings.processed_data_dir,
        settings.faiss_index_dir,
        settings.upload_data_dir,
        settings.eval_data_dir,
        settings.cache_dir,
    ]:
        Path(path_str).mkdir(parents=True, exist_ok=True)
    return settings
