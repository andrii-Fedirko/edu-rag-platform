from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["ollama", "openai", "mock"] = "mock"
    database_url: str = "sqlite:///./learning.db"
    chroma_dir: str = "./chroma_db"
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen3:4b-instruct"
    ollama_embed_model: str = "embeddinggemma:latest"
    ollama_timeout_sec: int = Field(default=120, ge=1)
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"
    top_k: int = Field(default=4, ge=1, le=20)
    max_input_chars: int = Field(default=8000, ge=100, le=50000)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
