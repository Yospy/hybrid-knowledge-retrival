from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv()


class Settings(BaseSettings):
    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="OPENAI_EMBEDDING_MODEL",
    )
    openai_agent_model: str = Field(default="gpt-5.1", alias="OPENAI_AGENT_MODEL")
    artifacts_root: Path = Field(default=PROJECT_ROOT / "artifacts", alias="ARTIFACTS_ROOT")
    retrieve_base_url: str = Field(default="http://127.0.0.1:8000", alias="RETRIEVE_BASE_URL")
    retrieve_top_k: int = Field(default=4, alias="RETRIEVE_TOP_K")
    agent_session_db: Path = Field(
        default=PROJECT_ROOT / "artifacts" / "agent_sessions.sqlite",
        alias="AGENT_SESSION_DB",
    )
    hnsw_space: str = Field(default="cosine", alias="HNSW_SPACE")
    hnsw_m: int = Field(default=16, alias="HNSW_M")
    hnsw_ef_construction: int = Field(default=200, alias="HNSW_EF_CONSTRUCTION")
    hnsw_ef_search: int = Field(default=50, alias="HNSW_EF_SEARCH")

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        populate_by_name=True,
        extra="ignore",
    )


def get_settings() -> Settings:
    return Settings()
