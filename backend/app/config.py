from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///./data/paperpilot.db"
    data_dir: Path = Path("data")
    ragflow_url: str = "http://localhost:8080"
    ragflow_api_key: str = ""
    ragflow_dataset_id: str = ""
    ragflow_version: str = "v1.0.0-rc2"
    ragflow_embedding_model: str = ""
    ragflow_rerank_id: str = ""
    # Enable only after the pinned deployment's page origin has been checked against a PDF.
    ragflow_position_page_base: int | None = Field(default=None, ge=0, le=1)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_max_tokens: int = Field(default=4096, ge=256, le=16384)
    llm_thinking: Literal["enabled", "disabled"] | None = None
    max_context_chars: int = Field(default=32000, ge=4000, le=120000)
    request_timeout: float = Field(default=90, gt=0)
    llm_max_retries: int = Field(default=1, ge=0, le=2)
    parse_timeout: float = Field(default=1800, gt=0)
    max_upload_mb: int = Field(default=30, ge=1, le=100)
    retrieval_candidates: int = Field(default=30, ge=8)
    retrieval_keep: int = Field(default=8, ge=1, le=8)
    query_expansion: bool = True
    question_planning: bool = True
    fact_slot_coverage: bool = True
    local_pdf_evidence: bool = True
    numeric_guard: bool = True
    max_tool_calls: int = Field(default=10, ge=3, le=10)
    max_retrieval_rounds: int = Field(default=3, ge=1, le=3)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @field_validator("ragflow_position_page_base", "llm_thinking", mode="before")
    @classmethod
    def blank_page_base(cls, value):
        return None if value == "" else value


@lru_cache
def get_settings() -> Settings:
    return Settings()
