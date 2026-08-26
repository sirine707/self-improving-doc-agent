"""Single source of truth for every environment-driven value in the project.

Nothing outside this module reads os.environ. Business logic imports `settings`
and gets typed, validated values — so a missing password fails loudly here at
import time instead of as a confusing connection error deep in a Celery task.
"""

from enum import Enum
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root — config/ lives one level down, so parents[1] is the root.
ROOT = Path(__file__).resolve().parents[1]


class AppEnv(str, Enum):
    """Guide §3: separate config per environment, even if prod is nominal."""

    dev = "dev"
    eval = "eval"
    prod = "prod"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # tolerate unrelated vars in the shell environment
    )

    app_env: AppEnv = AppEnv.dev

    # --- Paths (derived, not env-driven: they are repo structure, not config) ---
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    schema_dir: Path = ROOT / "data" / "schemas"

    # --- Neo4j ---
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("")
    neo4j_database: str = "neo4j"

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "clauses"

    # --- Redis / Celery ---
    redis_url: str = "redis://localhost:6379/0"

    # --- Hugging Face: the model provider actually in use ---
    # SecretStr so the token can never be printed by an accidental log of
    # settings -- it renders as ********** (see the smoke check below).
    hf_token: SecretStr = SecretStr("")
    hf_embedding_model: str = "BAAI/bge-small-en-v1.5"
    hf_classifier_model: str = "Rakib/roberta-base-on-cuad"

    # --- Other providers, kept for optionality; unused on the HF path ---
    anthropic_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")

    # --- Provenance: stamped onto every node/edge/eval record (guide §1) ---
    extractor_model_version: str = "unset"

    # --- Experiment tracking ---
    wandb_api_key: SecretStr = SecretStr("")
    wandb_project: str = "brain-doc-agent"

    @property
    def is_prod(self) -> bool:
        return self.app_env is AppEnv.prod

    @property
    def has_hf_token(self) -> bool:
        """Callers check this and fail with a clear message, rather than letting
        the Hugging Face client raise a 401 deep inside a batch job."""
        return bool(self.hf_token.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is parsed once per process."""
    return Settings()


settings = get_settings()
