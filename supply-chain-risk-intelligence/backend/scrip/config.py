"""Central configuration (12-factor: everything overridable via environment / .env)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), env_prefix="SCRIP_", extra="ignore")

    # Storage
    database_url: str = f"sqlite:///{(ROOT / 'data' / 'scrip.db').as_posix()}"
    redis_url: str | None = None  # e.g. redis://localhost:6379/0 ; falls back to in-process cache
    data_dir: Path = ROOT / "data"
    artifacts_dir: Path = ROOT / "artifacts"
    mlflow_tracking_uri: str = f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}"
    mlflow_artifact_root: str = (ROOT / "mlruns" / "artifacts").as_uri()

    # External APIs (all optional; pipelines degrade gracefully and record failures)
    comtrade_api_key: str | None = None          # https://comtradedeveloper.un.org (free tier); preview API used without key
    noaa_user_agent: str = "scrip-supply-chain-risk (contact: ops@example.com)"  # api.weather.gov requires a UA
    kaggle_username: str | None = None
    kaggle_key: str | None = None
    anthropic_api_key: str | None = None         # optional LLM extraction for NLP risk pipeline
    llm_model: str = "claude-haiku-5-5"
    http_timeout_s: float = 30.0
    http_max_retries: int = 4

    # App
    api_cors_origins: str = "*"
    random_seed: int = 42
    mc_default_scenarios: int = 10_000

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    (ROOT / "mlruns").mkdir(exist_ok=True)
    for d in (s.processed_dir, s.synthetic_dir, s.models_dir, s.reports_dir, s.raw_dir / "api_cache"):
        d.mkdir(parents=True, exist_ok=True)
    return s
