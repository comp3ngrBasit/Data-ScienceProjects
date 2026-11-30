import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def settings():
    from scrip.config import get_settings
    return get_settings()


@pytest.fixture(scope="session")
def artifacts_ready(settings):
    need = [settings.models_dir / "delay_model.joblib", settings.processed_dir / "order_features.parquet"]
    if not all(p.exists() for p in need):
        pytest.skip("trained artifacts not present – run `python -m scrip.pipelines.cli all --offline` first")
    return True
