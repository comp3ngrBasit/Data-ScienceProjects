import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(artifacts_ready):
    from scrip.api.main import app
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("path", ["/api/health", "/api/overview", "/api/risk/countries", "/api/suppliers?limit=5",
                                  "/api/shipments/predictions?limit=5", "/api/scenarios/presets", "/api/models",
                                  "/api/causal", "/api/data/provenance"])
def test_get_endpoints(client, path):
    r = client.get(path)
    assert r.status_code == 200, r.text


def test_simulate_and_compare(client):
    r = client.post("/api/simulate", json={"scenario": {"name": "t", "safety_stock_days": 10}, "n": 1000, "save": False})
    assert r.status_code == 200 and r.json()["expected_loss"] >= 0
    r = client.post("/api/simulate/compare", json={"scenario": {"chokepoint_prob": {"Panama Canal": 1}}, "n": 1000})
    assert r.status_code == 200 and "delta" in r.json()


def test_validation_errors(client):
    assert client.post("/api/simulate", json={"n": 10}).status_code == 422
    assert client.get("/api/suppliers?sort=__nope__").status_code == 400
    assert client.get("/api/suppliers/NOPE").status_code == 404


def test_nlp_endpoint(client):
    r = client.post("/api/nlp/extract", json={"texts": ["Port strike in Busan"]})
    assert r.status_code == 200 and r.json()[0]["risks"][0]["category"] == "labor"
