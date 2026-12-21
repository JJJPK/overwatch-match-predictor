"""Integration tests for FastAPI inference endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")
    assert "models_loaded" in body


def test_heroes_endpoint() -> None:
    resp = client.get("/heroes")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 32
    assert "reinhardt" in body["heroes"]


def test_predict_rejects_unknown_hero() -> None:
    resp = client.post(
        "/predict",
        json={
            "blue_heroes": ["not_a_real_hero"],
            "red_heroes": ["reinhardt"],
        },
    )
    assert resp.status_code == 422


def test_predict_valid_and_symmetric_when_models_present() -> None:
    health = client.get("/health").json()
    if health["status"] != "ok":
        return

    blue = ["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"]
    red = ["orisa", "sigma", "reaper", "doomfist", "baptiste", "zenyatta"]

    r1 = client.post("/predict", json={"blue_heroes": blue, "red_heroes": red, "model_key": "logreg"})
    r2 = client.post("/predict", json={"blue_heroes": red, "red_heroes": blue, "model_key": "logreg"})
    assert r1.status_code == 200
    assert r2.status_code == 200
    b1 = r1.json()
    b2 = r2.json()
    assert 0.0 <= b1["blue_win_probability"] <= 1.0
    assert abs((b1["blue_win_probability"] + b2["blue_win_probability"]) - 1.0) < 1e-3
    assert abs((b1["blue_win_probability"] + b1["red_win_probability"]) - 1.0) < 1e-3
