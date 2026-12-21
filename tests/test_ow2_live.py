"""Unit and API tests for OW2 5v5 live meta estimator."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app
from src.ow2_live import OW2LiveService, empirical_bayes_winrate

client = TestClient(app)


def test_empirical_bayes_shrinkage_dampens_low_pickrate() -> None:
    low_pick = empirical_bayes_winrate(raw_winrate_pct=100.0, pickrate_pct=1.0, prior_strength=10.0)
    high_pick = empirical_bayes_winrate(raw_winrate_pct=100.0, pickrate_pct=40.0, prior_strength=10.0)
    assert 0.50 < low_pick < 0.60
    assert high_pick > low_pick


def test_ow2_snapshot_contains_heroes_and_maps() -> None:
    svc = OW2LiveService()
    assert len(svc.heroes_list) >= 40
    assert len(svc.maps_list) >= 30


def test_ow2_predict_is_strictly_antisymmetric_and_mirror_is_half() -> None:
    svc = OW2LiveService()
    blue = ["winston", "tracer", "genji", "ana", "kiriko"]
    red = ["ramattra", "sojourn", "cassidy", "baptiste", "lucio"]

    r1 = svc.predict_5v5(blue, red, region="asia", use_live=False)
    r2 = svc.predict_5v5(red, blue, region="asia", use_live=False)
    assert abs((r1["blue_win_probability"] + r2["blue_win_probability"]) - 1.0) < 1e-3

    rm = svc.predict_5v5(blue, blue, region="asia", use_live=False)
    assert abs(rm["blue_win_probability"] - 0.5) < 1e-6


def test_ow2_meta_and_predict_endpoints() -> None:
    meta_resp = client.get("/ow2/meta")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["hero_count"] >= 40
    assert "asia" in meta["regions"]

    pred_resp = client.post(
        "/ow2/predict",
        json={
            "blue_heroes": ["winston", "tracer", "genji", "ana", "kiriko"],
            "red_heroes": ["ramattra", "sojourn", "cassidy", "baptiste", "lucio"],
            "region": "asia",
            "use_live": False,
        },
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["format"] == "5v5"
    assert body["estimator_type"] == "live_meta_log_odds_empirical_bayes"
    assert 0.0 <= body["blue_win_probability"] <= 1.0


def test_ow2_predict_rejects_unknown_hero() -> None:
    resp = client.post(
        "/ow2/predict",
        json={
            "blue_heroes": ["fake_ow2_hero"],
            "red_heroes": ["winston"],
            "use_live": False,
        },
    )
    assert resp.status_code == 422
