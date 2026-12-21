"""Tests verifying exact native TreeSHAP additivity for LightGBM and XGBoost."""

from __future__ import annotations

import math

import numpy as np
import xgboost as xgb
from fastapi.testclient import TestClient

from api.main import app
from src.features import build_antisymmetric_features, summarize_static_roster
from src.predictor import MatchPredictorService

client = TestClient(app)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def test_lightgbm_treeshap_additivity() -> None:
    svc = MatchPredictorService()
    if "lightgbm" not in svc.models:
        return
    blue = summarize_static_roster(["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"])
    red = summarize_static_roster(["orisa", "sigma", "reaper", "doomfist", "baptiste", "zenyatta"])
    x = build_antisymmetric_features(blue, red).reshape(1, -1)

    model = svc.models["lightgbm"]
    prob = float(model.predict_proba(x)[0, 1])
    shap_row = model.predict(x, pred_contrib=True)[0]
    reconstructed = _sigmoid(float(np.sum(shap_row)))
    assert abs(prob - reconstructed) < 1e-5


def test_xgboost_treeshap_additivity() -> None:
    svc = MatchPredictorService()
    if "xgboost" not in svc.models:
        return
    blue = summarize_static_roster(["winston", "dva", "tracer", "genji", "lucio", "ana"])
    red = summarize_static_roster(["orisa", "sigma", "ashe", "hanzo", "baptiste", "mercy"])
    x = build_antisymmetric_features(blue, red).reshape(1, -1)

    model = svc.models["xgboost"]
    prob = float(model.predict_proba(x)[0, 1])
    iter_range = (
        (0, model.best_iteration + 1)
        if getattr(model, "best_iteration", None) is not None
        else (0, 0)
    )
    shap_row = model.get_booster().predict(
        xgb.DMatrix(x), pred_contribs=True, iteration_range=iter_range
    )[0]
    reconstructed = _sigmoid(float(np.sum(shap_row)))
    assert abs(prob - reconstructed) < 1e-5


def test_predict_api_returns_treeshap_metadata() -> None:
    resp = client.post(
        "/predict",
        json={
            "blue_heroes": ["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"],
            "red_heroes": ["orisa", "sigma", "reaper", "doomfist", "baptiste", "zenyatta"],
            "model_key": "lightgbm",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["explanation_method"] == "exact_treeshap_lightgbm"
    assert isinstance(body["shap_base_value"], float)
    assert len(body["top_drivers"]) > 0
