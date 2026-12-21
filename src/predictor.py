"""Unified inference service shared by FastAPI and Streamlit."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import torch

from src.config import HERO_LIST, METRICS_DIR, MODELS_DIR
from src.data_ingest import load_hero_metadata
from src.features import (
    FEATURE_NAMES,
    build_antisymmetric_features,
    summarize_static_roster,
)
from src.models import OverwatchWinNet

MODEL_LABELS: dict[str, str] = {
    "logreg": "Logistic Regression",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "pytorch_resmlp": "PyTorch ResMLP (Calibrated)",
}


class MatchPredictorService:
    """Loads trained models & metadata and serves calibrated win-probability predictions."""

    def __init__(self) -> None:
        self.hero_metadata = load_hero_metadata()
        self.summary: dict[str, Any] = {}
        summary_path = METRICS_DIR / "benchmark_summary.json"
        if summary_path.exists():
            self.summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.default_model_key: str = self.summary.get("best_model_key", "xgboost")
        self.models: dict[str, Any] = {}
        self.pytorch_scaler: Any = None
        self.pytorch_temperature: float = 1.0
        self._load_models()

    def _load_models(self) -> None:
        for key in ("logreg", "xgboost", "lightgbm"):
            path = MODELS_DIR / f"{key}.joblib"
            if path.exists():
                self.models[key] = joblib.load(path)

        pt_path = MODELS_DIR / "pytorch_resmlp.pt"
        scaler_path = MODELS_DIR / "pytorch_scaler.joblib"
        if pt_path.exists() and scaler_path.exists():
            ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
            net = OverwatchWinNet(
                input_dim=ckpt["input_dim"],
                hidden_dim=ckpt["hidden_dim"],
                dropout=ckpt["dropout"],
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.models["pytorch_resmlp"] = net
            self.pytorch_scaler = joblib.load(scaler_path)
            self.pytorch_temperature = float(ckpt.get("temperature", 1.0))

    @property
    def is_ready(self) -> bool:
        return len(self.models) > 0

    def available_models(self) -> list[str]:
        return list(self.models.keys())

    def _predict_single_proba(self, model_key: str, x: np.ndarray) -> float:
        x_2d = x.reshape(1, -1)
        if model_key == "pytorch_resmlp":
            x_s = self.pytorch_scaler.transform(x_2d).astype(np.float32)
            with torch.no_grad():
                logit = float(self.models[model_key](torch.tensor(x_s)).item())
            return float(1.0 / (1.0 + np.exp(-(logit / self.pytorch_temperature))))
        return float(self.models[model_key].predict_proba(x_2d)[0, 1])

    def _explain_features(self, x: np.ndarray, top_k: int = 8) -> list[dict[str, Any]]:
        """Approximate per-feature log-odds contribution using the standardized LogReg weights."""
        if "logreg" not in self.models:
            return []
        pipe = self.models["logreg"]
        scaler = pipe.named_steps["scaler"]
        clf = pipe.named_steps["clf"]
        x_scaled = scaler.transform(x.reshape(1, -1))[0]
        contribs = x_scaled * clf.coef_[0]
        order = np.argsort(np.abs(contribs))[::-1][:top_k]
        items: list[dict[str, Any]] = []
        for idx in order:
            if abs(contribs[idx]) < 1e-4:
                continue
            fname = FEATURE_NAMES[idx]
            display = (
                self.hero_metadata.get(fname.replace("hero_diff_", ""), {}).get(
                    "name", fname.replace("hero_diff_", "").title()
                )
                if fname.startswith("hero_diff_")
                else fname.replace("_diff", "").replace("_", " ").title()
            )
            items.append(
                {
                    "feature": fname,
                    "label": display,
                    "value": round(float(x[idx]), 4),
                    "log_odds_contribution": round(float(contribs[idx]), 4),
                    "favors": "blue" if contribs[idx] > 0 else "red",
                }
            )
        return items

    def predict(
        self,
        blue_heroes: list[str],
        red_heroes: list[str],
        blue_swaps: int = 0,
        red_swaps: int = 0,
        blue_unique_heroes: int | None = None,
        red_unique_heroes: int | None = None,
        model_key: str | None = None,
    ) -> dict[str, Any]:
        """Predict Blue vs Red win probability with optional model selection."""
        if not self.is_ready:
            raise RuntimeError("No trained models found. Run `python -m src.train` first.")

        chosen_key = model_key or self.default_model_key
        if chosen_key not in self.models:
            chosen_key = self.available_models()[0]

        blue_vec = summarize_static_roster(
            blue_heroes, num_swaps=blue_swaps, estimated_unique_heroes=blue_unique_heroes
        )
        red_vec = summarize_static_roster(
            red_heroes, num_swaps=red_swaps, estimated_unique_heroes=red_unique_heroes
        )
        x = build_antisymmetric_features(blue_vec, red_vec)

        blue_win_prob = self._predict_single_proba(chosen_key, x)
        red_win_prob = 1.0 - blue_win_prob

        all_model_probs = {
            k: round(self._predict_single_proba(k, x), 4) for k in self.available_models()
        }

        return {
            "model_used": chosen_key,
            "model_label": MODEL_LABELS.get(chosen_key, chosen_key),
            "blue_win_probability": round(blue_win_prob, 4),
            "red_win_probability": round(red_win_prob, 4),
            "predicted_winner": "blue" if blue_win_prob >= 0.5 else "red",
            "confidence": round(max(blue_win_prob, red_win_prob), 4),
            "all_models_blue_prob": all_model_probs,
            "top_drivers": self._explain_features(x, top_k=8),
            "supported_heroes_count": len(HERO_LIST),
        }
