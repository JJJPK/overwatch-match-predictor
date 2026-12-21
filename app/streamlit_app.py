"""Interactive Streamlit live demo for Overwatch Match Outcome Prediction."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import HERO_LIST, METRICS_DIR, PLOTS_DIR  # noqa: E402
from src.predictor import MODEL_LABELS, MatchPredictorService  # noqa: E402

st.set_page_config(
    page_title="Overwatch Match Outcome Predictor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = os.getenv("API_BASE_URL", "").rstrip("/")


@st.cache_resource
def get_local_service() -> MatchPredictorService:
    return MatchPredictorService()


def load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def hero_display_name(hero_meta: dict[str, Any], key: str) -> str:
    return hero_meta.get(key, {}).get("name", key.replace("_", " ").title())


def run_prediction(payload: dict[str, Any], local_svc: MatchPredictorService) -> dict[str, Any]:
    if API_BASE_URL:
        try:
            resp = httpx.post(f"{API_BASE_URL}/predict", json=payload, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            data["_backend"] = f"FastAPI ({API_BASE_URL})"
            return data
        except Exception:
            pass
    data = local_svc.predict(**payload)
    data["_backend"] = "Embedded local inference service"
    return data


def main() -> None:
    local_svc = get_local_service()
    hero_meta = local_svc.hero_metadata
    summary = load_json(METRICS_DIR / "benchmark_summary.json")
    cal_data = load_json(METRICS_DIR / "calibration_data.json")

    st.title("🎯 Overwatch Match Outcome Predictor")
    st.caption(
        "End-to-end MLOps project comparing Logistic Regression, XGBoost, LightGBM, "
        "and a Temperature-Scaled PyTorch Residual MLP on leak-free team composition features."
    )

    if not local_svc.is_ready:
        st.error("Trained model artifacts were not found. Run `python -m src.train` first.")
        return

    # Sidebar controls
    with st.sidebar:
        st.header("Inference Settings")
        model_options = local_svc.available_models()
        default_idx = (
            model_options.index(local_svc.default_model_key)
            if local_svc.default_model_key in model_options
            else 0
        )
        selected_model = st.selectbox(
            "Model",
            options=model_options,
            index=default_idx,
            format_func=lambda k: MODEL_LABELS.get(k, k),
        )
        st.markdown("---")
        st.subheader("Quick Presets")
        preset = st.radio(
            "Load iconic Overwatch comp matchup",
            options=["Custom", "Rush vs Double Shield", "Dive vs Poke", "Mirror Control"],
            index=0,
        )
        st.markdown("---")
        dataset_info = summary.get("dataset", {})
        if dataset_info:
            st.caption(f"**Dataset:** {dataset_info.get('total_usable_matches', 0):,} matches")
            dr = dataset_info.get("date_range", ["?", "?"])
            st.caption(f"**Date range:** {dr[0]} → {dr[1]}")
            st.caption(f"**Best model:** {summary.get('best_model', 'N/A')}")
            st.caption(f"**Metadata:** OverFast REST API ({dataset_info.get('heroes_enriched', 32)} heroes)")

    presets: dict[str, tuple[list[str], list[str]]] = {
        "Rush vs Double Shield": (
            ["reinhardt", "zarya", "mei", "reaper", "lucio", "moira"],
            ["orisa", "sigma", "hanzo", "widowmaker", "baptiste", "zenyatta"],
        ),
        "Dive vs Poke": (
            ["winston", "dva", "tracer", "genji", "lucio", "ana"],
            ["orisa", "sigma", "ashe", "hanzo", "baptiste", "mercy"],
        ),
        "Mirror Control": (
            ["reinhardt", "zarya", "mei", "mccree", "lucio", "ana"],
            ["reinhardt", "zarya", "mei", "mccree", "lucio", "ana"],
        ),
    }

    default_blue, default_red = presets.get(
        preset,
        (
            ["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"],
            ["orisa", "sigma", "reaper", "doomfist", "baptiste", "zenyatta"],
        ),
    )

    tab_predict, tab_bench, tab_mlops = st.tabs(
        ["⚔️ Live Match Predictor", "📊 Model Benchmarks & Calibration", "⚙️ MLOps Architecture"]
    )

    with tab_predict:
        col_blue, col_red = st.columns(2)
        with col_blue:
            st.subheader("🔵 Blue Team Composition")
            blue_heroes = st.multiselect(
                "Select 1–6 Blue heroes",
                options=list(HERO_LIST),
                default=default_blue,
                max_selections=6,
                format_func=lambda k: f"{hero_display_name(hero_meta, k)} ({hero_meta.get(k, {}).get('ow1_role', '').title()})",
                key=f"blue_{preset}",
            )
            blue_swaps = st.slider("Blue team hero swaps (adaptation)", 0, 10, 1, key="blue_swaps")

        with col_red:
            st.subheader("🔴 Red Team Composition")
            red_heroes = st.multiselect(
                "Select 1–6 Red heroes",
                options=list(HERO_LIST),
                default=default_red,
                max_selections=6,
                format_func=lambda k: f"{hero_display_name(hero_meta, k)} ({hero_meta.get(k, {}).get('ow1_role', '').title()})",
                key=f"red_{preset}",
            )
            red_swaps = st.slider("Red team hero swaps (adaptation)", 0, 10, 1, key="red_swaps")

        if not blue_heroes or not red_heroes:
            st.warning("Select at least 1 hero for both Blue and Red teams.")
        else:
            payload = {
                "blue_heroes": blue_heroes,
                "red_heroes": red_heroes,
                "blue_swaps": blue_swaps,
                "red_swaps": red_swaps,
                "model_key": selected_model,
            }
            result = run_prediction(payload, local_svc)

            blue_p = result["blue_win_probability"]
            red_p = result["red_win_probability"]

            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("🔵 Blue Win Probability", f"{blue_p * 100:.1f}%")
            m2.metric("🔴 Red Win Probability", f"{red_p * 100:.1f}%")
            winner_label = "🔵 Blue Favoured" if result["predicted_winner"] == "blue" else "🔴 Red Favoured"
            m3.metric("Predicted Edge", winner_label, f"{(max(blue_p, red_p) - 0.5) * 100:+.1f} pp")

            st.progress(blue_p, text=f"Blue {blue_p * 100:.1f}%  |  Red {red_p * 100:.1f}%  —  Model: {result['model_label']}")
            st.caption(f"Served via: `{result['_backend']}`")

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### Cross-Model Consensus (Blue Win %)")
                consensus_df = pd.DataFrame(
                    [
                        {
                            "Model": MODEL_LABELS.get(k, k),
                            "Blue Win %": round(v * 100, 2),
                        }
                        for k, v in result["all_models_blue_prob"].items()
                    ]
                )
                fig, ax = plt.subplots(figsize=(6, 3.2))
                colors = ["#3b82f6" if v >= 50 else "#ef4444" for v in consensus_df["Blue Win %"]]
                bars = ax.barh(consensus_df["Model"], consensus_df["Blue Win %"], color=colors, height=0.55)
                ax.axvline(50.0, color="#64748b", linestyle="--", linewidth=1)
                ax.set_xlim(0, 100)
                ax.set_xlabel("Blue Win Probability (%)")
                for bar, val in zip(bars, consensus_df["Blue Win %"]):
                    ax.text(min(val + 1.5, 91), bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9, fontweight="bold")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c_right:
                st.markdown("#### Key Matchup Drivers (Log-Odds)")
                drivers = result.get("top_drivers", [])
                if drivers:
                    drv_df = pd.DataFrame(drivers).iloc[::-1]
                    fig, ax = plt.subplots(figsize=(6, 3.2))
                    bar_colors = ["#3b82f6" if f == "blue" else "#ef4444" for f in drv_df["favors"]]
                    ax.barh(drv_df["label"], drv_df["log_odds_contribution"], color=bar_colors, height=0.6)
                    ax.axvline(0.0, color="#334155", linewidth=1)
                    ax.set_xlabel("← Favors Red   |   Log-Odds Contribution   |   Favors Blue →")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("Mirror matchup — antisymmetric feature differences are zero (50/50).")

    with tab_bench:
        st.subheader("Chronological Held-Out Test Set Benchmarks")
        if summary.get("metrics"):
            rows = []
            for model_name, m in summary["metrics"].items():
                rows.append(
                    {
                        "Model": f"⭐ {model_name}" if model_name == summary.get("best_model") else model_name,
                        "ROC-AUC ↑": m["roc_auc"],
                        "Log-Loss ↓": m["log_loss"],
                        "Brier Score ↓": m["brier_score"],
                        "ECE (10-bin) ↓": m["ece"],
                        "Accuracy ↑": m["accuracy"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            uncal = summary.get("pytorch_uncalibrated_metrics")
            temp = summary.get("pytorch_temperature")
            if uncal and temp:
                st.info(
                    f"**Temperature Scaling Effect (PyTorch ResMLP, T={temp:.3f}):** "
                    f"Log-Loss improved from `{uncal['log_loss']:.4f}` → "
                    f"`{summary['metrics']['PyTorch ResMLP (Calibrated)']['log_loss']:.4f}`, "
                    f"ECE changed from `{uncal['ece']:.4f}` → "
                    f"`{summary['metrics']['PyTorch ResMLP (Calibrated)']['ece']:.4f}`."
                )

        p1, p2 = st.columns(2)
        with p1:
            if (PLOTS_DIR / "calibration_curve.png").exists():
                st.image(str(PLOTS_DIR / "calibration_curve.png"), caption="Calibration Curve (Reliability Diagram)")
            elif cal_data:
                st.json(cal_data)
        with p2:
            if (PLOTS_DIR / "roc_curves.png").exists():
                st.image(str(PLOTS_DIR / "roc_curves.png"), caption="ROC Curves — Test Set")

        if (PLOTS_DIR / "model_comparison.png").exists():
            st.image(str(PLOTS_DIR / "model_comparison.png"), caption="Metric Comparison Across All 4 Models")
        if (PLOTS_DIR / "hero_impact.png").exists():
            st.image(str(PLOTS_DIR / "hero_impact.png"), caption="Standardized Hero Win-Impact Weights")

    with tab_mlops:
        st.subheader("System Design & Data Integrity Choices")
        st.markdown(
            """
            - **Zero Data Leakage:** Outcome-derived telemetry (`won_fights`, `blue_won_fights`, `red_won_fights`, `duration`)
              is strictly excluded from the feature pipeline.
            - **Chronological Split (70 / 15 / 15):** Older matches train the models; the newest 15% evaluate
              forward generalization across patches and shifting metas.
            - **Side-Bias Correction (Antisymmetry):** Voluntary match uploads (OverTrack.gg) skew Blue win rate
              to ~55.6%. Using antisymmetric features (`f(Blue) - f(Red)`) paired with symmetric team-swap
              augmentation enforces `P(A beats B) + P(B beats A) ≈ 1.0`.
            - **Live REST Metadata Integration:** Hero display names, portraits, and roles are synced from the
              public [OverFast API](https://overfast-api.tekrop.fr/) with graceful local fallback.
            - **Production Serving:** FastAPI (`/health`, `/heroes`, `/model-info`, `/predict`), Pydantic v2 validation,
              Docker containerization, and GitHub Actions CI (`ruff` + `pytest` + `docker build`).
            """
        )


if __name__ == "__main__":
    main()
