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
from src.ow2_live import DIVISIONS, GAMEMODES, PLATFORMS, REGIONS, OW2LiveService  # noqa: E402
from src.owcs import OWCSService  # noqa: E402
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


@st.cache_resource
def get_ow2_service() -> OW2LiveService:
    return OW2LiveService()


@st.cache_resource
def get_owcs_service() -> OWCSService:
    return OWCSService()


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

    ow2_svc = get_ow2_service()
    owcs_svc = get_owcs_service()
    tab_ow2, tab_owcs, tab_predict, tab_bench, tab_mlops = st.tabs(
        [
            "🔥 OW2 5v5 Live Meta",
            "🏆 OWCS 2026 Pro",
            "⚔️ ML Predictor (6v6)",
            "📊 Model Benchmarks & Calibration",
            "⚙️ MLOps Architecture",
        ]
    )

    with tab_owcs:
        st.subheader("OWCS 2026 Pro Esports — Elo Predictor & Hero Ban Analytics")
        st.caption(
            f"Ingested **{len(owcs_svc.matches)} real OWCS 2026 series** across "
            f"**{len(owcs_svc.tournaments)} tournaments** via the Liquipedia Overwatch Wiki API "
            "(World Finals, Midseason Championship, Champions Clash, EMEA / NA / Korea Stage 3)."
        )

        owcs_teams = owcs_svc.teams
        if len(owcs_teams) >= 2:
            tc1, tc2 = st.columns(2)
            with tc1:
                team1 = st.selectbox("🔵 Team 1", options=owcs_teams, index=0, key="owcs_t1")
            with tc2:
                team2 = st.selectbox(
                    "🔴 Team 2",
                    options=owcs_teams,
                    index=min(1, len(owcs_teams) - 1),
                    key="owcs_t2",
                )

            owcs_pred = owcs_svc.predict_match(team1, team2)
            p1 = owcs_pred["team1_win_probability"]
            p2 = owcs_pred["team2_win_probability"]
            h2h = owcs_pred["head_to_head"]

            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric(f"🔵 {owcs_pred['team1']}", f"{p1 * 100:.1f}%", f"Elo {owcs_pred['team1_elo']}")
            pm2.metric(f"🔴 {owcs_pred['team2']}", f"{p2 * 100:.1f}%", f"Elo {owcs_pred['team2_elo']}")
            pm3.metric("Elo Diff", f"{owcs_pred['elo_diff']:+.1f}")
            pm4.metric("H2H (2026)", f"{h2h['team1_wins']} - {h2h['team2_wins']}", f"{h2h['matches_played']} series")
            st.progress(p1, text=f"{owcs_pred['team1']} {p1 * 100:.1f}%  |  {owcs_pred['team2']} {p2 * 100:.1f}%")

        lb_col, ban_col = st.columns(2)
        with lb_col:
            st.markdown("#### 📊 OWCS 2026 Chronological Elo Rankings")
            st.dataframe(
                pd.DataFrame(owcs_svc.leaderboard()).rename(
                    columns={
                        "rank": "#",
                        "team": "Team",
                        "elo": "Elo",
                        "wins": "W",
                        "losses": "L",
                        "win_rate_pct": "Win %",
                        "map_diff": "Map ±",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        with ban_col:
            st.markdown("#### 🚫 Top Pro Hero Bans (OWCS 2026)")
            bans = owcs_svc.top_bans(12)
            if bans:
                ban_df = pd.DataFrame(bans).iloc[::-1]
                fig, ax = plt.subplots(figsize=(6, 4.2))
                ax.barh(ban_df["hero"], ban_df["ban_rate_pct"], color="#f97316", height=0.65)
                ax.set_xlabel("Ban Rate (% of parsed maps)")
                for i, (rate, cnt) in enumerate(zip(ban_df["ban_rate_pct"], ban_df["bans"])):
                    ax.text(rate + 0.3, i, f"{rate:.1f}% ({cnt})", va="center", fontsize=8)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with st.expander("🗓️ Recent Parsed OWCS 2026 Matches"):
            recent_rows = [
                {
                    "Date": m["date"],
                    "Tournament": m["tournament"],
                    "Team 1": m["team1"],
                    "Score": f"{m['score1']} - {m['score2']}",
                    "Team 2": m["team2"],
                    "Winner": m["winner"],
                }
                for m in reversed(owcs_svc.matches[-25:])
            ]
            st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)

    with tab_ow2:
        st.subheader("Overwatch 2 (5v5) Live Matchup Estimator — OverFast API")
        st.caption(
            "Pulls live hero **winrate, pickrate, and banrate** for all **55 OW2 heroes** across "
            "**59 maps** from OverFast API, regularized with **Empirical Bayes shrinkage** toward 50% "
            "(since Blizzard does not expose individual 5v5 match histories)."
        )

        f1, f2, f3, f4, f5 = st.columns(5)
        with f1:
            ow2_region = st.selectbox("Region", options=list(REGIONS), index=0, key="ow2_region")
        with f2:
            ow2_platform = st.selectbox("Platform", options=list(PLATFORMS), index=0, key="ow2_platform")
        with f3:
            ow2_mode = st.selectbox("Mode", options=list(GAMEMODES), index=0, key="ow2_mode")
        with f4:
            ow2_div = st.selectbox("Tier", options=list(DIVISIONS), index=0, key="ow2_div")
        with f5:
            map_keys = ["all"] + [m["key"] for m in ow2_svc.maps_list]
            ow2_map = st.selectbox(
                "Map",
                options=map_keys,
                index=0,
                format_func=lambda k: "All Maps" if k == "all" else ow2_svc.maps_by_key.get(k, {}).get("name", k),
                key="ow2_map",
            )

        ow2_prior = st.slider(
            "Empirical Bayes prior strength (shrinks low-pickrate noise toward 50%)",
            min_value=0.0,
            max_value=40.0,
            value=10.0,
            step=1.0,
            key="ow2_prior",
        )

        ow2_hero_keys = sorted(ow2_svc.heroes_by_key.keys())

        def _ow2_label(k: str) -> str:
            h = ow2_svc.heroes_by_key.get(k, {})
            return f"{h.get('name', k.title())} ({h.get('role', '').title()})"

        col_b5, col_r5 = st.columns(2)
        with col_b5:
            st.markdown("#### 🔵 Blue Team (5v5)")
            ow2_blue = st.multiselect(
                "Select 1–5 Blue OW2 heroes",
                options=ow2_hero_keys,
                default=[k for k in ["winston", "tracer", "genji", "ana", "kiriko"] if k in ow2_hero_keys],
                max_selections=5,
                format_func=_ow2_label,
                key="ow2_blue",
            )
        with col_r5:
            st.markdown("#### 🔴 Red Team (5v5)")
            ow2_red = st.multiselect(
                "Select 1–5 Red OW2 heroes",
                options=ow2_hero_keys,
                default=[k for k in ["ramattra", "sojourn", "cassidy", "baptiste", "lucio"] if k in ow2_hero_keys],
                max_selections=5,
                format_func=_ow2_label,
                key="ow2_red",
            )

        if not ow2_blue or not ow2_red:
            st.warning("Select at least 1 hero for both Blue and Red teams.")
        else:
            ow2_res = ow2_svc.predict_5v5(
                blue_heroes=ow2_blue,
                red_heroes=ow2_red,
                platform=ow2_platform,
                gamemode=ow2_mode,
                region=ow2_region,
                competitive_division=ow2_div,
                map_key=ow2_map,
                prior_strength=ow2_prior,
                use_live=True,
            )
            bp5 = ow2_res["blue_win_probability"]
            rp5 = ow2_res["red_win_probability"]

            st.markdown("---")
            k1, k2, k3 = st.columns(3)
            k1.metric("🔵 Blue Win Probability (5v5)", f"{bp5 * 100:.1f}%")
            k2.metric("🔴 Red Win Probability (5v5)", f"{rp5 * 100:.1f}%")
            k3.metric("Data Source", ow2_res["data_source"].replace("_", " ").title())
            st.progress(bp5, text=f"Blue {bp5 * 100:.1f}%  |  Red {rp5 * 100:.1f}%  (Empirical Bayes Log-Odds)")

            rc1, rc2 = st.columns(2)
            with rc1:
                st.markdown("##### 🔵 Blue Roster Breakdown")
                st.dataframe(
                    pd.DataFrame(ow2_res["blue_roster"])[
                        ["name", "role", "raw_winrate_pct", "adjusted_winrate_pct", "pickrate_pct", "banrate_pct"]
                    ].rename(
                        columns={
                            "name": "Hero",
                            "role": "Role",
                            "raw_winrate_pct": "Raw WR %",
                            "adjusted_winrate_pct": "Bayes WR %",
                            "pickrate_pct": "Pick %",
                            "banrate_pct": "Ban %",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            with rc2:
                st.markdown("##### 🔴 Red Roster Breakdown")
                st.dataframe(
                    pd.DataFrame(ow2_res["red_roster"])[
                        ["name", "role", "raw_winrate_pct", "adjusted_winrate_pct", "pickrate_pct", "banrate_pct"]
                    ].rename(
                        columns={
                            "name": "Hero",
                            "role": "Role",
                            "raw_winrate_pct": "Raw WR %",
                            "adjusted_winrate_pct": "Bayes WR %",
                            "pickrate_pct": "Pick %",
                            "banrate_pct": "Ban %",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            recs = ow2_res.get("swap_recommendations_for_blue", [])
            if recs:
                st.markdown("##### 💡 Top Role-Matched Swap Suggestions (Blue Team)")
                st.dataframe(
                    pd.DataFrame(recs)[
                        ["role", "replace_name", "suggest_name", "winrate_lift_pp", "suggested_adj_winrate_pct", "suggested_pickrate_pct"]
                    ].rename(
                        columns={
                            "role": "Role",
                            "replace_name": "Replace",
                            "suggest_name": "Swap To",
                            "winrate_lift_pp": "Est. Lift (pp)",
                            "suggested_adj_winrate_pct": "Bayes WR %",
                            "suggested_pickrate_pct": "Pick %",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            with st.expander("📋 Full Live Hero Meta Table (Selected Region / Tier / Map)"):
                full_stats, _ = ow2_svc.get_hero_stats(
                    platform=ow2_platform,
                    gamemode=ow2_mode,
                    region=ow2_region,
                    competitive_division=ow2_div,
                    map_key=ow2_map,
                    use_live=True,
                )
                meta_rows = []
                for hkey, st_row in full_stats.items():
                    hmeta = ow2_svc.heroes_by_key.get(hkey, {})
                    meta_rows.append(
                        {
                            "Hero": hmeta.get("name", hkey.title()),
                            "Role": hmeta.get("role", "").title(),
                            "Winrate %": st_row.get("winrate", 0.0),
                            "Pickrate %": st_row.get("pickrate", 0.0),
                            "Banrate %": st_row.get("banrate", 0.0),
                        }
                    )
                if meta_rows:
                    st.dataframe(
                        pd.DataFrame(meta_rows).sort_values("Winrate %", ascending=False),
                        use_container_width=True,
                        hide_index=True,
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
                method = result.get("explanation_method", "linear_log_odds_approx")
                base_val = result.get("shap_base_value", 0.0)
                if method == "exact_treeshap_lightgbm":
                    exp_title = "#### Exact TreeSHAP Drivers (LightGBM)"
                elif method == "exact_treeshap_xgboost":
                    exp_title = "#### Exact TreeSHAP Drivers (XGBoost)"
                elif method == "exact_linear_logreg":
                    exp_title = "#### Exact Log-Odds Drivers (LogReg)"
                else:
                    exp_title = "#### Key Matchup Drivers (Linear Approx.)"
                st.markdown(exp_title)
                drivers = result.get("top_drivers", [])
                if drivers:
                    drv_df = pd.DataFrame(drivers).iloc[::-1]
                    fig, ax = plt.subplots(figsize=(6, 3.2))
                    bar_colors = ["#3b82f6" if f == "blue" else "#ef4444" for f in drv_df["favors"]]
                    ax.barh(drv_df["label"], drv_df["log_odds_contribution"], color=bar_colors, height=0.6)
                    ax.axvline(0.0, color="#334155", linewidth=1)
                    ax.set_xlabel("← Favors Red   |   SHAP Log-Odds Impact   |   Favors Blue →")
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                    st.caption(f"Method: `{method}` · Base value (log-odds): `{base_val:+.4f}`")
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
