# Overwatch Match Outcome Predictor (End-to-End MLOps)

Tri-mode **Overwatch 2 (5v5 Live Meta)**, **OWCS 2026 Pro Esports**, & **Historical Match Benchmark (39,733 matches)** MLOps project:
1. **🔥 OW2 5v5 Live Meta Mode (`OverFast REST API`)** — Fetches live hero **winrates, pickrates, and banrates** for **55 OW2 heroes** across **59 maps**, sliced by region (`asia` / `americas` / `europe`), platform, and competitive tier (`bronze` → `grandmaster`). Uses **Empirical Bayes shrinkage** toward a 50% prior and symmetric **log-odds aggregation** to estimate 5v5 matchups and suggest role-matched hero swaps.
2. **🏆 OWCS 2026 Pro Esports Mode (`Liquipedia Overwatch Wiki API`)** — Parses real **OWCS 2026** tournament series (**69 matches** across World Finals, Midseason Championship, Champions Clash, EMEA / NA / Korea Stage 3), computes chronological **Elo power rankings**, tracks **pro hero bans**, and serves head-to-head series win probabilities.
3. **⚔️ Verified Supervised ML Benchmark (`39,733 Real Matches`)** — Trains and compares **Logistic Regression**, **XGBoost**, **LightGBM**, and a **PyTorch Residual MLP** with chronological splits, antisymmetric features, calibration curves, **FastAPI**, **Docker**, **GitHub Actions CI**, and **Streamlit**.

🚀 **Live Demo:** [overwatch-match-predictor-karwuvgdguklduc2za5khd.streamlit.app](https://overwatch-match-predictor-karwuvgdguklduc2za5khd.streamlit.app/)

![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResMLP-EE4C2C?logo=pytorch&logoColor=white)

---

## Architecture

```mermaid
flowchart LR
    Z["Zenodo OverTrack Dataset\n(39,733 usable 6v6 matches)"] --> I["src/data_ingest.py"]
    O["OverFast REST API\n(55 OW2 heroes, 59 maps, live stats)"] --> OW2["src/ow2_live.py\nEmpirical Bayes Log-Odds\n5v5 Estimator + Swap Recs"]
    L["Liquipedia Wiki API\n(69 OWCS 2026 pro series + bans)"] --> OWCS["src/owcs.py\nChronological Elo Ratings\n+ Pro Hero Ban Analytics"]
    I --> F["src/features.py\n38 leak-free antisymmetric features"]
    F --> T["src/train.py\nChronological 70/15/15 split\n+ symmetric swap aug"]
    T --> M["artifacts/models/\nLogReg | XGBoost | LightGBM | PyTorch ResMLP"]
    M --> API["api/main.py\nFastAPI + Pydantic v2\n(/predict, /ow2/predict, /owcs/predict)"]
    OW2 --> API
    OWCS --> API
    API --> UI["app/streamlit_app.py\nOW2 5v5 + OWCS + ML Diagnostics"]
```

---

## Key ML Engineering & Data Integrity Decisions

- **Zero Target Leakage:** Outcome-derived columns (`won_fights`, `blue_won_fights`, `red_won_fights`, `duration`) are strictly excluded from the feature pipeline.
- **Chronological Evaluation Split (70 / 15 / 15):** Models train on the oldest 27,813 matches, validate on the next 5,960, and are evaluated on the newest **5,960** matches (`2020-02-14` → `2020-05-26`) to avoid future patch/meta leakage.
- **Voluntary-Uploader Side-Bias Correction:** Raw OverTrack.gg uploads skew Blue team win rate to **55.63%**. Representing every matchup with strictly **antisymmetric features** (`f(Blue) - f(Red)`) paired with symmetric team-swap augmentation enforces `P(A beats B) + P(B beats A) ≈ 1.0`.
- **Post-Hoc Calibration:** The PyTorch Residual MLP uses validation **temperature scaling** (`T = 1.0747`), reducing Expected Calibration Error (ECE) by **20.5%** (`0.0146` → `0.0116`) and improving Log-Loss (`0.5646` → `0.5642`).
- **Exact TreeSHAP Explainability:** Per-match predictions from **LightGBM** and **XGBoost** return exact C++ **TreeSHAP** log-odds attributions (`pred_contrib=True` / `pred_contribs=True`, verified for Shapley additivity in `tests/test_shap.py`) with zero heavyweight dependency bloat.
- **Live REST Metadata Integration:** Hero display names, portraits, and roles are synced from [OverFast API](https://overfast-api.tekrop.fr/) with graceful offline fallback.

---

## Benchmark Results (Held-Out Chronological Test Set, Symmetric 50/50)

| Model | ROC-AUC ↑ | Log-Loss ↓ | Brier Score ↓ | ECE (10-bin) ↓ | Accuracy ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2 Baseline) | 0.7863 | 0.5605 | 0.1886 | 0.0185 | 71.59% |
| XGBoost | 0.7942 | 0.5502 | 0.1851 | 0.0096 | 71.80% |
| **LightGBM** ⭐ *(Selected)* | **0.7949** | **0.5493** | **0.1848** | **0.0096** | **71.90%** |
| PyTorch ResMLP (Temp-Scaled) | 0.7817 | 0.5642 | 0.1904 | 0.0116 | 71.62% |

*Key finding:* Regularized gradient boosted trees (LightGBM / XGBoost) outperform the residual neural network on low-dimensional structured composition features, achieving **< 1% ECE** out of the box and lowest proper scoring losses.

### Diagnostic Plots

| Calibration Curve (Reliability Diagram) | ROC Curves |
| :---: | :---: |
| ![Calibration Curve](artifacts/plots/calibration_curve.png) | ![ROC Curves](artifacts/plots/roc_curves.png) |

| Model Comparison | Hero Win-Impact Weights |
| :---: | :---: |
| ![Model Comparison](artifacts/plots/model_comparison.png) | ![Hero Impact](artifacts/plots/hero_impact.png) |

---

## Quickstart (Local)

```bash
# 1. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple -r requirements-dev.txt

# 2. Download data, enrich hero metadata, train all 4 models & generate plots
python -m src.train

# 3. Run FastAPI inference server
uvicorn api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs

# 4. Run Streamlit interactive demo
API_BASE_URL=http://localhost:8000 streamlit run app/streamlit_app.py
```

### Run via Docker Compose

```bash
docker compose up --build
# FastAPI:   http://localhost:8000/docs
# Streamlit: http://localhost:8501
```

### Tests & Lint

```bash
ruff check src api app tests
pytest -v
```

---

## Free Cloud Deployment Guide

1. **Streamlit Community Cloud (Interactive Demo UI — Free):**
   - Push this repo to GitHub.
   - Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo, branch `main`, main file `app/streamlit_app.py`.
   - The app automatically runs in embedded inference mode using the committed model artifacts (or point `API_BASE_URL` in **Secrets** to your deployed FastAPI URL).
2. **Hugging Face Spaces / Render (FastAPI Docker Backend — Free Tier):**
   - Create a new **Docker Space** on Hugging Face Spaces (or a **Web Service** on Render using `Dockerfile`), connect this repo, and expose port `8000` (or `7860` on HF Spaces).

---

## Limitations & Next Steps

- **Dataset Era:** The public Zenodo OverTrack archive covers **OW1 6v6** matches (`2020-02` to `2020-05`, 32 heroes). Blizzard does not provide an official live OW2 match-timeline API, so OW1 role assignments (e.g., Doomfist as Damage) are preserved for model fidelity while OverFast API supplies live metadata.
- **Future Work:** Add out-of-fold hero-pair synergy/counter embeddings, ingest recent OWCS tournament CSVs (5v5) for cross-era domain adaptation, and add SHAP TreeExplainer attribution endpoints.

## Data Sources

- **Match Data:** Zenodo — *OverWatch Match Data* (record `10359600`, sourced from OverTrack.gg).
- **Hero Metadata API:** [OverFast API](https://overfast-api.tekrop.fr/) (unofficial REST API, MIT License).
