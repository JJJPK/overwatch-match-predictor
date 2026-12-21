"""Reproducible training, calibration, and 4-model benchmark pipeline."""

from __future__ import annotations

import json
import logging
import math
import random
from datetime import UTC, datetime
from typing import Any

import joblib
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from lightgbm import early_stopping as lgb_early_stopping
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    METRICS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TRAIN_FRAC,
    VAL_FRAC,
)
from src.data_ingest import (
    download_match_dataset,
    fetch_overfast_hero_metadata,
    load_raw_matches,
)
from src.features import FEATURE_NAMES, augment_symmetric, build_dataset_arrays
from src.models import (
    OverwatchWinNet,
    build_lightgbm,
    build_logistic_regression,
    build_xgboost,
)

logger = logging.getLogger(__name__)


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=False)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        bin_acc = float(y_true[mask].mean())
        bin_conf = float(y_prob[mask].mean())
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute ranking, proper scoring rules, calibration error, and accuracy."""
    y_prob = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(compute_ece(y_true, y_prob, n_bins=10), 4),
        "accuracy": round(float(accuracy_score(y_true, (y_prob >= 0.5).astype(int))), 4),
    }


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit post-hoc temperature scaling scalar T > 0 on validation logits."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    y_t = torch.tensor(y_true, dtype=torch.float32)
    log_temp = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
    criterion = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.1, 10.0)
        loss = criterion(logits_t / temp, y_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(0.1, 10.0).item())


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    epochs: int = 28,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
) -> tuple[OverwatchWinNet, StandardScaler, float, np.ndarray, np.ndarray]:
    """Train Residual MLP with AdamW, cosine annealing, early stopping & temperature scaling."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train).astype(np.float32)
    X_va_s = scaler.transform(X_val).astype(np.float32)
    X_te_s = scaler.transform(X_test).astype(np.float32)

    train_ds = TensorDataset(
        torch.tensor(X_tr_s, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.tensor(X_va_s, dtype=torch.float32)
    y_va_t = torch.tensor(y_val, dtype=torch.float32)
    X_te_t = torch.tensor(X_te_s, dtype=torch.float32)

    model = OverwatchWinNet(input_dim=X_train.shape[1], hidden_dim=128, dropout=0.25)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    patience = 6
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_va_t)
            val_loss = float(criterion(val_logits, y_va_t).item())

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("PyTorch early stop at epoch %d (best val loss=%.4f)", epoch, best_val_loss)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_logits_np = model(X_va_t).numpy()
        test_logits_np = model(X_te_t).numpy()

    temperature = fit_temperature(val_logits_np, y_val)
    test_probs_raw = 1.0 / (1.0 + np.exp(-test_logits_np))
    test_probs_cal = 1.0 / (1.0 + np.exp(-(test_logits_np / temperature)))
    logger.info("PyTorch temperature scaling factor T=%.4f", temperature)
    return model, scaler, temperature, test_probs_raw, test_probs_cal


def save_plots(
    y_test: np.ndarray,
    preds: dict[str, np.ndarray],
    metrics: dict[str, dict[str, float]],
    logreg_coefs: np.ndarray,
) -> None:
    """Generate publication-quality diagnostic plots for README & Streamlit."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    palette = {
        "Logistic Regression": "#3b82f6",
        "XGBoost": "#10b981",
        "LightGBM": "#f59e0b",
        "PyTorch ResMLP (Calibrated)": "#ef4444",
    }

    # 1. Calibration Curve (Reliability Diagram)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect Calibration")
    for name, prob in preds.items():
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        ece = metrics[name]["ece"]
        brier = metrics[name]["brier_score"]
        ax.plot(
            mean_pred,
            frac_pos,
            marker="o",
            linewidth=2,
            color=palette.get(name, "#334155"),
            label=f"{name} (Brier={brier:.4f}, ECE={ece:.4f})",
        )
    ax.set_title("Calibration Curves (Reliability Diagram) — Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Predicted Win Probability")
    ax.set_ylabel("Observed Win Frequency")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "calibration_curve.png", dpi=160)
    plt.close(fig)

    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Random (AUC=0.5000)")
    for name, prob in preds.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = metrics[name]["roc_auc"]
        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            color=palette.get(name, "#334155"),
            label=f"{name} (AUC={auc:.4f})",
        )
    ax.set_title("ROC Curves — Chronological Test Set", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curves.png", dpi=160)
    plt.close(fig)

    # 3. Model Comparison Bar Chart
    model_names = list(metrics.keys())
    short_labels = ["LogReg", "XGBoost", "LightGBM", "PyTorch\nResMLP"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (key, title) in zip(
        axes,
        [
            ("roc_auc", "ROC-AUC (higher better)"),
            ("log_loss", "Log-Loss (lower better)"),
            ("brier_score", "Brier Score (lower better)"),
        ],
    ):
        vals = [metrics[m][key] for m in model_names]
        colors = [palette.get(m, "#334155") for m in model_names]
        bars = ax.bar(short_labels, vals, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.6)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        vmin, vmax = min(vals), max(vals)
        pad = max((vmax - vmin) * 0.6, 0.005)
        ax.set_ylim(max(0, vmin - pad), vmax + pad)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + pad * 0.08,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    fig.suptitle("Overwatch Match Outcome Model Comparison", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    # 4. Top Hero Win-Impact Features (LogReg standardized coefficients)
    hero_names = [f.replace("hero_diff_", "") for f in FEATURE_NAMES[:32]]
    hero_coefs = logreg_coefs[:32]
    order = np.argsort(hero_coefs)
    bottom_idx = order[:8]
    top_idx = order[-8:]
    sel = np.concatenate([bottom_idx, top_idx])
    labels = [hero_names[i].title() for i in sel]
    values = hero_coefs[sel]
    colors = ["#ef4444" if v < 0 else "#10b981" for v in values]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(labels, values, color=colors, edgecolor="#1e293b", linewidth=0.5)
    ax.axvline(0.0, color="#334155", linewidth=1)
    ax.set_title("Top Standardized Hero Win-Impact Coefficients (LogReg Baseline)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Standardized Log-Odds Weight (Blue Share − Red Share)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "hero_impact.png", dpi=160)
    plt.close(fig)


def run_training() -> dict[str, Any]:
    set_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    download_match_dataset(RAW_DATA_PATH)
    hero_meta = fetch_overfast_hero_metadata()

    logger.info("Loading raw matches from %s ...", RAW_DATA_PATH)
    matches = load_raw_matches(RAW_DATA_PATH)
    X, y, timestamps = build_dataset_arrays(matches)
    n_matches = len(y)
    raw_win_rate = float(y.mean())
    logger.info(
        "Built %d usable matches | %d features | raw blue win rate=%.3f",
        n_matches,
        X.shape[1],
        raw_win_rate,
    )

    # Chronological split (prevents future patch/meta leakage)
    train_end = int(n_matches * TRAIN_FRAC)
    val_end = int(n_matches * (TRAIN_FRAC + VAL_FRAC))
    X_tr_raw, y_tr_raw = X[:train_end], y[:train_end]
    X_va_raw, y_va_raw = X[train_end:val_end], y[train_end:val_end]
    X_te_raw, y_te_raw = X[val_end:], y[val_end:]

    # Symmetric augmentation removes voluntary-uploader side bias
    X_train, y_train = augment_symmetric(X_tr_raw, y_tr_raw)
    X_val, y_val = augment_symmetric(X_va_raw, y_va_raw)
    X_test, y_test = augment_symmetric(X_te_raw, y_te_raw)

    logger.info(
        "Chronological split (symmetric pairs): train=%d, val=%d, test=%d",
        len(y_train),
        len(y_val),
        len(y_test),
    )

    # 1. Logistic Regression baseline
    logger.info("Training Logistic Regression...")
    logreg = build_logistic_regression(RANDOM_SEED)
    logreg.fit(X_train, y_train)
    p_logreg = logreg.predict_proba(X_test)[:, 1]
    joblib.dump(logreg, MODELS_DIR / "logreg.joblib")

    # 2. XGBoost
    logger.info("Training XGBoost...")
    xgb = build_xgboost(RANDOM_SEED)
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    p_xgb = xgb.predict_proba(X_test)[:, 1]
    joblib.dump(xgb, MODELS_DIR / "xgboost.joblib")

    # 3. LightGBM
    logger.info("Training LightGBM...")
    lgb = build_lightgbm(RANDOM_SEED)
    lgb.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb_early_stopping(stopping_rounds=40, verbose=False)],
    )
    p_lgb = lgb.predict_proba(X_test)[:, 1]
    joblib.dump(lgb, MODELS_DIR / "lightgbm.joblib")

    # 4. PyTorch Residual MLP + Temperature Scaling
    logger.info("Training PyTorch Residual MLP...")
    nn_model, nn_scaler, temperature, p_nn_raw, p_nn_cal = train_pytorch_mlp(
        X_train, y_train, X_val, y_val, X_test
    )
    torch.save(
        {
            "state_dict": nn_model.state_dict(),
            "input_dim": int(X.shape[1]),
            "hidden_dim": 128,
            "dropout": 0.25,
            "temperature": temperature,
        },
        MODELS_DIR / "pytorch_resmlp.pt",
    )
    joblib.dump(nn_scaler, MODELS_DIR / "pytorch_scaler.joblib")

    # Collect metrics
    preds: dict[str, np.ndarray] = {
        "Logistic Regression": p_logreg,
        "XGBoost": p_xgb,
        "LightGBM": p_lgb,
        "PyTorch ResMLP (Calibrated)": p_nn_cal,
    }
    metrics: dict[str, dict[str, float]] = {
        name: evaluate_predictions(y_test, prob) for name, prob in preds.items()
    }
    uncalibrated_nn_metrics = evaluate_predictions(y_test, p_nn_raw)

    # Select best model by lowest log-loss (proper scoring rule for calibrated probabilities)
    best_model_name = min(metrics.keys(), key=lambda m: metrics[m]["log_loss"])
    model_file_map = {
        "Logistic Regression": "logreg",
        "XGBoost": "xgboost",
        "LightGBM": "lightgbm",
        "PyTorch ResMLP (Calibrated)": "pytorch_resmlp",
    }

    # Save calibration curve points for interactive frontend rendering
    calibration_data: dict[str, dict[str, list[float]]] = {}
    for name, prob in preds.items():
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        calibration_data[name] = {
            "mean_predicted": [round(float(v), 4) for v in mean_pred],
            "observed_frequency": [round(float(v), 4) for v in frac_pos],
        }

    # Save top hero linear impacts for explainability fallback
    logreg_coefs = logreg.named_steps["clf"].coef_[0]
    hero_impacts = {
        FEATURE_NAMES[i].replace("hero_diff_", ""): round(float(logreg_coefs[i]), 4)
        for i in range(32)
    }

    date_min = datetime.fromtimestamp(int(timestamps.min()), UTC).strftime("%Y-%m-%d")
    date_max = datetime.fromtimestamp(int(timestamps.max()), UTC).strftime("%Y-%m-%d")

    summary: dict[str, Any] = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "source": "Zenodo OverTrack Match Dataset (record 10359600)",
            "metadata_api": "OverFast REST API (overfast-api.tekrop.fr)",
            "heroes_enriched": len(hero_meta),
            "total_usable_matches": int(n_matches),
            "raw_blue_win_rate": round(raw_win_rate, 4),
            "date_range": [date_min, date_max],
            "num_features": int(X.shape[1]),
            "feature_names": FEATURE_NAMES,
            "split": {
                "strategy": "chronological_70_15_15_with_symmetric_team_swap_aug",
                "train_matches": int(len(y_tr_raw)),
                "val_matches": int(len(y_va_raw)),
                "test_matches": int(len(y_te_raw)),
                "test_symmetric_rows": int(len(y_test)),
            },
        },
        "best_model": best_model_name,
        "best_model_key": model_file_map[best_model_name],
        "pytorch_temperature": round(temperature, 4),
        "pytorch_uncalibrated_metrics": uncalibrated_nn_metrics,
        "metrics": metrics,
        "hero_impacts_logreg": hero_impacts,
    }

    (METRICS_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (METRICS_DIR / "calibration_data.json").write_text(json.dumps(calibration_data, indent=2), encoding="utf-8")

    save_plots(y_test, preds, metrics, logreg_coefs)

    print("\n=== Test Set Benchmark (Chronological, Symmetric 50/50) ===")
    print(f"{'Model':<30} {'AUC':>8} {'LogLoss':>9} {'Brier':>8} {'ECE':>8} {'Acc':>8}")
    print("-" * 76)
    for name, m in metrics.items():
        star = " *" if name == best_model_name else ""
        print(
            f"{name:<30} {m['roc_auc']:>8.4f} {m['log_loss']:>9.4f} "
            f"{m['brier_score']:>8.4f} {m['ece']:>8.4f} {m['accuracy']:>8.4f}{star}"
        )
    print(f"\nBest model (lowest Log-Loss): {best_model_name}")
    print(f"Saved artifacts to {MODELS_DIR}, {METRICS_DIR}, {PLOTS_DIR}")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_training()
