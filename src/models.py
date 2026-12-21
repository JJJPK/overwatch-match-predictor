"""Model definitions: PyTorch Residual MLP and tabular classifier builders."""

from __future__ import annotations

import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


class ResidualBlock(nn.Module):
    """Pre-norm residual block for tabular neural classification."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class OverwatchWinNet(nn.Module):
    """Residual MLP binary classifier predicting blue-team win logits."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


def build_logistic_regression(random_state: int = 42) -> Pipeline:
    """L2-regularized Logistic Regression baseline with standard scaling."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
        ]
    )


def build_xgboost(random_state: int = 42) -> XGBClassifier:
    """Regularized XGBoost classifier with early stopping on validation log-loss."""
    return XGBClassifier(
        n_estimators=600,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.5,
        reg_lambda=2.0,
        eval_metric="logloss",
        early_stopping_rounds=40,
        random_state=random_state,
        n_jobs=4,
        tree_method="hist",
    )


def build_lightgbm(random_state: int = 42) -> LGBMClassifier:
    """Regularized LightGBM classifier."""
    return LGBMClassifier(
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=23,
        max_depth=5,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=random_state,
        n_jobs=4,
        verbose=-1,
    )
