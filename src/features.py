"""Leak-free, antisymmetric feature engineering for Overwatch team compositions."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.config import HERO_LIST, OW1_HERO_ROLES, ROLES

HERO_TO_IDX: dict[str, int] = {hero: idx for idx, hero in enumerate(HERO_LIST)}
ROLE_TO_IDX: dict[str, int] = {role: idx for idx, role in enumerate(ROLES)}

FEATURE_NAMES: list[str] = (
    [f"hero_diff_{h}" for h in HERO_LIST]
    + [f"role_diff_{r}" for r in ROLES]
    + ["unique_heroes_diff", "comp_switches_diff", "comp_entropy_diff"]
)


def summarize_team_composition(entries: list[dict[str, Any]]) -> np.ndarray:
    """Encode a team's composition entries into a fixed-length vector.

    Strictly excludes outcome-leaking fields such as `won_fights` or `teamfights`.
    Returns vector of shape (37,):
      - 32 hero playtime shares (normalized by total team composition time)
      - 3 OW1 role playtime shares (tank, damage, support)
      - unique heroes fielded count
      - number of distinct composition segments (swaps)
      - Shannon entropy of hero playtime distribution (flexibility)
    """
    hero_time = np.zeros(len(HERO_LIST), dtype=np.float64)
    role_time = np.zeros(len(ROLES), dtype=np.float64)
    total_time = 0.0
    unique_heroes: set[str] = set()

    for entry in entries:
        seg_time = float(entry.get("time") or 0.0)
        if seg_time <= 0.0:
            continue
        heroes = [h for h in entry.get("heroes", []) if h in HERO_TO_IDX]
        if not heroes:
            continue
        total_time += seg_time
        for h in heroes:
            unique_heroes.add(h)
            hero_time[HERO_TO_IDX[h]] += seg_time
            role_time[ROLE_TO_IDX[OW1_HERO_ROLES[h]]] += seg_time

    if total_time > 0.0:
        hero_share = hero_time / total_time
        # Normalized role share relative to total player-seconds
        total_role_time = float(role_time.sum())
        role_share = role_time / total_role_time if total_role_time > 0.0 else role_time
        probs = hero_share[hero_share > 0.0]
        probs = probs / probs.sum()
        entropy = float(-(probs * np.log(probs)).sum())
    else:
        hero_share = hero_time
        role_share = role_time
        entropy = 0.0

    # Extra scalars: unique hero count, composition count, hero entropy
    n_comps = float(sum(1 for e in entries if (e.get("time") or 0.0) > 0.0))
    extras = np.array([float(len(unique_heroes)), n_comps, entropy], dtype=np.float64)
    return np.concatenate([hero_share, role_share, extras])


def summarize_static_roster(
    heroes: list[str],
    num_swaps: int = 0,
    estimated_unique_heroes: int | None = None,
) -> np.ndarray:
    """Build a team vector directly from a static roster (for live API / Streamlit inference)."""
    valid_heroes = [h for h in heroes if h in HERO_TO_IDX]
    entry = {"heroes": valid_heroes, "time": 1.0}
    vec = summarize_team_composition([entry])
    # Allow user to simulate in-match hero swapping / adaptation
    if estimated_unique_heroes is not None:
        vec[-3] = float(max(estimated_unique_heroes, len(set(valid_heroes))))
    vec[-2] = float(1 + max(0, num_swaps))
    if num_swaps > 0 and vec[-1] > 0.0:
        # Mild entropy boost reflecting hero rotation across a match
        vec[-1] = float(vec[-1] + 0.15 * math.log1p(num_swaps))
    return vec


def build_antisymmetric_features(blue_vec: np.ndarray, red_vec: np.ndarray) -> np.ndarray:
    """Compute strictly antisymmetric matchup features: x(blue, red) = blue - red."""
    return (blue_vec - red_vec).astype(np.float32)


def build_dataset_arrays(
    matches: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw match dicts to chronological arrays (X, y, timestamps).

    Only uses hero composition telemetry (no `won_fights`, `teamfights`, or `duration`).
    """
    sorted_matches = sorted(matches, key=lambda m: m.get("time", 0))
    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    timestamps: list[int] = []

    for match in sorted_matches:
        comps = match["compositions"]
        blue_vec = summarize_team_composition(comps["blue"])
        red_vec = summarize_team_composition(comps["red"])
        if blue_vec[: len(HERO_LIST)].sum() == 0.0 or red_vec[: len(HERO_LIST)].sum() == 0.0:
            continue
        X_rows.append(build_antisymmetric_features(blue_vec, red_vec))
        y_rows.append(1 if match["result"] == "WIN" else 0)
        timestamps.append(int(match.get("time", 0)))

    return (
        np.vstack(X_rows).astype(np.float32),
        np.array(y_rows, dtype=np.int64),
        np.array(timestamps, dtype=np.int64),
    )


def augment_symmetric(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eliminate voluntary-uploader side bias by pairing (x, y) with (-x, 1 - y)."""
    X_aug = np.vstack([X, -X]).astype(np.float32)
    y_aug = np.concatenate([y, 1 - y]).astype(np.int64)
    return X_aug, y_aug
