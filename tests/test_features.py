"""Unit tests for leak-free antisymmetric feature engineering."""

from __future__ import annotations

import numpy as np

from src.features import (
    FEATURE_NAMES,
    augment_symmetric,
    build_antisymmetric_features,
    build_dataset_arrays,
    summarize_static_roster,
    summarize_team_composition,
)


def test_feature_dimensions_match_names() -> None:
    blue = summarize_static_roster(["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"])
    red = summarize_static_roster(["orisa", "sigma", "reaper", "doomfist", "baptiste", "zenyatta"])
    diff = build_antisymmetric_features(blue, red)
    assert diff.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(diff).all()


def test_strict_antisymmetry() -> None:
    blue = summarize_static_roster(["winston", "dva", "tracer", "genji", "lucio", "ana"], num_swaps=2)
    red = summarize_static_roster(["orisa", "sigma", "ashe", "hanzo", "baptiste", "mercy"], num_swaps=0)
    x_ab = build_antisymmetric_features(blue, red)
    x_ba = build_antisymmetric_features(red, blue)
    assert np.allclose(x_ab, -x_ba, atol=1e-6)


def test_mirror_matchup_is_zero() -> None:
    comp = ["reinhardt", "zarya", "mei", "mccree", "lucio", "ana"]
    vec = summarize_static_roster(comp, num_swaps=1)
    diff = build_antisymmetric_features(vec, vec)
    assert np.allclose(diff, 0.0)


def test_no_target_leakage_from_won_fights() -> None:
    comp_a = [{"heroes": ["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"], "time": 300, "won_fights": 0}]
    comp_b = [{"heroes": ["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"], "time": 300, "won_fights": 99}]
    assert np.allclose(summarize_team_composition(comp_a), summarize_team_composition(comp_b))


def test_dataset_arrays_chronological_and_symmetric_aug() -> None:
    matches = [
        {
            "time": 200,
            "result": "WIN",
            "compositions": {
                "blue": [{"heroes": ["reinhardt", "zarya", "mei", "hanzo", "ana", "lucio"], "time": 120}],
                "red": [{"heroes": ["orisa", "sigma", "reaper", "doomfist", "baptiste", "zenyatta"], "time": 120}],
            },
        },
        {
            "time": 100,
            "result": "LOSS",
            "compositions": {
                "blue": [{"heroes": ["winston", "dva", "tracer", "genji", "lucio", "zenyatta"], "time": 90}],
                "red": [{"heroes": ["reinhardt", "zarya", "mei", "mccree", "lucio", "moira"], "time": 90}],
            },
        },
    ]
    X, y, ts = build_dataset_arrays(matches)
    assert list(ts) == [100, 200]
    assert list(y) == [0, 1]
    X_aug, y_aug = augment_symmetric(X, y)
    assert X_aug.shape == (4, len(FEATURE_NAMES))
    assert float(y_aug.mean()) == 0.5
