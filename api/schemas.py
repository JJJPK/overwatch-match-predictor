"""Pydantic v2 schemas for the Overwatch Match Outcome Predictor API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.config import HERO_LIST


class PredictRequest(BaseModel):
    blue_heroes: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        examples=[["reinhardt", "zarya", "hanzo", "mei", "ana", "lucio"]],
        description="List of hero keys for the Blue team (1–6 heroes).",
    )
    red_heroes: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        examples=[["orisa", "sigma", "reaper", "doomfist", "baptiste", "zenyatta"]],
        description="List of hero keys for the Red team (1–6 heroes).",
    )
    blue_swaps: int = Field(0, ge=0, le=20, description="Estimated number of composition swaps by Blue.")
    red_swaps: int = Field(0, ge=0, le=20, description="Estimated number of composition swaps by Red.")
    blue_unique_heroes: int | None = Field(
        None, ge=1, le=32, description="Optional total unique heroes fielded by Blue."
    )
    red_unique_heroes: int | None = Field(
        None, ge=1, le=32, description="Optional total unique heroes fielded by Red."
    )
    model_key: Literal["logreg", "xgboost", "lightgbm", "pytorch_resmlp"] | None = Field(
        None, description="Optional model override; defaults to the best calibrated model."
    )

    @field_validator("blue_heroes", "red_heroes")
    @classmethod
    def validate_heroes(cls, heroes: list[str]) -> list[str]:
        normalized = [h.strip().lower() for h in heroes]
        unknown = [h for h in normalized if h not in HERO_LIST]
        if unknown:
            raise ValueError(f"Unknown hero keys: {unknown}. Query GET /heroes for valid keys.")
        return normalized


class FeatureDriver(BaseModel):
    feature: str
    label: str
    value: float
    log_odds_contribution: float
    favors: Literal["blue", "red"]


class PredictResponse(BaseModel):
    model_used: str
    model_label: str
    blue_win_probability: float
    red_win_probability: float
    predicted_winner: Literal["blue", "red"]
    confidence: float
    all_models_blue_prob: dict[str, float]
    explanation_method: str
    shap_base_value: float
    top_drivers: list[FeatureDriver]
    supported_heroes_count: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: list[str]
    default_model: str


class ModelInfoResponse(BaseModel):
    default_model_key: str
    models_loaded: list[str]
    benchmark_summary: dict[str, Any]


class OW2PredictRequest(BaseModel):
    blue_heroes: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        examples=[["winston", "tracer", "genji", "ana", "kiriko"]],
        description="OW2 5v5 Blue team roster (1–5 hero keys from GET /ow2/meta).",
    )
    red_heroes: list[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        examples=[["ramattra", "sojourn", "cassidy", "baptiste", "lucio"]],
        description="OW2 5v5 Red team roster (1–5 hero keys from GET /ow2/meta).",
    )
    platform: Literal["pc", "console"] = "pc"
    gamemode: Literal["competitive", "quickplay"] = "competitive"
    region: Literal["asia", "americas", "europe"] = "asia"
    competitive_division: Literal[
        "all",
        "bronze",
        "silver",
        "gold",
        "platinum",
        "emerald",
        "diamond",
        "master",
        "grandmaster",
    ] = "all"
    map_key: str = "all"
    prior_strength: float = Field(10.0, ge=0.0, le=100.0)
    use_live: bool = True

    @field_validator("blue_heroes", "red_heroes")
    @classmethod
    def normalize_keys(cls, heroes: list[str]) -> list[str]:
        return [h.strip().lower() for h in heroes]


class OWCSPredictRequest(BaseModel):
    team1: str = Field(..., min_length=1, examples=["Team Falcons"])
    team2: str = Field(..., min_length=1, examples=["Team Liquid"])
