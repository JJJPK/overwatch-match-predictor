"""FastAPI inference server for Overwatch Match Outcome Prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    OW2PredictRequest,
    OWCSPredictRequest,
    PredictRequest,
    PredictResponse,
)
from src.ow2_live import DIVISIONS, GAMEMODES, PLATFORMS, REGIONS, OW2LiveService
from src.owcs import OWCSService
from src.predictor import MatchPredictorService

service: MatchPredictorService | None = None
ow2_service: OW2LiveService | None = None
owcs_service: OWCSService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = MatchPredictorService()
    yield
    service = None


app = FastAPI(
    title="Overwatch Match Outcome Predictor API",
    description=(
        "Calibrated win-probability inference API comparing Logistic Regression, "
        "XGBoost, LightGBM, and PyTorch Residual MLP on leak-free Overwatch team composition features."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_service() -> MatchPredictorService:
    global service
    if service is None:
        service = MatchPredictorService()
    return service


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    svc = _get_service()
    return HealthResponse(
        status="ok" if svc.is_ready else "degraded",
        models_loaded=svc.available_models(),
        default_model=svc.default_model_key,
    )


@app.get("/heroes", tags=["metadata"])
def list_heroes() -> dict[str, Any]:
    svc = _get_service()
    return {"count": len(svc.hero_metadata), "heroes": svc.hero_metadata}


@app.get("/model-info", response_model=ModelInfoResponse, tags=["metadata"])
def model_info() -> ModelInfoResponse:
    svc = _get_service()
    return ModelInfoResponse(
        default_model_key=svc.default_model_key,
        models_loaded=svc.available_models(),
        benchmark_summary=svc.summary,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict_match(payload: PredictRequest) -> PredictResponse:
    svc = _get_service()
    if not svc.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded. Run training pipeline (`python -m src.train`) first.",
        )
    result = svc.predict(
        blue_heroes=payload.blue_heroes,
        red_heroes=payload.red_heroes,
        blue_swaps=payload.blue_swaps,
        red_swaps=payload.red_swaps,
        blue_unique_heroes=payload.blue_unique_heroes,
        red_unique_heroes=payload.red_unique_heroes,
        model_key=payload.model_key,
    )
    return PredictResponse(**result)


def _get_ow2_service() -> OW2LiveService:
    global ow2_service
    if ow2_service is None:
        ow2_service = OW2LiveService()
    return ow2_service


@app.get("/ow2/meta", tags=["ow2-5v5"])
def ow2_meta() -> dict[str, Any]:
    svc = _get_ow2_service()
    return {
        "hero_count": len(svc.heroes_list),
        "map_count": len(svc.maps_list),
        "platforms": list(PLATFORMS),
        "gamemodes": list(GAMEMODES),
        "regions": list(REGIONS),
        "divisions": list(DIVISIONS),
        "heroes": svc.heroes_list,
        "maps": svc.maps_list,
    }


@app.get("/ow2/stats", tags=["ow2-5v5"])
def ow2_stats(
    platform: str = "pc",
    gamemode: str = "competitive",
    region: str = "asia",
    competitive_division: str = "all",
    map_key: str = "all",
    use_live: bool = True,
) -> dict[str, Any]:
    svc = _get_ow2_service()
    stats_by_hero, source = svc.get_hero_stats(
        platform=platform,
        gamemode=gamemode,
        region=region,
        competitive_division=competitive_division,
        map_key=map_key,
        use_live=use_live,
    )
    return {"data_source": source, "count": len(stats_by_hero), "stats": list(stats_by_hero.values())}


@app.post("/ow2/predict", tags=["ow2-5v5"])
def predict_ow2_5v5(payload: OW2PredictRequest) -> dict[str, Any]:
    svc = _get_ow2_service()
    unknown = [h for h in (payload.blue_heroes + payload.red_heroes) if h not in svc.heroes_by_key]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown OW2 hero keys: {sorted(set(unknown))}. Query GET /ow2/meta for valid keys.",
        )
    return svc.predict_5v5(
        blue_heroes=payload.blue_heroes,
        red_heroes=payload.red_heroes,
        platform=payload.platform,
        gamemode=payload.gamemode,
        region=payload.region,
        competitive_division=payload.competitive_division,
        map_key=payload.map_key,
        prior_strength=payload.prior_strength,
        use_live=payload.use_live,
    )


def _get_owcs_service() -> OWCSService:
    global owcs_service
    if owcs_service is None:
        owcs_service = OWCSService()
    return owcs_service


@app.get("/owcs/meta", tags=["owcs-pro"])
def owcs_meta() -> dict[str, Any]:
    svc = _get_owcs_service()
    return {
        "source": svc.snapshot.get("source", "Liquipedia Overwatch Wiki API"),
        "match_count": len(svc.matches),
        "tournaments": svc.tournaments,
        "teams": svc.teams,
        "leaderboard": svc.leaderboard(),
        "top_bans": svc.top_bans(15),
        "recent_matches": list(reversed(svc.matches[-20:])),
    }


@app.post("/owcs/predict", tags=["owcs-pro"])
def predict_owcs_match(payload: OWCSPredictRequest) -> dict[str, Any]:
    svc = _get_owcs_service()
    return svc.predict_match(payload.team1, payload.team2)
