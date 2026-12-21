"""FastAPI inference server for Overwatch Match Outcome Prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import HealthResponse, ModelInfoResponse, PredictRequest, PredictResponse
from src.predictor import MatchPredictorService

service: MatchPredictorService | None = None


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
