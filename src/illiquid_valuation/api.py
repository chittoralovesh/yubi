"""REST API (FastAPI). Thin adapter: all validation lives in the pydantic domain models."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from . import __version__
from .domain import BatchValuationRequest, ValuationRequest, ValuationResult
from .engine import SnapshotCache
from .market import MarketDataUnavailable
from .pipeline import TrainedSystem


def create_app(system: TrainedSystem) -> FastAPI:
    app = FastAPI(title="Illiquid Bond Valuation", version=__version__,
                  description="Point estimates with distribution-free (conformal) confidence bands.")
    cache = SnapshotCache()
    engine, store = system.engine, system.store

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/model")
    def model_info() -> dict:
        return {
            "levels": engine.levels.tolist(),
            "calibration_nodes": engine.calibrator.group_sizes(),
            "market_data_window": [str(store.dates[0]), str(store.dates[-1])],
            "spread_bounds_bps": [engine.cfg.calib.spread_floor_bps, engine.cfg.calib.spread_cap_bps],
        }

    @app.post("/v1/valuations", response_model=ValuationResult)
    def value_one(req: ValuationRequest) -> ValuationResult:
        try:
            return engine.value_requests([req], store, cache)[0]
        except MarketDataUnavailable as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    @app.post("/v1/valuations/batch", response_model=list[ValuationResult])
    def value_many(req: BatchValuationRequest) -> list[ValuationResult]:
        try:
            return engine.value_requests(req.requests, store, cache)
        except MarketDataUnavailable as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    return app
