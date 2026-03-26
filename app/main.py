from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.dependencies import set_services
from app.engagement.service import EngagementService
from app.hand_strength.estimator import HandStrengthEstimator
from app.routers.engagement import router as engagement_router
from app.routers.hand_strength import router as hand_strength_router
from app.routers.health import router as health_router


_LOGGER = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_: FastAPI):
    estimator = None
    try:
        estimator = HandStrengthEstimator()
        _LOGGER.info(f"Hand-strength model loaded, {estimator.model_path}")
    except Exception:
        _LOGGER.exception("Failed to load hand-strength model")

    engagement = EngagementService()
    set_services(hand_strength=estimator, engagement=engagement)

    yield


app = FastAPI(
    title="CashbackCards ML Service",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(hand_strength_router)
app.include_router(engagement_router)
