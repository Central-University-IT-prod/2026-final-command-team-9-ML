from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter

from app.dependencies import get_engagement_service, get_hand_strength_service


router = APIRouter(prefix="/v1", tags=["health"])

_STARTED_AT = datetime.now(timezone.utc)


@router.get("/health")
async def health() -> dict:
    estimator = get_hand_strength_service()
    engagement = get_engagement_service()
    now = datetime.now(timezone.utc)
    uptime_seconds = int((now - _STARTED_AT).total_seconds())

    hs_loaded = estimator is not None
    hs_version = None
    if hs_loaded and isinstance(estimator.metadata, dict):
        hs_version = estimator.metadata.get("version")

    engagement_status = engagement.status()
    return {
        "status": "ok",
        "models": {
            "hand_strength": {
                "loaded": hs_loaded,
                "version": hs_version,
            },
            "engagement": {
                "loaded": bool(engagement_status.get("loaded")),
                "version": engagement_status.get("version"),
                "contract_ok": bool(engagement_status.get("contract_ok")),
                "degraded": bool(engagement_status.get("degraded")),
            },
        },
        "uptime_seconds": uptime_seconds,
    }
