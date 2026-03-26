from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter

from app.dependencies import get_engagement_service
from app.schemas import (
    EngagementBatchRequest,
    EngagementBatchResponse,
    EngagementScoreRequest,
    EngagementScoreResult,
)


router = APIRouter(prefix="/v1/engagement", tags=["engagement"])


def _score_one(service, player: EngagementScoreRequest) -> EngagementScoreResult:
    result = service.safe_score(
        deb_card_flg=player.deb_card_flg,
        cred_card_flg=player.cred_card_flg,
        mb_session_all_count=player.mb_session_all_count,
        wordle_game_ses_cnt=player.wordle_game_ses_cnt,
        quizi_game_ses_cnt=player.quizi_game_ses_cnt,
    )
    return EngagementScoreResult(
        user_id=player.user_id,
        score=float(result["score"]),
        segment=str(result["segment"]),
        source=str(result["source"]),
        status=str(result["status"]),
        error_code=result.get("error_code"),
        model_version=service.model_meta.get("version"),
        computed_at=datetime.now(timezone.utc),
    )


@router.post("/score", response_model=EngagementScoreResult)
async def score(body: EngagementScoreRequest) -> EngagementScoreResult:
    service = get_engagement_service()
    return _score_one(service, body)


@router.post("/score-batch", response_model=EngagementBatchResponse)
async def score_batch(body: EngagementBatchRequest) -> EngagementBatchResponse:
    service = get_engagement_service()
    return EngagementBatchResponse(
        results=[_score_one(service, player) for player in body.players],
        computed_at=datetime.now(timezone.utc),
    )


@router.get("/status")
async def status() -> dict:
    service = get_engagement_service()
    return service.status()
