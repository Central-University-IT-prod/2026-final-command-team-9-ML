from __future__ import annotations

from app.engagement.service import EngagementService
from app.hand_strength.estimator import HandStrengthEstimator


_HAND_STRENGTH: HandStrengthEstimator | None = None
_ENGAGEMENT: EngagementService | None = None


def set_services(hand_strength: HandStrengthEstimator | None, engagement: EngagementService) -> None:
    global _HAND_STRENGTH, _ENGAGEMENT
    _HAND_STRENGTH = hand_strength
    _ENGAGEMENT = engagement


def get_hand_strength_service() -> HandStrengthEstimator | None:
    return _HAND_STRENGTH


def get_engagement_service() -> EngagementService:
    if _ENGAGEMENT is None:
        raise RuntimeError("engagement_service_not_initialized")
    return _ENGAGEMENT
