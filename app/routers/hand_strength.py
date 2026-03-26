from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app.dependencies import get_hand_strength_service
from app.hand_strength.estimator import CardModel, CardRarity, CardType, DeckModel, compute_dpi
from app.schemas import (
    HandStrengthScoreDiffRequest,
    HandStrengthScoreDiffResponse,
    HandStrengthScoreRequest,
    HandStrengthScoreResponse,
)


router = APIRouter(prefix="/v1/hand-strength", tags=["hand-strength"])


def _to_deck_model(deck) -> DeckModel:
    rarity_map = {
        "common": CardRarity.COMMON,
        "rare": CardRarity.RARE,
        "epic": CardRarity.EPIC,
        "legendary": CardRarity.LEGENDARY,
    }
    cards = [
        CardModel(
            id=card.id,
            name=card.name,
            up=card.up,
            down=card.down,
            left=card.left,
            right=card.right,
            card_type=CardType.HUMANOID,
            rarity=rarity_map[card.rarity.lower()],
        )
        for card in deck.cards
    ]
    model = DeckModel(id=deck.id, name=deck.name, cards=cards)
    model.validate()
    return model


@router.post("/score", response_model=HandStrengthScoreResponse)
async def score(body: HandStrengthScoreRequest) -> HandStrengthScoreResponse:
    estimator = get_hand_strength_service()
    if estimator is None:
        raise HTTPException(status_code=503, detail="model_not_loaded")

    deck = _to_deck_model(body.deck)
    hand_strength = float(estimator.score(deck, body.ruleset))
    dpi = compute_dpi(deck, hand_strength)
    model_version = None
    if isinstance(estimator.metadata, dict):
        model_version = estimator.metadata.get("version")
    return HandStrengthScoreResponse(
        hand_strength=hand_strength,
        dpi=dpi,
        model_version=model_version,
        computed_at=datetime.now(timezone.utc),
    )


@router.post("/score-diff", response_model=HandStrengthScoreDiffResponse)
async def score_diff(body: HandStrengthScoreDiffRequest) -> HandStrengthScoreDiffResponse:
    estimator = get_hand_strength_service()
    if estimator is None:
        raise HTTPException(status_code=503, detail="model_not_loaded")

    deck_a = _to_deck_model(body.deck_a)
    deck_b = _to_deck_model(body.deck_b)
    score_diff_value = float(estimator.score_diff(deck_a, deck_b, body.ruleset))
    score_a = float(estimator.score(deck_a, body.ruleset))
    score_b = float(estimator.score(deck_b, body.ruleset))
    dpi_a = compute_dpi(deck_a, score_a)
    dpi_b = compute_dpi(deck_b, score_b)
    model_version = None
    if isinstance(estimator.metadata, dict):
        model_version = estimator.metadata.get("version")

    return HandStrengthScoreDiffResponse(
        score_diff=score_diff_value,
        dpi_a=dpi_a,
        dpi_b=dpi_b,
        model_version=model_version,
    )
