from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path

import numpy as np


FEATURE_DIM = 63


class CardRarity(str, Enum):
    COMMON = "common"
    RARE = "rare"
    EPIC = "epic"
    LEGENDARY = "legendary"


class CardType(str, Enum):
    BEAST = "beast"
    MACHINE = "machine"
    ARCANE = "arcane"
    ELEMENTAL = "elemental"
    HUMANOID = "humanoid"


@dataclass(frozen=True)
class CardModel:
    id: str
    name: str
    up: int
    left: int
    down: int
    right: int
    card_type: CardType
    rarity: CardRarity


@dataclass
class DeckModel:
    id: str
    name: str
    cards: list[CardModel]

    def validate(self) -> None:
        if len(self.cards) != 5:
            raise ValueError("Deck must contain exactly 5 cards")


def _normalize_ruleset(ruleset: str | None) -> str:
    value = (ruleset or "BASIC").upper()
    if value not in {"BASIC", "COMBO", "REVERSE"}:
        return "BASIC"
    return value


def _compute_coverage(cards) -> float:
    opposite = {
        "up": "down",
        "down": "up",
        "left": "right",
        "right": "left",
    }

    weak_cover_values: list[float] = []
    for index, card in enumerate(cards):
        current = {
            "up": float(card.up),
            "down": float(card.down),
            "left": float(card.left),
            "right": float(card.right),
        }
        others = cards[:index] + cards[index + 1 :]
        if not others:
            continue

        for direction, value in current.items():
            if value > 4:
                continue
            opposite_dir = opposite[direction]
            best_cover = max(float(getattr(other, opposite_dir)) for other in others)
            weak_cover_values.append(best_cover)

    if not weak_cover_values:
        return 0.0
    return float(np.mean(weak_cover_values))


def extract_deck_features(deck: DeckModel, ruleset: str) -> np.ndarray:
    rs = _normalize_ruleset(ruleset)
    cards = list(deck.cards)

    card_level_features: list[float] = []
    all_sides: list[float] = []
    combo_balance_parts: list[float] = []

    for card in cards:
        up = float(card.up)
        down = float(card.down)
        left = float(card.left)
        right = float(card.right)

        sides = np.array([up, down, left, right], dtype=np.float64)
        adjusted = (11.0 - sides) if rs == "REVERSE" else sides

        total = float(np.sum(sides))
        max_side = float(np.max(sides))
        min_side = float(np.min(sides))
        spread = max_side - min_side
        mean_side = float(np.mean(sides))
        std_side = float(np.std(sides))
        ruleset_adjusted_mean = float(np.mean(adjusted))

        card_level_features.extend(
            [
                up,
                down,
                left,
                right,
                total,
                max_side,
                min_side,
                spread,
                mean_side,
                std_side,
                ruleset_adjusted_mean,
            ]
        )

        all_sides.extend([up, down, left, right])
        combo_balance_parts.append(1.0 / (1.0 + std_side))

    sides_array = np.array(all_sides, dtype=np.float64) if all_sides else np.array([0.0], dtype=np.float64)
    deck_features = [
        float(np.mean(sides_array)),
        float(np.max(sides_array)),
        float(np.min(sides_array)),
        float(np.std(sides_array)),
        float(np.sum(sides_array >= 8.0)),
        float(np.sum(sides_array <= 3.0)),
        _compute_coverage(cards),
        float(np.mean(combo_balance_parts)) if combo_balance_parts else 0.0,
    ]

    features = np.array(card_level_features + deck_features, dtype=np.float32)
    if features.shape != (FEATURE_DIM,):
        raise ValueError(f"Expected feature dim {FEATURE_DIM}, got {features.shape}")
    return features


class HandStrengthEstimator:
    def __init__(self, model_path: str | Path | None = None):
        if model_path is None:
            model_path = Path(os.environ.get("HAND_STRENGTH_MODEL_PATH", "data/hand_strength_model.pkl"))
        self.model_path = str(model_path)

        with open(self.model_path, "rb") as fp:
            payload = pickle.load(fp)
        self.model = payload["model"]
        self.scaler = payload["scaler"]
        self.metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        self._calibration_scores: np.ndarray | None = payload.get("calibration_scores")

        meta_dim = self.metadata.get("feature_dim")
        if meta_dim is not None and int(meta_dim) != FEATURE_DIM:
            raise ValueError(
                f"Model metadata feature_dim={meta_dim} does not match runtime FEATURE_DIM={FEATURE_DIM}"
            )

    def score(self, deck: DeckModel, ruleset: str = "BASIC") -> float:
        feat = extract_deck_features(deck, ruleset)
        avg = self._average_deck_features(_normalize_ruleset(ruleset))
        diff = (feat - avg).reshape(1, -1)
        raw = float(self.model.predict(self.scaler.transform(diff))[0])

        if self._calibration_scores is not None:
            idx = int(np.searchsorted(self._calibration_scores, raw))
            n = len(self._calibration_scores)
            return float(np.clip(idx / n, 0.0, 1.0))

        return float(np.clip(raw + 0.5, 0.0, 1.0))

    def score_diff(self, deck_a: DeckModel, deck_b: DeckModel, ruleset: str = "BASIC") -> float:
        feat_a = extract_deck_features(deck_a, ruleset)
        feat_b = extract_deck_features(deck_b, ruleset)
        diff = (feat_a - feat_b).reshape(1, -1)
        raw = float(self.model.predict(self.scaler.transform(diff))[0])
        return float(np.clip(raw, -0.5, 0.5))

    @lru_cache(maxsize=8)
    def _average_deck_features(self, ruleset: str) -> np.ndarray:
        cards = [
            CardModel(
                id=f"avg_{i}",
                name=f"Avg {i}",
                up=5,
                left=5,
                down=5,
                right=5,
                card_type=CardType.HUMANOID,
                rarity=CardRarity.COMMON,
            )
            for i in range(5)
        ]
        avg_deck = DeckModel(id="avg", name="Average Deck", cards=cards)
        return extract_deck_features(avg_deck, ruleset)


_RARITY_WEIGHTS: dict[str, float] = {
    "legendary": 1.0,
    "epic": 0.65,
    "rare": 0.30,
    "common": 0.0,
}


def compute_dpi(deck: DeckModel, hand_strength: float) -> float:
    if not deck.cards:
        return hand_strength
    rarity_score = sum(_RARITY_WEIGHTS.get(c.rarity.value, 0.0) for c in deck.cards) / len(deck.cards)
    max_side = max(max(c.up, c.down, c.left, c.right) for c in deck.cards)
    ceiling = (max_side - 1) / 9.0
    return float(min(max(0.65 * hand_strength + 0.20 * rarity_score + 0.15 * ceiling, 0.0), 1.0))
