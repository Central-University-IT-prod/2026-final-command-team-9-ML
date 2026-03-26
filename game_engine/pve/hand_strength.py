from __future__ import annotations

import logging
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from .types import CardModel, CardRarity, CardType
from .types import DeckModel
from typing import Optional

FEATURE_DIM = 63
_LOGGER = logging.getLogger("game_engine.pve.hand_strength")
_ESTIMATOR_SINGLETON: dict[str, "HandStrengthEstimator"] = {}
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DATA_DIR = _PROJECT_ROOT / "data"
_DEFAULT_MODEL_PATH = _DATA_DIR / "hand_strength_model.pkl"
_RUNTIME_STATS: dict[str, int | str | None] = {
    "attempts": 0,
    "errors": 0,
    "fallbacks": 0,
    "last_error_code": None,
}
_DEGRADED_ERROR_RATE_THRESHOLD = 0.25
_DEGRADED_MIN_ATTEMPTS = 20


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
    def __init__(self, model_path: str | Path = _DEFAULT_MODEL_PATH):
        self.model_path = str(model_path)
        with open(self.model_path, "rb") as fp:
            payload = pickle.load(fp)
        self.model = payload["model"]
        self.scaler = payload["scaler"]
        self.metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        # Поддержка старых моделей без калибровки
        self._calibration_scores: Optional[np.ndarray] = payload.get("calibration_scores")

        meta_dim = self.metadata.get("feature_dim")
        if meta_dim is not None and int(meta_dim) != FEATURE_DIM:
            raise ValueError(
                f"Model metadata feature_dim={meta_dim} does not match runtime FEATURE_DIM={FEATURE_DIM}"
            )

    def score(self, deck: DeckModel, ruleset: str = "BASIC") -> float:
        feat = extract_deck_features(deck, ruleset)
        avg  = self._average_deck_features(_normalize_ruleset(ruleset))
        diff = (feat - avg).reshape(1, -1)
        raw  = float(self.model.predict(self.scaler.transform(diff))[0])

        if self._calibration_scores is not None:
            # Percentile по реальному распределению предсказаний
            idx = int(np.searchsorted(self._calibration_scores, raw))
            n   = len(self._calibration_scores)
            return float(np.clip(idx / n, 0.0, 1.0))

        # Fallback для старых моделей без калибровки
        _LOGGER.warning("No calibration_scores in model, falling back to raw+0.5")
        return float(np.clip(raw + 0.5, 0.0, 1.0))

    def score_diff(self, deck_a: DeckModel, deck_b: DeckModel, ruleset: str = "BASIC") -> float:
        # score_diff не меняется — модель обучена именно на разностях,
        # поэтому raw уже правильно откалиброван
        feat_a = extract_deck_features(deck_a, ruleset)
        feat_b = extract_deck_features(deck_b, ruleset)
        diff   = (feat_a - feat_b).reshape(1, -1)
        raw    = float(self.model.predict(self.scaler.transform(diff))[0])
        return float(np.clip(raw, -0.5, 0.5))

    @lru_cache(maxsize=8)
    def _average_deck_features(self, ruleset: str) -> np.ndarray:
        cards = [
            CardModel(
                id=f"avg_{i}",
                name=f"Avg {i}",
                up=5, left=5, down=5, right=5,
                card_type=CardType.HUMANOID,
                rarity=CardRarity.COMMON,
            )
            for i in range(5)
        ]
        avg_deck = DeckModel(id="avg", name="Average Deck", cards=cards)
        return extract_deck_features(avg_deck, ruleset)


def get_estimator(model_path: str | None = None) -> HandStrengthEstimator | None:
    path = str(Path(model_path) if model_path is not None else _DEFAULT_MODEL_PATH)
    if path in _ESTIMATOR_SINGLETON:
        return _ESTIMATOR_SINGLETON[path]

    if not Path(path).exists():
        _LOGGER.warning("Hand strength model not found: %s", path)
        return None

    try:
        estimator = HandStrengthEstimator(model_path=path)
        sanity = estimator._average_deck_features("BASIC")
        if sanity.shape != (FEATURE_DIM,):
            raise ValueError(f"Invalid feature size {sanity.shape}, expected {(FEATURE_DIM,)}")
        _ESTIMATOR_SINGLETON[path] = estimator
        return estimator
    except Exception:
        _LOGGER.exception("Failed to load hand strength estimator from %s", path)
        return None


def get_estimator_status(model_path: str | None = None) -> dict[str, object]:
    path = str(Path(model_path) if model_path is not None else _DEFAULT_MODEL_PATH)
    path_obj = Path(path)
    exists = path_obj.exists()

    estimator = get_estimator(path)
    loaded = estimator is not None
    metadata = estimator.metadata if loaded and hasattr(estimator, "metadata") else {}
    attempts = int(_RUNTIME_STATS["attempts"])
    errors = int(_RUNTIME_STATS["errors"])
    fallbacks = int(_RUNTIME_STATS["fallbacks"])
    error_rate = float(errors / attempts) if attempts > 0 else 0.0
    degraded_by_quality = attempts >= _DEGRADED_MIN_ATTEMPTS and error_rate >= _DEGRADED_ERROR_RATE_THRESHOLD

    return {
        "path": str(path_obj),
        "exists": exists,
        "loaded": loaded,
        "source": "ml" if loaded else "fallback",
        "version": metadata.get("version") if isinstance(metadata, dict) else None,
        "model_family": metadata.get("model_family") if isinstance(metadata, dict) else None,
        "feature_dim": metadata.get("feature_dim") if isinstance(metadata, dict) else None,
        "attempts": attempts,
        "errors": errors,
        "fallbacks": fallbacks,
        "error_rate": error_rate,
        "degraded": (not loaded) or degraded_by_quality,
        "last_error_code": _RUNTIME_STATS["last_error_code"],
    }


def _record_runtime_result(source: str, error_code: str | None) -> None:
    _RUNTIME_STATS["attempts"] = int(_RUNTIME_STATS["attempts"]) + 1
    if source == "fallback":
        _RUNTIME_STATS["fallbacks"] = int(_RUNTIME_STATS["fallbacks"]) + 1
    if error_code is not None:
        _RUNTIME_STATS["errors"] = int(_RUNTIME_STATS["errors"]) + 1
        _RUNTIME_STATS["last_error_code"] = error_code


def safe_score_deck(deck: DeckModel, ruleset: str = "BASIC") -> dict[str, object]:
    estimator = get_estimator()
    if estimator is None:
        response = {
            "score": 0.0,
            "source": "fallback",
            "status": "ok",
            "error_code": "model_unavailable",
            "model_version": None,
        }
        _record_runtime_result(source=str(response["source"]), error_code=str(response["error_code"]))
        return response

    try:
        score = float(estimator.score(deck, ruleset))
        model_version = None
        if hasattr(estimator, "metadata") and isinstance(estimator.metadata, dict):
            model_version = estimator.metadata.get("version")
        response = {
            "score": score,
            "source": "ml",
            "status": "ok",
            "error_code": None,
            "model_version": model_version,
        }
        _record_runtime_result(source=str(response["source"]), error_code=None)
        return response
    except ValueError:
        _LOGGER.exception("Hand strength scoring contract error")
        response = {
            "score": 0.0,
            "source": "fallback",
            "status": "ok",
            "error_code": "input_contract_error",
            "model_version": None,
        }
        _record_runtime_result(source=str(response["source"]), error_code=str(response["error_code"]))
        return response
    except Exception:
        _LOGGER.exception("Hand strength scoring failed")
        response = {
            "score": 0.0,
            "source": "fallback",
            "status": "ok",
            "error_code": "predict_failed",
            "model_version": None,
        }
        _record_runtime_result(source=str(response["source"]), error_code=str(response["error_code"]))
        return response
