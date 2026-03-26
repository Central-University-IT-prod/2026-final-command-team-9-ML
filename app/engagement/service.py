from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


_LOGGER = logging.getLogger("uvicorn.error")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame()

    X["deb_card_flg"] = df["deb_card_flg"]
    X["cred_card_flg"] = df["cred_card_flg"]
    X["has_both_cards"] = (df["deb_card_flg"] & df["cred_card_flg"]).astype(int)

    X["log_mb_sessions"] = np.log1p(df["mb_session_all_count"])
    X["log_wordle"] = np.log1p(df["wordle_game_ses_cnt"])
    X["log_quizi"] = np.log1p(df["quizi_game_ses_cnt"])

    X["mb_sessions"] = df["mb_session_all_count"]
    X["wordle_sessions"] = df["wordle_game_ses_cnt"]
    X["quizi_sessions"] = df["quizi_game_ses_cnt"]

    X["total_game_sessions"] = df["wordle_game_ses_cnt"] + df["quizi_game_ses_cnt"]
    X["log_total_game"] = np.log1p(X["total_game_sessions"])

    X["played_wordle"] = (df["wordle_game_ses_cnt"] > 0).astype(int)
    X["played_quizi"] = (df["quizi_game_ses_cnt"] > 0).astype(int)
    X["played_any_game"] = (X["total_game_sessions"] > 0).astype(int)
    X["played_both_games"] = (
        (df["wordle_game_ses_cnt"] > 0) & (df["quizi_game_ses_cnt"] > 0)
    ).astype(int)

    total = df["wordle_game_ses_cnt"] + df["quizi_game_ses_cnt"] + 1e-9
    X["game_diversity"] = 1.0 - np.abs(
        df["wordle_game_ses_cnt"] / total - df["quizi_game_ses_cnt"] / total
    )

    X["bank_x_game"] = X["log_mb_sessions"] * X["log_total_game"]
    X["active_bank_and_game"] = (
        (df["mb_session_all_count"] > 5) & (X["total_game_sessions"] > 0)
    ).astype(int)

    X["mb_tier"] = pd.cut(
        df["mb_session_all_count"],
        bins=[-1, 0, 10, 30, 100, 9999],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)

    return X


def score_to_segment(score: float) -> str:
    if score >= 0.5:
        return "Super-engaged 🔥"
    if score >= 0.3:
        return "Hot 🟠"
    if score >= 0.1:
        return "Warm 🟡"
    return "Cold 🔵"


def _normalize_segment(segment: str) -> str:
    mapping = {
        "super-engaged 🔥": "super_engaged",
        "hot 🟠": "hot",
        "warm 🟡": "warm",
        "cold 🔵": "cold",
    }
    return mapping.get(segment.strip().lower(), "cold")


class EngagementService:
    def __init__(self):
        model_path = Path(os.environ.get("ENGAGEMENT_MODEL_PATH", "data/engagement_model.pkl"))
        self.model_path = model_path
        self.model = None
        self.model_meta: dict = {}
        self.contract_ok = False
        self.contract_error: str | None = None
        self.runtime_stats: dict[str, int | str | None] = {
            "attempts": 0,
            "errors": 0,
            "fallbacks": 0,
            "last_error_code": None,
        }
        self.degraded_error_rate_threshold = 0.25
        self.degraded_min_attempts = 20

        if not model_path.exists():
            _LOGGER.warning("Engagement model not found: %s", model_path)
            return

        try:
            with model_path.open("rb") as fp:
                payload = pickle.load(fp)
            if isinstance(payload, dict):
                self.model = payload.get("model")
                self.model_meta = {
                    "version": payload.get("version"),
                    "best_model_name": payload.get("best_model_name"),
                    "feature_count": len(payload.get("feature_names", []) or []),
                }
                self._validate_model_contract(payload)
            else:
                self.model = payload
                self.contract_ok = False
                self.contract_error = "legacy_payload_without_metadata"
        except Exception:
            _LOGGER.exception("Failed to load engagement model from %s", model_path)
            self.model = None
            self.contract_ok = False
            self.contract_error = "load_failed"

    def _validate_model_contract(self, payload: dict) -> None:
        required_keys = {"model", "feature_names", "best_model_name", "version"}
        missing = sorted(required_keys - set(payload.keys()))
        if missing:
            self.contract_ok = False
            self.contract_error = f"missing_keys:{','.join(missing)}"
            return

        feature_names = payload.get("feature_names") or []
        expected = list(build_features(
            pd.DataFrame(
                [{
                    "deb_card_flg": 0,
                    "cred_card_flg": 0,
                    "mb_session_all_count": 0,
                    "wordle_game_ses_cnt": 0,
                    "quizi_game_ses_cnt": 0,
                }]
            )
        ).columns)
        if list(feature_names) != expected:
            self.contract_ok = False
            self.contract_error = "feature_names_mismatch"
            return

        self.contract_ok = True
        self.contract_error = None

    def status(self) -> dict:
        attempts = int(self.runtime_stats["attempts"])
        errors = int(self.runtime_stats["errors"])
        fallbacks = int(self.runtime_stats["fallbacks"])
        error_rate = float(errors / attempts) if attempts > 0 else 0.0
        degraded_by_quality = (
            attempts >= self.degraded_min_attempts and error_rate >= self.degraded_error_rate_threshold
        )
        return {
            "path": str(self.model_path),
            "exists": self.model_path.exists(),
            "loaded": self.model is not None,
            "source": "ml" if self.model is not None else "fallback",
            "version": self.model_meta.get("version"),
            "model_family": self.model_meta.get("best_model_name"),
            "feature_count": self.model_meta.get("feature_count"),
            "contract_ok": self.contract_ok,
            "contract_error": self.contract_error,
            "attempts": attempts,
            "errors": errors,
            "fallbacks": fallbacks,
            "error_rate": error_rate,
            "degraded": (self.model is None) or (not self.contract_ok) or degraded_by_quality,
            "last_error_code": self.runtime_stats["last_error_code"],
        }

    def _record_runtime_result(self, source: str, error_code: str | None) -> None:
        self.runtime_stats["attempts"] = int(self.runtime_stats["attempts"]) + 1
        if source == "fallback":
            self.runtime_stats["fallbacks"] = int(self.runtime_stats["fallbacks"]) + 1
        if error_code is not None:
            self.runtime_stats["errors"] = int(self.runtime_stats["errors"]) + 1
            self.runtime_stats["last_error_code"] = error_code

    def score(
        self,
        deb_card_flg: int,
        cred_card_flg: int,
        mb_session_all_count: int,
        wordle_game_ses_cnt: int,
        quizi_game_ses_cnt: int,
    ) -> tuple[float, str]:
        if self.model is None:
            return 0.0, "cold"

        source = pd.DataFrame(
            [
                {
                    "deb_card_flg": deb_card_flg,
                    "cred_card_flg": cred_card_flg,
                    "mb_session_all_count": mb_session_all_count,
                    "wordle_game_ses_cnt": wordle_game_ses_cnt,
                    "quizi_game_ses_cnt": quizi_game_ses_cnt,
                }
            ]
        )
        features = build_features(source)
        score = float(self.model.predict_proba(features)[:, 1][0])
        segment = _normalize_segment(score_to_segment(score))
        return score, segment

    def safe_score(
        self,
        deb_card_flg: int,
        cred_card_flg: int,
        mb_session_all_count: int,
        wordle_game_ses_cnt: int,
        quizi_game_ses_cnt: int,
    ) -> dict:
        if self.model is None:
            response = {
                "score": 0.0,
                "segment": "cold",
                "source": "fallback",
                "status": "ok",
                "error_code": "model_unavailable",
            }
            self._record_runtime_result(source=str(response["source"]), error_code=str(response["error_code"]))
            return response

        if not self.contract_ok:
            response = {
                "score": 0.0,
                "segment": "cold",
                "source": "fallback",
                "status": "ok",
                "error_code": self.contract_error or "contract_invalid",
            }
            self._record_runtime_result(source=str(response["source"]), error_code=str(response["error_code"]))
            return response

        try:
            score, segment = self.score(
                deb_card_flg=deb_card_flg,
                cred_card_flg=cred_card_flg,
                mb_session_all_count=mb_session_all_count,
                wordle_game_ses_cnt=wordle_game_ses_cnt,
                quizi_game_ses_cnt=quizi_game_ses_cnt,
            )
            response = {
                "score": float(score),
                "segment": str(segment),
                "source": "ml",
                "status": "ok",
                "error_code": None,
            }
            self._record_runtime_result(source=str(response["source"]), error_code=None)
            return response
        except Exception:
            _LOGGER.exception("Engagement scoring failed, switching to fallback")
            response = {
                "score": 0.0,
                "segment": "cold",
                "source": "fallback",
                "status": "ok",
                "error_code": "predict_failed",
            }
            self._record_runtime_result(source=str(response["source"]), error_code=str(response["error_code"]))
            return response
