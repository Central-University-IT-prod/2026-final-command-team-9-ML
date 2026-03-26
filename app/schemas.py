from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, field_validator


_RULESET_VALUES = {"BASIC", "COMBO", "REVERSE"}


class CardSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    up: int = Field(ge=1, le=10)
    down: int = Field(ge=1, le=10)
    left: int = Field(ge=1, le=10)
    right: int = Field(ge=1, le=10)
    card_type: str = "humanoid"
    rarity: str = Field(pattern="^(common|rare|epic|legendary)$")


class DeckSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    cards: list[CardSchema] = Field(min_length=5, max_length=5)


class HandStrengthScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deck: DeckSchema
    ruleset: str = "BASIC"

    @field_validator("ruleset")
    @classmethod
    def validate_ruleset(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in _RULESET_VALUES:
            raise ValueError("ruleset must be one of BASIC, COMBO, REVERSE")
        return normalized


class HandStrengthScoreDiffRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deck_a: DeckSchema
    deck_b: DeckSchema
    ruleset: str = "BASIC"

    @field_validator("ruleset")
    @classmethod
    def validate_ruleset(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in _RULESET_VALUES:
            raise ValueError("ruleset must be one of BASIC, COMBO, REVERSE")
        return normalized


class HandStrengthScoreResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hand_strength: float
    dpi: float
    model_version: str | None
    computed_at: datetime


class HandStrengthScoreDiffResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score_diff: float
    dpi_a: float
    dpi_b: float
    model_version: str | None


class EngagementScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    deb_card_flg: int = Field(ge=0, le=1)
    cred_card_flg: int = Field(ge=0, le=1)
    mb_session_all_count: int = Field(ge=0)
    wordle_game_ses_cnt: int = Field(ge=0)
    quizi_game_ses_cnt: int = Field(ge=0)


class EngagementScoreResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    score: float
    segment: str
    source: str
    status: str
    error_code: str | None = None
    model_version: str | None = None
    computed_at: datetime


class EngagementBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    players: list[EngagementScoreRequest] = Field(min_length=1, max_length=500)


class EngagementBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    results: list[EngagementScoreResult]
    computed_at: datetime


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    models: dict
    uptime_seconds: int
