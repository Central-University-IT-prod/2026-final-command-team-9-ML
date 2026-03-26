from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


BOARD_SIZE = 3
BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
HAND_SIZE = 5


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


class Outcome(str, Enum):
    WIN = "win"
    LOSS = "loss"
    DRAW = "draw"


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


@dataclass(frozen=True)
class HandCard:
    instance_id: str
    card: CardModel


@dataclass
class DeckModel:
    id: str
    name: str
    cards: list[CardModel]

    def validate(
        self,
        legendary_limit: int = 1,
        high_rarity_limit: int = 2,
        high_rarities: Optional[set[CardRarity]] = None,
    ) -> None:
        if len(self.cards) != HAND_SIZE:
            raise ValueError(f"Deck must contain exactly {HAND_SIZE} cards")

        unique_card_ids = {card.id for card in self.cards}
        if len(unique_card_ids) != len(self.cards):
            raise ValueError("Deck cannot contain duplicate cards")

        high_rarity_set = high_rarities or {CardRarity.EPIC, CardRarity.LEGENDARY}
        legendary_count = sum(1 for card in self.cards if card.rarity == CardRarity.LEGENDARY)
        high_rarity_count = sum(1 for card in self.cards if card.rarity in high_rarity_set)

        if legendary_count > legendary_limit:
            raise ValueError(f"Deck cannot contain more than {legendary_limit} legendary card(s)")
        if high_rarity_count > high_rarity_limit:
            raise ValueError(f"Deck cannot contain more than {high_rarity_limit} high-rarity cards")


@dataclass(frozen=True)
class RewardModel:
    id: str
    kind: str
    amount: int


@dataclass(frozen=True)
class NpcModel:
    id: str
    name: str
    difficulty: str
    deck: DeckModel
    active_rules: tuple[str, ...]
    rewards: tuple[RewardModel, ...]
    location: str
    tournament_id: Optional[str] = None


@dataclass(frozen=True)
class TournamentModel:
    id: str
    name: str
    location: str
    npc_ids: tuple[str, ...]


@dataclass(frozen=True)
class Action:
    player_id: str
    card_instance_id: str
    position: int

    @property
    def position_x(self) -> int:
        return self.position // BOARD_SIZE

    @property
    def position_y(self) -> int:
        return self.position % BOARD_SIZE

    @staticmethod
    def from_xy(player_id: str, card_instance_id: str, position_x: int, position_y: int) -> "Action":
        if position_x < 0 or position_x >= BOARD_SIZE:
            raise ValueError("position_x must be in range [0, 2]")
        if position_y < 0 or position_y >= BOARD_SIZE:
            raise ValueError("position_y must be in range [0, 2]")
        return Action(
            player_id=player_id,
            card_instance_id=card_instance_id,
            position=position_x * BOARD_SIZE + position_y,
        )


@dataclass
class PlacedCard:
    owner_id: str
    instance_id: str
    card: CardModel


@dataclass
class RewardConfig:
    win: float = 1.0
    loss: float = -1.0
    draw: float = 0.1


@dataclass
class GameState:
    board: list[Optional[PlacedCard]]
    hands: dict[str, list[HandCard]]
    players: tuple[str, str]
    current_player: str
    active_rules: tuple[str, ...]
    visibility: dict[str, set[str]]
    ruleset: str = "BASIC"
    blocked_rules: set[str] = field(default_factory=set)
    overridden_rules: set[str] = field(default_factory=set)
    move_order_index: dict[str, int] = field(default_factory=dict)
    turn: int = 0
    finished: bool = False
    winner_id: Optional[str] = None
    meta: dict[str, object] = field(default_factory=dict)

    def clone(self) -> GameState:
        return GameState(
            board=[None if slot is None else PlacedCard(slot.owner_id, slot.instance_id, slot.card) for slot in self.board],
            hands={player_id: list(cards) for player_id, cards in self.hands.items()},
            players=self.players,
            current_player=self.current_player,
            active_rules=self.active_rules,
            visibility={player_id: set(values) for player_id, values in self.visibility.items()},
            ruleset=self.ruleset,
            blocked_rules=set(self.blocked_rules),
            overridden_rules=set(self.overridden_rules),
            move_order_index=dict(self.move_order_index),
            turn=self.turn,
            finished=self.finished,
            winner_id=self.winner_id,
            meta=dict(self.meta),
        )

    @property
    def available_positions(self) -> list[int]:
        return [index for index, slot in enumerate(self.board) if slot is None]

    def opponent_of(self, player_id: str) -> str:
        first, second = self.players
        if player_id == first:
            return second
        if player_id == second:
            return first
        raise ValueError("Unknown player_id")


@dataclass(frozen=True)
class MoveOutcome:
    applied_action: Action
    captured_positions: tuple[int, ...]
    finished: bool
    winner_id: Optional[str]
    score: dict[str, int]


@dataclass(frozen=True)
class StateEncoding:
    available_positions: tuple[int, ...]
    available_cards: dict[str, tuple[str, ...]]
    active_modifiers: tuple[str, ...]
    board_state: tuple[dict[str, object], ...]
    hidden_cards: dict[str, tuple[str, ...]]
