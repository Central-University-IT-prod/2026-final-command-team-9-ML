from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from logging import Logger
from random import Random
from typing import Optional, Type

from .types import Action, GameState


class RuleModifier(ABC):
    name: str = "base"
    priority: int = 100
    blocks: set[str] = set()
    overrides: set[str] = set()

    def on_match_start(self, state: GameState, rng: Random, logger: Logger) -> None:
        return None

    def update_visibility(self, state: GameState, rng: Random, logger: Logger) -> None:
        return None

    def allowed_card_ids(
        self,
        state: GameState,
        player_id: str,
        rng: Random,
        logger: Logger,
    ) -> Optional[set[str]]:
        return None

    def allowed_positions(
        self,
        state: GameState,
        player_id: str,
        rng: Random,
        logger: Logger,
    ) -> Optional[set[int]]:
        return None

    def transform_action(
        self,
        state: GameState,
        action: Action,
        rng: Random,
        logger: Logger,
    ) -> Action:
        return action


@dataclass(frozen=True)
class ResolvedRuleSet:
    active: tuple[RuleModifier, ...]
    blocked: frozenset[str]
    overridden: frozenset[str]


class RuleRegistry:
    def __init__(self) -> None:
        self._rules: dict[str, Type[RuleModifier]] = {}

    def register(self, rule_type: Type[RuleModifier]) -> None:
        self._rules[rule_type.name] = rule_type

    def create(self, name: str) -> RuleModifier:
        rule_type = self._rules.get(name)
        if rule_type is None:
            raise ValueError(f"Unknown rule modifier: {name}")
        return rule_type()

    def resolve(self, names: list[str], blocked_rules: Optional[set[str]] = None) -> ResolvedRuleSet:
        blocked = set(blocked_rules or set())
        created: list[RuleModifier] = [self.create(name) for name in names if name not in blocked]

        overridden: set[str] = set()
        for rule in created:
            blocked.update(rule.blocks)
            overridden.update(rule.overrides)

        resolved = [
            rule for rule in created if rule.name not in blocked and rule.name not in overridden
        ]
        resolved.sort(key=lambda item: item.priority)

        return ResolvedRuleSet(
            active=tuple(resolved),
            blocked=frozenset(blocked),
            overridden=frozenset(overridden),
        )


class AllOpenRule(RuleModifier):
    name = "all_open"
    priority = 10
    overrides = {"three_open"}

    def update_visibility(self, state: GameState, rng: Random, logger: Logger) -> None:
        for viewer in state.players:
            opponent = state.opponent_of(viewer)
            state.visibility[viewer] = {card.instance_id for card in state.hands[opponent]}


class ThreeOpenRule(RuleModifier):
    name = "three_open"
    priority = 20

    def update_visibility(self, state: GameState, rng: Random, logger: Logger) -> None:
        for viewer in state.players:
            opponent = state.opponent_of(viewer)
            opponent_cards = [card.instance_id for card in state.hands[opponent]]
            if len(opponent_cards) <= 3:
                state.visibility[viewer] = set(opponent_cards)
                continue
            state.visibility[viewer] = set(rng.sample(opponent_cards, 3))


class OrderRule(RuleModifier):
    name = "order"
    priority = 30

    def allowed_card_ids(
        self,
        state: GameState,
        player_id: str,
        rng: Random,
        logger: Logger,
    ) -> Optional[set[str]]:
        hand = state.hands[player_id]
        if not hand:
            return set()

        index = state.move_order_index.get(player_id, 0)
        if index >= len(hand):
            index = len(hand) - 1
        return {hand[index].instance_id}


class ChaosRule(RuleModifier):
    name = "chaos"
    priority = 40

    def allowed_positions(
        self,
        state: GameState,
        player_id: str,
        rng: Random,
        logger: Logger,
    ) -> Optional[set[int]]:
        empty_positions = state.available_positions
        if not empty_positions:
            return set()

        key = f"chaos:{player_id}:{state.turn}"
        cached_value = state.meta.get(key)
        if isinstance(cached_value, int) and cached_value in empty_positions:
            return {cached_value}

        forced_position = rng.choice(empty_positions)
        state.meta[key] = forced_position
        return {forced_position}

    def transform_action(
        self,
        state: GameState,
        action: Action,
        rng: Random,
        logger: Logger,
    ) -> Action:
        key = f"chaos:{action.player_id}:{state.turn}"
        forced_position = state.meta.get(key)
        if not isinstance(forced_position, int):
            empty_positions = state.available_positions
            if not empty_positions:
                return action
            forced_position = rng.choice(empty_positions)
            state.meta[key] = forced_position

        if forced_position != action.position:
            logger.debug(
                "Chaos override: requested position=%s forced_position=%s",
                action.position,
                forced_position,
            )
        return Action(
            player_id=action.player_id,
            card_instance_id=action.card_instance_id,
            position=forced_position,
        )


class SwapRule(RuleModifier):
    name = "swap"
    priority = 50

    def on_match_start(self, state: GameState, rng: Random, logger: Logger) -> None:
        first, second = state.players
        first_hand = state.hands[first]
        second_hand = state.hands[second]
        if not first_hand or not second_hand:
            return

        first_index = rng.randrange(len(first_hand))
        second_index = rng.randrange(len(second_hand))
        first_hand[first_index], second_hand[second_index] = second_hand[second_index], first_hand[first_index]

        logger.debug(
            "Swap applied: player=%s index=%s <-> player=%s index=%s",
            first,
            first_index,
            second,
            second_index,
        )


def default_registry() -> RuleRegistry:
    registry = RuleRegistry()
    registry.register(AllOpenRule)
    registry.register(ThreeOpenRule)
    registry.register(OrderRule)
    registry.register(ChaosRule)
    registry.register(SwapRule)
    return registry
