from __future__ import annotations

import logging
from dataclasses import dataclass
from random import Random
from typing import Iterable, Optional

from .rules import ResolvedRuleSet, RuleRegistry, default_registry
from .types import (
    Action,
    BOARD_CELLS,
    BOARD_SIZE,
    DeckModel,
    GameState,
    MoveOutcome,
    Outcome,
    PlacedCard,
    RewardConfig,
    StateEncoding,
)


_DIRECTION_TO_OFFSET = {
    "up": -BOARD_SIZE,
    "down": BOARD_SIZE,
    "left": -1,
    "right": 1,
}

_OPPOSITE_DIRECTION = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
}


@dataclass(frozen=True)
class MoveAlternative:
    action: Action
    expected_reward: float


class PveGameEngine:
    def __init__(
        self,
        reward_config: Optional[RewardConfig] = None,
        rule_registry: Optional[RuleRegistry] = None,
        random_seed: int = 0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.reward_config = reward_config or RewardConfig()
        self.rule_registry = rule_registry or default_registry()
        self.random_seed = random_seed
        self._rng = Random(random_seed)
        self._logger = logger or logging.getLogger("game_engine.pve")

    def initialize_match(
        self,
        player_deck: DeckModel,
        opponent_deck: DeckModel,
        player_id: str = "player",
        opponent_id: str = "npc",
        rule_modifiers: Optional[list[str]] = None,
        blocked_rules: Optional[set[str]] = None,
    ) -> GameState:
        player_deck.validate()
        opponent_deck.validate()

        _CAPTURE_RULESETS = {"BASIC", "REVERSE", "COMBO"}
        all_modifiers = list(rule_modifiers or [])
        capture_ruleset = next(
            (r.upper() for r in reversed(all_modifiers) if r.upper() in _CAPTURE_RULESETS),
            "BASIC",
        )
        modifier_rules = [r for r in all_modifiers if r.upper() not in _CAPTURE_RULESETS]

        requested_rules = tuple(all_modifiers)
        resolved_rules = self.rule_registry.resolve(modifier_rules, blocked_rules=set(blocked_rules or set()))
        players = (player_id, opponent_id)

        player_hand = [
            self._build_hand_instance(owner_id=player_id, card_id=card.id, index=index, card=card)
            for index, card in enumerate(player_deck.cards)
        ]
        opponent_hand = [
            self._build_hand_instance(owner_id=opponent_id, card_id=card.id, index=index, card=card)
            for index, card in enumerate(opponent_deck.cards)
        ]

        state = GameState(
            board=[None for _ in range(BOARD_CELLS)],
            hands={player_id: player_hand, opponent_id: opponent_hand},
            players=players,
            current_player=player_id,
            active_rules=tuple(rule.name for rule in resolved_rules.active),
            visibility={player_id: set(), opponent_id: set()},
            ruleset=capture_ruleset,
            blocked_rules=set(resolved_rules.blocked),
            overridden_rules=set(resolved_rules.overridden),
            move_order_index={player_id: 0, opponent_id: 0},
            turn=0,
            finished=False,
            winner_id=None,
            meta={
                "requested_rules": requested_rules,
                "requested_blocked_rules": tuple(blocked_rules or set()),
            },
        )

        self._apply_start_rules(state, resolved_rules)
        self._update_visibility(state, resolved_rules)
        return state

    def generate_legal_actions(self, state: GameState, player_id: Optional[str] = None) -> list[Action]:
        if state.finished:
            return []

        actor = player_id or state.current_player
        if actor != state.current_player:
            return []

        hand = state.hands.get(actor, [])
        if not hand:
            return []

        empty_positions = set(state.available_positions)
        if not empty_positions:
            return []

        allowed_card_ids = {item.instance_id for item in hand}
        allowed_positions = set(empty_positions)

        for rule in self._resolved_from_state(state).active:
            constrained_cards = rule.allowed_card_ids(state, actor, self._rng, self._logger)
            if constrained_cards is not None:
                allowed_card_ids &= constrained_cards
            constrained_positions = rule.allowed_positions(state, actor, self._rng, self._logger)
            if constrained_positions is not None:
                allowed_positions &= constrained_positions

        actions: list[Action] = []
        for hand_card in hand:
            if hand_card.instance_id not in allowed_card_ids:
                continue
            for position in sorted(allowed_positions):
                actions.append(
                    Action(
                        player_id=actor,
                        card_instance_id=hand_card.instance_id,
                        position=position,
                    )
                )
        return actions

    def apply_action(self, state: GameState, action: Action) -> MoveOutcome:
        if state.finished:
            raise ValueError("Match is already finished")
        if action.player_id != state.current_player:
            raise ValueError("Action player is not current player")

        transformed_action = action
        for rule in self._resolved_from_state(state).active:
            transformed_action = rule.transform_action(state, transformed_action, self._rng, self._logger)

        card = self._pop_card_from_hand(state, transformed_action.player_id, transformed_action.card_instance_id)
        if card is None:
            raise ValueError("Card instance not found in hand")

        if transformed_action.position not in state.available_positions:
            raise ValueError("Target position is not available")

        state.board[transformed_action.position] = PlacedCard(
            owner_id=transformed_action.player_id,
            instance_id=card.instance_id,
            card=card.card,
        )

        captured_positions = self._resolve_captures(
            state=state,
            source_positions=(transformed_action.position,),
            owner_id=transformed_action.player_id,
        )

        state.turn += 1
        state.move_order_index[transformed_action.player_id] = state.move_order_index.get(transformed_action.player_id, 0) + 1
        self._update_visibility(state, self._resolved_from_state(state))

        score = self.calculate_score(state)
        self._finalize_if_finished(state, score)

        if not state.finished:
            state.current_player = state.opponent_of(transformed_action.player_id)

        self._logger.debug(
            "Action applied: turn=%s player=%s card=%s pos=%s captured=%s score=%s",
            state.turn,
            transformed_action.player_id,
            transformed_action.card_instance_id,
            transformed_action.position,
            captured_positions,
            score,
        )

        return MoveOutcome(
            applied_action=transformed_action,
            captured_positions=tuple(sorted(captured_positions)),
            finished=state.finished,
            winner_id=state.winner_id,
            score=score,
        )

    def simulate_action(self, state: GameState, action: Action) -> tuple[GameState, MoveOutcome]:
        cloned = state.clone()
        outcome = self.apply_action(cloned, action)
        return cloned, outcome

    def evaluate_terminal_reward(self, state: GameState, perspective_player: str) -> float:
        if not state.finished:
            raise ValueError("State must be terminal")
        if state.winner_id is None:
            return self.reward_config.draw
        if state.winner_id == perspective_player:
            return self.reward_config.win
        return self.reward_config.loss

    def calculate_score(self, state: GameState) -> dict[str, int]:
        score = {state.players[0]: 0, state.players[1]: 0}
        for slot in state.board:
            if slot is None:
                continue
            score[slot.owner_id] += 1
        return score

    def encode_state(self, state: GameState, viewer_id: str) -> StateEncoding:
        if viewer_id not in state.players:
            raise ValueError("Unknown viewer")

        hidden_cards = {}
        for player_id in state.players:
            if player_id == viewer_id:
                continue
            visible = state.visibility.get(viewer_id, set())
            hidden_cards[player_id] = tuple(
                card.instance_id for card in state.hands[player_id] if card.instance_id not in visible
            )

        available_cards = {
            player_id: tuple(card.instance_id for card in cards)
            for player_id, cards in state.hands.items()
        }

        board_state = []
        for position, slot in enumerate(state.board):
            if slot is None:
                board_state.append({"position": position, "owner": None, "card": None})
                continue
            board_state.append(
                {
                    "position": position,
                    "owner": slot.owner_id,
                    "card": {
                        "id": slot.card.id,
                        "type": slot.card.card_type.value,
                        "rarity": slot.card.rarity.value,
                        "up": slot.card.up,
                        "left": slot.card.left,
                        "down": slot.card.down,
                        "right": slot.card.right,
                    },
                }
            )

        return StateEncoding(
            available_positions=tuple(state.available_positions),
            available_cards=available_cards,
            active_modifiers=state.active_rules,
            board_state=tuple(board_state),
            hidden_cards={key: tuple(value) for key, value in hidden_cards.items()},
        )

    def outcome(self, state: GameState, player_id: str) -> Outcome:
        if not state.finished:
            raise ValueError("State is not terminal")
        if state.winner_id is None:
            return Outcome.DRAW
        if state.winner_id == player_id:
            return Outcome.WIN
        return Outcome.LOSS

    def _apply_start_rules(self, state: GameState, resolved: ResolvedRuleSet) -> None:
        for rule in resolved.active:
            rule.on_match_start(state, self._rng, self._logger)

    def _update_visibility(self, state: GameState, resolved: ResolvedRuleSet) -> None:
        for viewer in state.players:
            state.visibility[viewer] = set()
        for rule in resolved.active:
            rule.update_visibility(state, self._rng, self._logger)

    def _resolved_from_state(self, state: GameState) -> ResolvedRuleSet:
        _CAPTURE_RULESETS = {"BASIC", "REVERSE", "COMBO"}
        modifier_names = [r for r in state.active_rules if r.upper() not in _CAPTURE_RULESETS]
        return self.rule_registry.resolve(modifier_names, blocked_rules=set(state.blocked_rules))

    def _build_hand_instance(self, owner_id: str, card_id: str, index: int, card) -> object:
        from .types import HandCard

        return HandCard(
            instance_id=f"{owner_id}:{index}:{card_id}",
            card=card,
        )

    def _pop_card_from_hand(self, state: GameState, player_id: str, card_instance_id: str):
        hand = state.hands.get(player_id, [])
        for index, hand_card in enumerate(hand):
            if hand_card.instance_id == card_instance_id:
                return hand.pop(index)
        return None

    def _resolve_captures(
        self,
        state: GameState,
        source_positions: Iterable[int],
        owner_id: str,
    ) -> set[int]:
        ruleset = state.ruleset.upper()
        reverse = ruleset == "REVERSE"
        chain = ruleset == "COMBO"

        captured: set[int] = set()
        # For BASIC and REVERSE only the initially placed card triggers captures
        # (no propagation). For COMBO newly captured cards are also queued.
        queue = list(source_positions)
        initial = set(queue)
        processed: set[int] = set()

        while queue:
            source_position = queue.pop(0)

            if not chain and source_position not in initial:
                continue

            if source_position in processed:
                continue
            processed.add(source_position)

            source_slot = state.board[source_position]
            if source_slot is None:
                continue

            for direction, target_position in self._adjacent_positions(source_position):
                target_slot = state.board[target_position]
                if target_slot is None or target_slot.owner_id == owner_id:
                    continue

                source_value = self._side_value(source_slot.card, direction)
                opposite = _OPPOSITE_DIRECTION[direction]
                target_value = self._side_value(target_slot.card, opposite)

                wins = source_value < target_value if reverse else source_value > target_value
                if not wins:
                    continue

                target_slot.owner_id = owner_id
                if target_position not in captured:
                    captured.add(target_position)
                    queue.append(target_position)

        return captured

    def _adjacent_positions(self, position: int) -> list[tuple[str, int]]:
        row = position // BOARD_SIZE
        col = position % BOARD_SIZE
        result: list[tuple[str, int]] = []

        if row > 0:
            result.append(("up", position + _DIRECTION_TO_OFFSET["up"]))
        if row < BOARD_SIZE - 1:
            result.append(("down", position + _DIRECTION_TO_OFFSET["down"]))
        if col > 0:
            result.append(("left", position + _DIRECTION_TO_OFFSET["left"]))
        if col < BOARD_SIZE - 1:
            result.append(("right", position + _DIRECTION_TO_OFFSET["right"]))

        return result

    def _side_value(self, card, direction: str) -> int:
        if direction == "up":
            return card.up
        if direction == "down":
            return card.down
        if direction == "left":
            return card.left
        return card.right

    def _finalize_if_finished(self, state: GameState, score: dict[str, int]) -> None:
        no_cells_left = len(state.available_positions) == 0
        no_cards_left = not state.hands[state.players[0]] and not state.hands[state.players[1]]

        if not no_cells_left and not no_cards_left:
            return

        player_a, player_b = state.players
        state.finished = True
        if score[player_a] == score[player_b]:
            state.winner_id = None
        elif score[player_a] > score[player_b]:
            state.winner_id = player_a
        else:
            state.winner_id = player_b
