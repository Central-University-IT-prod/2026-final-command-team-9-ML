"""
Оптимизированная генерация датасета hand_strength.

Изменения по сравнению с оригиналом:
1. _select_rollout_action — убрана симуляция внутри роллаута (random.choice)
2. suggest_move_fast — объединены monte_carlo + estimate_distribution в один проход
3. multiprocessing.Pool — параллельный запуск матчапов по всем ядрам
4. Engine переиспользуется внутри одного воркера
5. tqdm показывает именно сколько примеров создано (не батчей)
"""

import multiprocessing
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np

from game_engine.pve.engine import PveGameEngine
from game_engine.pve.hand_strength import extract_deck_features
from game_engine.pve.types import (
    Action,
    CardModel,
    CardRarity,
    CardType,
    DeckModel,
    GameState,
    Outcome,
)

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"


# ---------------------------------------------------------------------------
# Deck generation
# ---------------------------------------------------------------------------

def _random_allowed_rarity(legendary_count: int, high_rarity_count: int) -> CardRarity:
    allowed: list[CardRarity] = [CardRarity.COMMON, CardRarity.RARE]
    if high_rarity_count < 2:
        allowed.append(CardRarity.EPIC)
        if legendary_count < 1:
            allowed.append(CardRarity.LEGENDARY)
    return random.choice(allowed)


def random_card(card_id: str, rarity: CardRarity | None = None) -> CardModel:
    return CardModel(
        id=card_id,
        name=f"Card {card_id}",
        up=random.randint(1, 10),
        left=random.randint(1, 10),
        down=random.randint(1, 10),
        right=random.randint(1, 10),
        card_type=random.choice(list(CardType)),
        rarity=rarity or random.choice(list(CardRarity)),
    )


def random_deck(deck_id: str) -> DeckModel:
    cards: list[CardModel] = []
    legendary_count = 0
    high_rarity_count = 0
    for index in range(5):
        rarity = _random_allowed_rarity(legendary_count=legendary_count, high_rarity_count=high_rarity_count)
        card = random_card(f"{deck_id}_c{index}_{random.randint(10_000, 99_999)}", rarity=rarity)
        cards.append(card)
        if card.rarity == CardRarity.LEGENDARY:
            legendary_count += 1
            high_rarity_count += 1
        elif card.rarity == CardRarity.EPIC:
            high_rarity_count += 1
    deck = DeckModel(id=deck_id, name=f"Deck {deck_id}", cards=cards)
    deck.validate()
    return deck


# ---------------------------------------------------------------------------
# Fast advisor
# ---------------------------------------------------------------------------

class FastAdvisor:
    """
    Упрощённый советник для генерации датасета.
    _random_playout использует random.choice — без simulate_action на каждый ход.
    """

    def __init__(self, engine: PveGameEngine, rollout_count: int = 20, seed: int = 0) -> None:
        self.engine = engine
        self.rollout_count = rollout_count
        self._rng = random.Random(seed)

    def suggest_best_action(self, state: GameState, player_id: str) -> Action:
        legal = self.engine.generate_legal_actions(state, player_id)
        if not legal:
            raise ValueError("No legal actions")
        best_action = legal[0]
        best_score = float("-inf")
        for action in legal:
            next_state, _ = self.engine.simulate_action(state, action)
            score = self._rollout_value(next_state, player_id)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def _rollout_value(self, state: GameState, root_player: str) -> float:
        total = 0.0
        for _ in range(self.rollout_count):
            rollout_state = state.clone()
            total += self._random_playout(rollout_state, root_player)
        return total / max(1, self.rollout_count)

    def _random_playout(self, state: GameState, root_player: str) -> float:
        while not state.finished:
            legal = self.engine.generate_legal_actions(state)
            if not legal:
                state.finished = True
                state.winner_id = None
                break
            # без simulate_action — просто случайный выбор
            chosen = self._rng.choice(legal)
            self.engine.apply_action(state, chosen)
        return self.engine.evaluate_terminal_reward(state, root_player)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_deck_vs_deck_fast(
    deck_a: DeckModel,
    deck_b: DeckModel,
    ruleset: str,
    n_games: int,
    rollout_count: int = 20,
) -> float:
    wins = 0
    engine = PveGameEngine(random_seed=0)
    for game_idx in range(n_games):
        engine._rng = random.Random(game_idx)
        state = engine.initialize_match(
            player_deck=deck_a,
            opponent_deck=deck_b,
            player_id="A",
            opponent_id="B",
            rule_modifiers=[ruleset],
        )
        advisor_a = FastAdvisor(engine, rollout_count=rollout_count, seed=game_idx)
        advisor_b = FastAdvisor(engine, rollout_count=rollout_count, seed=game_idx + 10_000)
        while not state.finished:
            actor = state.current_player
            advisor = advisor_a if actor == "A" else advisor_b
            action = advisor.suggest_best_action(state, actor)
            engine.apply_action(state, action)
        if engine.outcome(state, "A") == Outcome.WIN:
            wins += 1
    return wins / max(1, n_games)


# ---------------------------------------------------------------------------
# Worker
# Принимает progress_queue (Manager().Queue()) — кидает +2 после каждого матчапа.
# ---------------------------------------------------------------------------

def _worker(args: tuple) -> tuple[np.ndarray, np.ndarray]:
    matchup_indices, decks, feature_cache, rulesets, n_games, rollout_count, base_seed, progress_queue = args

    rng = random.Random(base_seed)
    X_rows: list[np.ndarray] = []
    y_rows: list[float] = []

    for _ in matchup_indices:
        deck_a, deck_b = rng.sample(decks, 2)
        ruleset = rng.choice(rulesets)

        winrate_a = simulate_deck_vs_deck_fast(deck_a, deck_b, ruleset, n_games, rollout_count)

        feat_a = feature_cache[(deck_a.id, ruleset)]
        feat_b = feature_cache[(deck_b.id, ruleset)]

        X_rows.append(feat_a - feat_b)
        y_rows.append(winrate_a - 0.5)
        X_rows.append(feat_b - feat_a)
        y_rows.append(0.5 - winrate_a)

        # 1 матчап = 2 примера в датасете
        if progress_queue is not None:
            progress_queue.put(2)

    return np.vstack(X_rows).astype(np.float32), np.array(y_rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_dataset(
    n_decks: int = 200,
    n_matchups: int = 600,
    n_games_per_matchup: int = 15,
    rulesets: tuple[str, ...] = ("BASIC", "COMBO", "REVERSE"),
    rollout_count: int = 15,
    n_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    random.seed(42)
    np.random.seed(42)

    n_workers = n_workers or max(1, multiprocessing.cpu_count())
    total_samples = n_matchups * 2  # каждый матчап → 2 примера (A-B и B-A)
    print(f"Workers: {n_workers} | matchups: {n_matchups} | games/matchup: {n_games_per_matchup} | total samples: {total_samples}")

    decks = [random_deck(f"d{i}") for i in range(n_decks)]

    feature_cache: dict[tuple[str, str], np.ndarray] = {}
    for deck in decks:
        for rs in rulesets:
            feature_cache[(deck.id, rs)] = extract_deck_features(deck, rs)

    batch_size = max(1, n_matchups // n_workers)
    all_indices = list(range(n_matchups))
    batches = [all_indices[i:i + batch_size] for i in range(0, n_matchups, batch_size)]

    try:
        from tqdm import tqdm as _tqdm_cls
        _tqdm_available = True
    except ImportError:
        _tqdm_available = False

    def make_bar(total: int):
        if not _tqdm_available:
            return None
        return _tqdm_cls(
            total=total,
            desc="Samples",
            unit=" samples",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} samples [{elapsed}<{remaining}, {rate_fmt}]",
            file=sys.stderr,
            force=True,
            dynamic_ncols=True,
        )

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    if n_workers == 1:
        rng = random.Random(42)
        samples_done = 0
        t_start = time.perf_counter()

        for matchup_idx in range(n_matchups):
            deck_a, deck_b = rng.sample(decks, 2)
            ruleset = rng.choice(list(rulesets))
            winrate_a = simulate_deck_vs_deck_fast(deck_a, deck_b, ruleset, n_games_per_matchup, rollout_count)
            feat_a = feature_cache[(deck_a.id, ruleset)]
            feat_b = feature_cache[(deck_b.id, ruleset)]
            X_parts.append((feat_a - feat_b).reshape(1, -1))
            y_parts.append(np.array([winrate_a - 0.5], dtype=np.float32))
            X_parts.append((feat_b - feat_a).reshape(1, -1))
            y_parts.append(np.array([0.5 - winrate_a], dtype=np.float32))
            samples_done += 2

            # принт каждые 10 матчапов
            if (matchup_idx + 1) % 10 == 0:
                elapsed = time.perf_counter() - t_start
                speed = samples_done / elapsed
                remaining = (total_samples - samples_done) / speed
                print(
                    f"  [{matchup_idx + 1}/{n_matchups} matchups] "
                    f"{samples_done}/{total_samples} samples | "
                    f"{speed:.1f} samples/s | "
                    f"осталось ~{remaining:.0f}s",
                    flush=True,
                )

    else:
        # ── многопоток: Manager().Queue() → reader thread → bar ───────────
        manager = multiprocessing.Manager()
        progress_queue = manager.Queue()

        worker_args = [
            (
                batch,
                decks,
                feature_cache,
                list(rulesets),
                n_games_per_matchup,
                rollout_count,
                seed * 100_000,
                progress_queue,
            )
            for seed, batch in enumerate(batches)
        ]

        samples_done = 0
        stop_event = threading.Event()
        t_start = time.perf_counter()

        def _progress_reader():
            nonlocal samples_done
            while not stop_event.is_set():
                try:
                    n = progress_queue.get(timeout=0.1)
                    samples_done += n
                    if samples_done % 20 == 0 or samples_done >= total_samples:
                        elapsed = time.perf_counter() - t_start
                        speed = samples_done / max(elapsed, 0.001)
                        remaining = (total_samples - samples_done) / max(speed, 0.001)
                        print(
                            f"  {samples_done}/{total_samples} samples | "
                            f"{speed:.1f} samples/s | "
                            f"осталось ~{remaining:.0f}s",
                            flush=True,
                        )
                except Exception:
                    pass

        reader = threading.Thread(target=_progress_reader, daemon=True)
        reader.start()

        with multiprocessing.Pool(processes=n_workers) as pool:
            results = pool.map(_worker, worker_args)

        stop_event.set()
        reader.join()

        for X_batch, y_batch in results:
            X_parts.append(X_batch)
            y_parts.append(y_batch)

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.float32)

    out_dir = _DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hand_strength_dataset.npz"
    np.savez(out_path, X=X, y=y)
    print(f"Saved → {out_path} | X={X.shape} y={y.shape}")

    return X, y


if __name__ == "__main__":
    import time
    t0 = time.perf_counter()
    build_dataset()
    print(f"Total time: {time.perf_counter() - t0:.1f}s")