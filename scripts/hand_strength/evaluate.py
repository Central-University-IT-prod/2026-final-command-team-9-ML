from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from scripts.ml.generate_dataset import random_deck, simulate_deck_vs_deck_fast
from game_engine.pve.hand_strength import extract_deck_features

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"


def evaluate_model(model, scaler, X_test, y_test):
    X_scaled = scaler.transform(X_test)
    pred = model.predict(X_scaled)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    errors = np.abs(pred - y_test)

    p50 = float(np.percentile(errors, 50))
    p90 = float(np.percentile(errors, 90))
    p95 = float(np.percentile(errors, 95))

    print(f"MAE: {mae:.6f}")
    print(f"R²: {r2:.6f}")
    print(f"Error percentiles: p50={p50:.6f} p90={p90:.6f} p95={p95:.6f}")

    out_dir = _DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "eval_plot.png"

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.3, s=12)
    lo = min(float(np.min(y_test)), float(np.min(pred)))
    hi = max(float(np.max(y_test)), float(np.max(pred)))
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Predicted vs Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"Saved plot to {out_path}")


def evaluate_matchmaking_quality(model, scaler, n_tests=200):
    correct = 0
    confidence_bins = {
        "low": {"total": 0, "correct": 0},
        "mid": {"total": 0, "correct": 0},
        "high": {"total": 0, "correct": 0},
    }

    for idx in range(n_tests):
        deck_a = random_deck(f"eval_a_{idx}")
        deck_b = random_deck(f"eval_b_{idx}")
        ruleset = np.random.choice(["BASIC", "COMBO", "REVERSE"])  # type: ignore[arg-type]

        feat_a = extract_deck_features(deck_a, str(ruleset))
        feat_b = extract_deck_features(deck_b, str(ruleset))
        diff = (feat_a - feat_b).reshape(1, -1)

        pred_diff = float(model.predict(scaler.transform(diff))[0])
        pred_sign = 1 if pred_diff >= 0.0 else -1

        wr = simulate_deck_vs_deck_fast(deck_a, deck_b, str(ruleset), n_games=5)
        actual_sign = 1 if wr >= 0.5 else -1

        ok = pred_sign == actual_sign
        if ok:
            correct += 1

        abs_diff = abs(pred_diff)
        if abs_diff < 0.1:
            bucket = "low"
        elif abs_diff < 0.2:
            bucket = "mid"
        else:
            bucket = "high"
        confidence_bins[bucket]["total"] += 1
        confidence_bins[bucket]["correct"] += int(ok)

    accuracy = correct / max(1, n_tests)
    print(f"Accuracy: {accuracy:.4f}")
    print("Confidence calibration:")
    for bucket in ("low", "mid", "high"):
        total = confidence_bins[bucket]["total"]
        bucket_acc = confidence_bins[bucket]["correct"] / max(1, total)
        print(f"  {bucket}: n={total}, acc={bucket_acc:.4f}")


if __name__ == "__main__":
    model_path = _DATA_DIR / "hand_strength_model.pkl"
    data_path = _DATA_DIR / "hand_strength_dataset.npz"
    with open(model_path, "rb") as fp:
        payload = pickle.load(fp)
    model = payload["model"]
    scaler = payload["scaler"]

    ds = np.load(data_path)
    X = ds["X"]
    y = ds["y"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    evaluate_model(model, scaler, X_test, y_test)
    evaluate_matchmaking_quality(model, scaler, n_tests=200)
