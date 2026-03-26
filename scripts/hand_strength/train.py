from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from game_engine.pve.hand_strength import FEATURE_DIM


_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"


def _feature_names() -> list[str]:
    names: list[str] = []
    card_stat_names = [
        "up",
        "down",
        "left",
        "right",
        "sum",
        "max",
        "min",
        "spread",
        "mean",
        "std",
        "ruleset_adjusted_mean",
    ]
    for card_idx in range(5):
        for stat in card_stat_names:
            names.append(f"card{card_idx}_{stat}")

    names.extend(
        [
            "deck_mean",
            "deck_max",
            "deck_min",
            "deck_std",
            "deck_star_count",
            "deck_weak_count",
            "deck_coverage",
            "deck_combo_balance",
        ]
    )
    if len(names) != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} feature names, got {len(names)}")
    return names

def train_hand_strength_model(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)
    ridge_pred = ridge.predict(X_val_scaled)
    ridge_mae = mean_absolute_error(y_val, ridge_pred)

    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=500,
        early_stopping=True,
        random_state=42,
    )
    mlp.fit(X_train_scaled, y_train)
    mlp_pred = mlp.predict(X_val_scaled)
    mlp_mae = mean_absolute_error(y_val, mlp_pred)

    print(f"Ridge MAE: {ridge_mae:.6f}")
    print(f"MLP   MAE: {mlp_mae:.6f}")

    model = ridge if ridge_mae <= mlp_mae else mlp

    all_preds = model.predict(scaler.transform(X))
    calibration_scores = np.sort(all_preds).astype(np.float32)
    print(
        f"Calibration: min={calibration_scores[0]:.4f} "
        f"p50={np.median(calibration_scores):.4f} "
        f"max={calibration_scores[-1]:.4f}"
    )

    return model, scaler, calibration_scores


def save_model(model, scaler, calibration_scores, path):
    feature_names = _feature_names()
    payload = {
        "model": model,
        "scaler": scaler,
        "calibration_scores": calibration_scores,
        "metadata": {
            "model_family": type(model).__name__,
            "feature_dim": FEATURE_DIM,
            "feature_names": feature_names,
            "version": "hand_strength.v1",
        },
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        pickle.dump(payload, fp)


if __name__ == "__main__":
    dataset = np.load(_DATA_DIR / "hand_strength_dataset.npz")
    X = dataset["X"]
    y = dataset["y"]

    model, scaler, calibration_scores = train_hand_strength_model(X, y)
    model_out = _DATA_DIR / "hand_strength_model.pkl"
    save_model(model, scaler, calibration_scores, model_out)
    print(f"Saved model to {model_out}")

    if isinstance(model, Ridge):
        names = _feature_names()
        weights = np.abs(model.coef_)
        top_indices = np.argsort(weights)[-10:][::-1]
        print("Top-10 Ridge coefficients by absolute value:")
        for idx in top_indices:
            print(f"  {names[idx]}: coef={model.coef_[idx]:.6f}")
