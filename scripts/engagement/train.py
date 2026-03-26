"""
Engagement prediction pipeline
Target: game_task_done_flg (binary, 2.4% positive)
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# DATA_PATH = "./data/games_data_product_case_032026.csv"
# OUT_DIR = Path("/data/outputs")
# OUT_DIR.mkdir(parents=True, exist_ok=True)


_HERE = Path(__file__).resolve().parent  # scripts/ml/
_ROOT = _HERE.parent.parent  # project root

DATA_PATH = _ROOT / "data" / "games_data_product_case_032026.csv"
OUT_DIR = _ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
# ── 1. LOAD & CLEAN ──────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    # fix decimal comma in mb_session_all_count
    df["mb_session_all_count"] = (
        df["mb_session_all_count"]
        .astype(str)
        .str.replace(",", ".")
        .astype(float)
        .astype(int)
    )
    return df


# ── 2. FEATURE ENGINEERING ──────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame()

    # raw features
    X["deb_card_flg"] = df["deb_card_flg"]
    X["cred_card_flg"] = df["cred_card_flg"]
    X["has_both_cards"] = (df["deb_card_flg"] & df["cred_card_flg"]).astype(int)

    # log-transformed counts (heavy right skew)
    X["log_mb_sessions"] = np.log1p(df["mb_session_all_count"])
    X["log_wordle"] = np.log1p(df["wordle_game_ses_cnt"])
    X["log_quizi"] = np.log1p(df["quizi_game_ses_cnt"])

    # raw counts (tree-based models can use directly)
    X["mb_sessions"] = df["mb_session_all_count"]
    X["wordle_sessions"] = df["wordle_game_ses_cnt"]
    X["quizi_sessions"] = df["quizi_game_ses_cnt"]

    # total game activity
    X["total_game_sessions"] = df["wordle_game_ses_cnt"] + df["quizi_game_ses_cnt"]
    X["log_total_game"] = np.log1p(X["total_game_sessions"])

    # activity flags (any game played at all)
    X["played_wordle"] = (df["wordle_game_ses_cnt"] > 0).astype(int)
    X["played_quizi"] = (df["quizi_game_ses_cnt"] > 0).astype(int)
    X["played_any_game"] = ((df["wordle_game_ses_cnt"] + df["quizi_game_ses_cnt"]) > 0).astype(int)
    X["played_both_games"] = (
        (df["wordle_game_ses_cnt"] > 0) & (df["quizi_game_ses_cnt"] > 0)
    ).astype(int)

    # game diversity: how balanced is activity across two games
    total = df["wordle_game_ses_cnt"] + df["quizi_game_ses_cnt"] + 1e-9
    X["game_diversity"] = 1.0 - np.abs(
        df["wordle_game_ses_cnt"] / total - df["quizi_game_ses_cnt"] / total
    )

    # bank × game interaction: active in both domains
    X["bank_x_game"] = X["log_mb_sessions"] * X["log_total_game"]
    X["active_bank_and_game"] = (
        (df["mb_session_all_count"] > 5) & (X["total_game_sessions"] > 0)
    ).astype(int)

    # mb activity tiers
    X["mb_tier"] = pd.cut(
        df["mb_session_all_count"],
        bins=[-1, 0, 10, 30, 100, 9999],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)

    return X


# ── 3. TRAIN / EVALUATE ──────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame):
    X = build_features(df)
    y = df["game_task_done_flg"]

    print(f"Dataset: {len(df):,} rows | positives: {y.sum():,} ({y.mean()*100:.1f}%)")
    print(f"Features: {X.shape[1]} — {list(X.columns)}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # class imbalance: weight minority class proportionally
    sample_weights = compute_sample_weight("balanced", y_train)

    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                C=0.1,
                random_state=42,
            )),
        ]),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=" * 55)
    for name, model in models.items():
        print(f"\n── {name} ──")

        if name == "GradientBoosting":
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)

        # cross-val ROC-AUC
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)

        print(f"  ROC-AUC:      {roc:.4f}")
        print(f"  PR-AUC:       {pr_auc:.4f}  (важнее при дисбалансе)")
        print(f"  CV ROC-AUC:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # threshold at 0.5 report
        pred = (proba >= 0.5).astype(int)
        print(classification_report(y_test, pred, target_names=["not engaged", "engaged"]))

        results[name] = {
            "model": model,
            "proba": proba,
            "roc_auc": roc,
            "pr_auc": pr_auc,
        }

    # pick best by PR-AUC (right metric for imbalanced)
    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best = results[best_name]
    print(f"\n✓ Best model: {best_name}  (PR-AUC={best['pr_auc']:.4f})")

    return results, best_name, X_test, y_test, X.columns.tolist()


# ── 4. FEATURE IMPORTANCE ────────────────────────────────────────────────────

def plot_feature_importance(results, feature_names, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, model_name in zip(axes, ["GradientBoosting", "RandomForest"]):
        model = results[model_name]["model"]
        importances = model.feature_importances_
        idx = np.argsort(importances)[-15:]  # top-15
        ax.barh(
            [feature_names[i] for i in idx],
            importances[idx],
            color="#4C72B0",
        )
        ax.set_title(f"Feature Importance — {model_name}", fontsize=11)
        ax.set_xlabel("Importance")
        ax.tick_params(labelsize=9)

    plt.tight_layout()
    path = out_dir / "feature_importance.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ── 5. ROC / PR CURVES ───────────────────────────────────────────────────────

def plot_curves(results, y_test, out_dir):
    colors = {"LogisticRegression": "#e74c3c", "GradientBoosting": "#2ecc71", "RandomForest": "#3498db"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for name, res in results.items():
        proba = res["proba"]
        roc = res["roc_auc"]
        pr = res["pr_auc"]
        color = colors[name]

        # ROC
        RocCurveDisplay.from_predictions(
            y_test, proba, name=f"{name} (AUC={roc:.3f})", ax=ax1, color=color
        )
        # PR
        PrecisionRecallDisplay.from_predictions(
            y_test, proba, name=f"{name} (AP={pr:.3f})", ax=ax2, color=color
        )

    ax1.set_title("ROC Curve", fontsize=12)
    ax2.set_title("Precision-Recall Curve", fontsize=12)
    for ax in (ax1, ax2):
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = out_dir / "roc_pr_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ── 6. ENGAGEMENT SCORE DISTRIBUTION ─────────────────────────────────────────

def plot_score_distribution(results, best_name, y_test, out_dir):
    proba = results[best_name]["proba"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # distribution by class
    ax = axes[0]
    ax.hist(proba[y_test == 0], bins=50, alpha=0.6, label="Not engaged", color="#e74c3c", density=True)
    ax.hist(proba[y_test == 1], bins=50, alpha=0.7, label="Engaged", color="#2ecc71", density=True)
    ax.set_xlabel("Engagement Score (probability)")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution by Class\n({best_name})")
    ax.legend()

    # cumulative: how many users above threshold
    ax = axes[1]
    thresholds = np.linspace(0, 1, 100)
    pct_flagged = [(proba >= t).mean() * 100 for t in thresholds]
    ax.plot(thresholds, pct_flagged, color="#3498db", linewidth=2)
    ax.axvline(0.3, color="orange", linestyle="--", label="threshold=0.3")
    ax.axvline(0.5, color="red", linestyle="--", label="threshold=0.5")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("% Users Flagged as Engaged")
    ax.set_title("Coverage vs Threshold")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = out_dir / "score_distribution.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ── 7. SEGMENT TABLE ─────────────────────────────────────────────────────────

def build_segment_table(df, results, best_name, out_dir):
    """Attach engagement score to full dataset and show segment stats."""
    X_full = build_features(df)
    model = results[best_name]["model"]
    df = df.copy()
    df["engagement_score"] = model.predict_proba(X_full)[:, 1]

    bins = [0, 0.1, 0.3, 0.5, 1.01]
    labels = ["Cold (0–0.1)", "Warm (0.1–0.3)", "Hot (0.3–0.5)", "Super-engaged (0.5+)"]
    df["engagement_segment"] = pd.cut(df["engagement_score"], bins=bins, labels=labels, right=False)

    seg = df.groupby("engagement_segment", observed=True).agg(
        users=("party_rk", "count"),
        task_done_rate=("game_task_done_flg", "mean"),
        avg_mb_sessions=("mb_session_all_count", "mean"),
        avg_wordle=("wordle_game_ses_cnt", "mean"),
        avg_quizi=("quizi_game_ses_cnt", "mean"),
    ).round(3)
    seg["users_pct"] = (seg["users"] / len(df) * 100).round(1)

    print("\n── Segment Table ──")
    print(seg.to_string())

    seg.to_csv(out_dir / "engagement_segments.csv")
    print(f"Saved: {out_dir / 'engagement_segments.csv'}")
    return df


# ── 8. SAVE MODEL ─────────────────────────────────────────────────────────────

def save_model(results, best_name, feature_names, out_dir):
    payload = {
        "model": results[best_name]["model"],
        "feature_names": feature_names,
        "best_model_name": best_name,
        "version": "1.0",
    }
    path = out_dir / "engagement_model.pkl"
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved: {path}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data...")
    df = load_data(DATA_PATH)

    print("Training models...")
    results, best_name, X_test, y_test, feature_names = train_and_evaluate(df)

    print("\nGenerating plots...")
    plot_feature_importance(results, feature_names, OUT_DIR)
    plot_curves(results, y_test, OUT_DIR)
    plot_score_distribution(results, best_name, y_test, OUT_DIR)

    print("\nBuilding segments...")
    df_scored = build_segment_table(df, results, best_name, OUT_DIR)

    save_model(results, best_name, feature_names, OUT_DIR)

    print("\nDone.")
