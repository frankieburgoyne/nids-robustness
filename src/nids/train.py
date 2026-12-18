import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_NAMES = ("logreg", "rf", "xgb")


# Build one of the three models, not trained yet. Call .fit(X, y) on it to train it.
def make_model(name: str, seed: int = 42):
    if name == "logreg":
        # Put every feature on the same scale first, so big numbers (like bytes) don't drown out small ones
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])

    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed,
        )

    if name == "xgb":
        return XGBClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
            n_jobs=-1, random_state=seed,
        )

    raise ValueError(f"Unknown model {name!r}. Choices: {MODEL_NAMES}")


# Give each flow an attack probability from 0 to 1. All other code gets its scores from here.
def score(model, X: pd.DataFrame) -> np.ndarray:
    # predict_proba returns two columns: chance of benign, chance of attack. We want the second.
    return model.predict_proba(X)[:, 1]


# Keep every attack row, but at most max_benign benign rows, so training fits in 16 GB of RAM
def cap_benign(X: pd.DataFrame, y: pd.Series, max_benign: int = 500_000, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    # Row positions (0, 1, 2, ...) of each kind
    benign = np.flatnonzero(y == 0)
    attack = np.flatnonzero(y == 1)

    # Already small enough, so nothing to remove
    if len(benign) <= max_benign:
        return X, y

    # Pick benign rows at random, never the same row twice
    rng = np.random.default_rng(seed)
    benign = rng.choice(benign, size=max_benign, replace=False)

    # Sort so the rows stay in their original order. The same positions go to X and y, so they still match.
    keep = np.sort(np.concatenate([benign, attack]))
    return X.iloc[keep], y.iloc[keep]


# Save the trained model, plus a small JSON file with its threshold and feature names
def save_artifacts(model, threshold: float, features: list[str], out_dir: Path, name: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out_dir / f"{name}.joblib")

    # float() because JSON can't store some NumPy number types
    info = {"threshold": float(threshold), "fpr": 0.01, "features": list(features)}
    (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2))


# Load what save_artifacts wrote: the model, its threshold, and its feature names in order
def load_artifacts(out_dir: Path, name: str) -> tuple[object, float, list[str]]:
    out_dir = Path(out_dir)
    model = joblib.load(out_dir / f"{name}.joblib")
    info = json.loads((out_dir / f"{name}.json").read_text())
    return model, info["threshold"], info["features"]