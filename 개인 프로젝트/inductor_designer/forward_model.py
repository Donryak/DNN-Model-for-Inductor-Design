"""Forward surrogate: geometry (N, L1, L2, W, S) + frequency -> (L, Q).

Why forward instead of the original (L, Q) -> geometry network?
The inverse mapping is one-to-many: at 700 MHz, 287 different simulated
geometries satisfy L = 700 nH +/-10 % and Q = 60 +/-10 %. A regression net
trained on that averages incompatible answers and returns a geometry that
matches none of them (the original report measured up to 85 % error).
The forward mapping is a proper function, so it can be learned accurately
(about 1 % error on unseen geometries), and the inverse problem is then solved
by searching the design grid (see ``designer.py``).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import GEOMETRY_COLS, MODEL_DIR

FEATURES = (*GEOMETRY_COLS, "freq_mhz")
DEFAULT_MODEL_PATH = MODEL_DIR / "forward_model.joblib"


def _features(df: pd.DataFrame) -> np.ndarray:
    X = df[list(FEATURES)].to_numpy(dtype=float)
    n, l1, l2, w, s, f = X.T
    # Physics-inspired helpers: total trace length and mean diameter drive L,
    # trace width/length drives series resistance and therefore Q.
    mean_side = (l1 + l2) / 2 - n * (w + s)
    length = 4 * n * np.maximum(mean_side, 1e-3)
    fill = (n * (w + s)) / np.minimum(l1, l2)
    return np.column_stack([X, length, mean_side, fill, np.log(f)])


def _make_regressor(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=1500, learning_rate=0.1, max_leaf_nodes=63,
        l2_regularization=1e-3, early_stopping=False, random_state=seed,
    )


@dataclass
class ForwardModel:
    """Predicts log L and log Q with one gradient-boosted model each."""

    seed: int = 0
    models: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    # Hash of the saved model file; identifies cached predictions. None = unsaved.
    fingerprint: str | None = None

    def fit(self, df: pd.DataFrame) -> "ForwardModel":
        X = _features(df)
        for target in ("L", "Q"):
            self.models[target] = _make_regressor(self.seed).fit(X, np.log(df[target].to_numpy()))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("model is not trained")
        X = _features(df)
        return pd.DataFrame(
            {t: np.exp(self.models[t].predict(X)) for t in ("L", "Q")}, index=df.index
        )

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"seed": self.seed, "models": self.models, "metrics": self.metrics}, path, compress=3)
        self.fingerprint = _file_hash(path)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> "ForwardModel":
        blob = joblib.load(path)
        return cls(seed=blob["seed"], models=blob["models"], metrics=blob.get("metrics", {}),
                   fingerprint=_file_hash(path))


def _file_hash(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def error_table(true: pd.DataFrame, pred: pd.DataFrame, freq: pd.Series) -> pd.DataFrame:
    """Per-frequency relative errors (%) of L and Q."""
    rows = []
    err = pd.DataFrame({
        "freq_mhz": freq.to_numpy(),
        "L": (pred["L"].to_numpy() / true["L"].to_numpy() - 1) * 100,
        "Q": (pred["Q"].to_numpy() / true["Q"].to_numpy() - 1) * 100,
    })
    for f, g in list(err.groupby("freq_mhz")) + [("all", err)]:
        rows.append({
            "freq_mhz": f, "n": len(g),
            "L_MAPE_%": g["L"].abs().mean(), "L_p95_%": g["L"].abs().quantile(0.95),
            "Q_MAPE_%": g["Q"].abs().mean(), "Q_p95_%": g["Q"].abs().quantile(0.95),
        })
    return pd.DataFrame(rows)
