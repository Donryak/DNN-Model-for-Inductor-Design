"""Check that inductor_designer.legacy reproduces the original Keras models.

Needs TensorFlow/Keras (not in requirements.txt):
    pip install tensorflow-cpu pandas h5py scikit-learn joblib
    python scripts/verify_legacy_tf.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inductor_designer.config import DATA_DIR, LEGACY_MODEL_DIR  # noqa: E402
from inductor_designer.legacy import LegacyModel  # noqa: E402


def program_py_post(y: np.ndarray) -> np.ndarray:
    """Literal transcription of Program.py predict_model() post-processing."""
    out = []
    for row in y:
        N = round(row[0] * 4) / 4
        L1, L2, W, S = np.round(row[1:], 2)
        L1, L2 = round(L1 * 10) / 10, round(L2 * 10) / 10
        W, S = round(W * 100) / 100, round(S * 100) / 100
        out.append([max(0.25, min(N, 5)), max(2, min(L1, 15)), max(2, min(L2, 15)),
                    max(0.05, min(W, 1)), max(0.05, min(S, 1))])
    return np.array(out)


def main() -> None:
    print("keras", keras.__version__)
    rng = np.random.default_rng(0)
    for f in range(100, 1000, 100):
        tag = f"{float(f)}MHz"
        km = keras.models.load_model(LEGACY_MODEL_DIR / f"TR_model_{tag}.h5", compile=False)
        sx = joblib.load(LEGACY_MODEL_DIR / f"scaler_X_{tag}.pkl")
        sy = joblib.load(LEGACY_MODEL_DIR / f"scaler_Y_{tag}.pkl")
        d = pd.read_csv(Path(DATA_DIR) / f"frequency_{tag}.csv")
        X = d[["L", "Q"]].sample(2000, random_state=0).to_numpy()        # network units (10x nH)
        X = np.vstack([X, np.c_[rng.uniform(10, 3000, 500), rng.uniform(10, 110, 500)]])
        yk = sy.inverse_transform(km.predict(sx.transform(X), verbose=0))
        lm = LegacyModel(f)
        yn = lm.raw(X, true_nH=False)
        bad = (np.abs(program_py_post(yk) - lm.predict(X, true_nH=False)) > 1e-6).any(axis=1).sum()
        print(f"{f} MHz: raw max|diff| {np.abs(yk - yn).max():.1e}, final geometry mismatches {bad}/{len(X)}")


if __name__ == "__main__":
    main()
