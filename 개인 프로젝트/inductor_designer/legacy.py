"""Run the original capstone Keras models without TensorFlow.

The ``.h5`` files are a plain Dense/ReLU stack (Dropout is a no-op at
inference), so a few lines of NumPy reproduce them exactly. This lets the new
designer be benchmarked against the original program.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from .config import LEGACY_MODEL_DIR


class LegacyModel:
    def __init__(self, freq_mhz: int, model_dir: Path = LEGACY_MODEL_DIR):
        import h5py
        import joblib

        tag = f"{float(freq_mhz)}MHz"
        with h5py.File(Path(model_dir) / f"TR_model_{tag}.h5", "r") as f:
            cfg = json.loads(f.attrs["model_config"])
            dense = [l["config"] for l in cfg["config"]["layers"] if l["class_name"] == "Dense"]
            self.layers = []
            for c in dense:
                grp = f["model_weights"][c["name"]]
                kernel = bias = None

                def _visit(name, obj):
                    nonlocal kernel, bias
                    if name.endswith("kernel"):
                        kernel = obj[()]
                    elif name.endswith("bias"):
                        bias = obj[()]

                grp.visititems(_visit)
                self.layers.append((kernel, bias, c["activation"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.sx = joblib.load(Path(model_dir) / f"scaler_X_{tag}.pkl")
            self.sy = joblib.load(Path(model_dir) / f"scaler_Y_{tag}.pkl")

    def raw(self, LQ: np.ndarray) -> np.ndarray:
        h = self.sx.transform(np.asarray(LQ, dtype=float))
        for k, b, act in self.layers:
            h = h @ k + b
            if act == "relu":
                h = np.maximum(h, 0)
        return self.sy.inverse_transform(h)

    def predict(self, LQ: np.ndarray) -> np.ndarray:
        """Same post-processing as the original Program.py (rounding + clamping)."""
        y = self.raw(LQ)
        n = np.clip(np.round(y[:, 0] * 4) / 4, 0.25, 5)
        l1 = np.clip(np.round(y[:, 1] * 10) / 10, 2, 15)
        l2 = np.clip(np.round(y[:, 2] * 10) / 10, 2, 15)
        w = np.clip(np.round(y[:, 3] * 100) / 100, 0.05, 1)
        s = np.clip(np.round(y[:, 4] * 100) / 100, 0.05, 1)
        return np.column_stack([n, l1, l2, w, s])
