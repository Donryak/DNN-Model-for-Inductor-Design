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

from .config import L_UNIT_CORRECTION, LEGACY_MODEL_DIR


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

    def raw(self, LQ: np.ndarray, true_nH: bool = True) -> np.ndarray:
        """Network output. The original was trained on the CSV's 10x-scaled L, so
        a true-nH input is scaled up first (``true_nH=False`` feeds it unchanged,
        which is what the original Program.py did with a user's nH value)."""
        LQ = np.array(LQ, dtype=float)
        if true_nH:
            LQ[:, 0] = LQ[:, 0] * L_UNIT_CORRECTION
        h = self.sx.transform(LQ)
        for k, b, act in self.layers:
            h = h @ k + b
            if act == "relu":
                h = np.maximum(h, 0)
        return self.sy.inverse_transform(h)

    def predict(self, LQ: np.ndarray, true_nH: bool = True) -> np.ndarray:
        """Same post-processing as the original Program.py (rounding + clamping)."""
        y = self.raw(LQ, true_nH)
        # Program.py rounds twice: first to 2 decimals, then to the grid
        # (e.g. 4.147 -> 4.15 -> 4.2). Reproduced exactly, including that quirk.
        n = np.clip(np.round(y[:, 0] * 4) / 4, 0.25, 5)
        r = np.round(y[:, 1:], 2)
        l1 = np.clip(np.round(r[:, 0] * 10) / 10, 2, 15)
        l2 = np.clip(np.round(r[:, 1] * 10) / 10, 2, 15)
        w = np.clip(np.round(r[:, 2] * 100) / 100, 0.05, 1)
        s = np.clip(np.round(r[:, 3] * 100) / 100, 0.05, 1)
        return np.column_stack([n, l1, l2, w, s])
