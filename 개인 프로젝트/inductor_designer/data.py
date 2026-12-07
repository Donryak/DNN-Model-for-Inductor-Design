"""Loading and cleaning of the ADS simulation dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, FREQUENCIES_MHZ, GEOMETRY_COLS, MIN_VALID_Q


def geometric_margin(df: pd.DataFrame) -> pd.Series:
    """min(L1, L2) - (2NW + (2N-1)S): >0 means the spiral physically fits."""
    need = 2 * df["N"] * df["W"] + (2 * df["N"] - 1) * df["S"]
    return np.minimum(df["L1"], df["L2"]) - need


def load_raw(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """All frequency files concatenated, with a numeric ``freq_mhz`` column."""
    frames = []
    for f in FREQUENCIES_MHZ:
        path = Path(data_dir) / f"frequency_{f}.0MHz.csv"
        if not path.exists():
            raise FileNotFoundError(f"dataset file missing: {path}")
        df = pd.read_csv(path)
        df["freq_mhz"] = float(f)
        frames.append(df.drop(columns=["freq"], errors="ignore"))
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame, min_q: float = MIN_VALID_Q) -> pd.DataFrame:
    """Keep physically meaningful inductive operating points only."""
    out = df.copy()
    for c in GEOMETRY_COLS:
        out[c] = out[c].round(4)
    mask = (out["L"] > 0) & (out["Q"] >= min_q) & (geometric_margin(out) > 0)
    out = out[mask].drop_duplicates(subset=["freq_mhz", *GEOMETRY_COLS])
    out["area"] = out["L1"] * out["L2"]
    return out.reset_index(drop=True)


def load_dataset(data_dir: Path = DATA_DIR, min_q: float = MIN_VALID_Q) -> pd.DataFrame:
    return clean(load_raw(data_dir), min_q=min_q)


def geometry_key(df: pd.DataFrame) -> pd.Series:
    """Stable id for a geometry, independent of frequency (for group splits)."""
    return df[list(GEOMETRY_COLS)].round(3).astype(str).agg("_".join, axis=1)
