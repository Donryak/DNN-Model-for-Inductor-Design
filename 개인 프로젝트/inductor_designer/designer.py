"""Inverse design: find the smallest inductor that meets an (L, Q) spec.

Search space = the grid the ADS sweeps used, restricted to
  * geometrically feasible spirals: min(L1, L2) > 2NW + (2N-1)S, and
  * the region actually covered by simulations at that frequency (so the
    surrogate never extrapolates, e.g. beyond self-resonance where the
    original data was removed).
Every candidate is scored by the forward surrogate; feasible ones are ranked
by footprint area L1*L2 (the project's optimisation goal).
Real simulated rows that already meet the spec are reported separately as
"ADS-verified" designs.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import GEOMETRY_COLS, LEN_STEP, MODEL_DIR, N_STEP, S_VALUES, W_VALUES
from .forward_model import ForwardModel

# Scale used to measure "distance to the nearest simulation" in grid steps.
# L2 was swept with a 0.8 mm step in places (see the AHK script).
_SUPPORT_SCALE = np.array([0.25, 0.5, 0.8, 0.05, 0.1])
SUPPORT_RADIUS = 1.0
CACHE_DIR = MODEL_DIR / "cache"


@dataclass(frozen=True)
class Spec:
    freq_mhz: float
    L_nH: float
    Q: float
    L_tol: float = 0.05          # relative tolerance on L
    Q_mode: str = "min"          # "min": Q >= target ; "match": |Q-target| <= Q_tol
    Q_tol: float = 0.10
    # Guard band for surrogate error: a prediction must meet the spec with
    # this much room to spare (relative). ~p95 of the held-out model error.
    margin: float = 0.025

    def mask(self, L: np.ndarray, Q: np.ndarray, margin: float = 0.0) -> np.ndarray:
        ok = np.abs(L / self.L_nH - 1) <= max(self.L_tol - margin, 0.0)
        if self.Q_mode == "min":
            ok &= Q >= self.Q * (1 + margin)
        else:
            ok &= np.abs(Q / self.Q - 1) <= max(self.Q_tol - margin, 0.0)
        return ok


def full_grid(n_max: float = 8.0, len_min: float = 2.0, len_max: float = 10.0) -> np.ndarray:
    n = np.arange(N_STEP, n_max + 1e-9, N_STEP)
    side = np.round(np.arange(len_min, len_max + 1e-9, LEN_STEP), 1)
    g = np.array(np.meshgrid(n, side, side, W_VALUES, S_VALUES, indexing="ij")).reshape(5, -1).T
    need = 2 * g[:, 0] * g[:, 3] + (2 * g[:, 0] - 1) * g[:, 4]
    return g[np.minimum(g[:, 1], g[:, 2]) > need]


class Designer:
    def __init__(self, model: ForwardModel, dataset: pd.DataFrame, cache_dir: Path | None = CACHE_DIR):
        self.model = model
        self.data = dataset
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._grid = None
        self._candidates: dict[float, pd.DataFrame] = {}

    @property
    def frequencies(self) -> list[float]:
        return sorted(self.data["freq_mhz"].unique())

    def candidates(self, freq_mhz: float) -> pd.DataFrame:
        """Scored candidate table for one frequency (cached in memory and on disk)."""
        freq_mhz = float(freq_mhz)
        if freq_mhz in self._candidates:
            return self._candidates[freq_mhz]
        path = self.cache_dir / f"candidates_{int(freq_mhz)}MHz.parquet" if self.cache_dir else None
        if path is not None and path.exists():
            try:
                table = pd.read_parquet(path)
                self._candidates[freq_mhz] = table
                return table
            except Exception:  # stale / unreadable cache: rebuild
                pass
        sims = self.data[self.data["freq_mhz"] == freq_mhz]
        if sims.empty:
            raise ValueError(f"no simulation data at {freq_mhz} MHz")
        if self._grid is None:
            self._grid = full_grid()
        tree = cKDTree(sims[list(GEOMETRY_COLS)].to_numpy() / _SUPPORT_SCALE)
        dist, _ = tree.query(self._grid / _SUPPORT_SCALE, distance_upper_bound=SUPPORT_RADIUS + 1e-6)
        g = self._grid[np.isfinite(dist)]
        table = pd.DataFrame(g, columns=list(GEOMETRY_COLS))
        table["freq_mhz"] = freq_mhz
        pred = self.model.predict(table)
        table["L"] = pred["L"].astype("float32")
        table["Q"] = pred["Q"].astype("float32")
        table["area"] = (table["L1"] * table["L2"]).astype("float32")
        table["support_dist"] = dist[np.isfinite(dist)].astype("float32")
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                table.to_parquet(path, index=False)
            except Exception:
                pass
        self._candidates[freq_mhz] = table
        return table

    @staticmethod
    def _rank(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
        df = df.copy()
        df["L_err_%"] = (df["L"] / spec.L_nH - 1) * 100
        df["Q_err_%"] = (df["Q"] / spec.Q - 1) * 100
        # Smallest area first; among equal area prefer the closest L, then higher Q.
        order = np.lexsort((-df["Q"].to_numpy(), df["L_err_%"].abs().to_numpy(), df["area"].round(4).to_numpy()))
        return df.iloc[order]

    def design(self, spec: Spec, top_k: int = 10) -> pd.DataFrame:
        """Model-based recommendations, smallest footprint first."""
        cand = self.candidates(spec.freq_mhz)
        hits = cand[spec.mask(cand["L"].to_numpy(), cand["Q"].to_numpy(), margin=spec.margin)]
        return self._rank(hits, spec).head(top_k).reset_index(drop=True)

    def verified(self, spec: Spec, top_k: int = 10) -> pd.DataFrame:
        """Simulated (ADS) designs that already meet the spec, smallest first."""
        sims = self.data[self.data["freq_mhz"] == float(spec.freq_mhz)]
        hits = sims[spec.mask(sims["L"].to_numpy(), sims["Q"].to_numpy())]
        cols = [*GEOMETRY_COLS, "freq_mhz", "L", "Q", "area"]
        return self._rank(hits[cols], spec).head(top_k).reset_index(drop=True)

    def achievable_range(self, freq_mhz: float) -> dict:
        c = self.candidates(freq_mhz)
        return {"L_min": float(c["L"].min()), "L_max": float(c["L"].max()),
                "Q_min": float(c["Q"].min()), "Q_max": float(c["Q"].max())}

    def q_frontier(self, freq_mhz: float, bins: int = 60) -> pd.DataFrame:
        """Best achievable Q per L bin (for the design-space plot)."""
        c = self.candidates(freq_mhz)
        edges = np.geomspace(c["L"].min(), c["L"].max(), bins + 1)
        idx = np.clip(np.digitize(c["L"], edges) - 1, 0, bins - 1)
        out = c.assign(bin=idx).groupby("bin").agg(L=("L", "median"), Q_max=("Q", "max"), area_min=("area", "min"))
        return out.reset_index(drop=True)
