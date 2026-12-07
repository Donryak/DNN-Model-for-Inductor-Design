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

from .config import DEFAULT_MAX_L_RATIO, FREQUENCIES_MHZ, GEOMETRY_COLS, LEN_STEP, MODEL_DIR, N_STEP, S_VALUES, W_VALUES, f_over_srf
from .forward_model import ForwardModel

# Scale used to measure "distance to the nearest simulation" in grid steps.
# L2 was swept with a 0.8 mm step in places (see the AHK script).
_SUPPORT_SCALE = np.array([0.25, 0.5, 0.8, 0.05, 0.1])
SUPPORT_RADIUS = 1.0
CACHE_DIR = MODEL_DIR / "cache"
CACHE_VERSION = "v3"


@dataclass(frozen=True)
class Spec:
    freq_mhz: float
    L_nH: float
    Q: float
    L_tol: float = 0.05          # relative tolerance on L
    Q_mode: str = "min"          # "min": Q >= target ; "match": |Q-target| <= Q_tol
    Q_tol: float = 0.10
    # Guard bands for surrogate error: a prediction must meet the spec with
    # this much room to spare (relative). ~p95 of the held-out model error
    # (reports/forward_model_accuracy.csv).
    L_margin: float = 0.025
    Q_margin: float = 0.02
    # Self-resonance guard: L(f) / L(100 MHz) must not exceed this (None = off).
    max_l_ratio: float | None = DEFAULT_MAX_L_RATIO

    def mask(self, L: np.ndarray, Q: np.ndarray, guard: bool = False,
             l_ratio: np.ndarray | None = None) -> np.ndarray:
        lm, qm = (self.L_margin, self.Q_margin) if guard else (0.0, 0.0)
        ok = np.abs(L / self.L_nH - 1) <= max(self.L_tol - lm, 0.0)
        if self.Q_mode == "min":
            ok &= Q >= self.Q * (1 + qm)
        else:
            ok &= np.abs(Q / self.Q - 1) <= max(self.Q_tol - qm, 0.0)
        if self.max_l_ratio is not None and l_ratio is not None:
            ok &= np.nan_to_num(np.asarray(l_ratio, dtype=float), nan=1.0) <= self.max_l_ratio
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
        path = None
        if self.cache_dir is not None and self.model.fingerprint:
            # Keyed on model + data so a retrain or a new cleaning rule never reuses stale predictions.
            tag = f"{CACHE_VERSION}_{self.model.fingerprint}_{len(self.data)}"
            path = self.cache_dir / f"candidates_{int(freq_mhz)}MHz_{tag}.parquet"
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
        g, dist = self._supported(self._grid, sims)
        table = pd.DataFrame(g, columns=list(GEOMETRY_COLS))
        table["freq_mhz"] = freq_mhz
        pred = self.model.predict(table)
        table["L"] = pred["L"].astype("float32")
        table["Q"] = pred["Q"].astype("float32")
        base_f = float(min(FREQUENCIES_MHZ))
        if freq_mhz == base_f:
            table["L_ratio"] = np.float32(1.0)
        else:
            L0 = self.model.predict(table.assign(freq_mhz=base_f))["L"].to_numpy()
            table["L_ratio"] = (table["L"].to_numpy() / L0).astype("float32")
        table["area"] = (table["L1"] * table["L2"]).astype("float32")
        table["support_dist"] = dist.astype("float32")
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                table.to_parquet(path, index=False)
            except Exception:
                pass
        self._candidates[freq_mhz] = table
        return table

    def _supported(self, grid: np.ndarray, sims: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Grid points the data vouches for at this frequency.

        * Geometries that WERE simulated but are invalid here (resonant / removed)
          are excluded outright.
        * Otherwise a candidate needs a valid simulation within SUPPORT_RADIUS grid
          steps that is at least as large (N, L1, L2 >=). Self-resonance moves
          down in frequency as a spiral grows, so a larger valid neighbour implies
          the candidate is also below resonance; a smaller one does not.
        """
        cols = list(GEOMETRY_COLS)
        valid = sims[cols].to_numpy()
        all_sim = self.data[cols].drop_duplicates().to_numpy()
        valid_set = {tuple(r) for r in np.round(valid, 3).tolist()}
        bad = {tuple(r) for r in np.round(all_sim, 3).tolist()} - valid_set
        tree = cKDTree(valid / _SUPPORT_SCALE)
        keep = np.zeros(len(grid), bool)
        best = np.full(len(grid), np.inf)
        eps = 1e-6
        step = 300_000
        for start in range(0, len(grid), step):
            chunk = grid[start:start + step]
            d, idx = tree.query(chunk / _SUPPORT_SCALE, k=24, distance_upper_bound=SUPPORT_RADIUS + eps)
            found = np.isfinite(d)
            nb = valid[np.where(found, idx, 0)]                       # (n, k, 5)
            dom = found & (nb[..., 0] >= chunk[:, None, 0] - eps) \
                & (nb[..., 1] >= chunk[:, None, 1] - eps) & (nb[..., 2] >= chunk[:, None, 2] - eps)
            keep[start:start + len(chunk)] = dom.any(axis=1)
            best[start:start + len(chunk)] = np.where(found, d, np.inf).min(axis=1)
        if bad:
            idx = np.flatnonzero(keep)
            known_bad = np.array([tuple(r) in bad for r in np.round(grid[idx], 3).tolist()], dtype=bool)
            keep[idx[known_bad]] = False
        return grid[keep], best[keep]

    @staticmethod
    def _rank(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
        df = df.copy()
        df["L_err_%"] = (df["L"] / spec.L_nH - 1) * 100
        df["Q_err_%"] = (df["Q"] / spec.Q - 1) * 100
        if "L_ratio" in df:
            df["f_over_srf"] = f_over_srf(df["L_ratio"].fillna(1.0))
        # Smallest area first; among equal area prefer the closest L, then higher Q.
        order = np.lexsort((-df["Q"].to_numpy(), df["L_err_%"].abs().to_numpy(), df["area"].round(4).to_numpy()))
        return df.iloc[order]

    def design(self, spec: Spec, top_k: int = 10) -> pd.DataFrame:
        """Model-based recommendations, smallest footprint first."""
        cand = self.candidates(spec.freq_mhz)
        hits = cand[spec.mask(cand["L"].to_numpy(), cand["Q"].to_numpy(), guard=True,
                              l_ratio=cand["L_ratio"].to_numpy())]
        return self._rank(hits, spec).head(top_k).reset_index(drop=True)

    def verified(self, spec: Spec, top_k: int = 10) -> pd.DataFrame:
        """Simulated (ADS) designs that already meet the spec, smallest first."""
        sims = self.data[self.data["freq_mhz"] == float(spec.freq_mhz)]
        hits = sims[spec.mask(sims["L"].to_numpy(), sims["Q"].to_numpy(), l_ratio=sims["L_ratio"].to_numpy())]
        cols = [*GEOMETRY_COLS, "freq_mhz", "L", "Q", "area", "L_ratio"]
        return self._rank(hits[cols], spec).head(top_k).reset_index(drop=True)

    def achievable_range(self, freq_mhz: float, max_l_ratio: float | None = DEFAULT_MAX_L_RATIO) -> dict:
        c = self.candidates(freq_mhz)
        if max_l_ratio is not None:
            c = c[c["L_ratio"] <= max_l_ratio]
        return {"L_min": float(c["L"].min()), "L_max": float(c["L"].max()),
                "Q_min": float(c["Q"].min()), "Q_max": float(c["Q"].max())}

    def q_frontier(self, freq_mhz: float, bins: int = 60) -> pd.DataFrame:
        """Best achievable Q per L bin (for the design-space plot)."""
        c = self.candidates(freq_mhz)
        edges = np.geomspace(c["L"].min(), c["L"].max(), bins + 1)
        idx = np.clip(np.digitize(c["L"], edges) - 1, 0, bins - 1)
        out = c.assign(bin=idx).groupby("bin").agg(L=("L", "median"), Q_max=("Q", "max"), area_min=("area", "min"))
        return out.reset_index(drop=True)
