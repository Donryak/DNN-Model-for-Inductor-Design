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
import hashlib
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import DEFAULT_MAX_L_RATIO, GEOMETRY_COLS, LEN_STEP, MODEL_DIR, N_STEP, S_VALUES, W_VALUES, f_over_srf
from .forward_model import ForwardModel
from .freq_interp import interpolate_LQ

# Scale used to measure "distance to the nearest simulation" in grid steps.
# L2 was swept with a 0.8 mm step in places (see the AHK script).
_SUPPORT_SCALE = np.array([0.25, 0.5, 0.8, 0.05, 0.1])
SUPPORT_RADIUS = 1.0
CACHE_DIR = MODEL_DIR / "cache"
CACHE_VERSION = "v4"
NEIGHBOUR_K = 128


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

    def __post_init__(self):
        if not (self.freq_mhz > 0 and self.L_nH > 0 and self.Q > 0):
            raise ValueError("freq, L and Q must be positive")
        if not (self.L_tol > 0 and self.Q_tol > 0):
            raise ValueError("tolerances must be positive")
        if self.L_margin < 0 or self.Q_margin < 0:
            raise ValueError("guard margins must be >= 0")
        if self.Q_mode not in ("min", "match"):
            raise ValueError("Q_mode must be 'min' or 'match'")
        if self.max_l_ratio is not None and self.max_l_ratio < 1:
            raise ValueError("max_l_ratio must be >= 1 (or None)")

    def effective_margins(self) -> tuple[float, float]:
        """Guard bands, capped at half the tolerance so they never swallow the spec."""
        return min(self.L_margin, self.L_tol / 2), min(self.Q_margin, self.Q_tol / 2)

    def mask(self, L: np.ndarray, Q: np.ndarray, guard: bool = False,
             l_ratio: np.ndarray | None = None) -> np.ndarray:
        lm, qm = self.effective_margins() if guard else (0.0, 0.0)
        Q_margin_min = self.Q_margin if guard else 0.0   # "min" mode has no tolerance to swallow
        ok = np.abs(L / self.L_nH - 1) <= self.L_tol - lm
        if self.Q_mode == "min":
            ok &= Q >= self.Q * (1 + Q_margin_min)
        else:
            ok &= np.abs(Q / self.Q - 1) <= self.Q_tol - qm
        if self.max_l_ratio is not None and l_ratio is not None:
            # Unknown ratio (no low-frequency reference) cannot prove the design is
            # below resonance, so it fails the guard.
            ok &= np.nan_to_num(np.asarray(l_ratio, dtype=float), nan=np.inf) <= self.max_l_ratio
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
        self._lock = threading.RLock()
        sim = self.data[list(GEOMETRY_COLS)].round(3)
        self._data_hash = hashlib.sha1(pd.util.hash_pandas_object(
            self.data[[*GEOMETRY_COLS, "freq_mhz", "L", "Q"]], index=False).values.tobytes()).hexdigest()[:10]
        self._simulated = {tuple(r) for r in sim.drop_duplicates().to_numpy().tolist()}

    @property
    def frequencies(self) -> list[float]:
        """Simulated frequencies (MHz)."""
        return sorted(self.data["freq_mhz"].unique())

    def is_simulated(self, freq_mhz: float) -> bool:
        return float(freq_mhz) in self.frequencies

    def check_frequency(self, freq_mhz: float) -> None:
        f, fs = float(freq_mhz), self.frequencies
        if not fs[0] <= f <= fs[-1]:
            raise ValueError(f"{f:g} MHz is outside the simulated range {fs[0]:g}-{fs[-1]:g} MHz "
                             "(no extrapolation)")

    def candidates(self, freq_mhz: float) -> pd.DataFrame:
        """Scored candidate table for one frequency (cached in memory and on disk)."""
        freq_mhz = float(freq_mhz)
        self.check_frequency(freq_mhz)
        with self._lock:
            if freq_mhz not in self._candidates:
                self._candidates[freq_mhz] = self._build(freq_mhz)
            return self._candidates[freq_mhz]

    def _cache_tag(self) -> str:
        params = f"{_SUPPORT_SCALE.tolist()}|{SUPPORT_RADIUS}|{NEIGHBOUR_K}|{len(self._grid_cached())}"
        h = hashlib.sha1(params.encode()).hexdigest()[:6]
        return f"{CACHE_VERSION}_{self.model.fingerprint}_{self._data_hash}_{h}"

    def _grid_cached(self) -> np.ndarray:
        if self._grid is None:
            self._grid = full_grid()
        return self._grid

    def _build(self, freq_mhz: float) -> pd.DataFrame:
        path = None
        if self.cache_dir is not None and self.model.fingerprint:
            # Keyed on model, data content and search parameters so nothing stale is reused.
            path = self.cache_dir / f"candidates_{freq_mhz:g}MHz_{self._cache_tag()}.parquet"
        if path is not None and path.exists():
            try:
                return pd.read_parquet(path)
            except Exception:  # stale / unreadable cache: rebuild
                pass
        if self.is_simulated(freq_mhz):
            table = self._build_simulated(freq_mhz)
        else:
            table = self._build_interpolated(freq_mhz)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                table.to_parquet(path, index=False)
            except Exception:
                pass
        return table

    def _build_simulated(self, freq_mhz: float) -> pd.DataFrame:
        sims = self.data[self.data["freq_mhz"] == freq_mhz]
        g, dist = self._supported(self._grid_cached(), sims)
        table = pd.DataFrame(g, columns=list(GEOMETRY_COLS))
        table["freq_mhz"] = freq_mhz
        pred = self.model.predict(table)
        table["L"] = pred["L"].astype("float32")
        table["Q"] = pred["Q"].astype("float32")
        base_f = self.frequencies[0]
        if freq_mhz == base_f:
            table["L_ratio"] = np.float32(1.0)
        else:
            L0 = self.model.predict(table.assign(freq_mhz=base_f))["L"].to_numpy()
            table["L_ratio"] = (table["L"].to_numpy() / L0).astype("float32")
        table["area"] = (table["L1"] * table["L2"]).round(4)   # float64, same as the dataset
        table["support_dist"] = dist.astype("float32")
        return table

    def _build_interpolated(self, freq_mhz: float) -> pd.DataFrame:
        """Candidates between two simulated frequencies (see freq_interp.py).

        Support comes from the next simulated frequency ABOVE: self-resonance only
        gets closer as frequency rises, so a geometry valid there is valid here.
        L and Q are predicted at every simulated frequency up to that one and
        interpolated with the LC model.
        """
        fs = self.frequencies
        f_hi = min(f for f in fs if f > freq_mhz)
        upper = self.candidates(f_hi)
        table = upper[list(GEOMETRY_COLS)].copy()
        used = [f for f in fs if f <= f_hi]
        Ls, Qs = [], []
        for f in used:
            p = self.model.predict(table.assign(freq_mhz=f))
            Ls.append(p["L"].to_numpy())
            Qs.append(p["Q"].to_numpy())
        L_f, Q_f = interpolate_LQ(np.array(used), np.vstack(Ls), np.vstack(Qs), freq_mhz)
        table["freq_mhz"] = freq_mhz
        table["L"] = L_f.astype("float32")
        table["Q"] = Q_f.astype("float32")
        table["L_ratio"] = (L_f / Ls[0]).astype("float32")
        table["area"] = upper["area"].to_numpy()
        table["support_dist"] = upper["support_dist"].to_numpy()
        keep = np.isfinite(L_f) & np.isfinite(Q_f) & (Q_f > 0)
        return table[keep].reset_index(drop=True)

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
        valid_set = {tuple(r) for r in np.round(valid, 3).tolist()}
        bad = self._simulated - valid_set
        tree = cKDTree(valid / _SUPPORT_SCALE)
        keep = np.zeros(len(grid), bool)
        best = np.full(len(grid), np.inf)
        eps = 1e-6
        k = min(NEIGHBOUR_K, len(valid))
        step = 40_000
        for start in range(0, len(grid), step):
            chunk = grid[start:start + step]
            d, idx = tree.query(chunk / _SUPPORT_SCALE, k=k, distance_upper_bound=SUPPORT_RADIUS + eps)
            d, idx = d.reshape(len(chunk), -1), idx.reshape(len(chunk), -1)
            found = np.isfinite(d)
            nb = valid[np.where(found, idx, 0)]                       # (n, k, 5)
            dom = (found & (nb[..., 0] >= chunk[:, None, 0] - eps)
                   & (nb[..., 1] >= chunk[:, None, 1] - eps) & (nb[..., 2] >= chunk[:, None, 2] - eps)).any(axis=1)
            # Rows whose k-neighbour list is full may have a dominating neighbour beyond k.
            for i in np.flatnonzero(found[:, -1] & ~dom):
                nbr = valid[tree.query_ball_point(chunk[i] / _SUPPORT_SCALE, SUPPORT_RADIUS + eps)]
                dom[i] = bool(np.all(nbr[:, :3] >= chunk[i, :3] - eps, axis=1).any())
            keep[start:start + len(chunk)] = dom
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
            df["f_over_srf"] = f_over_srf(df["L_ratio"])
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
        self.check_frequency(spec.freq_mhz)
        sims = self.data[self.data["freq_mhz"] == float(spec.freq_mhz)]   # empty between simulated frequencies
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
