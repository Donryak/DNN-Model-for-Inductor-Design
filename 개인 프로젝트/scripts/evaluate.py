"""Benchmark: original capstone model vs. the new surrogate + search designer.

All numbers use one train/test split by geometry (80/20). Specs are taken from
held-out simulations, so every spec is achievable. "Success" = the original
project goal: L and Q both within +/-10 % of the request.

A. Selection among held-out simulations (ADS ground truth)
   The surrogate (trained without these geometries) picks, among the held-out
   geometries at that frequency, the smallest one it predicts to meet the spec
   (with the shipped guard bands). The pick is scored with its real ADS result.
   This measures how reliably model-based selection lands inside the spec.
   Note: a plain table lookup over simulations would score 100 % here by
   construction; the value of the model is that it also covers grid points
   that were never simulated (part C).

B. Original model
   The original Keras net (NumPy port of the .h5 weights + Program.py
   post-processing) proposes a geometry. Most of these geometries were never
   simulated (off-grid W/S), so they are scored with the same train-only
   surrogate (~1 % error). Where the proposal coincides with a held-out
   simulation, the ADS truth is reported too. The original net was trained on a
   random 80 % of rows, so most specs were in its training set (favours it).

C. Shipped full-grid designer
   ``Designer`` built from training data only searches the whole grid. Its pick
   has ADS ground truth only if it is a held-out simulation; we report that
   coverage, the success on it, and how far picks are from the nearest
   simulation compared with held-out geometries (the interpolation regime part
   A validated).

    python scripts/evaluate.py [--per-freq 300]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from inductor_designer.config import GEOMETRY_COLS, REPORT_DIR, S_VALUES, W_VALUES  # noqa: E402
from inductor_designer.data import geometric_margin, geometry_key, load_dataset  # noqa: E402
from inductor_designer.designer import _SUPPORT_SCALE, Designer, Spec  # noqa: E402
from inductor_designer.forward_model import ForwardModel  # noqa: E402
from inductor_designer.legacy import LegacyModel  # noqa: E402

TOL = 0.10
RATIO = 1.3      # self-resonance design rule (Spec.max_l_ratio default)
G = list(GEOMETRY_COLS)


def keys(df_or_arr) -> pd.Index:
    a = df_or_arr[G].to_numpy() if isinstance(df_or_arr, pd.DataFrame) else np.asarray(df_or_arr)
    return pd.Index(["_".join(f"{v:.3f}" for v in r) for r in a])


def pick(L_pred, Q_pred, area, spec: Spec, ratio) -> int | None:
    cand = np.flatnonzero(spec.mask(L_pred, Q_pred, guard=True, l_ratio=ratio))
    if not len(cand):
        return None
    order = np.lexsort((-Q_pred[cand], np.abs(L_pred[cand] / spec.L_nH - 1), np.round(area[cand], 4)))
    return int(cand[order[0]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-freq", type=int, default=300)
    args = ap.parse_args()

    data = load_dataset()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
                  .split(data, groups=geometry_key(data)))
    train, test = data.iloc[tr].reset_index(drop=True), data.iloc[te].reset_index(drop=True)
    model = ForwardModel().fit(train)                       # never sees held-out geometries
    test[["L_pred", "Q_pred"]] = model.predict(test)[["L", "Q"]].to_numpy()
    full = Designer(model, train, cache_dir=None)           # shipped designer, train-only data

    rows = []
    rng = np.random.default_rng(0)
    for f in sorted(test["freq_mhz"].unique()):
        pool = test[test["freq_mhz"] == f].reset_index(drop=True)
        pool_idx = pd.Series(np.arange(len(pool)), index=keys(pool))
        # Specs only from operating points that respect the design rule (no near-resonance L).
        eligible = pool[pool["L_ratio"] <= RATIO]
        specs = eligible.sample(min(args.per_freq, len(eligible)), random_state=int(rng.integers(1e9)))
        L_t, Q_t, area = pool["L"].to_numpy(), pool["Q"].to_numpy(), pool["area"].to_numpy()
        L_p, Q_p = pool["L_pred"].to_numpy(), pool["Q_pred"].to_numpy()
        R_t = pool["L_ratio"].to_numpy()
        L0_p = model.predict(pool.assign(freq_mhz=100.0))["L"].to_numpy()
        R_p = L_p / L0_p

        legacy = LegacyModel(int(f))
        geo = pd.DataFrame(legacy.predict(specs[["L", "Q"]].to_numpy()), columns=G)
        geo["freq_mhz"] = f
        est = model.predict(geo)
        on_grid = (geo["W"].round(2).isin(W_VALUES) & geo["S"].round(2).isin(S_VALUES)).to_numpy()
        feasible = (geometric_margin(geo) > 0).to_numpy()
        lg_truth_idx = pool_idx.reindex(keys(geo)).to_numpy()

        cand = full.candidates(f)
        c_L, c_Q, c_area = cand["L"].to_numpy(), cand["Q"].to_numpy(), cand["area"].to_numpy()
        c_keys = keys(cand)
        c_dist = cand["support_dist"].to_numpy()
        tree = cKDTree(train[train["freq_mhz"] == f][G].to_numpy() / _SUPPORT_SCALE)

        for i, (_, s) in enumerate(specs.iterrows()):
            spec = Spec(f, s["L"], s["Q"], L_tol=TOL, Q_mode="match", Q_tol=TOL, max_l_ratio=RATIO)
            r = {"freq_mhz": f, "L": s["L"], "Q": s["Q"]}
            ok_true = spec.mask(L_t, Q_t, l_ratio=R_t)          # truth incl. the resonance rule
            best_true = area[ok_true].min()
            r["best_area"] = best_true
            # A
            p = pick(L_p, Q_p, area, spec, R_p)
            r["A_ok"] = p is not None and bool(ok_true[p])
            r["A_area_ratio"] = area[p] / best_true if r["A_ok"] else np.nan
            r["A_L_err_%"] = abs(L_t[p] / s["L"] - 1) * 100 if p is not None else np.nan
            # B
            r["B_ok_est"] = bool(spec.mask(est["L"].to_numpy()[[i]], est["Q"].to_numpy()[[i]])[0])
            r["B_L_err_%"] = abs(est["L"].iat[i] / s["L"] - 1) * 100
            r["B_on_grid"], r["B_feasible"] = bool(on_grid[i]), bool(feasible[i])
            r["B_area_ratio"] = geo["L1"].iat[i] * geo["L2"].iat[i] / best_true
            j = lg_truth_idx[i]
            r["B_has_truth"] = not np.isnan(j)
            r["B_ok_truth"] = bool(ok_true[int(j)]) if r["B_has_truth"] else np.nan
            # C
            q = pick(c_L, c_Q, c_area, spec, cand["L_ratio"].to_numpy())
            r["C_found"] = q is not None
            if q is not None:
                k = pool_idx.get(c_keys[q])
                r["C_has_truth"] = k is not None
                r["C_ok_truth"] = bool(ok_true[k]) if k is not None else np.nan
                r["C_area_ratio"] = c_area[q] / best_true
                r["C_support_dist"] = c_dist[q]
            rows.append(r)
        # interpolation distance of held-out geometries (the regime A validated)
        d_ho, _ = tree.query(pool[G].to_numpy() / _SUPPORT_SCALE)
        rows.append({"freq_mhz": f, "_heldout_dist_le1": float(np.mean(d_ho <= 1.0 + 1e-6))})

    res = pd.DataFrame(rows)
    ho = res.dropna(subset=["_heldout_dist_le1"]).set_index("freq_mhz")["_heldout_dist_le1"]
    res = res[res["_heldout_dist_le1"].isna()].drop(columns="_heldout_dist_le1")

    def summarize(g: pd.DataFrame) -> pd.Series:
        c_truth = g[g.get("C_has_truth", False) == True]  # noqa: E712
        b_truth = g[g["B_has_truth"]]
        return pd.Series({
            "specs": len(g),
            "A_success_%": 100 * g["A_ok"].mean(),
            "A_area_vs_best": g["A_area_ratio"].median(),
            "B_success_est_%": 100 * g["B_ok_est"].mean(),
            "B_L_err_median_%": g["B_L_err_%"].median(),
            "B_offgrid_%": 100 * (1 - g["B_on_grid"].mean()),
            "B_area_vs_best": g["B_area_ratio"].median(),
            "B_truth_n": len(b_truth),
            "B_success_truth_%": 100 * b_truth["B_ok_truth"].astype(float).mean() if len(b_truth) else np.nan,
            "C_found_%": 100 * g["C_found"].mean(),
            "C_truth_coverage_%": 100 * len(c_truth) / max(int(g["C_found"].sum()), 1),
            "C_success_truth_%": 100 * c_truth["C_ok_truth"].astype(float).mean() if len(c_truth) else np.nan,
            "C_area_vs_best": g["C_area_ratio"].median(),
            "C_pick_dist_le1_%": 100 * (g["C_support_dist"] <= 1.0 + 1e-6).mean(),
        })

    summ = res.groupby("freq_mhz").apply(summarize)
    summ.loc["all"] = summarize(res)
    summ["heldout_dist_le1_%"] = (100 * ho).reindex(summ.index)
    summ.loc["all", "heldout_dist_le1_%"] = 100 * ho.mean()
    summ = summ.round(2)
    pd.set_option("display.width", 250)
    print(summ.to_string())
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summ.to_csv(REPORT_DIR / "benchmark_summary.csv")
    res.round(4).to_csv(REPORT_DIR / "benchmark_detail.csv", index=False)


if __name__ == "__main__":
    main()
