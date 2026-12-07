"""Benchmark: original capstone model vs. the new surrogate + search designer.

Specs are taken from simulated designs that were *held out* from training, so
every spec is known to be achievable. Success criterion is the original
project goal: simulated L and Q both within 10 % of the request.

* Legacy   - original Keras model (re-implemented in NumPy) -> geometry.
             Its geometry has no simulation, so its L/Q are estimated with the
             forward surrogate trained on all data (~1 % error, which only
             flatters the legacy model). Off-grid / infeasible outputs are counted.
* New      - surrogate trained WITHOUT the held-out geometries picks, among the
             held-out geometries, the smallest one it predicts to meet the spec.
             The pick is then scored with its real ADS result: no circularity.

    python scripts/evaluate.py [--per-freq 300]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

from inductor_designer.config import GEOMETRY_COLS, REPORT_DIR, S_VALUES, W_VALUES  # noqa: E402
from inductor_designer.data import geometric_margin, geometry_key, load_dataset  # noqa: E402
from inductor_designer.designer import Spec  # noqa: E402
from inductor_designer.forward_model import DEFAULT_MODEL_PATH, ForwardModel  # noqa: E402
from inductor_designer.legacy import LegacyModel  # noqa: E402

TOL = 0.10
MARGIN = 0.025   # guard band used by the designer (see Spec.margin)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-freq", type=int, default=300)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    data = load_dataset()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
                  .split(data, groups=geometry_key(data)))
    train, test = data.iloc[tr], data.iloc[te].copy()
    model = ForwardModel().fit(train)
    test[["L_pred", "Q_pred"]] = model.predict(test)[["L", "Q"]].to_numpy()
    oracle = ForwardModel.load(DEFAULT_MODEL_PATH)

    rows = []
    for f in sorted(test["freq_mhz"].unique()):
        pool = test[test["freq_mhz"] == f]
        specs = pool.sample(min(args.per_freq, len(pool)), random_state=int(rng.integers(1e9)))
        legacy = LegacyModel(int(f))
        geo = pd.DataFrame(legacy.predict(specs[["L", "Q"]].to_numpy()), columns=list(GEOMETRY_COLS))
        geo["freq_mhz"] = f
        est = oracle.predict(geo)
        on_grid = geo["W"].round(2).isin(W_VALUES) & geo["S"].round(2).isin(S_VALUES)
        feasible = geometric_margin(geo) > 0

        L_true, Q_true = pool["L"].to_numpy(), pool["Q"].to_numpy()
        L_pred, Q_pred = pool["L_pred"].to_numpy(), pool["Q_pred"].to_numpy()
        area = pool["area"].to_numpy()
        for i, (_, s) in enumerate(specs.iterrows()):
            spec = Spec(f, s["L"], s["Q"], L_tol=TOL, Q_mode="match", Q_tol=TOL)
            # legacy
            lg_ok = bool(spec.mask(np.array([est["L"].iat[i]]), np.array([est["Q"].iat[i]]))[0])
            # new: choose with predictions, score with truth
            cand = np.flatnonzero(spec.mask(L_pred, Q_pred, margin=MARGIN))
            true_ok = np.flatnonzero(spec.mask(L_true, Q_true))
            best_true_area = area[true_ok].min()
            if len(cand):
                pick = cand[np.lexsort((np.abs(L_pred[cand] / s["L"] - 1), area[cand]))[0]]
                new_ok = bool(spec.mask(L_true[[pick]], Q_true[[pick]])[0])
                new_area = area[pick]
                new_Lerr = abs(L_true[pick] / s["L"] - 1) * 100
                new_Qerr = abs(Q_true[pick] / s["Q"] - 1) * 100
            else:
                new_ok, new_area, new_Lerr, new_Qerr = False, np.nan, np.nan, np.nan  # no pick = failure
            rows.append({
                "freq_mhz": f, "L": s["L"], "Q": s["Q"],
                "legacy_ok": lg_ok, "legacy_on_grid": bool(on_grid.iat[i]), "legacy_feasible": bool(feasible.iat[i]),
                "legacy_L_err_%": abs(est["L"].iat[i] / s["L"] - 1) * 100,
                "legacy_Q_err_%": abs(est["Q"].iat[i] / s["Q"] - 1) * 100,
                "legacy_area": geo["L1"].iat[i] * geo["L2"].iat[i],
                "new_ok": new_ok, "new_L_err_%": new_Lerr, "new_Q_err_%": new_Qerr,
                "new_area": new_area, "best_area": best_true_area,
            })
    res = pd.DataFrame(rows)
    summ = res.groupby("freq_mhz").agg(
        specs=("L", "size"),
        legacy_success_pct=("legacy_ok", lambda x: 100 * x.mean()),
        legacy_L_err_median=("legacy_L_err_%", "median"),
        legacy_offgrid_pct=("legacy_on_grid", lambda x: 100 * (1 - x.mean())),
        legacy_infeasible_pct=("legacy_feasible", lambda x: 100 * (1 - x.mean())),
        new_success_pct=("new_ok", lambda x: 100 * x.mean()),
        new_L_err_median=("new_L_err_%", "median"),
        new_area_over_best=("new_area", "sum"),
    )
    ok = res[res["new_ok"]]
    summ["new_area_over_best"] = ok.groupby("freq_mhz").apply(lambda g: (g["new_area"] / g["best_area"]).median())
    summ["legacy_area_over_best"] = res.groupby("freq_mhz").apply(lambda g: (g["legacy_area"] / g["best_area"]).median())
    total = pd.DataFrame([{
        "specs": len(res),
        "legacy_success_pct": 100 * res["legacy_ok"].mean(),
        "legacy_L_err_median": res["legacy_L_err_%"].median(),
        "legacy_offgrid_pct": 100 * (1 - res["legacy_on_grid"].mean()),
        "legacy_infeasible_pct": 100 * (1 - res["legacy_feasible"].mean()),
        "new_success_pct": 100 * res["new_ok"].mean(),
        "new_L_err_median": res["new_L_err_%"].median(),
        "new_area_over_best": (ok["new_area"] / ok["best_area"]).median(),
        "legacy_area_over_best": (res["legacy_area"] / res["best_area"]).median(),
    }], index=pd.Index(["all"], name="freq_mhz"))
    summ = pd.concat([summ, total]).round(2)
    print(summ.to_string())
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summ.to_csv(REPORT_DIR / "benchmark_summary.csv")
    res.round(4).to_csv(REPORT_DIR / "benchmark_detail.csv", index=False)


if __name__ == "__main__":
    main()
