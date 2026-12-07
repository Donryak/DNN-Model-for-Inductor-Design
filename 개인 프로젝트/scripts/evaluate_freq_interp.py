"""Can the designer work at a frequency that was never simulated?

Leave-one-frequency-out: for each held-out frequency fh (300, 500, 700 MHz by
default) the forward model is retrained WITHOUT any fh data and the designer
is built without it, so fh is handled exactly like an unsimulated frequency
(e.g. 750 MHz) - but with a 200 MHz gap instead of 100 MHz, i.e. harder than
real use. Then:

1. Accuracy: candidates the designer proposes at fh that WERE simulated at fh
   are compared with their ADS truth.
     * interp  - shipped method (predict at simulated frequencies, LC-model
                 interpolation, freq_interp.py)
     * direct  - the tree model queried at fh directly (step function)
2. Design success: specs are drawn from ADS results at fh (L ratio <= 1.3).
   Among the candidates that have ADS truth, the designer picks the smallest
   one it predicts to meet the spec (shipped guard bands); success = the
   pick's real L and Q both within +/-10 % and real L ratio <= 1.3.

    python scripts/evaluate_freq_interp.py [--freqs 300 500 700] [--per-freq 300]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inductor_designer.config import GEOMETRY_COLS, REPORT_DIR  # noqa: E402
from inductor_designer.data import load_dataset  # noqa: E402
from inductor_designer.designer import Designer, Spec  # noqa: E402
from inductor_designer.forward_model import ForwardModel  # noqa: E402

TOL, RATIO = 0.10, 1.3
G = list(GEOMETRY_COLS)


def pick(L, Q, ratio, area, spec: Spec):
    idx = np.flatnonzero(spec.mask(L, Q, guard=True, l_ratio=ratio))
    if not len(idx):
        return None
    return int(idx[np.lexsort((-Q[idx], np.abs(L[idx] / spec.L_nH - 1), np.round(area[idx], 4)))[0]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freqs", type=float, nargs="+", default=[300.0, 500.0, 700.0])
    ap.add_argument("--per-freq", type=int, default=300)
    a = ap.parse_args()
    data = load_dataset()
    acc_rows, des_rows = [], []
    rng = np.random.default_rng(0)
    for fh in a.freqs:
        t0 = time.time()
        rest = data[data["freq_mhz"] != fh].reset_index(drop=True)
        model = ForwardModel().fit(rest)
        des = Designer(model, rest, cache_dir=None)
        cand = des.candidates(fh)                          # interpolated path (fh unknown to it)
        truth = data[data["freq_mhz"] == fh]
        m = cand.merge(truth[[*G, "L", "Q", "L_ratio"]], on=G, suffixes=("", "_true"))
        direct = model.predict(m[G].assign(freq_mhz=fh))
        for name, Lp, Qp in (("interp", m["L"], m["Q"]), ("direct", direct["L"], direct["Q"])):
            eL = (np.asarray(Lp) / m["L_true"] - 1).abs() * 100
            eQ = (np.asarray(Qp) / m["Q_true"] - 1).abs() * 100
            acc_rows.append({"freq_mhz": fh, "method": name, "n": len(m),
                             "L_MAPE_%": eL.mean(), "L_p95_%": eL.quantile(.95), "L_max_%": eL.max(),
                             "Q_MAPE_%": eQ.mean(), "Q_p95_%": eQ.quantile(.95), "Q_max_%": eQ.max()})
        # design success on the candidates that have ADS truth
        specs = m[m["L_ratio_true"] <= RATIO].sample(min(a.per_freq, len(m)), random_state=int(rng.integers(1e9)))
        L_t, Q_t, R_t = m["L_true"].to_numpy(), m["Q_true"].to_numpy(), m["L_ratio_true"].to_numpy()
        area = m["area"].to_numpy()
        variants = {"interp": (m["L"].to_numpy(), m["Q"].to_numpy(), m["L_ratio"].to_numpy()),
                    "direct": (direct["L"].to_numpy(), direct["Q"].to_numpy(),
                               direct["L"].to_numpy() / model.predict(m[G].assign(freq_mhz=100.0))["L"].to_numpy())}
        for _, s in specs.iterrows():
            spec = Spec(fh, s["L_true"], s["Q_true"], L_tol=TOL, Q_mode="match", Q_tol=TOL)
            ok_true = spec.mask(L_t, Q_t, l_ratio=R_t)
            best = area[ok_true].min()
            row = {"freq_mhz": fh}
            for name, (Lp, Qp, Rp) in variants.items():
                p = pick(Lp, Qp, Rp, area, spec)
                row[f"{name}_found"] = p is not None
                row[f"{name}_ok"] = p is not None and bool(ok_true[p])
                row[f"{name}_area_ratio"] = area[p] / best if p is not None and ok_true[p] else np.nan
            des_rows.append(row)
        print(f"{fh:g} MHz done in {time.time() - t0:.0f}s ({len(m):,} candidates with ADS truth)")

    acc = pd.DataFrame(acc_rows)
    d = pd.DataFrame(des_rows)
    summ = d.groupby("freq_mhz").agg(
        specs=("interp_ok", "size"),
        interp_success_pct=("interp_ok", lambda x: 100 * x.mean()),
        interp_area_vs_best=("interp_area_ratio", "median"),
        direct_success_pct=("direct_ok", lambda x: 100 * x.mean()),
        direct_area_vs_best=("direct_area_ratio", "median"))
    pd.set_option("display.width", 200)
    print("\nprediction accuracy at the held-out frequency (%):")
    print(acc.round(2).to_string(index=False))
    print("\ndesign success at the held-out frequency:")
    print(summ.round(3).to_string())
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    acc.round(4).to_csv(REPORT_DIR / "freq_interp_accuracy.csv", index=False)
    summ.round(4).to_csv(REPORT_DIR / "freq_interp_design.csv")


if __name__ == "__main__":
    main()
