"""Physical sanity checks of the ADS dataset (units and turn convention).

1. L column vs. L recomputed from the stored S11 (Z = 50(1+S)/(1-S), L = Im Z / w).
2. Modified-Wheeler formula (Mohan et al., 1999) vs. the data, for two readings
   of N (full turns vs. quarter turns) and with/without the 10x unit fix.
3. Each +0.25 in N must add one side (monotone L increase at every quarter).
4. L1 <-> L2 swap symmetry.

    python scripts/verify_physics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from inductor_designer.config import DATA_DIR  # noqa: E402

MU0 = 4e-7 * np.pi


def wheeler_nH(n, dout_mm, w_mm, s_mm):
    din = np.maximum(dout_mm - 2 * n * w_mm - 2 * (n - 1) * s_mm, 1e-3)
    davg, rho = (dout_mm + din) / 2, (dout_mm - din) / (dout_mm + din)
    return 2.34 * MU0 * n**2 * davg * 1e-3 / (1 + 2.75 * rho) * 1e9


def main() -> None:
    print("1) L column / L from S11")
    for f in (100, 500, 900):
        d = pd.read_csv(Path(DATA_DIR) / f"frequency_{f}.0MHz.csv").dropna()
        s = d["mag(S(1,1))"].to_numpy() * np.exp(1j * np.deg2rad(d["phase(S(1,1))"].to_numpy()))
        z = 50 * (1 + s) / (1 - s)
        r = d["L"].to_numpy() / (z.imag / (2 * np.pi * f * 1e6) * 1e9)
        print(f"   {f} MHz: median {np.median(r):.4f}, IQR {np.percentile(r, 25):.4f}-{np.percentile(r, 75):.4f} (n={len(d)})")

    d = pd.read_csv(Path(DATA_DIR) / "frequency_100.0MHz.csv")
    d = d[d["Q"] > 10]
    dout = (d["L1"] + d["L2"]) / 2
    m = d["N"] >= 1.5
    print("2) data L / modified-Wheeler L  (100 MHz, N >= 1.5)")
    for label, L in (("CSV value", d["L"]), ("CSV / 10", d["L"] / 10)):
        for nlabel, n in (("N = turns", d["N"]), ("N = quarter turns", d["N"] / 4)):
            w = wheeler_nH(n, dout, d["W"], d["S"])
            r = (L / w)[m]
            c = np.corrcoef(np.log(L[m]), np.log(w[m]))[0, 1]
            print(f"   {label:9s} | {nlabel:17s}: ratio median {r.median():6.2f}, log-corr {c:.3f}")

    print("3) relative L increase per +0.25 turn, by fractional part of N")
    inc = []
    for _, g in d.groupby(["L1", "L2", "W", "S"]):
        x = g.set_index("N")["L"]
        inc += [(n % 1, x[n + 0.25] / x[n] - 1) for n in x.index if n + 0.25 in x.index]
    inc = pd.DataFrame(inc, columns=["frac", "inc"])
    print("   ", inc.groupby("frac")["inc"].median().round(3).to_dict(), f"(n={len(inc)}, share>0: {(inc.inc > 0).mean():.3f})")

    print("4) L1 <-> L2 swap")
    key = ["N", "L1", "L2", "W", "S"]
    a = d.set_index(key)["L"]
    b = d.rename(columns={"L1": "L2", "L2": "L1"}).set_index(key)["L"]
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    j = j[j.index.get_level_values("L1") != j.index.get_level_values("L2")]
    r = (j["a"] / j["b"] - 1).abs() * 100
    print(f"   pairs {len(j)}: median |dL| {r.median():.2f}%, p95 {r.quantile(.95):.2f}%")


if __name__ == "__main__":
    main()
