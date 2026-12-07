"""Command-line designer.

    python -m inductor_designer.cli --freq 700 --L 40 --Q 70
"""
from __future__ import annotations

import argparse

import pandas as pd

from .data import load_dataset
from .designer import Designer, Spec
from .forward_model import DEFAULT_MODEL_PATH, ForwardModel


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Smallest planar spiral inductor for a given L, Q.")
    ap.add_argument("--freq", type=float, required=True, help="operating frequency in MHz, 100-900 (between the simulated 100 MHz steps it is interpolated)")
    ap.add_argument("--L", type=float, required=True, help="target inductance in nH")
    ap.add_argument("--Q", type=float, required=True, help="target quality factor")
    ap.add_argument("--L-tol", type=float, default=5.0, help="L tolerance in %% (default 5)")
    ap.add_argument("--Q-mode", choices=["min", "match"], default="min")
    ap.add_argument("--Q-tol", type=float, default=10.0, help="Q tolerance in %% for --Q-mode match")
    ap.add_argument("--L-margin", type=float, default=2.5, help="L model-error guard band in %%")
    ap.add_argument("--Q-margin", type=float, default=2.0, help="Q model-error guard band in %%")
    ap.add_argument("--max-l-ratio", type=float, default=1.3,
                    help="self-resonance guard: max L(f)/L(100 MHz); 0 disables (default 1.3)")
    ap.add_argument("--top", type=int, default=10, help="number of candidates to show (>= 1)")
    ap.add_argument("--csv", help="write the candidates to this CSV file")
    a = ap.parse_args(argv)
    if a.top < 1:
        ap.error("--top must be >= 1")

    dataset = load_dataset()
    freqs = sorted(dataset["freq_mhz"].unique())
    if not freqs[0] <= a.freq <= freqs[-1]:
        ap.error(f"--freq must be within the simulated range {freqs[0]:g}-{freqs[-1]:g} MHz (no extrapolation)")
    try:
        spec = Spec(a.freq, a.L, a.Q, a.L_tol / 100, a.Q_mode, a.Q_tol / 100, a.L_margin / 100,
                    a.Q_margin / 100, a.max_l_ratio or None)
    except ValueError as e:
        ap.error(str(e))
    designer = Designer(ForwardModel.load(DEFAULT_MODEL_PATH), dataset)
    res = designer.design(spec, top_k=a.top)
    ver = designer.verified(spec, top_k=min(a.top, 3))
    pd.set_option("display.width", 140)
    if not designer.is_simulated(a.freq):
        print(f"{a.freq:g} MHz was not simulated: L and Q are interpolated from the neighbouring "
              "frequencies (LC model). No ADS-verified designs exist here; re-simulate before use.\n")
    cols = ["N", "L1", "L2", "W", "S", "L", "Q", "area", "L_err_%", "Q_err_%", "f_over_srf"]
    if res.empty and ver.empty:
        r = designer.achievable_range(a.freq, a.max_l_ratio or None)
        print(f"No design meets the spec. Range at {a.freq:g} MHz: "
              f"L {r['L_min']:.1f}-{r['L_max']:.0f} nH, Q {r['Q_min']:.1f}-{r['Q_max']:.1f}")
        return
    if res.empty:
        print("No model-based candidate clears the guard bands (try smaller --L-margin/--Q-margin).")
    else:
        print("Model-based recommendations (smallest area first):")
        print(res[cols].round(3).to_string(index=False))
    if len(ver):
        print("\nADS-simulated designs that meet the spec:")
        print(ver[cols].round(3).to_string(index=False))
    if a.csv:
        out = pd.concat([res[cols].assign(source="model"), ver[cols].assign(source="ADS")], ignore_index=True)
        out.to_csv(a.csv, index=False)
        print(f"\nwritten {a.csv}")


if __name__ == "__main__":
    main()
