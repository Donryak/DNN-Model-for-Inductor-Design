"""Physics-based interpolation between the simulated frequencies.

The ADS sweeps exist only at 100, 200, ..., 900 MHz. The forward model is a
tree ensemble, so between those points it is a step function (750 MHz returns
the 700 MHz answer). Instead we predict at the simulated frequencies and
interpolate with a lumped LC model of the inductor:

* Apparent inductance of an inductor with parasitic capacitance:
      L(f) = L0 / (1 - (f / f_SRF)^2)   =>   1/L is a straight line in f^2.
  The ADS data follows this closely: leave-one-frequency-out on the raw data
  (200 MHz gaps) gives 0.02 % mean L error with a spline in f^2.
* Q = 2*pi*f*L / R_eff, and the same LC model inflates the series resistance
  as R_eff = R / (1 - (f/f_SRF)^2)^2 = R * (L/L0)^2. The intrinsic R(f)
  (conductor + skin effect) is smooth in sqrt(f), so we interpolate log R in
  sqrt(f) with a monotone PCHIP and convert back. Leave-one-frequency-out:
  Q p95 error 1.15 % (vs 5.9 % for interpolating Q directly).

See scripts/evaluate_freq_interp.py for the end-to-end check with the model.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator


def interpolate_LQ(freqs: np.ndarray, L: np.ndarray, Q: np.ndarray, f: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate L and Q to frequency ``f``.

    freqs: (m,) ascending simulated frequencies (m >= 2) bracketing ``f``.
    L, Q: (m, n) values at those frequencies for n geometries.
    Returns (L_f, Q_f), each (n,). Rows whose LC fit puts ``f`` at or beyond
    resonance get NaN.
    """
    freqs = np.asarray(freqs, dtype=float)
    L = np.asarray(L, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if not freqs[0] <= f <= freqs[-1]:
        raise ValueError("interpolation only: f must lie within the simulated frequencies")
    # 1/L = a + b f^2, least squares over all points (shared design matrix).
    A = np.column_stack([np.ones_like(freqs), freqs ** 2])
    (a, b), *_ = np.linalg.lstsq(A, 1.0 / L, rcond=None)
    inv_Lf = a + b * f ** 2
    ok = (a > 0) & (inv_Lf > 0)
    L0 = np.where(ok, 1.0 / np.where(a > 0, a, np.nan), np.nan)
    L_f = np.where(ok, 1.0 / np.where(inv_Lf > 0, inv_Lf, np.nan), np.nan)
    # Intrinsic series resistance with the resonance inflation removed.
    R = 2 * np.pi * freqs[:, None] * L / Q * (L0 / L) ** 2
    logR_f = PchipInterpolator(np.sqrt(freqs), np.log(R), axis=0)(np.sqrt(f))
    Q_f = 2 * np.pi * f * L_f * (L0 / L_f) ** 2 / np.exp(logR_f)
    return L_f, Q_f
