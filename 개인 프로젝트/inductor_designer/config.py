"""Paths and design-space constants. Every path is relative to the repository."""
from __future__ import annotations

from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent          # .../개인 프로젝트
REPO_DIR = PROJECT_DIR.parent                                  # repository root
DATA_DIR = REPO_DIR / "DATASET"                                # original ADS export (read-only)
LEGACY_MODEL_DIR = REPO_DIR / "DNN MODEL"                      # original Keras models (read-only)
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

FREQUENCIES_MHZ = (100, 200, 300, 400, 500, 600, 700, 800, 900)
GEOMETRY_COLS = ("N", "L1", "L2", "W", "S")
TARGET_COLS = ("L", "Q")

# Grid the ADS sweeps were run on (see "ADS Simulation Auto.ahk" and DATASET).
N_STEP = 0.25        # turns
LEN_STEP = 0.1       # mm, L1 / L2
W_VALUES = (0.10, 0.15, 0.20, 0.25, 0.30)   # mm
S_VALUES = (0.10, 0.20, 0.25, 0.30)         # mm (0.15 was never simulated)

# The ADS data display computed L with "L=10E9*imag(Z)/(2*pi*freq)". In ADS
# (as in C/Python) 10E9 means 1e10, so the L column of every CSV is 10x the
# true inductance in nH. Verified: L recomputed from the stored S11
# (Z = 50(1+S)/(1-S), L = Im Z / w) is exactly 1/10 of the column for all rows,
# and only the corrected values agree with the modified-Wheeler formula
# (see scripts/verify_physics.py). Q is unaffected.
L_UNIT_CORRECTION = 10.0

# Rows with Q below this are at/near self-resonance: phase(S11) -> 0, so
# L = Im(Z)/w explodes (values up to 6e3 nH appear). They are not usable
# operating points and are dropped from training.
MIN_VALID_Q = 10.0

# Apparent inductance rises as L0 / (1 - (f/f_SRF)^2) when approaching
# self-resonance. Design rule (applied when designing, not when training):
# the L at the operating frequency may be at most DEFAULT_MAX_L_RATIO x the
# same geometry's L at 100 MHz. 1.3 <=> f <~ 0.48 f_SRF.
DEFAULT_MAX_L_RATIO = 1.3


def f_over_srf(l_ratio):
    """Approximate f / f_SRF from the inductance rise ratio L(f) / L(100 MHz) (NaN stays NaN)."""
    r = np.asarray(l_ratio, dtype=float)
    r = np.where(np.isnan(r), np.nan, np.maximum(r, 1.0))
    return np.sqrt(1.0 - 1.0 / r)
