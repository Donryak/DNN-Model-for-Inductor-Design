"""Paths and design-space constants. Every path is relative to the repository."""
from __future__ import annotations

from pathlib import Path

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

# Rows with Q below this are at/near self-resonance: phase(S11) -> 0, so
# L = Im(Z)/w explodes (values up to 6e4 nH appear). They are not usable
# operating points and are dropped from training.
MIN_VALID_Q = 10.0
