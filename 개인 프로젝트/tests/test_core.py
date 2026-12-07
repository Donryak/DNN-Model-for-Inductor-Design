import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inductor_designer.config import DATA_DIR, LEGACY_MODEL_DIR  # noqa: E402
from inductor_designer.data import clean, geometric_margin, load_dataset  # noqa: E402
from inductor_designer.designer import Designer, Spec, full_grid  # noqa: E402
from inductor_designer.forward_model import DEFAULT_MODEL_PATH, ForwardModel  # noqa: E402
from inductor_designer.freq_interp import interpolate_LQ  # noqa: E402
from inductor_designer.geometry import min_clearance, spiral_centerline, spiral_svg  # noqa: E402

needs_data = pytest.mark.skipif(not DATA_DIR.exists(), reason="dataset not present")
needs_model = pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="run scripts/train.py first")


def test_spec_mask_min_and_match():
    s = Spec(700, 100, 50, L_tol=0.05, Q_mode="min")
    L = np.array([100, 104, 106, 100])
    Q = np.array([50, 60, 60, 49])
    assert s.mask(L, Q).tolist() == [True, True, False, False]
    g = Spec(700, 100, 50, L_tol=0.05, Q_mode="min", L_margin=0.02, Q_margin=0.0)
    assert g.mask(L, Q, guard=True).tolist() == [True, False, False, False]
    m = Spec(700, 100, 50, L_tol=0.05, Q_mode="match", Q_tol=0.1)
    assert m.mask(np.array([100, 100]), np.array([54, 56])).tolist() == [True, False]


def test_spec_guards():
    # Unknown resonance ratio cannot prove the design is safe.
    s = Spec(700, 100, 50)
    assert s.mask(np.array([100, 100]), np.array([60, 60]), l_ratio=np.array([1.1, np.nan])).tolist() == [True, False]
    assert Spec(700, 100, 50, max_l_ratio=None).mask(np.array([100]), np.array([60]), l_ratio=np.array([np.nan]))[0]
    # Margin is capped at half the tolerance.
    assert Spec(700, 100, 50, L_tol=0.02, L_margin=0.05).effective_margins()[0] == pytest.approx(0.01)
    for bad in (dict(L_nH=0), dict(Q=-1), dict(L_tol=0), dict(L_margin=-0.1), dict(Q_mode="x"), dict(max_l_ratio=0.5)):
        with pytest.raises(ValueError):
            Spec(**{"freq_mhz": 700, "L_nH": 100, "Q": 50, **bad})


def test_frequency_interpolation_recovers_lc_model():
    # Exact lumped model: L = L0/(1-x^2), R_eff = R(f)/(1-x^2)^2 with R = R0 + k*sqrt(f).
    f = np.arange(100.0, 901.0, 100.0)
    L0, fsrf = np.array([10.0, 60.0]), np.array([3000.0, 1400.0])
    R0, k = np.array([0.5, 2.0]), np.array([0.05, 0.2])

    def lq(ff):
        ff = np.atleast_1d(ff)[:, None]
        x2 = (ff / fsrf) ** 2
        L = L0 / (1 - x2)
        Q = 2 * np.pi * ff * L / ((R0 + k * np.sqrt(ff)) / (1 - x2) ** 2)
        return L, Q

    L, Q = lq(f)
    Lf, Qf = interpolate_LQ(f, L, Q, 750.0)
    Lt, Qt = lq(750.0)
    assert np.allclose(Lf, Lt[0], rtol=1e-9)
    assert np.allclose(Qf, Qt[0], rtol=2e-3)       # PCHIP on a smooth R(f)
    with pytest.raises(ValueError):
        interpolate_LQ(f, L, Q, 950.0)


def test_drawn_clearance():
    assert min_clearance(3, 6, 6, 0.2, 0.2) == pytest.approx(0.2)      # whole turns: exactly S
    assert min_clearance(0.75, 6, 6, 0.2, 0.2) == pytest.approx(6 - 0.2 - 0.2)  # opposite sides of one turn


def test_grid_is_feasible_and_on_sweep_values():
    g = full_grid(n_max=3, len_max=4)
    need = 2 * g[:, 0] * g[:, 3] + (2 * g[:, 0] - 1) * g[:, 4]
    assert (np.minimum(g[:, 1], g[:, 2]) > need).all()
    assert set(np.round(g[:, 4], 2)) <= {0.1, 0.2, 0.25, 0.3}


def test_spiral_stays_inside_footprint():
    p = spiral_centerline(5, 3.8, 2.2, 0.1, 0.1)
    assert len(p) == 21
    assert p[:, 0].min() >= 0 and p[:, 0].max() <= 3.8
    assert p[:, 1].min() >= 0 and p[:, 1].max() <= 2.2
    assert spiral_svg(2, 5, 4, 0.2, 0.2).startswith("<svg")


@needs_data
def test_inductance_units_match_s11():
    from inductor_designer.data import load_raw
    d = load_raw().dropna(subset=["mag(S(1,1))"]).sample(3000, random_state=0)
    s = d["mag(S(1,1))"].to_numpy() * np.exp(1j * np.deg2rad(d["phase(S(1,1))"].to_numpy()))
    z = 50 * (1 + s) / (1 - s)
    l_true = z.imag / (2 * np.pi * d["freq_mhz"].to_numpy() * 1e6) * 1e9
    assert np.median(np.abs(d["L"].to_numpy() / l_true - 1)) < 1e-3


def test_clean_computes_resonance_ratio():
    df = pd.DataFrame({
        "L": [10, 12, 20], "Q": [50, 50, 50], "N": [1] * 3, "L1": [3] * 3, "L2": [3] * 3,
        "W": [.2] * 3, "S": [.2] * 3, "freq_mhz": [100.0, 200.0, 300.0],
    })
    assert clean(df)["L_ratio"].round(2).tolist() == [1.0, 1.2, 2.0]
    assert clean(df, max_l_ratio=1.3)["freq_mhz"].tolist() == [100.0, 200.0]
    s = Spec(300, 20, 40, max_l_ratio=1.3)
    assert s.mask(np.array([20, 20]), np.array([50, 50]), l_ratio=np.array([1.2, 2.0])).tolist() == [True, False]


def test_clean_drops_resonant_and_infeasible_rows():
    df = pd.DataFrame({
        "L": [10, 10, -1, 10], "Q": [50, 5, 50, 50],
        "N": [1, 1, 1, 5], "L1": [3, 3, 3, 2], "L2": [3, 3, 3, 2], "W": [.2] * 4, "S": [.2] * 4,
        "freq_mhz": [100.0] * 4,
    })
    out = clean(df)
    assert len(out) == 1 and (geometric_margin(out) > 0).all()


@needs_data
@needs_model
def test_designer_end_to_end():
    d = Designer(ForwardModel.load(), load_dataset(), cache_dir=None)
    spec = Spec(500, 70, 60)
    res = d.design(spec, top_k=5)
    assert len(res) == 5
    assert res["area"].is_monotonic_increasing
    assert spec.mask(res["L"].to_numpy(), res["Q"].to_numpy(), guard=True, l_ratio=res["L_ratio"].to_numpy()).all()
    assert (res["L_ratio"] <= 1.3).all()
    ver = d.verified(spec, top_k=5)
    assert len(ver) and spec.mask(ver["L"].to_numpy(), ver["Q"].to_numpy(), l_ratio=ver["L_ratio"].to_numpy()).all()
    # Model's pick should be within ~10% of the best simulated footprint.
    assert res["area"].iat[0] <= ver["area"].iat[0] * 1.1
    # Same dtype as the dataset so model and ADS areas compare exactly (no float32 ties).
    assert res["area"].dtype == ver["area"].dtype == np.float64
    # Guard margins larger than the tolerance are capped instead of emptying the result.
    assert len(d.design(Spec(500, 70, 60, L_tol=0.02, L_margin=0.03), top_k=1)) == 1
    # Outside the simulated range there is no extrapolation.
    for f in (50, 950):
        with pytest.raises(ValueError, match="outside the simulated range"):
            d.candidates(f)


@needs_data
@needs_model
def test_forward_model_matches_simulation():
    data = load_dataset().sample(2000, random_state=1)
    pred = ForwardModel.load().predict(data)
    assert (np.abs(pred["L"] / data["L"] - 1)).median() < 0.02
    assert (np.abs(pred["Q"] / data["Q"] - 1)).median() < 0.02


@pytest.mark.skipif(not (LEGACY_MODEL_DIR / "TR_model_700.0MHz.h5").exists(), reason="legacy model absent")
def test_legacy_model_runs_without_tensorflow():
    pytest.importorskip("h5py")
    from inductor_designer.legacy import LegacyModel
    m = LegacyModel(700)
    out = m.predict(np.array([[70.0, 60.0]]))
    assert out.shape == (1, 5)
    # true-nH input is scaled to the network's 10x training units
    assert np.allclose(m.raw(np.array([[70.0, 60.0]])), m.raw(np.array([[700.0, 60.0]]), true_nH=False))
