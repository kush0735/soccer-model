import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from socmod.core import score_mat, probs1x2, invert, devig_power
from socmod.bets import settle_ah


def test_grid_sums_to_one():
    M = score_mat(np.array([1.4, 2.5]), np.array([1.1, 0.6]), -0.08)
    assert np.allclose(M.sum(1), 1)


def test_inversion_roundtrip():
    lh, la = np.array([1.6, 0.9]), np.array([1.0, 1.7])
    pH, pD, pA = probs1x2(score_mat(lh, la, -0.08))
    h, a, e = invert(pH, pA, np.full(2, np.nan), np.full(2, np.nan), np.full(2, np.nan), np.full(2, np.nan), -0.08)
    assert np.allclose(h, lh, atol=0.05) and np.allclose(a, la, atol=0.05)


def test_devig_sums():
    p = devig_power(np.array([[1.9, 3.6, 4.2]]))
    assert abs(p.sum() - 1) < 1e-9 and p[0, 0] > p[0, 2]


def test_asian_handicap_settlement():
    # home -0.25: win by 1 -> full win; draw -> half loss
    w, l = settle_ah(np.array([-0.25, -0.25, -0.75, 0.5, 0.0]), np.array([1.0, 0.0, 1.0, 0.0, 0.0]))
    assert w.tolist() == [1.0, 0.0, 0.5, 1.0, 0.0]
    assert l.tolist() == [0.0, 0.5, 0.0, 0.0, 0.0]
