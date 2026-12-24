"""Host checks of the comparison helpers of woof/verify/cases/hex_km5_cbl.py (the two arms need a GPU)."""
from __future__ import annotations

import numpy as np

from woof.verify.cases import hex_km5_cbl as case


def _run(path, z, theta, tke, kh, pblh):
    np.savez(path, z=z, seconds=np.array([0.0, 600.0]), pblh=np.array(pblh), w_max=np.array([0.0, 0.1]),
             theta=np.stack(theta), tke=np.stack(tke), kh=np.stack(kh))
    return path


def test_mixed_layer_top_is_the_inversion():
    z = np.arange(0.0, 2000.0, 100.0) + 50.0
    theta = np.where(z < 800.0, 300.0, 300.0 + 0.01 * (z - 800.0))
    theta[8] += 1.0
    assert case.mixed_layer_top(z, theta) == 0.5 * (z[7] + z[8])


def test_column_warming_counts_the_layer_below_the_lowest_level():
    z = np.array([50.0, 150.0, 250.0])
    assert case.column_warming(z, np.array([1.0, 1.0, 0.0])) == 50.0 + 100.0 + 50.0


def test_identical_runs_compare_equal_and_differences_are_reported(tmp_path):
    z = np.linspace(50.0, 3950.0, 40)
    th0 = case.sounding(z)
    th1 = th0 + np.where(z < 500.0, 0.5, 0.0)
    tke = [np.zeros_like(z), np.exp(-z / 500.0)]
    kh = [np.zeros_like(z), 10.0 * np.exp(-z / 500.0)]
    a = _run(tmp_path / "a.npz", z, [th0, th1], tke, kh, [0.0, 500.0])
    rows = case.compare(a, a)
    assert [row["minutes"] for row in rows] == [0.0, 10.0]
    assert rows[1]["theta_max_abs_diff"] == 0.0 and rows[1]["pblh"] == (500.0, 500.0)
    assert rows[1]["heat_gain"][0] == rows[1]["heat_gain"][1] > 0
    b = _run(tmp_path / "b.npz", z, [th0, th1 + 0.1], tke, kh, [0.0, 450.0])
    rows = case.compare(a, b)
    assert abs(rows[1]["theta_max_abs_diff"] - 0.1) < 1e-9 and rows[1]["pblh"] == (500.0, 450.0)
