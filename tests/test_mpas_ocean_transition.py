"""MPAS-Ocean's scale-aware settings across a resolution transition (plan S2b).

:mod:`woof.verify.mpas_ocean_transition`: a steady zonal flow through a fine cap on a two-resolution
sphere, with ``woof hex ocean preset --fit``'s settings, against the same flow on the uniform
background mesh.

THE BREAKAGES THESE PREVENT
---------------------------
1. An analyser that cannot see grid-scale noise (a checkerboard must score, a constant must not).
2. A transition band that imprints grid-scale noise beyond the hex screen's factor over the cap and
   the far field, or mesh scaling that makes the band noisier than the unscaled run (slow: needs
   ``rw_mpas_mesh``). The uniform background mesh's band noise is reported, not gated (see the
   module's docstring for why).
"""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from woof.verify import mpas_ocean_transition as t


def _ring(n):
    """A ring of n cells (two neighbours each) and its edges."""
    coc = np.stack([(np.arange(n) - 1) % n, (np.arange(n) + 1) % n], axis=1)
    return coc, np.full(n, 2)


def test_two_dx_noise_scores_a_checkerboard_not_a_constant():
    coc, nec = _ring(10)
    assert np.all(t.two_dx_noise(np.full(10, 3.0), cells_on_cell=coc, n_edges_on_cell=nec) == 0.0)
    check = np.where(np.arange(10) % 2 == 0, 1.0, -1.0)
    assert np.all(np.abs(t.two_dx_noise(check, cells_on_cell=coc, n_edges_on_cell=nec)) == 2.0)
    # a linear ramp away from the wrap has no 2-dx noise
    noise = t.two_dx_noise(np.arange(10.0), cells_on_cell=coc, n_edges_on_cell=nec)
    assert np.all(noise[1:-1] == 0.0)


def test_kinetic_energy_of_a_uniform_flow():
    # two cells sharing two edges, area dc*dv: KE = 2 * 0.25 * u^2 per cell
    coe = np.array([[0, 1], [0, 1]])
    ke = t.kinetic_energy(np.array([2.0, 2.0]), cells_on_edge=coe, dc_edge=np.ones(2), dv_edge=np.ones(2),
                          area_cell=np.ones(2))
    assert np.all(ke == 2.0)


def test_distance_and_spec():
    lat = np.radians(np.array([0.0, 0.0, 90.0]))
    lon = np.radians(np.array([0.0, 90.0, 0.0]))
    r = t.distance_km(lat, lon, (0.0, 0.0))
    assert r[0] == 0.0 and abs(r[1] - np.pi / 2 * t.RADIUS * 1e-3) < 1e-6
    spec = t.two_resolution_spec()
    assert spec["background_km"] == 240.0 and spec["regions"][0]["spacing_km"] == 60.0


def _mesh_tool():
    from woof.hex import engines
    try:
        return engines.resolve(engines.MESH)
    except Exception:
        return None


@pytest.mark.slow
@pytest.mark.skipif(_mesh_tool() is None, reason="rw_mpas_mesh (tools/rustwx) is not built")
def test_the_transition_band_screen(tmp_path):
    """Two days of the zonal flow on the 240-60 km mesh with the fit's mesh scaling: the band's 2-dx
    kinetic-energy-change noise is at most IMPRINT_FACTOR times the cap's and the far field's larger,
    and at most the unscaled run's.  The uniform 240 km mesh's band noise is printed (report only)."""
    spec = tmp_path / "varres.json"
    spec.write_text(json.dumps(t.two_resolution_spec()), encoding="utf-8")
    tool = str(_mesh_tool())
    subprocess.run([tool, "--spec", str(spec), "--out", str(tmp_path / "varres.nc")], check=True,
                   capture_output=True)
    subprocess.run([tool, "--background-km", "240", "--out", str(tmp_path / "uniform.nc")], check=True,
                   capture_output=True)
    noise = {}
    for name, mesh, scaling in (("scaled", "varres.nc", True), ("unscaled", "varres.nc", False),
                                ("uniform", "uniform.nc", True)):
        t.run_case(tmp_path / mesh, tmp_path / name, hours=t.GATE_HOURS, scaling=scaling)
        noise[name] = {key: t.band_noise(tmp_path / name, band_km=km)
                       for key, km in (("cap", t.CAP_KM), ("band", t.BAND_KM), ("far", t.FAR_KM))}
    print(json.dumps(noise, indent=1))
    scaled = noise["scaled"]
    assert all(np.isfinite(scaled[k]["rms"]) for k in scaled)
    assert scaled["band"]["cells"] > 3 * noise["uniform"]["band"]["cells"]
    around = max(scaled["cap"]["rms"], scaled["far"]["rms"])
    assert scaled["band"]["rms"] <= t.IMPRINT_FACTOR * around, noise
    assert scaled["band"]["rms"] <= noise["unscaled"]["band"]["rms"], noise
