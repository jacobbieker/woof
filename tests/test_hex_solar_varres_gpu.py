"""An hour of a variable-resolution hex forecast with the solar output on (opt-in, slow).

The case is one of ``components/hex/bench/varres-cases.v1.json`` (default ``pdx-vr``, Portland: a 3 km
core graded to about 20 km, dt 18 s), started at the cases' default cycle (00Z, when the sun is low but up
over the CONUS west coast in November).  The forecast runs WOOF's physics on the engine's generic seam with
RTE+RRTMGP every 540 s, ``swint_opt = 1``, ``solar_history = 1`` and three SYNTHETIC PV blocks placed at
offsets from the case centre (no real site), and is held to:

* a ``solar_d01_<valid time>.nc`` sidecar per 15-minute frame after the start, with every model step of
  the window sampled, lit irradiance moving on every step (swint), and nonzero DC power;
* the window's last sample is the frame's own word: each site's GHI/DNI/DHI at the last step equals the
  history ``swdown``/``swddni``/``swddif`` of its column in that frame, bit for bit;
* the history carries the solar fields (``swddir``, ``swdownc``, ``coszr``), finite, with a lit direct
  beam, and the receipt lists the sidecars.

Opt in as for tests/test_hex_varres_gpu.py: ``WOOF_HEX_VARRES_CASE=<work dir>`` holding a case prepared by
``python tools/hex_varres.py prep NAME --work-dir DIR``; ``WOOF_HEX_SOLAR_VARRES_NAME`` names it (default
``pdx-vr``).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = os.environ.get("WOOF_HEX_VARRES_CASE")
if not ROOT:
    pytest.skip("opt-in: set WOOF_HEX_VARRES_CASE to a work dir prepared by tools/hex_varres.py prep",
                allow_module_level=True)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import hex_varres as vr  # noqa: E402

pytestmark = pytest.mark.slow
NAME = os.environ.get("WOOF_HEX_SOLAR_VARRES_NAME", "pdx-vr")
PHYSICS = ["mp_physics=6", "config_radt_lw_scheme=rrtmgp_lw", "config_radt_sw_scheme=rrtmgp_sw",
           "swint_opt=1", "solar_history=1"]
#: Synthetic blocks: offsets (degrees) from the case centre, inside the 3 km core.
OFFSETS = ((0.05, -0.08), (-0.12, 0.10), (0.20, 0.15))


def _find(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find(value, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find(value, key)
            if found is not None:
                return found
    return None


def test_an_hour_with_solar_sites_on_a_variable_resolution_mesh(tmp_path):
    data = vr.load_cases()
    case = vr.case_row(NAME, data)
    assert case["kind"] == "regional"
    source = Path(ROOT) / NAME
    work = tmp_path / NAME
    shutil.copytree(source, work, ignore=shutil.ignore_patterns("forecast", "products", "grib", "met"))
    for path in work.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        if str(source) in text:
            path.write_text(text.replace(str(source), str(work)), encoding="utf-8")
    sites = tmp_path / "sites.csv"
    lat0, lon0 = case["center"]
    with open(sites, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "lat", "lon", "dc_kw", "ac_kw", "mount"])
        for n, (dlat, dlon) in enumerate(OFFSETS):
            writer.writerow([f"block{n}", f"{lat0 + dlat:.4f}", f"{lon0 + dlon:.4f}", 5000.0, 4000.0,
                             "fixed" if n == 2 else "single_axis"])
    argv = [sys.executable, "-m", "woof", "hex", "regional", *vr.case_arguments(case, Path(ROOT)),
            "--cycle", data["cycle_default"], "--source", data["source_default"], "--hours", "1",
            "--history-every-minutes", "15", "--work-dir", str(work),
            "--skip", "mesh", "--skip", "intermediate", "--skip", "init", "--skip", "lbc", "--skip", "contract",
            *(f"--forecast-arg=--physics={item}" for item in (*PHYSICS, f"solar_sites={sites}")),
            "--forecast-arg=--radiation-seconds=540", "--no-products"]
    done = subprocess.run(argv, cwd=str(REPO), capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    check_forecast(work / "forecast")


def check_forecast(forecast: Path) -> None:
    """The sidecars and the history of a finished run (callable on a kept
    forecast directory)."""
    import netCDF4

    receipt = json.loads((forecast / "forecast-receipt.json").read_text(encoding="utf-8"))
    dt = float(receipt["driver_receipt"]["forecast"]["schedule"]["dt_seconds"])
    files = _find(receipt, "solar_files")
    sidecars = sorted(forecast.glob("solar_d01_*.nc"))
    assert files is not None and sorted(Path(p).name for p in files.values()) == [p.name for p in sidecars]
    assert len(sidecars) == 4, [p.name for p in sidecars]

    first = sidecars[0]
    valid = first.name[len("solar_d01_"):-len(".nc")]
    history = forecast / f"cuda-history.{valid.replace(':', '.')}.nc"
    assert history.exists(), sorted(p.name for p in forecast.glob("cuda-history.*.nc"))
    with netCDF4.Dataset(first) as side, netCDF4.Dataset(history) as frame:
        assert int(side.swint_opt) == 1 and side.dimensions["site"].size == len(OFFSETS)
        steps = np.asarray(side["step_seconds"][:])
        assert steps.size == round(900.0 / dt) and np.all(steps == dt)
        ghi = np.asarray(side["GHI"][:])
        assert (ghi[0] > 0.0).all(), ghi[0]
        lit = ghi[:, 0] > 1.0
        assert (np.diff(ghi[lit, 0]) != 0.0).all(), "swint moves the irradiance on every lit step"
        # 00Z is near sunset over the case: GHI is a few W m-2, so the DC
        # power is small but positive and the inverter's PVWatts curve
        # (negative efficiency below about 0.6% load) gives zero AC.
        assert (np.asarray(side["PDC"][:]) > 0.0).all()
        columns = np.asarray(side["grid_i"][:])
        for sidecar_name, history_name in (("GHI", "swdown"), ("DNI", "swddni"), ("DHI", "swddif")):
            last = np.asarray(side[sidecar_name][-1, :], dtype=np.float32)
            published = np.asarray(frame[history_name][:], dtype=np.float32).reshape(-1)[columns]
            assert np.array_equal(last.view(np.uint32), published.view(np.uint32)), sidecar_name
        for name in ("swddir", "swdownc", "coszr"):
            assert name in frame.variables, name
            value = np.asarray(frame[name][:], dtype=np.float32)
            assert np.isfinite(value).all(), name
        assert float(np.asarray(frame["swddir"][:]).max()) > 0.0
        clear = np.asarray(frame["swdownc"][:]).reshape(-1)[columns]
        assert (clear > 0.0).all()
