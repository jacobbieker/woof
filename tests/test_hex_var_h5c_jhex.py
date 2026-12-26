"""H5c J-hex lane: hex 3D-Var and MPAS-JEDI 4.0.1 on the same HEX forecast background.

``tools/mpasjedi_oracle/dump_h5c.sh DATA`` runs MPAS-JEDI's 3D-Var (MPASstatic B, synthetic
Radiosonde/Aircraft/SfcPressure IODA, 2 x 10 DRPCG) on a ``woof hex forecast --jedi-background``
state on x1.40962; here ``woof hex var`` runs the same configuration on the same files.  The gate:
every analysed variable's increment, per outer loop, correlates with MPAS-JEDI's at >= 0.999999
and agrees to 1e-5 of its largest value, and the first quadratic J agrees to 1e-8.

``WOOF_MPASJEDI_H5C_DATA`` names DATA: ``init0.nc``, ``mpasout.f001.nc``, ``obs/*_2022092401.nc4`` and
the oracle's ``out/`` (``inc1``/``inc2``, ``run2.log``).  On pb: /mnt/NVME1/woof-work/mpasjedi/dumps/h5c.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

DATA = os.environ.get("WOOF_MPASJEDI_H5C_DATA")
pytestmark = pytest.mark.skipif(not DATA, reason="WOOF_MPASJEDI_H5C_DATA is not set (H5c J-hex lane dumps)")
DATE = "2022-09-24_01.00.00"
CORR = 0.999999
REL_MAX = 1e-5  # max |hex - JEDI| / max |JEDI| per variable; 7e-7 measured (docs/var.md)
J_TOL = 1e-8


def _config(data: Path, path: Path) -> None:
    obs = data / "obs"
    path.write_text(f"""
window: {{begin: '2022-09-24T00:30:00Z', end: '2022-09-24T01:30:00Z'}}
geometry: {data / 'init0.nc'}
background: {data / 'mpasout.f001.nc'}
mode: exact
covariance: {{kind: mpas static}}
observations:
- {{name: Radiosonde, file: {obs / 'sonde_2022092401.nc4'}, simulated variables: [airTemperature, windEastward, windNorthward, specificHumidity], obs operator: {{name: VertInterp}}}}
- {{name: Aircraft, file: {obs / 'aircraft_2022092401.nc4'}, simulated variables: [airTemperature, windEastward, windNorthward], obs operator: {{name: VertInterp}}}}
- {{name: SfcPressure, file: {obs / 'surface_2022092401.nc4'}, simulated variables: [stationPressure], obs operator: {{name: SfcCorrected, correction scheme to use: UKMO, station_altitude: stationElevation}}, linear obs operator: {{name: Identity}}}}
outer loops:
- {{ninner: 10, gradient norm reduction: 1e-10}}
- {{ninner: 10, gradient norm reduction: 1e-10}}
""", encoding="utf-8")


def test_hex_var_matches_mpasjedi_on_a_hex_background(tmp_path):
    from woof.hex.cli import main
    from woof.hex.var.increment_io import read_analysis_increment

    data = Path(DATA)
    cfg = tmp_path / "jhex.yaml"
    _config(data, cfg)
    out = tmp_path / "out"
    assert main(["var", str(cfg), "--out", str(out)]) == 0
    receipt = json.loads((out / "receipt.json").read_text())
    log = (data / "out" / "run2.log").read_text()
    j0 = float(re.search(r"Quadratic cost function: J\s+\(\s*0\) = (\S+)", log).group(1))
    assert abs(receipt["loops"][0]["quadratic_j"][0] - j0) <= J_TOL * abs(j0)
    for k in (1, 2):
        ref = read_analysis_increment(data / "out" / f"inc{k}.{DATE}.nc")
        got = read_analysis_increment(out / f"increment.loop{k}.nc")
        for name, a in ref.items():
            x = np.asarray(a, np.float64).ravel()
            y = np.asarray(got[name], np.float64).ravel()
            assert x.size == y.size and np.all(np.isfinite(y)), name
            assert np.corrcoef(x, y)[0, 1] >= CORR, (k, name)
            assert np.max(np.abs(y - x)) <= REL_MAX * np.max(np.abs(x)), (k, name)
