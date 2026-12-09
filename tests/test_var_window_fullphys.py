"""The 4D.6.A1 gate: 4D-Var about a full-physics convective forecast.

``tests/_var4d_fullphys.py`` (child process) runs the WRFDA tutorial case
(the L0 lane's files; Lambert, terrain, moist, specified) with a convective
forecast's namelist (Thompson, MYNN, no cumulus, ``diff_opt 2`` / ``km_opt
4``, ``diff_6th_opt 2`` with ``diff_6th_slopeopt``, ``zadvect_implicit``),
the window (``physics="wrfplus"``) linearised about woof's full-physics
forecast, and a two-outer-loop OSSE on theta observations.

Breakage this prevents:
- a window on that trajectory whose AD is not its TL's transpose (every
  input, the ice species and the boundary tables among them);
- a minimisation that does not lower the nonlinear cost of the
  full-physics forecast;
- a TL that is not the derivative of the window's own step, or that loses
  the full-physics forecast's response to a theta perturbation.

``WOOF_WRFDA481_4DVAR_L0_DIR`` (or ``WOOF_WRFDA471_4DVAR_L0_DIR``) is
``tools/wrfda_oracle/run_4dvar.sh l0``'s run directory (only its ``namelist.input``,
``fg`` and ``wrfbdy_d01`` are read: the tutorial's files, the same in both lanes).
The forecast and the window run at each WRF generation (``WOOF_VAR4D_GENERATION``
wrf_481, the gate of record, and wrf_471).  The backend is
``WOOF_TEST_VAR4D_BACKEND`` (host by default; cuda on pb).

The bounds are from the pb CUDA runs docs/dev/WRFDA-4DVAR-PLAN.md "4D.6.A1"
records (both generations): GATE_MEASURED
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STRICT = dict(GPUWM_WRF_EXACT="1", WOOF_WRF_EXACT_DIAGNOSTICS="1", WOOF_WRF_EXACT_ADVECTION="1",
              GPUWM_WRF_EXACT_DIFFUSION="1", GPUWM_WRF_EXACT_BIGSTEP="1")


@pytest.mark.parametrize("generation", ["wrf_481", "wrf_471"])
def test_full_physics_window_osse(tmp_path, generation):
    d = os.environ.get("WOOF_WRFDA481_4DVAR_L0_DIR") or os.environ.get("WOOF_WRFDA471_4DVAR_L0_DIR")
    if not d:
        pytest.skip("WOOF_WRFDA481_4DVAR_L0_DIR (or WOOF_WRFDA471_4DVAR_L0_DIR) is not set")
    backend = os.environ.get("WOOF_TEST_VAR4D_BACKEND", "host")
    if backend in ("mlx", "metal"):
        pytest.skip("the window is binary64: Metal stays refused")
    env = dict(os.environ, WOOF_BACKEND=backend, PYTHONPATH=str(ROOT), WOOF_HOST_CACHE=str(tmp_path / "hostcache"),
               WOOF_VAR4D_GENERATION=generation, **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_fullphys.py"), d, str(tmp_path)],
                          capture_output=True, text=True, env=env, timeout=14400)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    print(generation, json.dumps({k: out[k] for k in ("window_dot", "dots", "taylor", "j", "j_nl", "fd_own", "fd_full")}))
    assert set(out["species"]) == {"qv", "qc", "qr", "qi", "qs", "qg"}
    # the window's transpose on the full-physics trajectory, and WindowModel's
    assert out["window_dot"]["rel"] < 1e-13, out["window_dot"]
    for lhs, rhs in out["dots"]:
        assert lhs == pytest.approx(rhs, rel=1e-12)
    for digits, best in out["taylor"]:
        assert digits >= 4 and best == pytest.approx(1.0, abs=1e-3)
    # two outer loops lower the full-physics forecast's J, each loop its own
    (j0_1, jf_1, it_1), (j0_2, jf_2, it_2) = out["j"]
    jb, ja1, ja2 = out["j_nl"]
    assert j0_1 == pytest.approx(jb, rel=1e-12)
    assert jf_1 < j0_1 and jf_2 < j0_2 and it_1 >= 1 and it_2 >= 1
    assert ja1 < 0.5 * jb and ja2 < ja1
    # TL against finite differences: first order on the window's own step;
    # the full-physics forecast's response held to the simplified physics' gap
    errs = [e for _, e in out["fd_own"]]
    assert min(errs) < 1e-5 and errs[-1] < errs[0], out["fd_own"]
    assert max(out["fd_full"]) < 0.5, out["fd_full"]
