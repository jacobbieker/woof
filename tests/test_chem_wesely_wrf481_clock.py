"""Wesely dry deposition reads WRF's season day, step by step (WRF 4.8.1).

chem_driver hands dry_dep_driver ``ijulian = ifix(grid%julian)``
(chem/chem_driver.F:349, :1050-1052): the clock's current day of year,
counted from 0, advancing through the run.  The fixtures
(tests/data/oracles/chem/wesely_clock, built by
tools/chem_wrf471_oracle/wesely/build_clock.sh) run WRF 4.8.1's own time
manager (external/esmf_time_f90) and unmodified chem/module_dep_simple.F
step by step over six cases where the season changes mid-run or the day
counts over: the spring (89 -> 90) and autumn (270 -> 271) edges, a leap
year, the year's end, a restart of the spring case at its fourth step, and a
summer midnight at 7.5 s steps.  Each step's ``ijulian`` and every one of
the 42 RADM2 gases' ``ddvel`` on 150 columns (every USGS class) is WRF's.

Proven here: woof's process (``drydep.wesely``'s ``step``) takes the same
day and writes the same words, every step, on every case; a checkpoint
resumed mid-run reads the day of the straight run.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/data/oracles/chem/wesely_clock"
CASES = tuple(sorted(FIXTURES.glob("case_*")))
PARAMETERS = ROOT / "woof/data/chem/wesely/gas_parameters.v1.json"
#: run_wesely_clock.F90's gas order (Registry/registry.chem:3929).
ORDER = tuple(
    "so2 sulf no2 no o3 hno3 h2o2 ald hcho op1 op2 paa ora1 ora2 nh3 n2o5 no3 "
    "pan hc3 hc5 hc8 eth co ol2 olt oli tol xyl aco3 tpan hono hno4 ket gly "
    "mgly dcb onit csl iso hcl ho ho2".split())
_NUMBERS = ("hstar", "dhr", "f0", "dratio", "scpr23", "arm")
#: case 5 restarts case 1 at its 4th step: the simulation start is case 1's.
RESTART_OF = {"case_05": "case_01"}


def fixture(case):
    out = {}
    for line in (case / "manifest.txt").read_text().splitlines():
        name, dtype, *shape = line.split()
        array = np.fromfile(case / f"{name}.bin",
                            "<f4" if dtype == "float32" else "<i4")
        out[name] = array.reshape(tuple(map(int, shape)), order="F")
    return out


def _start(data):
    y, m, d, hh, mm, ss = (int(v) for v in data["start_ymdhms"])
    return datetime(y, m, d, hh, mm, ss)


def _simulation(case):
    """(simulation start, dt, first ktau, steps) as the run's clock sees it."""
    data = fixture(case)
    dt = float(data["dt"])
    first = int(data["first_ktau"])
    if case.name in RESTART_OF:
        origin = _start(fixture(case.parent / RESTART_OF[case.name]))
        assert _start(data) == origin + timedelta(seconds=(first - 1) * dt)
    else:
        origin = _start(data)
    return data, origin, dt, first, int(data["nstep"])


def _ctx(origin, curr_secs, ktau, dt, **extra):
    from woof.core.chem_context import ChemClock
    clock = ChemClock(gmt=origin.hour + origin.minute / 60.0 + origin.second / 3600.0,
                      julday=int(origin.timetuple().tm_yday),
                      curr_secs=float(curr_secs), ktau=int(ktau), dt=float(dt))
    state = SimpleNamespace(chem=SimpleNamespace(start_time=origin),
                            physics=SimpleNamespace(
                                noah_params=SimpleNamespace(lutype="USGS")))
    return SimpleNamespace(cfg=SimpleNamespace(sf_surface_physics=2), state=state,
                           clock=clock, **extra)


def test_fixture_inventory():
    assert [c.name for c in CASES] == [f"case_{n:02d}" for n in range(1, 7)]
    days = {c.name: [int(fixture(c)[f"ijulian_{n:02d}"])
                     for n in range(1, int(fixture(c)["nstep"]) + 1)] for c in CASES}
    assert days == {"case_01": [89, 89, 89, 90, 90, 90],
                    "case_02": [270, 270, 270, 270, 271, 271],
                    "case_03": [89] * 6 + [90, 90],
                    "case_04": [364, 364, 0, 0, 0, 0],
                    "case_05": [90, 90, 90],
                    "case_06": [180] * 4 + [181] * 4}
    # The season changes mid-run in cases 1, 2 and 3 (ktau > 2 on both sides).
    for name, step in (("case_01", 4), ("case_02", 5), ("case_03", 7)):
        data = fixture(FIXTURES / name)
        before = data[f"ddvel_{step - 1:02d}"]
        after = data[f"ddvel_{step:02d}"]
        assert not np.array_equal(before.view(np.uint32), after.view(np.uint32)), name


@pytest.mark.parametrize("case", CASES, ids=lambda p: p.name)
def test_the_day_is_chem_drivers_ijulian(case):
    from woof.core.chem_context import wrf_ijulian
    data, origin, dt, first, nstep = _simulation(case)
    for n in range(1, nstep + 1):
        ktau = first + n - 1
        ctx = _ctx(origin, (ktau - 1) * dt, ktau, dt)
        assert wrf_ijulian(ctx) == int(data[f"ijulian_{n:02d}"]), (case.name, n)
        # The hex route's chem state carries the start on itself.
        hex_ctx = _ctx(origin, (ktau - 1) * dt, ktau, dt)
        hex_ctx.state = SimpleNamespace(start_time=origin)
        assert wrf_ijulian(hex_ctx) == int(data[f"ijulian_{n:02d}"]), (case.name, n)


def test_the_start_day_was_the_wrong_season():
    """What woof read before: the start's 1-based day, held all run."""
    from woof.core.chem_drydep_gas import season
    wrong = []
    for case in CASES:
        data, origin, dt, first, nstep = _simulation(case)
        for n in range(1, nstep + 1):
            if season(int(origin.timetuple().tm_yday)) != season(int(data[f"ijulian_{n:02d}"])):
                wrong.append((case.name, n))
    # Case 5 resumes after the flip, where case 1's start day (90, counted from 1) is summer too.
    assert {name for name, _ in wrong} == {"case_01", "case_02", "case_03"}


def _rows():
    params = json.loads(PARAMETERS.read_text())
    out = []
    for name in ORDER:
        spec = {k: v for k, v in params[name].items() if k in _NUMBERS}
        scheme = "gocart_aerosol" if spec["arm"] == "particle" else "wesely"
        out.append(SimpleNamespace(name=name, drydep={"scheme": scheme, "wesely": spec}))
    return tuple(out)


@requires_gpu
@pytest.mark.parametrize("case", CASES, ids=lambda p: p.name)
def test_the_process_matches_wrf_every_step(case):
    """drydep.wesely's step, through its context, equals WRF's ddvel word for
    word on every step of every case (zeros before ktau = 3)."""
    import cupy as cp
    from woof.core import chem_drydep_gas as wesely

    data, origin, dt, first, nstep = _simulation(case)
    rows = _rows()
    index = {row.name: i for i, row in enumerate(rows)}
    ny, nx = data["tsk"].T.shape
    planes = {name: cp.asarray(np.ascontiguousarray(data[f"{name}_k1"].T))[None]
              for name in ("t_phy", "p_phy", "p8w", "qv", "qc", "qr")}
    met = {**planes,
           "z_at_w": cp.stack([cp.zeros((ny, nx), cp.float32),
                               cp.asarray(np.ascontiguousarray(data["dz1"].T))]),
           **{name: cp.asarray(np.ascontiguousarray(data[name].T))
              for name in ("tsk", "gsw", "vegfra", "ust", "rmol", "znt", "raincv",
                           "ivgtyp")}}
    chem_k1 = np.ascontiguousarray(data["chem_k1"].transpose(2, 1, 0))
    species = {row.name: cp.asarray(chem_k1[i])[None] for i, row in enumerate(rows)}
    diag = {"wesely_zero": cp.zeros((ny, nx), cp.float32),
            "wesely_aer_res_def": cp.empty((ny, nx), cp.float32),
            "wesely_aer_res_zcen": cp.empty((ny, nx), cp.float32),
            "wesely_ddvel": cp.empty((len(rows), ny, nx), cp.float32)}
    table = SimpleNamespace(rows_for=lambda key: rows if key == wesely.KEY else ())
    for n in range(1, nstep + 1):
        ktau = first + n - 1
        ddvel = cp.zeros((len(rows), ny, nx), cp.float32)
        ctx = _ctx(origin, (ktau - 1) * dt, ktau, dt, table=table, diag=diag, ddvel=ddvel,
                   met=lambda name: met[name], has=lambda name: name in met,
                   field=lambda row: species[row.name],
                   row_index=lambda row: index[row.name])
        wesely.step(ctx, dt, ktau)
        want = np.ascontiguousarray(data[f"ddvel_{n:02d}"].transpose(2, 1, 0))
        got = cp.asnumpy(ddvel)
        bad = [row.name for i, row in enumerate(rows)
               if not np.array_equal(got[i].view(np.uint32), want[i].view(np.uint32))]
        assert not bad, (case.name, n, ktau, bad)


def test_a_resumed_checkpoint_reads_the_straight_runs_day(monkeypatch, tmp_path):
    """Write a RADM2 checkpoint at case 1's 4th step, restore it, and the
    chem clock of the resumed run gives WRF's day for that step and on."""
    from test_chem_restart_roundtrip import _cfg, _seed_contract_state, _state
    from woof.core.chem_context import wrf_ijulian
    from woof.core.chem_driver import _clock
    from woof.io import restart

    data, origin, dt, first, nstep = _simulation(FIXTURES / "case_01")
    resumed = fixture(FIXTURES / "case_05")
    cfg = _cfg(chem_sets="radm2", dt=dt)
    source = _state(cfg, monkeypatch)
    _seed_contract_state(source, 20261223)
    source.elapsed_seconds = 3 * dt
    path = restart.write_restart(tmp_path / "radm2.npz", source, cfg)
    fresh = _state(cfg, monkeypatch)
    _seed_contract_state(fresh, 20261224)
    restart.restore_restart(path, fresh, cfg)
    assert fresh.elapsed_seconds == 3 * dt
    # The physics driver hands the run's start (the checkpoint's domain
    # start identity) to the chem state, as at t = 0.
    fresh.chem.start_time = origin
    for n in range(1, 4):
        ktau = 3 + n
        clock = _clock(fresh, cfg, ktau)
        clock = type(clock)(gmt=clock.gmt, julday=clock.julday,
                            curr_secs=clock.curr_secs + (n - 1) * dt,
                            ktau=ktau, dt=clock.dt)
        ctx = SimpleNamespace(cfg=cfg, state=fresh, clock=clock)
        assert wrf_ijulian(ctx) == int(resumed[f"ijulian_{n:02d}"])
        assert wrf_ijulian(ctx) == int(data[f"ijulian_{ktau:02d}"])
