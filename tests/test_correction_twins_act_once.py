"""A fault repaired by two corrections is repaired once.

Some of the fork's keyed corrections name a fault that an upstream repair
names too.  Where both reach one route the repair would act twice (or the
second would undo the first), so ``woof.correct_mode.UPSTREAM_TWINS`` and
``woof.core.dycore.geopotential_edge`` leave one of them.  The choice depends
on the process (its door, numerics and physics mode), so each case here
resolves in a process of its own.

========  =========================================  =================================
finding   the fork's key                             the upstream repair
========  =========================================  =================================
FQ1       ``gf_deep_rain_evaporation_booking``       ``gf_closed_column`` (GF1)
FQ2       ``ysu_surface_heat_exner``                 ``WOOF_PBL_LAND_HEAT``
FQ5       ``thompson_rain_snow_closure``             Thompson's closed limiter
FQ26      ``thompson_warm_rime_to_rain``             Thompson's closed limiter
FQ17      ``rhs_ph_specified_x_fourth``              the default's geopotential edge
========  =========================================  =================================
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# --- the WRF route --------------------------------------------------------

#: Environment that would choose a repair or a mode; cleared in every case, in both spellings (woof._env mirrors them).
_CHOOSERS = ("GPUWM_WRF_EXACT", "GPUWM_NUMERICS", "WOOF_PHYSICS_EXACT", "WOOF_FAST_DEFAULTS",
             "WOOF_PBL_LAND_HEAT", "WOOF_THOMPSON_CLOSED", "WOOF_MICRO_W30")
_DOOR = {"WOOF_FAST_DEFAULTS": "1"}
_STRICT = {"GPUWM_NUMERICS": "strict"}
#: process -> (environment, physics mode)
PROCESSES = {
    "door": (_DOOR, "correct"),
    "no door": ({}, "correct"),
    "door, repairs off by name": ({**_DOOR, "WOOF_PBL_LAND_HEAT": "0", "WOOF_THOMPSON_CLOSED": "0"}, "correct"),
    # The experimental forms are written on the closed limiter and compile it without a door.
    "no door, W30": ({"WOOF_MICRO_W30": "1"}, "correct"),
    "strict": (_STRICT, "correct"),
    "strict door": ({**_STRICT, **_DOOR}, "correct"),
    "exact": (_DOOR, "exact"),
    "exact strict": ({**_STRICT, **_DOOR}, "exact"),
    "wrf exact": ({"GPUWM_WRF_EXACT": "1"}, "exact"),
}

_PROBE = r"""
import json, sys
from pathlib import Path
from woof import correct_mode
from woof.config import RunConfig, validate_run_config
from woof.quirk_corrections import run_reads
from woof.core import kernels, pbl_budget
from woof.core.dycore import geopotential_edge
from woof.core.gf_closed_column import closes_column
from woof.core.kernels import module_source

mode = correct_mode.resolve(sys.argv[1])
def run(**kw):
    base = dict(nx=16, ny=16, nz=40, dx=12000., dy=12000., ztop=20000., dt=30., run_seconds=600., moist=True,
                bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2)
    return validate_run_config(RunConfig(**{**base, **mode.settings, **kw}))

out = {}
def pair(route, cfg, key, theirs):
    finding = next(c.finding for c in correct_mode.CORRECTIONS if key in c.keys)
    out[route] = dict(ours=run_reads(cfg, key), theirs=bool(theirs), uncorrected=finding in correct_mode.uncorrected(cfg))

gf = dict(cu_physics=3, cudt_minutes=0.)
for version in ("wrf_461", "gfl_873b414"):
    for closed in ("default", False):
        extra = {} if closed == "default" else dict(gf_closed_column=False)
        cfg = run(**gf, cu_gf_version=version, **extra)
        pair(f"FQ1 {version} {closed}", cfg, "gf_deep_rain_evaporation_booking", closes_column(cfg))

for land in (1, 2, 4, 3, 7, 8):
    try:
        cfg = run(sf_surface_physics=land, num_soil_layers={1: 5, 3: 9, 7: 2, 8: 3}.get(land, 4),
                  sf_sfclay_physics=7 if land == 7 else 1)
    except ValueError:
        continue
    pair(f"FQ2 land {land}", cfg, "ysu_surface_heat_exner", pbl_budget.land_heat_applies(cfg))

for mp in (8, 28, 38):
    for version in ("wrf_461", "wrf_44", "wrf_39_noaa"):
        try:
            cfg = run(mp_physics=mp, thompson_version=version)
        except ValueError:
            continue
        # The unit's own text says whether it holds the closed limiter; the WRF 3.9 fork's has no such form.
        text = module_source("thompson")
        closed = Path(kernels.__file__).parent / "closed" / "thompson.cu.diff"
        # Lines that only the closed limiter's edit adds.
        added = [line[1:].strip() for line in closed.read_text(encoding="utf-8").splitlines() if line[:2] == "+ "]
        shipped = (Path(kernels.__file__).parent / "thompson.cu").read_text(encoding="utf-8")
        added = [line for line in added if len(line) > 30 and line not in shipped]
        assert added
        theirs = {"wrf_461": lambda: sum(line in text for line in added) > len(added) // 2,
                  "wrf_44": lambda: "#define THOMPSON44_CLOSED_WATER 1" in module_source("thompson_column"),
                  "wrf_39_noaa": lambda: False}[version]()
        for finding, key in (("FQ5", "thompson_rain_snow_closure"), ("FQ26", "thompson_warm_rime_to_rain")):
            pair(f"{finding} mp {mp} {version}", cfg, key, theirs)

for side in ("specified", "nested"):
    out[f"FQ17 {side}"] = geopotential_edge(run(h_sca_adv_order=5, **{side: True}))
print(json.dumps(out))
"""


def _environment(settings):
    both = {prefix + name.split("_", 1)[1] for name in _CHOOSERS for prefix in ("WOOF_", "GPUWM_")}
    env = {k: v for k, v in os.environ.items() if k not in both}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *filter(None, [env.get("PYTHONPATH")])])
    return {**env, **settings}


@pytest.fixture(scope="module")
def resolved():
    cache = {}

    def of(process):
        if process not in cache:
            settings, mode = PROCESSES[process]
            done = subprocess.run([sys.executable, "-c", _PROBE, mode], env=_environment(settings), cwd=ROOT,
                                  capture_output=True, text=True, check=False)
            assert done.returncode == 0, done.stderr[-3000:]
            cache[process] = json.loads(done.stdout.splitlines()[-1])
        return cache[process]
    return of


def _pairs(rows):
    return {route: row for route, row in rows.items() if isinstance(row, dict)}


@pytest.mark.parametrize("process", sorted(PROCESSES))
def test_no_wrf_route_is_repaired_twice(resolved, process):
    rows = _pairs(resolved(process))
    assert {route.split()[0] for route in rows} == {"FQ1", "FQ2", "FQ5", "FQ26"}
    twice = [route for route, row in rows.items() if row["ours"] and row["theirs"]]
    assert not twice, twice


@pytest.mark.parametrize("process", sorted(p for p, (_, mode) in PROCESSES.items() if mode == "correct"))
def test_correct_mode_repairs_every_wrf_route_once(resolved, process):
    for route, row in _pairs(resolved(process)).items():
        # Neither fault exists there: GFL's Grell-Freitas books the evaporation itself, and RUC's HFX is a flux of
        # potential temperature already.
        if "gfl_873b414" in route or route == "FQ2 land 3":
            assert not row["ours"], route
            continue
        assert row["ours"] != row["theirs"], (route, row)
        assert row["uncorrected"] is False, (route, row)


@pytest.mark.parametrize("process", sorted(p for p, (_, mode) in PROCESSES.items() if mode == "exact"))
def test_exact_mode_repairs_no_wrf_route(resolved, process):
    rows = resolved(process)
    acting = [route for route, row in _pairs(rows).items() if row["ours"] or row["theirs"]]
    assert not acting, acting
    assert rows["FQ17 specified"] == rows["FQ17 nested"] == 1       # WRF's own x edge


def test_which_repair_acts(resolved):
    def ours(process):
        return {route for route, row in _pairs(resolved(process)).items() if row["ours"]}

    noaa = {"FQ5 mp 28 wrf_39_noaa", "FQ26 mp 28 wrf_39_noaa"}
    gf_open = {"FQ1 wrf_461 False"}
    door = ours("door")
    assert noaa <= set(_pairs(resolved("door")))
    # Upstream's repair everywhere it reaches: ours keeps the WRF 3.9 fork's column and an open Grell-Freitas column.
    assert door == noaa | gf_open
    # Without a door its limiter and its land heat are off, but WRF 4.4's column holds its water in every correct process.
    plain = ours("no door")
    assert plain == ours("door, repairs off by name")
    assert {"FQ2 land 2", "FQ5 mp 8 wrf_461", "FQ26 mp 28 wrf_461"} | noaa | gf_open <= plain
    assert not any("wrf_44" in route for route in plain)
    assert ours("no door, W30") == {route for route in plain if not (" mp " in route and route.endswith("wrf_461"))}
    # Strict numerics takes none of upstream's repairs of these faults, GF1's included.
    for process in ("strict", "strict door"):
        assert ours(process) == plain | {"FQ1 wrf_461 default"} | {r for r in _pairs(resolved(process)) if "wrf_44" in r}


@pytest.mark.parametrize("process,word", [("door", 2), ("no door", 2), ("strict", 3), ("strict door", 3)])
def test_the_geopotential_edge_takes_one_form(resolved, process, word):
    # One word selects one form: 2 the default's edge (which includes FQ17's), 3 WRF's with FQ17 alone.
    rows = resolved(process)
    assert rows["FQ17 specified"] == rows["FQ17 nested"] == word


_NOTICE = r"""
from woof import config
import sys
config.load_config(sys.argv[1])
"""


@pytest.mark.parametrize("key,scheme,what", [
    ("ysu_surface_heat_exner", "", "WOOF_PBL_LAND_HEAT"),
    ("gf_deep_rain_evaporation_booking", "cu_physics = 3\ncudt_minutes = 0.0\n", "gf_closed_column"),
    ("thompson_rain_snow_closure", "mp_physics = 8\n", "WOOF_THOMPSON_CLOSED"),
    ("thompson_warm_rime_to_rain", "mp_physics = 8\n", "WOOF_THOMPSON_CLOSED"),
])
def test_a_file_that_names_a_replaced_key_is_told_in_one_line(tmp_path, key, scheme, what):
    path = tmp_path / "run.toml"
    path.write_text("[run]\nnx = 16\nny = 16\nnz = 40\ndx = 12000.0\ndy = 12000.0\nztop = 20000.0\ndt = 30.0\n"
                    "run_seconds = 600.0\nmoist = true\nbl_pbl_physics = 1\nsf_sfclay_physics = 1\n"
                    f"sf_surface_physics = 2\nnum_soil_layers = 4\n{scheme}{key} = true\n")

    def load(settings):
        done = subprocess.run([sys.executable, "-c", _NOTICE, str(path)], env=_environment(settings), cwd=ROOT,
                              capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        return [line for line in (done.stdout + done.stderr).splitlines() if key in line]

    said = load(_DOOR)
    assert len(said) == 1 and "no longer read here" in said[0] and what in said[0], said
    if key != "gf_deep_rain_evaporation_booking":      # GF1 is a key, on without a door too
        assert load({}) == []


def test_kernels_of_the_two_physics_modes_never_share_a_module(monkeypatch):
    from woof import correct_mode
    from woof.core.device_cache import module_cache

    built = []

    @module_cache(maxsize=None)
    def unit(name):
        built.append((name, correct_mode.exact_run()))
        return built[-1]

    monkeypatch.delenv(correct_mode.EXACT_RUN_ENV, raising=False)
    correct = unit("thompson")
    assert unit("thompson") is correct
    monkeypatch.setenv(correct_mode.EXACT_RUN_ENV, "1")
    exact = unit("thompson")
    assert exact == ("thompson", True) and exact is not correct
    monkeypatch.delenv(correct_mode.EXACT_RUN_ENV)
    assert unit("thompson") is correct and len(built) == 2

# --- end of the WRF route -------------------------------------------------
