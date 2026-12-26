"""MPAS-Ocean v8.4.2 standard cases (plan item C6), word for word against v8.4.2's ocean_model, and their physics.

The reference is MPAS-Model v8.4.2's own ``ocean_model`` (the native double
build of ``tools/mpas_ocean_native/build.sh``: gfortran -O0
-ffp-contract=off, RKIND 8 with the default real promoted). For each of the
idealised compass cases below, at its compass resolution, MPAS's init mode
wrote ``init.nc`` (compass's two init steps: the cull mask on a doubly
periodic planar hexagonal mesh, MpasCellCuller, the case's levels) and its
forward mode ran the compass forward namelist for 100 steps, writing the
state every 10 steps (``tools/mpas_ocean_native/make_cases_fixture.py``; the
fixture is committed in tests/data/oracles/mpas_ocean_native_cases,
PROVENANCE.md):

- ``baroclinic_channel``: 10 km, 768 cells, 20 levels, dt 5 min (Ilicak et
  al. 2012's eddying channel);
- ``lock_exchange``: 0.5 km, 504 cells, 20 levels, dt 2 min;
- ``overflow``: 10 km, 88 cells, 100 levels, a sloped bottom (land levels),
  dt 3 min;
- ``internal_waves``: 5 km, 192 cells, 20 levels, dt 5 min;
- ``sea_mount``: 6.7 km, sigma levels over a Gaussian seamount, the
  Jackett-McDougall EOS and the Jacobian_from_TS pressure gradient, dt 3 min;
- ``soma``: 32 km on the sphere (compass's SOMA_32km_grid mesh), 100
  levels, a double-gyre bulk wind stress, KPP, Richardson mixing, del4 and
  the JM EOS, dt 10 min;
- ``ziso``: 20 km doubly periodic plane (1000 x 2000 km), 100 levels over a
  sloping shelf, a zonal bulk wind stress, KPP, surface and interior
  restoring of the active tracers, del4, dt 30 s.

soma's and ziso's forward mode reads the init mode's ``forcing.nc`` (the
wind stress and ziso's restoring fields) through the forcing_data stream.

Gates (C6):

- word for word, every field of the output stream, at the 10th step on
  every backend (host, Metal, CUDA) and at the 100th on CUDA (or with
  ``WOOF_OCEAN_C6_FULL=1``);
- on CUDA (``slow``): the long runs, their last record word for word against
  ocean_model's own long run (``long.nc``) and their physics:
  - lock exchange (18 h): the bottom front's speed against the hydrostatic
    theory 1/2 sqrt(g' H) (Benjamin 1968): v8.4.2 itself runs at 0.92 of it
    at the compass resolution and time step (``long.json``; the same 0.92
    to 0.94 at 0.1-10 m^2/s viscosity and a 30 s step), so the port is held
    to within 5 % of v8.4.2's speed and its ratio to the theory recorded;
    the normalized RPE change at 17 h of the order Petersen et al. (2015)
    report (1e-5 to 1e-4);
  - baroclinic channel (15 days): the mean rate of RPE change of the order
    Ilicak et al. (2012) and Petersen et al. (2015, fig. 12) report at
    10 km (2e-4 W m^-2 for MPAS-Ocean's hexagons, 8e-4 for MITgcm and MOM
    averaged over 320 days): within a decade of 2e-4 to 8e-4;
  - sea_mount (30 days): the spurious velocity of the resting stratified
    ocean over the seamount, v8.4.2's own 0.41 m/s (10 sigma levels over a
    4500 m mount; the plan's 1 cm/s is a z-level figure v8.4.2 itself
    does not meet on this case);
  - soma (10 days) and ziso (12 h), wind-driven from rest (the plan sets
    no target): the wind stress does positive work on the surface flow and
    the surface kinetic energy grows, both at v8.4.2's own values.

At RKIND 8 the forward mode's ``mpas_initialize_deriv_two`` calls glibc's
binary64 ``sin`` and ``cos``: the word-exact gates run in exact mode with
``WOOF_GLIBC239_LIBM64=1`` (skipped without it).

THE BREAKAGES THESE PREVENT
---------------------------
1. A step that is word-exact for three steps on the 72-cell channel but
   drifts on the standard cases' meshes, levels and options (the land
   levels of a sloped bottom, sigma levels, the JM EOS, the Jacobian
   pressure gradient, the cull): the 10th and 100th steps catch it.
2. A default-real literal at the wrong kind in MPAS's double build (the
   land levels' ``-1e34`` after the vertical mixing): the overflow's land
   levels differ.
3. Physics broken in a way three steps do not show (a front too slow, a
   channel that mixes, a seamount that spins up): the long runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify import mpas_ocean_cases as mc
from woof.verify.mpas_ocean_stream import word_mismatches

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native_cases"
CASES = ("baroclinic_channel", "lock_exchange", "overflow", "internal_waves", "sea_mount", "soma", "ziso")
#: the cases whose forward mode reads the init mode's forcing.nc (the forcing_data stream)
FORCED = ("soma", "ziso")
#: the cases whose records the fixture keeps as word digests (words.json; make_cases_fixture.DIGESTED)
DIGESTED = ("soma", "ziso")
SHORT_STEPS, N_STEPS = 10, 100
#: the long runs: case -> (duration, output interval)
LONG = {"lock_exchange": ("0000_18:00:00", "00:30:00"), "baroclinic_channel": ("0015_00:00:00", "0001_00:00:00"),
        "sea_mount": ("0030_00:00:00", "0001_00:00:00"), "soma": ("0010_00:00:00", "0001_00:00:00"),
        "ziso": ("0000_12:00:00", "01:00:00")}
#: fields of the output stream (all of them are compared)
FIELDS = ("ssh", "normalVelocity", "layerThickness", "temperature", "salinity", "density", "vertVelocityTop",
          "kineticEnergyCell")


def _backend() -> str:
    from woof import backend
    return backend.requested()


def _full() -> bool:
    return _backend() == "cuda" or os.environ.get("WOOF_OCEAN_C6_FULL", "") == "1"


def _needs_trig() -> None:
    from woof.hex.mpas_ice import rkind
    if not rkind.trig64():
        pytest.skip("RKIND 8 deriv_two: exact mode needs WOOF_GLIBC239_LIBM64=1")


def _namelist(case: str, tmp_path: Path) -> Path:
    path = tmp_path / "namelist.ocean"
    text = (FIXTURE / case / "namelist.ocean").read_text(encoding="utf-8")
    path.write_text(text + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
    return path


def _streams(case: str, tmp_path: Path, every: str | None = None) -> Path:
    text = (FIXTURE / case / "streams.ocean").read_text(encoding="utf-8")
    if every is not None:
        text, n = re.subn(r'(<stream name="output"[^>]*output_interval=")[^"]*"', rf'\g<1>{every}"', text)
        assert n == 1
    # the forcing_data stream's file stays in the fixture
    text = text.replace('filename_template="forcing.nc"', f'filename_template="{FIXTURE / case / "forcing.nc"}"')
    path = tmp_path / "streams.ocean"
    path.write_text(text, encoding="utf-8")
    return path


def _run(case: str, tmp_path: Path, steps: int, every: str | None = None) -> dict:
    """``steps`` steps of ``case``; with ``every`` (a long run), the output
    every ``every`` and on startup, as make_cases_fixture.py's long runs."""
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    namelist = _namelist(case, tmp_path)
    if every is not None:
        namelist.write_text(re.sub(r"^(\s*config_write_output_on_startup\s*=).*$", r"\g<1> .true.",
                                   namelist.read_text(encoding="utf-8"), flags=re.M), encoding="utf-8")
    run_v842.run(namelist=namelist, input=FIXTURE / case / "init.nc",
                 streams=_streams(case, tmp_path, every), out=tmp_path / "out", n_steps=steps)
    return sio.read_output(tmp_path / "out" / "output.nc")


def _want(case: str, which: str) -> list[tuple[str, dict]]:
    """ocean_model's records of ``which`` (``"output"``: the 10th and 100th
    steps; ``"long"``: the long run's last), each (xtime, field -> its
    words): the arrays (output.nc, long.nc) or, for :data:`DIGESTED`, their
    digests (words.json)."""
    if case in DIGESTED:
        words = json.loads((FIXTURE / case / "words.json").read_text(encoding="utf-8"))[which]
        return [(r["xtime"], {n: r["fields"][n] for n in FIELDS}) for r in words]
    data = _read(FIXTURE / case / ("output.nc" if which == "output" else "long.nc"))
    return [(x, {n: data[n][i] for n in FIELDS}) for i, x in enumerate(data["xtime"])]


def _mismatches(case: str, got: dict, g: int, want: dict) -> dict:
    """The fields of ``got``'s record ``g`` that differ from ``want``: the
    words that differ, or for :data:`DIGESTED` the levels that do."""
    if case in DIGESTED:
        return mc.word_digest_mismatches({n: got[n][g] for n in FIELDS}, want)
    bad = {}
    for name in FIELDS:
        n = word_mismatches(got[name][g], want[name])
        if n:
            bad[name] = n
    return bad


def _init(case: str) -> dict:
    import netCDF4
    with netCDF4.Dataset(FIXTURE / case / "init.nc") as ds:
        init = {n: ds.variables[n][:].data for n in mc.INIT_KEYS} | {"nVertLevels": len(ds.dimensions["nVertLevels"])}
    if case in FORCED:
        with netCDF4.Dataset(FIXTURE / case / "forcing.nc") as ds:
            init |= {n: ds.variables[n][0].data for n in mc.FORCING_KEYS}
    return init


def test_fixture_is_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (FIXTURE / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    files = {str(p.relative_to(FIXTURE)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(FIXTURE.glob("*/*"))}
    assert recorded == files
    names = ("init.nc", "namelist.ocean", "streams.ocean")
    assert set(files) == {f"{c}/{n}" for c in CASES for n in names} | {
        f"{c}/output.nc" for c in CASES if c not in DIGESTED} | {f"{c}/words.json" for c in DIGESTED} | {
        f"{c}/long.nc" for c in LONG if c not in DIGESTED} | {f"{c}/long.json" for c in LONG} | {
        f"{c}/forcing.nc" for c in FORCED}


def test_fixture_covers_the_cases():
    seen = {}
    for case in CASES:
        init = _init(case)
        want = _want(case, "output")
        assert len(want) == 2
        for _, record in want:
            assert np.dtype(record["layerThickness"]["dtype"] if case in DIGESTED else
                            record["layerThickness"].dtype).itemsize == 8
        if case in LONG:
            assert len(_want(case, "long")) == 1
        seen[case] = (len(init["areaCell"]), init["nVertLevels"],
                      bool(np.any(init["maxLevelCell"] < init["nVertLevels"])))
    assert seen == {"baroclinic_channel": (768, 20, False), "lock_exchange": (504, 20, False),
                    "overflow": (88, 100, True), "internal_waves": (192, 20, False),
                    "sea_mount": (2116, 10, False), "soma": (8521, 100, True), "ziso": (5600, 100, True)}


@requires_gpu
@pytest.mark.parametrize("case", CASES)
def test_the_short_run_is_v842_word_for_word(tmp_path, case):
    _needs_trig()
    (xtime, want), _ = _want(case, "output")
    got = _run(case, tmp_path, SHORT_STEPS)
    assert got["xtime"] == [xtime]
    bad = _mismatches(case, got, 0, want)
    assert not bad, bad


@requires_gpu
@pytest.mark.parametrize("case", CASES)
def test_the_full_run_is_v842_word_for_word(tmp_path, case):
    if not _full():
        pytest.skip("the 100-step gate runs on CUDA (or WOOF_OCEAN_C6_FULL=1)")
    _needs_trig()
    want = _want(case, "output")
    got = _run(case, tmp_path, N_STEPS)
    assert len(got["xtime"]) == N_STEPS // SHORT_STEPS
    for g, (xtime, record) in zip((0, N_STEPS // SHORT_STEPS - 1), want):
        assert got["xtime"][g] == xtime
        bad = _mismatches(case, got, g, record)
        assert not bad, (xtime, bad)


def _read(path: Path) -> dict:
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    return sio.read_output(path)


def _long(case: str, tmp_path: Path) -> tuple[dict, np.ndarray, dict]:
    """The case's long run: its records, their times (s) and v8.4.2's metrics;
    the last record word for word against ocean_model's."""
    if not _full():
        pytest.skip("the long runs run on CUDA (or WOOF_OCEAN_C6_FULL=1)")
    _needs_trig()
    from woof.hex.mpas_ocean import run_v842
    duration, every = LONG[case]
    dt = run_v842._interval(re.search(r"config_dt\s*=\s*'([^']*)'",
                                      (FIXTURE / case / "namelist.ocean").read_text()).group(1), "config_dt")
    got = _run(case, tmp_path, run_v842._interval(duration, "duration") // dt, every)
    every_s = run_v842._interval(every, "every")
    times = every_s * np.arange(len(got["xtime"]), dtype=np.float64)
    (xtime, last), = _want(case, "long")
    assert got["xtime"][-1] == xtime
    bad = _mismatches(case, got, -1, last)
    assert not bad, bad
    return got, times, json.loads((FIXTURE / case / "long.json").read_text(encoding="utf-8"))


@pytest.mark.slow
@requires_gpu
def test_the_lock_exchange_front_runs_at_v842s_speed(tmp_path):
    records, times, native = _long("lock_exchange", tmp_path)
    got = mc.case_metrics("lock_exchange", records, times, _init("lock_exchange"))
    assert got["front_speed"] == pytest.approx(native["front_speed"], rel=0.05)
    assert 0.85 <= got["front_speed_over_theory"] <= 1.05, got
    assert 1e-5 <= got["rpe_normalized_17h"] <= 1e-4, got


@pytest.mark.slow
@requires_gpu
def test_the_baroclinic_channel_mixes_as_ilicak_2012(tmp_path):
    records, times, native = _long("baroclinic_channel", tmp_path)
    got = mc.case_metrics("baroclinic_channel", records, times, _init("baroclinic_channel"))
    assert got["rpe_rate"] == pytest.approx(native["rpe_rate"], rel=1e-12)
    # within a decade of Ilicak et al. (2012) / Petersen et al. (2015)'s 2e-4 to 8e-4 W m^-2 at 10 km
    assert 2e-5 <= got["rpe_rate"] <= 8e-3, got


@pytest.mark.slow
@requires_gpu
def test_the_sea_mount_spurious_flow_is_v842s(tmp_path):
    """The sea mount starts at rest; its pressure-gradient error drives a
    spurious flow. v8.4.2 itself reaches 0.41 m/s after 30 days on the
    compass case (10 sigma levels over a 4500 m Gaussian mount in 5000 m,
    a steep test of sigma coordinates), far above the 1 cm/s a z-level grid
    keeps; the gate is v8.4.2's own speed, word for word."""
    records, times, native = _long("sea_mount", tmp_path)
    assert times[-1] == 30 * 86400.0
    got = mc.case_metrics("sea_mount", records, times, _init("sea_mount"))
    assert got["max_speed"] == native["max_speed"]
    assert 0.1 < got["max_speed"] < 1.0, got


@pytest.mark.slow
@requires_gpu
@pytest.mark.parametrize("case", ("soma", "ziso"))
def test_the_wind_drives_soma_and_ziso_as_v842(tmp_path, case):
    """soma and ziso start at rest under a steady wind stress: it does
    positive work on the surface flow (tau.u > 0, averaged over the
    records) and the surface kinetic energy grows, at v8.4.2's values."""
    records, times, native = _long(case, tmp_path)
    got = mc.case_metrics(case, records, times, _init(case))
    assert got == pytest.approx(native, rel=1e-12)
    assert got["wind_work_mean"] > 0.0, got
    assert got["surface_ke_last"] > got["surface_ke_first"], got


def test_the_word_digests_find_the_level():
    """One flipped word (or -0.0 for 0.0) fails the digest gate at its level."""
    rs = np.random.default_rng(1)
    record = {"temperature": rs.normal(size=(7, 5)), "ssh": rs.normal(size=7)}
    words = mc.record_words(record)
    assert mc.word_digest_mismatches(record, words) == {}
    t = record["temperature"].copy()
    t[3, 2] = np.nextafter(t[3, 2], np.inf)
    assert mc.word_digest_mismatches({**record, "temperature": t}, words) == {"temperature": [2]}
    ssh = record["ssh"].copy()
    ssh[0] = 0.0
    words = mc.record_words({**record, "ssh": ssh})
    ssh[0] = -0.0
    assert mc.word_digest_mismatches({**record, "ssh": ssh}, words) == {"ssh": "all"}
    assert mc.word_digest_mismatches({**record, "ssh": ssh.astype(np.float32)}, words) == {"ssh": "all"}


def test_the_wind_work_on_a_synthetic_edge():
    """An eastward stress on an eastward flow works, a westward one against it."""
    init = {"cellsOnEdge": np.array([[1, 2], [2, 0]]), "angleEdge": np.array([0.0, 0.0]),
            "dcEdge": np.array([2.0, 2.0]), "dvEdge": np.array([1.0, 1.0]),
            "windStressZonal": np.array([0.1, 0.3]), "windStressMeridional": np.array([0.0, 0.0])}
    u = np.array([[0.5, 0.0], [9.0, 0.0]])
    assert mc.wind_work(u, init) == pytest.approx(0.2 * 0.5 * 2.0 * 1.0 * 0.5)
    assert mc.wind_work(-u, init) < 0.0


def test_the_metrics_on_synthetic_columns():
    """RPE of a stable two-layer column and of its overturned copy are equal
    (sorting); mixing raises it; the front follows the threshold."""
    area = np.array([1.0, 1.0])
    h = np.ones((2, 2))
    stable = np.array([[1000.0, 1001.0], [1000.0, 1001.0]])
    flipped = stable[:, ::-1]
    mlc = np.array([2, 2])
    a = mc.reference_potential_energy(stable, h, area, mlc)
    assert a == mc.reference_potential_energy(flipped, h, area, mlc)
    mixed = np.full((2, 2), 1000.5)
    assert mc.reference_potential_energy(mixed, h, area, mlc) > a
    assert mc.lock_exchange_front(np.array([5.0, 5.0, 30.0]), np.array([0.0, 1.0, 2.0]), 0.5, 5.0, 30.0) == 0.5
    assert mc.front_speed(np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 5.0])) == pytest.approx(2.0)
    assert mc.benjamin_front_speed(5.0, 1026.0, 20.0) == pytest.approx(0.4888, abs=1e-4)
    assert mc.max_speed(np.array([[0.1, -0.5], [0.2, 9.0]]), np.array([2, 1])) == 0.5
