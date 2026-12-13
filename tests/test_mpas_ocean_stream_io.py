"""``woof hex ocean run``: an init file MPAS v8.4.2 wrote, run word for word against v8.4.2's ocean_model.

The reference is MPAS-Model v8.4.2's own ``ocean_model``, built natively
(``tools/mpas_ocean_native/build.sh``: init and forward modes, MPAS's stream
layer over PnetCDF; gfortran -O0 -ffp-contract=off at RKIND 4 and 8). Its init
mode wrote each case's ``init.nc`` (baroclinic_channel) on a planar mesh; its
forward mode ran three 5-minute steps on that file and wrote the output
stream (mesh, state, diagnostics and tracers) on startup and every step
(``tools/mpas_ocean_native/make_fixture.py``; the fixture is committed in
tests/data/oracles/mpas_ocean_native, PROVENANCE.md). Cases:

- ``channel``: a periodic hexagonal channel (72 cells);
- ``varres``: a JIGSAW variable-resolution box, 8 to 16 km, walls on every
  side, cells of five, six and seven sides (82 cells).

The port reads the init file as ocean_model's ``mesh`` and ``input`` streams
do (MPAS's local edge and vertex order, its connectivity reindexing), derives
the forward mode's mesh fields, runs the steps and writes the output stream:
every word of every field it writes is v8.4.2's. At RKIND 8 the forward mode's
``mpas_initialize_deriv_two`` calls glibc's binary64 ``sin`` and ``cos``: the
word-exact gate runs in exact mode with ``WOOF_GLIBC239_LIBM64=1`` (skipped
without it).

THE BREAKAGES THESE PREVENT
---------------------------
1. A reader that lays the file out other than MPAS does: MPAS orders a
   block's edges and vertices by first appearance around its cells, and
   ``ocn_diagnostic_solve``'s surface-layer velocity copy runs over the first
   nCells local edges (QUIRKS.md); a reader in file order disagrees there.
2. A writer that disagrees with MPAS's: global indices, zero past
   ``nEdgesOnCell``, every element at its global position, a field of an
   inactive package left out.
3. Forward-mode setup that drifts: pii at the build's default real kind,
   the deriv_two fit, the advection coefficients, the reconstruction.
4. A field quietly dropped or added: the set of native fields the port does
   not write is pinned.
5. A namelist option the port does not carry run anyway: refused by name.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.hex.errors import ConfigurationRefusal
from woof.verify.mpas_ocean_stream import word_mismatches

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native"
CASES = ("channel", "varres")
BOTH = ("r4", "r8")
#: native output fields the port's pools do not carry (GM, KPP, the
#: transport velocity, the slope tapering, hKappa, layerThicknessVertex)
NOT_WRITTEN = frozenset({
    "GMBolusVelocityMeridional", "GMBolusVelocityX", "GMBolusVelocityY", "GMBolusVelocityZ",
    "GMBolusVelocityZonal", "GMStreamFuncMeridional", "GMStreamFuncX", "GMStreamFuncY", "GMStreamFuncZ",
    "GMStreamFuncZonal", "boundaryLayerDepthEdge", "boundaryLayerDepthSmooth", "bulkRichardsonNumber",
    "bulkRichardsonNumberBuoy", "bulkRichardsonNumberShear", "gmStreamFuncTopOfCell", "gmStreamFuncTopOfEdge",
    "hEddyFlux", "hKappa", "hKappaQ", "indexBoundaryLayerDepth", "layerThicknessVertex",
    "relativeSlopeTapering", "relativeSlopeTaperingCell", "relativeSlopeTopOfCell",
    "relativeSlopeTopOfCellMeridional", "relativeSlopeTopOfCellX", "relativeSlopeTopOfCellY",
    "relativeSlopeTopOfCellZ", "relativeSlopeTopOfCellZonal", "relativeSlopeTopOfEdge", "surfaceBuoyancyForcing",
    "surfaceFrictionVelocity", "transportVelocityMeridional", "transportVelocityX", "transportVelocityY",
    "transportVelocityZ", "transportVelocityZonal", "unresolvedShear"})
#: the init mode's grid diagnostics, which the RKIND 8 run carries through
NOT_WRITTEN_R8 = NOT_WRITTEN | {"globalRx1Max", "globalVerticalStretchMax", "globalVerticalStretchMin"}


def _exact_namelist(case: str, precision: str, tmp_path: Path) -> Path:
    text = (FIXTURE / case / precision / "namelist.ocean").read_text(encoding="utf-8")
    path = tmp_path / "namelist.ocean"
    path.write_text(text + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
    return path


def _needs_trig(precision: str) -> None:
    from woof.hex.mpas_ice import rkind
    if precision == "r8" and not rkind.trig64():
        pytest.skip("RKIND 8 deriv_two: exact mode needs WOOF_GLIBC239_LIBM64=1")


def _compare(got: dict, want: dict) -> dict:
    bad = {}
    for name, words in want.items():
        if name not in got:
            continue
        if isinstance(words, (str, list)):
            if got[name] != words:
                bad[name] = (got[name], words)
        elif got[name].dtype != words.dtype:
            bad[name] = (got[name].dtype, words.dtype)
        elif word_mismatches(got[name], words):
            bad[name] = word_mismatches(got[name], words)
    return bad


def test_fixture_is_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (FIXTURE / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    files = {str(p.relative_to(FIXTURE)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(FIXTURE.glob("*/*/*"))}
    assert recorded == files
    assert set(files) == {f"{c}/{p}/{n}" for c in CASES for p in BOTH
                          for n in ("init.nc", "namelist.ocean", "streams.ocean", "output.nc")}


@pytest.mark.parametrize("precision", BOTH)
def test_fixture_covers_the_meshes(precision):
    import netCDF4
    seen = {}
    for case in CASES:
        with netCDF4.Dataset(FIXTURE / case / precision / "init.nc") as ds:
            assert np.dtype(ds.variables["areaCell"].dtype).itemsize == (8 if precision == "r8" else 4)
            seen[case] = (set(ds.variables["nEdgesOnCell"][:].tolist()), ds.getncattr("is_periodic"),
                          ds.getncattr("on_a_sphere"))
        with netCDF4.Dataset(FIXTURE / case / precision / "output.nc") as ds:
            assert len(ds.dimensions["Time"]) == 4
    assert seen["channel"] == ({6}, "YES", "NO")
    assert seen["varres"] == ({5, 6, 7}, "NO", "NO")


@requires_gpu
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("precision", BOTH)
def test_a_v842_init_file_runs_word_for_word(tmp_path, case, precision):
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    _needs_trig(precision)
    native = FIXTURE / case / precision
    run_v842.run(namelist=_exact_namelist(case, precision, tmp_path), input=native / "init.nc",
                 streams=native / "streams.ocean", out=tmp_path / "out")
    got = sio.read_output(tmp_path / "out" / "output.nc")
    want = sio.read_output(native / "output.nc")
    assert set(want) - set(got) == (NOT_WRITTEN_R8 if precision == "r8" else NOT_WRITTEN)
    assert set(got) <= set(want)
    assert got["xtime"] == want["xtime"]
    bad = _compare(got, want)
    assert not bad, bad


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_a_restart_continues_the_run_bitwise(tmp_path, precision):
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    _needs_trig(precision)
    native = FIXTURE / "varres" / precision
    namelist = _exact_namelist("varres", precision, tmp_path)
    run_v842.run(namelist=namelist, input=native / "init.nc", streams=native / "streams.ocean",
                 out=tmp_path / "a", n_steps=1)
    clock = run_v842.run(namelist=namelist, restart=tmp_path / "a" / "restart.npz",
                         streams=native / "streams.ocean", out=tmp_path / "b", n_steps=2)
    assert clock.time_stamp == "0001-01-01_00:15:00"
    got = sio.read_output(tmp_path / "b" / "output.nc")
    want = sio.read_output(native / "output.nc")
    # the continued run's records: on startup (the restart's time) and two steps
    assert got["xtime"] == want["xtime"][1:]
    tail = {k: (v[1:] if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == 4 else v) for k, v in want.items()
            if k not in ("xtime",)}
    bad = _compare(got, tail)
    assert not bad, bad


@requires_gpu
def test_the_reader_in_file_order_is_caught(tmp_path, monkeypatch):
    """MPAS's local order matters: in file order the surface-layer velocity differs."""
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    native = FIXTURE / "channel" / "r4"
    monkeypatch.setattr(sio, "local_order", lambda n_cells, n_edges_on_cell, on_cell, n, what: np.arange(n))
    run_v842.run(namelist=_exact_namelist("channel", "r4", tmp_path), input=native / "init.nc",
                 streams=native / "streams.ocean", out=tmp_path / "out")
    bad = _compare(sio.read_output(tmp_path / "out" / "output.nc"), sio.read_output(native / "output.nc"))
    assert "normalVelocitySurfaceLayer" in bad


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_the_input_stream_round_trips(tmp_path, precision):
    """Read, written back as the input stream, read again: the same words, and the
    mesh fields' words as MPAS wrote them."""
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    native = FIXTURE / "varres" / precision
    config = sio.read_namelist(native / "namelist.ocean")
    host, _ = sio.read_input(native / "init.nc", config=config, precision=precision)
    members = [(m["kind"], m["name"]) for m in sio.registry()["streams"]["input@forward"]["members"]]
    pools = sio.device_pools(host)
    sio.write_output(tmp_path / "again.nc", pools=pools, members=members, config=config)
    again, _ = sio.read_input(tmp_path / "again.nc", config=config, precision=precision)
    for pool, fields in host.items():
        for name, value in fields.items():
            if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
                assert word_mismatches(again[pool][name], value) == 0, (pool, name)
    written = sio.read_output(tmp_path / "again.nc")
    mpas = sio.read_output(native / "init.nc")
    mesh = [n for n in sio.stream_members("mesh") if n in written and n in mpas]
    assert len(mesh) > 40
    bad = {n: word_mismatches(np.asarray(written[n]).astype(mpas[n].dtype), mpas[n]) for n in mesh}
    assert not {k: v for k, v in bad.items() if v}, bad


def test_namelist_options_outside_the_port_are_refused(tmp_path):
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    base = (FIXTURE / "channel" / "r8" / "namelist.ocean").read_text(encoding="utf-8")
    assert sio.read_namelist(FIXTURE / "channel" / "r8" / "namelist.ocean")["config_dt"] == "00:05:00"
    for knob, value in (("config_ocean_run_mode", "'init'"), ("config_AM_globalStats_enable", ".true."),
                        ("config_use_activeTracers_surface_restoring", ".true."), ("config_no_such_option", "1")):
        path = tmp_path / f"{knob}.ocean"
        text, n = re.subn(rf"^(\s*{knob}\s*=).*$", rf"\g<1> {value}", base, flags=re.M)
        if not n:
            text = base + f"&woof_extra\n    {knob} = {value}\n/\n"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigurationRefusal) as refusal:
            sio.read_namelist(path)
        assert knob in refusal.value.knob
    # an option in another record's group: MPAS's namelist read stops on it
    path = tmp_path / "record.ocean"
    path.write_text(base + "&woof_extra\n    config_dt = '00:05:00'\n/\n", encoding="utf-8")
    with pytest.raises(ConfigurationRefusal, match="time_integration"):
        sio.read_namelist(path)


def test_runs_the_port_cannot_start_are_refused(tmp_path):
    from woof.hex.mpas_ocean import run_v842
    native = FIXTURE / "channel" / "r4"
    base = (native / "namelist.ocean").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="not both"):
        run_v842.run(namelist=native / "namelist.ocean", input=native / "init.nc", restart=tmp_path / "r.npz",
                     out=tmp_path / "out")
    for knob, value in (("config_do_restart", ".true."), ("config_start_time", "'file'")):
        path = tmp_path / f"{knob}.ocean"
        path.write_text(re.sub(rf"^(\s*{knob}\s*=).*$", rf"\g<1> {value}", base, flags=re.M), encoding="utf-8")
        with pytest.raises(ConfigurationRefusal) as refusal:
            run_v842.run(namelist=path, input=native / "init.nc", out=tmp_path / "out")
        assert refusal.value.knob == knob


def test_intervals_and_nested_structs_are_read_as_mpas_reads_them():
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    assert run_v842._interval("0000-00-01_00:00:00", "k") == 86400
    assert run_v842._interval("0000-00-00_00:05:00", "k") == 300
    assert run_v842._interval("01:00:00", "k") == 3600 and run_v842._interval("none", "k") is None
    for text in ("0000-01-00_00:00:00", "0001-00-00_00:00:00"):
        with pytest.raises(ConfigurationRefusal):
            run_v842._interval(text, "k")
    # a var_struct member brings the structs nested in it (forcing's tracer-group structs)
    fields = sio.registry()["fields"]
    nested = [n for n, e in fields.items() if e["struct"].startswith("forcing/") and "array" not in e
              and "constituents" not in e and e["type"] != "text"]
    assert nested
    pools = {"forcing": {n: np.zeros(1) for n in nested}}
    assert set(sio.output_fields([("var_struct", "forcing")], pools)) == set(nested)


def test_streams_with_time_stamped_output_are_refused(tmp_path):
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    text = (FIXTURE / "channel" / "r8" / "streams.ocean").read_text(encoding="utf-8")
    path = tmp_path / "streams.ocean"
    path.write_text(text.replace('filename_template="output.nc"', 'filename_template="output.$Y.nc"'),
                    encoding="utf-8")
    with pytest.raises(ConfigurationRefusal):
        sio.read_streams(path)
    assert sio.read_streams(FIXTURE / "channel" / "r8" / "streams.ocean")["output"]["interval"] == "00:05:00"


@requires_gpu
def test_the_cli_door(tmp_path):
    native = FIXTURE / "channel" / "r4"
    out = tmp_path / "out"
    proc = subprocess.run([sys.executable, "-m", "woof.hex.cli", "ocean", "run", "--namelist",
                           str(_exact_namelist("channel", "r4", tmp_path)), "--input", str(native / "init.nc"),
                           "--streams", str(native / "streams.ocean"), "--out", str(out), "--steps", "1"],
                          capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode == 0, proc.stderr
    assert '"clock": "0001-01-01_00:05:00"' in proc.stdout
    assert (out / "output.nc").exists() and (out / "restart.npz").exists()
    proc = subprocess.run([sys.executable, "-m", "woof.hex.cli", "ocean", "run", "--namelist",
                           str(native / "namelist.ocean"), "--input", str(native / "init.nc"), "--restart",
                           str(out / "restart.npz"), "--out", str(tmp_path / "x")],
                          capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert proc.returncode != 0 and "not both" in proc.stderr
