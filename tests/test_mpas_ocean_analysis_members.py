"""``woof hex ocean run``'s analysis members, word for word against v8.4.2's ocean_model.

The reference is MPAS-Model v8.4.2's own ``ocean_model`` (the native builds of
``tools/mpas_ocean_native/build.sh``, gfortran -O0 -ffp-contract=off at RKIND
4 and 8). Its forward mode ran three 5-minute steps on the stream fixture's
init files with the members enabled and wrote each member's output stream
and text files (``tools/mpas_ocean_native/make_am_fixture.py``; the fixture is
committed in tests/data/oracles/mpas_ocean_native_am, PROVENANCE.md). Groups
and cases:

- ``global_stats/channel``: computed and written on startup and every step;
- ``global_stats/varres``: the variable-resolution mesh (five- to
  seven-sided cells), computed on startup and every 10 minutes, written
  every 5 minutes but not on startup;
- ``global_stats/channel_filter_frazil``: the filtered thickness's and the
  frazil formation's fields read;
- ``weighted_averages/{channel,varres,channel_budgets}``:
  surfaceAreaWeightedAverages and layerVolumeWeightedAverage as globalStats's
  cases (the regions' masks, empty regions' HUGE and 1e20 extrema), the
  first two with the active-tracer budgets off (their rows 0), the last with
  them read. The planar meshes reach regions 2 and 7 only, so every region's
  bounds are also checked on synthetic cells against compute_mask;
- ``mixed_layer_depths/{channel,channel_sensitive,varres_quadratic,channel_cubic,channel_unreached}``:
  mixedLayerDepths' four depths at the default thresholds, at small ones
  (each depth interpolated, linear, quadratic and cubic) and at ones no
  column reaches (every fallback: the deepest level, the largest gradient,
  v8.4.2's density-gradient level-index column).
- ``time_series_stats/{channel_avg,channel_min,channel_max,channel_sum,channel_sos,varres_windows,channel_truncated}``:
  timeSeriesStatsCustom over six steps, each operation, one buffer reset
  every 10 minutes (avg computed and written on startup), two buffers with
  a start alarm and windows shorter than their repeats computed every 10
  minutes on the variable-resolution mesh, and a duration longer than its
  repeat (v8.4.2's truncation of the repeat interval). The windows are run
  through literal emulations of MPAS's clock alarms.
- ``transect_transport/{channel,varres,channel_skipped}``:
  transectTransport's per-level and total transport through one transect of
  edges (its masks, signs and group read from the fixture's
  ``transects.nc`` input stream; the group ``''``, as v8.4.2 cannot read
  the group names), computed every step, every 10 minutes on the
  variable-resolution mesh, and with every mask 0 (skipped, its sums 0).
  Correct mode's many transects and named groups are checked against the
  same words, each transect in its own row.

At RKIND 8 the forward mode's ``mpas_initialize_deriv_two`` calls glibc's
binary64 ``sin`` and ``cos``: the word-exact gate runs in exact mode with
``WOOF_GLIBC239_LIBM64=1`` (skipped without it).

THE BREAKAGES THESE PREVENT
---------------------------
1. A reduction in another order than MPAS's block-local loops (a tree sum,
   an atomic): the sums and averages lose words.
2. gfortran's MINVAL/MAXVAL and MIN/MAX semantics lost (an empty column's
   HUGE, the 1e34 seeds): the column-sum extrema and the minima differ.
3. A schedule that drifts from ocn_analysis_compute/write: the startup
   compute and write, the compute interval apart from the output interval
   (the varres case's stale 15-minute record).
4. The text files' ES24.14 edits or rows drifting from gfortran's.
5. An analysis member the port does not carry run anyway: refused by name.
6. timeSeriesStats' buffers started from anything but the bootstrap copy,
   its alarms read on another step than MPAS's (the flags lag the alarms
   one compute), or its fields named otherwise than modify_stream names
   them (a var_array's constituents per buffer).
7. transectTransport's masks read in the file's global edge order instead
   of the block-local one (the per-level sums add in another order), a term
   multiplied in another order, or a transect's sums in another row.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.hex.errors import ConfigurationRefusal
from woof.verify.mpas_ocean_stream import word_mismatches

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native_am"
STREAM_FIXTURE = ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native"
BOTH = ("r4", "r8")
#: group -> case -> (mesh, member output files, text files, records)
STATS_TEXT = tuple(f"stats_{n}.txt" for n in ("avg", "colmax", "colmin", "max", "min", "readme", "rms", "sum",
                                                  "time"))
WEIGHTED = ("layerVolumeWeightedAverage.nc", "surfaceAreaWeightedAverages.nc")
GROUPS = {
    "global_stats": {
        "channel": ("channel", ("globalStats.nc",), STATS_TEXT, 4),
        "varres": ("varres", ("globalStats.nc",), STATS_TEXT, 3),
        "channel_filter_frazil": ("channel", ("globalStats.nc",), STATS_TEXT, 4),
    },
    "weighted_averages": {
        "channel": ("channel", WEIGHTED, (), 4),
        "varres": ("varres", WEIGHTED, (), 3),
        "channel_budgets": ("channel", WEIGHTED, (), 4),
    },
    "mixed_layer_depths": {
        "channel": ("channel", ("mixedLayerDepths.nc",), (), 4),
        "channel_sensitive": ("channel", ("mixedLayerDepths.nc",), (), 4),
        "varres_quadratic": ("varres", ("mixedLayerDepths.nc",), (), 3),
        "channel_cubic": ("channel", ("mixedLayerDepths.nc",), (), 4),
        "channel_unreached": ("channel", ("mixedLayerDepths.nc",), (), 4),
    },
    "time_series_stats": {
        "channel_avg": ("channel", ("timeSeriesStatsCustom.nc",), (), 7),
        "channel_min": ("channel", ("timeSeriesStatsCustom.nc",), (), 6),
        "channel_max": ("channel", ("timeSeriesStatsCustom.nc",), (), 6),
        "channel_sum": ("channel", ("timeSeriesStatsCustom.nc",), (), 6),
        "channel_sos": ("channel", ("timeSeriesStatsCustom.nc",), (), 6),
        "varres_windows": ("varres", ("timeSeriesStatsCustom.nc",), (), 6),
        "channel_truncated": ("channel", ("timeSeriesStatsCustom.nc",), (), 6),
    },
    "transect_transport": {
        "channel": ("channel", ("transectTransport.nc",), (), 4),
        "varres": ("varres", ("transectTransport.nc",), (), 3),
        "channel_skipped": ("channel", ("transectTransport.nc",), (), 4),
    },
}
#: the input files a group's cases read, kept beside their streams
INPUTS = {"transect_transport": ("transects.nc",)}
CASES = [(g, c) for g, cases in GROUPS.items() for c in cases]


def _exact_namelist(native: Path, tmp_path: Path, extra: str = "") -> Path:
    text = (native / "namelist.ocean").read_text(encoding="utf-8")
    path = tmp_path / "namelist.ocean"
    path.write_text(text + extra + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
    return path


def _needs_trig(precision: str) -> None:
    from woof.hex.mpas_ice import rkind
    if precision == "r8" and not rkind.trig64():
        pytest.skip("RKIND 8 deriv_two: exact mode needs WOOF_GLIBC239_LIBM64=1")


def _run(group: str, case: str, precision: str, tmp_path: Path, extra: str = "", **kwargs):
    from woof.hex.mpas_ocean import run_v842
    mesh = GROUPS[group][case][0]
    native = FIXTURE / group / case / precision
    return run_v842.run(namelist=_exact_namelist(native, tmp_path, extra), input=STREAM_FIXTURE / mesh / precision /
                        "init.nc", streams=native / "streams.ocean", out=tmp_path / "out", **kwargs)


def test_fixture_is_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (FIXTURE / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    files = {str(p.relative_to(FIXTURE)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(FIXTURE.glob("*/*/*/*"))}
    inits = {k: v for k, v in recorded.items() if k.startswith("../")}
    assert {k: v for k, v in recorded.items() if not k.startswith("../")} == files
    assert set(files) == {f"{g}/{c}/{p}/{n}" for g, c in CASES for p in BOTH
                          for n in ("namelist.ocean", "streams.ocean", *GROUPS[g][c][1], *GROUPS[g][c][2],
                                    *INPUTS.get(g, ()))}
    # the init files each case ran on are the stream fixture's
    for name, digest in inits.items():
        assert hashlib.sha256((FIXTURE / name).resolve().read_bytes()).hexdigest() == digest, name
    assert {n.split("/")[2] for n in inits} == {GROUPS[g][c][0] for g, c in CASES}


def test_es_edits_as_gfortran():
    from woof.hex.mpas_ocean.analysis_v842 import es
    assert es(0.0) == "    0.00000000000000E+00"
    assert es(-1.0e34) == "   -1.00000000000000E+34"
    assert es(np.float32(0.1)) == "    1.00000001490116E-01"
    assert es(1.0e100) == "    1.00000000000000+100"
    assert es(float("nan")) == "                     NaN"
    assert es(float("inf")) == "                Infinity"


@requires_gpu
@pytest.mark.parametrize("group,case", CASES)
@pytest.mark.parametrize("precision", BOTH)
def test_the_members_run_word_for_word(tmp_path, group, case, precision):
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    _needs_trig(precision)
    _run(group, case, precision, tmp_path)
    native = FIXTURE / group / case / precision
    _, outputs, texts, records = GROUPS[group][case]
    for name in outputs:
        got, want = sio.read_output(tmp_path / "out" / name), sio.read_output(native / name)
        assert set(got) == set(want), set(got) ^ set(want)
        assert len(want["xtime"]) == records
        assert got["xtime"] == want["xtime"]
        bad = {}
        for field, words in want.items():
            if field == "xtime":
                continue
            if isinstance(words, list):      # text (timeSeriesStats' xtime_start and xtime_end)
                if got[field] != words:
                    bad[field] = (got[field], words)
                continue
            if got[field].dtype != words.dtype or word_mismatches(got[field], words):
                bad[field] = (got[field], words)
        assert not bad, sorted(bad)
    folder = tmp_path / "out" / "analysis_members"
    for name in texts:
        assert (folder / name).read_text(encoding="ascii") == (native / name).read_text(encoding="ascii"), name


def _settings(tmp_path: Path, settings: dict, streams: str | None = None) -> dict:
    """The channel r4 case with ``settings`` (namelist lines it holds) changed, for one step."""
    native = FIXTURE / "global_stats" / "channel" / "r4"
    text = (native / "namelist.ocean").read_text(encoding="utf-8")
    for name, value in settings.items():
        text, n = re.subn(rf"^(\s*{name}\s*=).*$", rf"\g<1> {value}", text, flags=re.M)
        assert n == 1, name
    path = tmp_path / "namelist.ocean"
    path.write_text(text + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
    kwargs = {"namelist": path, "input": STREAM_FIXTURE / "channel" / "r4" / "init.nc",
              "streams": native / "streams.ocean", "out": tmp_path / "out", "n_steps": 1}
    if streams is not None:
        (tmp_path / "streams.ocean").write_text(streams, encoding="utf-8")
        kwargs["streams"] = tmp_path / "streams.ocean"
    return kwargs


def test_a_member_not_ported_is_refused(tmp_path):
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    path = tmp_path / "namelist.ocean"
    path.write_text("&AM_okuboWeiss\n    config_AM_okuboWeiss_enable = .true.\n/\n", encoding="utf-8")
    with pytest.raises(ConfigurationRefusal, match="config_AM_okuboWeiss_enable"):
        sio.read_namelist(path)
    path.write_text("&AM_globalStats\n    config_AM_globalStats_enable = .true.\n/\n", encoding="utf-8")
    assert sio.read_namelist(path)["config_AM_globalStats_enable"] is True
    assert "globalStatsAMPKG" in sio.active_packages(sio.read_namelist(path))


@requires_gpu
def test_what_v842_stops_on_is_refused(tmp_path):
    from woof.hex.mpas_ocean import run_v842
    with pytest.raises(ConfigurationRefusal, match="config_AM_globalStats_output_stream"):
        run_v842.run(**_settings(tmp_path, {"config_AM_globalStats_output_stream": "'missing'"}))
    with pytest.raises(ConfigurationRefusal, match="config_AM_globalStats_compute_interval"):
        run_v842.run(**_settings(tmp_path, {"config_AM_globalStats_output_stream": "'none'"}))
    template = (FIXTURE / "global_stats" / "channel" / "r4" / "streams.ocean").read_text(encoding="utf-8")
    with pytest.raises(ConfigurationRefusal, match="filename_template"):
        run_v842.run(**_settings(tmp_path, {}, template.replace("globalStats.nc", "globalStats.$Y.nc")))
    with pytest.raises(ConfigurationRefusal, match="filename_template"):
        run_v842.run(**_settings(tmp_path, {}, template.replace('filename_template="globalStats.nc" ', "")))


@requires_gpu
def test_what_the_port_does_not_carry_is_refused_at_set_up(tmp_path):
    from woof.hex.mpas_ocean import run_v842
    knob = "config_AM_globalStats_compute_interval"
    for value, match in (("'none'", knob), ("'00:07:00'", knob)):
        with pytest.raises(ConfigurationRefusal, match=match):
            run_v842.run(**_settings(tmp_path, {knob: value}))
    with pytest.raises(ConfigurationRefusal, match="config_AM_globalStats_output_stream"):
        run_v842.run(**_settings(tmp_path, {"config_AM_globalStats_output_stream": "'output'"}))
    template = (FIXTURE / "global_stats" / "channel" / "r4" / "streams.ocean").read_text(encoding="utf-8")
    with pytest.raises(ConfigurationRefusal, match="output_interval"):
        run_v842.run(**_settings(tmp_path, {}, template.replace('output_interval="00:05:00" >',
                                                                'output_interval="00:07:00" >')))
    # a bad correction value is refused before the first step, with no startup compute
    kwargs = _settings(tmp_path, {"config_AM_globalStats_compute_on_startup": ".false."})
    text = kwargs["namelist"].read_text(encoding="utf-8")
    kwargs["namelist"].write_text(text.replace("&woof\n", "&woof\n    woof_global_stats_land_ice_area = 'nan'\n"),
                                  encoding="utf-8")
    with pytest.raises(ConfigurationRefusal, match="woof_global_stats_land_ice_area"):
        run_v842.run(**kwargs)
    assert not (tmp_path / "out" / "restart.npz").exists()
    # two members writing one stream
    native = FIXTURE / "weighted_averages" / "channel" / "r4"
    text = (native / "namelist.ocean").read_text(encoding="utf-8")
    text, n = re.subn(r"^(\s*config_AM_layerVolumeWeightedAverage_output_stream\s*=).*$",
                      r"\g<1> 'surfaceAreaWeightedAveragesOutput'", text, flags=re.M)
    assert n == 1
    (tmp_path / "shared.ocean").write_text(text + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
    with pytest.raises(ConfigurationRefusal, match="config_AM_layerVolumeWeightedAverage_output_stream"):
        run_v842.run(namelist=tmp_path / "shared.ocean", input=STREAM_FIXTURE / "channel" / "r4" / "init.nc",
                     streams=native / "streams.ocean", out=tmp_path / "shared", n_steps=1)


@requires_gpu
def test_a_restart_appends_to_the_members_files(tmp_path):
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    kwargs = _settings(tmp_path, {})
    run_v842.run(**kwargs)
    run_v842.run(**{**kwargs, "input": None, "restart": tmp_path / "out" / "restart.npz"})
    got = sio.read_output(tmp_path / "out" / "globalStats.nc")
    want = sio.read_output(FIXTURE / "global_stats" / "channel" / "r4" / "globalStats.nc")
    # the first leg (0, 5 min), then the restart's startup (5 min again) and its step (10 min)
    assert got["xtime"] == [want["xtime"][i] for i in (0, 1, 1, 2)]
    assert word_mismatches(got["layerThicknessSum"], want["layerThicknessSum"][[0, 1, 1, 2]]) == 0


@requires_gpu
def test_a_member_without_a_stream_computes_on_its_own_alarm(tmp_path):
    """compute every step, no stream: the text files still get a row per compute."""
    from woof.hex.mpas_ocean import run_v842
    run_v842.run(**_settings(tmp_path, {"config_AM_globalStats_output_stream": "'none'",
                                        "config_AM_globalStats_compute_interval": "'dt'"}))
    folder = tmp_path / "out" / "analysis_members"
    want = (FIXTURE / "global_stats" / "channel" / "r4" / "stats_sum.txt").read_text(encoding="ascii").splitlines()
    assert (folder / "stats_sum.txt").read_text(encoding="ascii").splitlines() == want[:2]
    assert not (tmp_path / "out" / "globalStats.nc").exists()


@requires_gpu
@pytest.mark.parametrize("value", ("v842", "zero"))
def test_the_land_ice_averages_over_no_floating_ice(value):
    """``woof_global_stats_land_ice_area``: the land-ice fluxes on and no
    floating ice. 'v842' writes v8.4.2's 0/0; 'zero' writes 0. The other
    words do not move."""
    import cupy as cp
    from woof.hex.mpas_ocean import analysis_v842 as am
    real = np.float32
    n_cells = 3
    pools = {
        "mesh": {"nVertLevels": 1, "nCells": n_cells, "nEdges": 1, "nVertices": 1,
                 "areaCell": cp.asarray(np.array([1, 2, 3, 0], real)), "areaTriangle": cp.ones(2, real),
                 "dcEdge": cp.ones(2, real), "dvEdge": cp.ones(2, real),
                 "maxLevelCell": cp.ones(n_cells + 1, np.int32), "maxLevelEdgeTop": cp.ones(2, np.int32),
                 "maxLevelVertexBot": cp.ones(2, np.int32)},
        "state": {k: cp.ones(n, real) for k, n in (("layerThickness", 4), ("layerThickness@2", 4),
                                                   ("normalVelocity", 2))},
        "diagnostics": {k: cp.ones(n, real) for k, n in (
            ("layerThicknessEdge", 2), ("tangentialVelocity", 2), ("relativeVorticity", 2),
            ("kineticEnergyCell", 4), ("normalizedRelativeVorticityEdge", 2),
            ("normalizedPlanetaryVorticityEdge", 2), ("pressure", 4), ("montgomeryPotential", 4),
            ("vertVelocityTop", 8), ("vertAleTransportTop", 8))},
        "tracers": {"activeTracers": cp.ones((4, 1, 2), real)},
        "forcing": {"activeTracersSurfaceFlux": cp.ones((4, 2), real), "landIceFreshwaterFlux": cp.ones(4, real),
                    "accumulatedLandIceMass": cp.ones(4, real), "accumulatedLandIceHeat": cp.ones(4, real),
                    "landIceMask": cp.zeros(4, np.int32)},
    }
    pools["globalStatsAM"] = am._member_pool("globalStatsAM", "r4", 1)
    configs = {"config_land_ice_flux_mode": "standalone", "config_density0": 1026.0,
               am.LAND_ICE_AREA_KEY: value}
    am.compute_global_stats(pools=pools, configs=configs, dt=300)
    stats = pools["globalStatsAM"]
    avg = cp.asnumpy(stats["avgGlobalStats"])
    i = [n for n, _, _ in am._variables(pools, configs)].index("landIceFreshwaterFlux")
    assert float(cp.asnumpy(stats["landIceFloatingAreaSum"])) == 0.0
    assert float(cp.asnumpy(stats["sumGlobalStats"])[i]) == 0.0
    if value == "v842":
        assert np.isnan(avg[i]) and np.isnan(cp.asnumpy(stats["rmsGlobalStats"])[i])
    else:
        assert avg[i] == 0.0 and cp.asnumpy(stats["rmsGlobalStats"])[i] == 0.0
    assert avg[0] == 1.0 and not np.isnan(np.delete(avg, range(i, i + 4))).any()


@requires_gpu
def test_the_volume_maxima_correction():
    """``woof_layer_volume_max``: 'max' (correct mode) writes the volume maxima
    as the maximum of the layer maxima; v8.4.2 writes the maximum of the layer
    minima. Every other word is v8.4.2's."""
    import tempfile
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    native = FIXTURE / "weighted_averages" / "channel" / "r4"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "namelist.ocean").write_text((native / "namelist.ocean").read_text(encoding="utf-8")
                                            + "&woof\n    config_physics_mode = 'exact'\n"
                                            "    woof_layer_volume_max = 'max'\n/\n", encoding="utf-8")
        run_v842.run(namelist=tmp / "namelist.ocean", input=STREAM_FIXTURE / "channel" / "r4" / "init.nc",
                     streams=native / "streams.ocean", out=tmp / "out")
        got = sio.read_output(tmp / "out" / "layerVolumeWeightedAverage.nc")
    want = sio.read_output(native / "layerVolumeWeightedAverage.nc")
    moved = {k for k in want if k != "xtime" and word_mismatches(got[k], want[k])}
    assert moved and all(k.startswith("maxVolume") for k in moved), sorted(moved)
    for k in (k for k in got if k.startswith("maxVolume")):
        layer = got["maxLayer" + k[len("maxVolume"):]]
        assert word_mismatches(got[k], layer.max(axis=-1)) == 0, k


#: compute_mask's regions as v8.4.2 writes them: (lat max, lat min, lon min, lon max) in degrees, None untested
REGIONS = ((None, 60.0, None, None), (15.0, -15.0, None, None), (-50.0, None, None, None),
           (5.0, -5.0, 210.0, 270.0), (5.0, -5.0, 160.0, 210.0), (5.0, -5.0, 190.0, 240.0),
           (None, None, None, None))


@requires_gpu
@pytest.mark.parametrize("precision", BOTH)
def test_the_region_masks_on_every_bound(precision):
    """compute_mask on cells at, and one word either side of, every region's
    bounds (the fixture's planar meshes reach regions 2 and 7 only): each
    region's count, area sum, minimum and maximum against compute_mask
    transcribed (strict comparisons, bounds real(v)*dtr at RKIND)."""
    import cupy as cp
    from woof.hex.mpas_ocean import analysis_v842 as am
    real = np.float32 if precision == "r4" else np.float64
    dtr = real(real(4.0) * real(np.pi / 4)) / real(180.0)
    lat_marks = sorted({v for r in REGIONS for v in r[:2] if v is not None} | {0.0, 89.0, -89.0})
    lon_marks = sorted({v for r in REGIONS for v in r[2:] if v is not None} | {0.0, 359.0})

    def near(v):
        at = real(real(v) * dtr)
        return np.nextafter(at, real(-np.inf)), at, np.nextafter(at, real(np.inf))

    lats = [x for v in lat_marks for x in near(v)]
    lons = [x for v in lon_marks for x in near(v)]
    lat, lon = (np.array(a, real) for a in zip(*[(a, b) for a in lats for b in lons]))
    n = lat.size
    value = np.arange(n, dtype=real)[::-1] - real(n // 2)
    area = real(1.0) + np.arange(n, dtype=real) % real(7)
    pools = {"mesh": {"nCells": n, "latCell": cp.asarray(np.append(lat, real(0))),
                      "lonCell": cp.asarray(np.append(lon, real(0))),
                      "maxLevelCell": cp.ones(n + 1, np.int32)},
             "state": {"layerThickness": cp.ones((n + 1, 1), real)}}
    work = np.zeros((1, 3, n), real)
    work[0, 1], work[0, 2] = area, value
    sums, lows, highs = (cp.asnumpy(a) for a in am._region_stats(pools, cp.asarray(work), 3, 1, False))
    huge = np.finfo(real).max
    for r, (lat_hi, lat_lo, lon_lo, lon_hi) in enumerate(REGIONS):
        mask = np.ones(n, bool)
        for bound, cells, outside in ((lat_hi, lat, np.greater), (lat_lo, lat, np.less),
                                      (lon_lo, lon, np.less), (lon_hi, lon, np.greater)):
            if bound is not None:
                mask &= ~outside(cells, real(real(bound) * dtr))
        assert 0 < mask.sum() < n or r == 6, r
        assert sums[r, 0, 0] == mask.sum(), r
        assert sums[r, 0, 1] == sum(area[mask].tolist(), real(0)), r
        assert lows[r, 0, 2] == (value[mask].min() if mask.any() else huge), r
        assert highs[r, 0, 2] == (value[mask].max() if mask.any() else -huge), r


@requires_gpu
@pytest.mark.parametrize("fallback", ["v842", "gradient"])
def test_the_density_gradient_fallback(fallback):
    """A column whose density gradient never reaches the threshold: v8.4.2
    takes zTop at maxloc of its level-index column (the deepest level it
    filled, maxLevelCell - 1); 'gradient' (correct mode) at the largest
    smoothed gradient, as the temperature path does."""
    import cupy as cp
    from woof.hex.mpas_ocean import analysis_v842 as am
    real, n, nl, mlc = np.float64, 1, 8, 7
    rho = np.array([1000.0, 1000.5, 1003.0, 1003.2, 1003.3, 1003.35, 1003.4, 1003.4])
    p = np.arange(1, nl + 1) * 1.0e5
    z_top = -np.arange(nl) * 10.0
    grad = np.zeros(nl)
    for k in range(2, mlc):
        grad[k - 1] = abs(rho[k - 2] - rho[k - 1]) / abs(p[k - 2] - p[k - 1])
    for k in range(2, mlc):
        grad[k - 1] = (grad[k - 2] + grad[k - 1] + grad[k]) / 3
    levels = {"gradient": int(np.argmax(grad)), "v842": mlc - 2}
    assert levels["gradient"] != levels["v842"]  # the two fallbacks differ here
    level = levels[fallback]

    def column(a):
        return cp.asarray(np.vstack([a, np.zeros(nl)]).astype(real))

    pools = {"mesh": {"nCells": n, "nVertLevels": nl, "maxLevelCell": cp.asarray(np.array([mlc, 0], np.int32))},
             "diagnostics": {"potentialDensity": column(rho), "pressure": column(p), "zMid": column(z_top - 5.0),
                             "zTop": column(z_top)},
             "tracers": {"activeTracers": cp.asarray(np.zeros((n + 1, nl, 2), real))},
             "mixedLayerDepthsAM": {k: cp.zeros(n + 1, real) for k in ("tThreshMLD", "dThreshMLD", "tGradMLD",
                                                                        "dGradMLD")}}
    config = {f"config_AM_mixedLayerDepths_{k}": v for k, v in (
        ("Tthreshold", False), ("Dthreshold", False), ("Tgradient", False), ("Dgradient", True),
        ("crit_temp_threshold", 0.2), ("crit_dens_threshold", 0.03), ("temp_gradient_threshold", 5e-7),
        ("den_gradient_threshold", 1.0), ("reference_pressure", 1.0e5), ("interp_method", 1))}
    am.compute_mixed_layer_depths(pools=pools, config=config, configs={am.MLD_FALLBACK_KEY: fallback})
    assert cp.asnumpy(pools["mixedLayerDepthsAM"]["dGradMLD"])[0] == abs(z_top[level])
    assert not cp.asnumpy(pools["mixedLayerDepthsAM"]["tGradMLD"]).any()  # off: left alone
    # a cell with no level is refused (v8.4.2 reads zMid(0, iCell))
    pools["mesh"]["maxLevelCell"][0] = 0
    with pytest.raises(ConfigurationRefusal, match="maxLevelCell"):
        am.compute_mixed_layer_depths(pools=pools, config=config, configs={am.MLD_FALLBACK_KEY: fallback})


_QUAD_RHO = np.array([1000.0, 1000.01, 1000.02, 1000.03, 1000.2, 1000.5, 1001.0, 1001.5])
_QUAD_P = np.arange(1, 9) * 1.0e5
_QUAD_Z_MID = -5.0 - np.arange(8) * 10.0
_QUAD_REF_PRESS, _QUAD_THRESH = 1.4e5, 0.03


def _quadratic_mld(endpoints: str) -> float:
    """dThreshMLD of the _QUAD_ column at interp_method = 2 (host float64).
    The quadratic with zero slope at x0 is y0 + (y1 - y0) t**2, t = (x - x0)
    / (x1 - x0) ('endpoints'); v8.4.2's reversed right-hand side gives
    y1 + (y0 - y1) t**2, y1 at x0 and y0 at x1."""
    def curve(y0, y1, x0, x1, x):
        t = (x - x0) / (x1 - x0)
        return y0 + (y1 - y0) * t * t if endpoints == "endpoints" else y1 + (y0 - y1) * t * t

    rho, z_mid = _QUAD_RHO, _QUAD_Z_MID
    ref = curve(rho[0], rho[1], _QUAD_P[0], _QUAD_P[1], _QUAD_REF_PRESS)
    k = next(k for k in range(1, len(rho)) if abs(rho[k] - ref) >= _QUAD_THRESH)
    mld = curve(z_mid[k - 1], z_mid[k], abs(rho[k - 1] - ref), abs(rho[k] - ref), _QUAD_THRESH)
    return abs(min(max(mld, z_mid[k]), z_mid[k - 1]))


@requires_gpu
@pytest.mark.parametrize("endpoints", ["v842", "endpoints"])
def test_the_quadratic_endpoints(endpoints):
    """interp_method = 2 on a density column through the threshold path
    matches its curve's closed form (_quadratic_mld), and the two differ."""
    import cupy as cp
    from woof.hex.mpas_ocean import analysis_v842 as am
    real, n, nl = np.float64, 1, len(_QUAD_RHO)

    def column(a):
        return cp.asarray(np.vstack([a, np.zeros(nl)]).astype(real))

    pools = {"mesh": {"nCells": n, "nVertLevels": nl, "maxLevelCell": cp.asarray(np.array([nl, 0], np.int32))},
             "diagnostics": {"potentialDensity": column(_QUAD_RHO), "pressure": column(_QUAD_P),
                             "zMid": column(_QUAD_Z_MID), "zTop": column(_QUAD_Z_MID + 5.0)},
             "tracers": {"activeTracers": cp.asarray(np.zeros((n + 1, nl, 2), real))},
             "mixedLayerDepthsAM": {k: cp.zeros(n + 1, real) for k in ("tThreshMLD", "dThreshMLD", "tGradMLD",
                                                                        "dGradMLD")}}
    config = {f"config_AM_mixedLayerDepths_{k}": v for k, v in (
        ("Tthreshold", False), ("Dthreshold", True), ("Tgradient", False), ("Dgradient", False),
        ("crit_temp_threshold", 0.2), ("crit_dens_threshold", _QUAD_THRESH), ("temp_gradient_threshold", 5e-7),
        ("den_gradient_threshold", 1.0), ("reference_pressure", _QUAD_REF_PRESS), ("interp_method", 2))}
    am.compute_mixed_layer_depths(pools=pools, config=config, configs={am.MLD_QUADRATIC_KEY: endpoints})
    got = cp.asnumpy(pools["mixedLayerDepthsAM"]["dThreshMLD"])[0]
    assert got == pytest.approx(_quadratic_mld(endpoints), rel=1e-12)
    assert not np.isclose(_quadratic_mld("v842"), _quadratic_mld("endpoints"))  # the case tells them apart


@requires_gpu
@pytest.mark.parametrize("case,mesh,correction,moves", [
    ("channel_unreached", "channel", "woof_mld_density_gradient_fallback = 'gradient'", {"dGradMLD"}),
    ("varres_quadratic", "varres", "woof_mld_quadratic_endpoints = 'endpoints'",
     {"tThreshMLD", "dThreshMLD", "tGradMLD", "dGradMLD"}),
])
def test_the_mld_corrections_in_a_run(tmp_path, case, mesh, correction, moves):
    """A fixture case in exact mode with one MLD correction named: only the
    depths it governs move from v8.4.2's words (the unreached density
    gradient; every depth the quadratic interpolates)."""
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    native = FIXTURE / "mixed_layer_depths" / case / "r4"
    (tmp_path / "namelist.ocean").write_text(
        (native / "namelist.ocean").read_text(encoding="utf-8") + "&woof\n    config_physics_mode = 'exact'\n"
        f"    {correction}\n/\n", encoding="utf-8")
    run_v842.run(namelist=tmp_path / "namelist.ocean", input=STREAM_FIXTURE / mesh / "r4" / "init.nc",
                 streams=native / "streams.ocean", out=tmp_path / "out")
    got = sio.read_output(tmp_path / "out" / "mixedLayerDepths.nc")
    want = sio.read_output(native / "mixedLayerDepths.nc")
    moved = {k for k in want if k != "xtime" and word_mismatches(got[k], want[k])}
    assert moved and moved <= moves, moved


@requires_gpu
def test_mixed_layer_depths_refusals(tmp_path):
    from woof.hex.mpas_ocean import run_v842
    native = FIXTURE / "mixed_layer_depths" / "channel" / "r4"
    base = (native / "namelist.ocean").read_text(encoding="utf-8")
    bad_interp, n = re.subn(r"^(\s*config_AM_mixedLayerDepths_interp_method\s*=).*$", r"\g<1> 4", base, flags=re.M)
    assert n == 1
    for text, extra, knob in ((bad_interp, "", "config_AM_mixedLayerDepths_interp_method"),
                              (base, "    woof_mld_density_gradient_fallback = 'deepest'\n",
                               "woof_mld_density_gradient_fallback"),
                              (base, "    woof_mld_quadratic_endpoints = 'swapped'\n",
                               "woof_mld_quadratic_endpoints")):
        path = tmp_path / f"{knob}.ocean"
        path.write_text(text + "&woof\n    config_physics_mode = 'exact'\n" + extra + "/\n", encoding="utf-8")
        with pytest.raises(ConfigurationRefusal, match=knob):
            run_v842.run(namelist=path, input=STREAM_FIXTURE / "channel" / "r4" / "init.nc",
                         streams=native / "streams.ocean", out=tmp_path / knob, n_steps=1)


# ---------------------------------------------------------------- timeSeriesStats

TSS_FILE = "timeSeriesStatsCustom.nc"


def _tss_run(tmp_path: Path, case: str, extra: str = "", precision: str = "r4", **kwargs):
    from woof.hex.mpas_ocean import run_v842
    mesh = GROUPS["time_series_stats"][case][0]
    native = FIXTURE / "time_series_stats" / case / precision
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "namelist.ocean"
    path.write_text((native / "namelist.ocean").read_text(encoding="utf-8") + "&woof\n    config_physics_mode = 'exact'\n"
                    + extra + "/\n", encoding="utf-8")
    run_v842.run(namelist=path, input=STREAM_FIXTURE / mesh / precision / "init.nc",
                 streams=kwargs.pop("streams", native / "streams.ocean"), out=tmp_path / "out", **kwargs)
    return sio_read(tmp_path / "out" / TSS_FILE), sio_read(native / TSS_FILE)


def sio_read(path: Path) -> dict:
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    return sio.read_output(path)


def _moved(got: dict, want: dict) -> set:
    return {k for k in want if (word_mismatches(got[k], want[k]) if isinstance(want[k], np.ndarray)
                                else got[k] != want[k])}


@requires_gpu
@pytest.mark.parametrize("case,correction,moves", [
    # the first window starts at its first sample: min, max, sum and sos drop the bootstrap copy
    ("channel_min", "woof_time_series_stats_first_window = 'reset'", None),
    ("channel_sum", "woof_time_series_stats_first_window = 'reset'", None),
    # a duration longer than its repeat: truncated to the repeat, so the window never pauses
    ("channel_truncated", "woof_time_series_stats_duration_truncation = 'duration'", None),
    # a window's first sample sets xtime_end
    ("channel_avg", "woof_time_series_stats_reset_xtime_end = 'end'", {"xtime_endCustom"}),
])
def test_the_time_series_stats_corrections_in_a_run(tmp_path, case, correction, moves):
    """A fixture case in exact mode with one correction named moves only what
    it governs from v8.4.2's words."""
    got, want = _tss_run(tmp_path, case, f"    {correction}\n")
    moved = _moved(got, want)
    assert moved, correction
    if moves is not None:
        assert moved == moves, moved
    if "first_window" in correction:
        # the counters and start times stay; the buffers are the samples' own statistics (the first
        # sample now a reset, v8.4.2's xtime_end left blank on it unless woof_time_series_stats_reset_xtime_end)
        assert not moved & {"timeCustom_counter", "xtime_startCustom"}
        assert got["xtime_endCustom"][0] == ""
    if "duration" in correction:
        assert list(got["timeCustom_counter"]) == [1, 2, 3, 4, 1, 2]
        assert list(want["timeCustom_counter"]) == [1, 2, 3, 3, 1, 2]
    if "xtime_end" in correction:
        # v8.4.2's record at 15 minutes holds the previous window's end; corrected, its own first sample
        assert want["xtime_endCustom"][3] == "0001-01-01_00:10:00"
        assert got["xtime_endCustom"][3] == "0001-01-01_00:15:00"


@requires_gpu
def test_time_series_stats_in_correct_mode(tmp_path):
    """The two-buffer case (a start alarm, windows shorter than their repeats)
    with every correction on (the default mode): the windows (counters and
    xtime_start) are v8.4.2's, each first sample also sets xtime_end, and
    buffer 1 (open at the start) no longer holds the bootstrap copy, while
    buffer 2 (opened by its start alarm, a reset) keeps v8.4.2's words."""
    from woof.hex.mpas_ocean import run_v842
    native = FIXTURE / "time_series_stats" / "varres_windows" / "r4"
    (tmp_path / "namelist.ocean").write_text((native / "namelist.ocean").read_text(encoding="utf-8"),
                                             encoding="utf-8")
    run_v842.run(namelist=tmp_path / "namelist.ocean", input=STREAM_FIXTURE / "varres" / "r4" / "init.nc",
                 streams=native / "streams.ocean", out=tmp_path / "out")
    got, want = sio_read(tmp_path / "out" / TSS_FILE), sio_read(native / TSS_FILE)
    for b in ("1", "2"):
        assert list(got[f"timeCustom_counter_{b}"]) == list(want[f"timeCustom_counter_{b}"])
    assert got["xtime_startCustom_2"] == want["xtime_startCustom_2"]
    # buffer 1's first sample (at 10 minutes) now starts its window: xtime_start is that sample's start
    assert got["xtime_startCustom_1"][1] == "0001-01-01_00:05:00" != want["xtime_startCustom_1"][1]
    assert got["xtime_endCustom_1"][1] == "0001-01-01_00:10:00"
    assert got["xtime_endCustom_2"][3] == "0001-01-01_00:20:00" != want["xtime_endCustom_2"][3]
    moved = _moved(got, want)
    assert not {k for k in moved if k.startswith("timeCustom_avg_") and k.endswith("_2")
                or "_2_" in k}, moved


@requires_gpu
def test_the_first_window_correction_against_the_samples(tmp_path):
    """Corrected, a buffer's first record (one sample, at 5 minutes) is the
    sample itself for min, max and sum alike; v8.4.2's (the fixture's) min
    and sum also hold the bootstrap copy (the input's words, or 0 for a
    diagnostic the input does not hold)."""
    reset = "    woof_time_series_stats_first_window = 'reset'\n"
    runs = {op: _tss_run(tmp_path / op, f"channel_{op}", reset) for op in ("min", "max", "sum")}
    fields = [k[len("timeCustom_min_"):] for k in runs["min"][0] if k.startswith("timeCustom_min_")]
    assert fields
    for f in fields:
        sample = runs["sum"][0][f"timeCustom_sum_{f}"][0]
        for op in ("min", "max"):
            assert not word_mismatches(runs[op][0][f"timeCustom_{op}_{f}"][0], sample), (op, f)
    v842 = {op: runs[op][1] for op in runs}
    assert any(word_mismatches(v842["min"][f"timeCustom_min_{f}"][0], v842["sum"][f"timeCustom_sum_{f}"][0])
               for f in fields)


@requires_gpu
def test_time_series_stats_refusals(tmp_path):
    from woof.hex.mpas_ocean import run_v842
    native = FIXTURE / "time_series_stats" / "channel_avg" / "r4"
    base = (native / "namelist.ocean").read_text(encoding="utf-8")

    def setting(name: str, value: str) -> str:
        text, n = re.subn(rf"^(\s*{name}\s*=).*$", rf"\g<1> {value}", base, flags=re.M)
        assert n == 1, name
        return text

    k = "config_AM_timeSeriesStatsCustom_"
    cases = [
        (setting(k + "restart_stream", "'timeSeriesStatsCustomRestart'"), "", k + "restart_stream"),
        (setting(k + "operation", "'median'"), "", k + "operation"),
        (setting(k + "output_stream", "'none'"), "", k + "output_stream"),
        (setting(k + "reset_intervals", "'00-01-00_00:00:00'"), "", k + "reset_intervals"),
        (setting(k + "reset_intervals", "'00:10:00;00:20:00'"), "", k + "reset_intervals"),
        (base, "    woof_time_series_stats_first_window = 'no'\n", "woof_time_series_stats_first_window"),
        (base, "    woof_time_series_stats_duration_truncation = 'no'\n",
         "woof_time_series_stats_duration_truncation"),
        (base, "    woof_time_series_stats_reset_xtime_end = 'no'\n", "woof_time_series_stats_reset_xtime_end"),
    ]
    for i, (text, extra, knob) in enumerate(cases):
        path = tmp_path / f"{i}.ocean"
        path.write_text(text + "&woof\n    config_physics_mode = 'exact'\n" + extra + "/\n", encoding="utf-8")
        with pytest.raises(ConfigurationRefusal, match=knob):
            run_v842.run(namelist=path, input=STREAM_FIXTURE / "channel" / "r4" / "init.nc",
                         streams=native / "streams.ocean", out=tmp_path / f"o{i}", n_steps=1)
    # a stream of a var_struct is not expanded here
    streams = (native / "streams.ocean").read_text(encoding="utf-8").replace(
        '<var name="ssh"/>', '<var_struct name="diagnostics"/>')
    (tmp_path / "struct.ocean").write_text(streams, encoding="utf-8")
    path = tmp_path / "base.ocean"
    path.write_text(base + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
    with pytest.raises(ConfigurationRefusal, match="streams.timeSeriesStatsCustomOutput"):
        run_v842.run(namelist=path, input=STREAM_FIXTURE / "channel" / "r4" / "init.nc",
                     streams=tmp_path / "struct.ocean", out=tmp_path / "struct", n_steps=1)
    # a continued run does not carry the windows
    run_v842.run(namelist=path, input=STREAM_FIXTURE / "channel" / "r4" / "init.nc",
                 streams=native / "streams.ocean", out=tmp_path / "cold", n_steps=1)
    with pytest.raises(ConfigurationRefusal, match=k + "enable"):
        run_v842.run(namelist=path, restart=tmp_path / "cold" / "restart.npz", streams=native / "streams.ocean",
                     out=tmp_path / "cold", n_steps=1)


def test_the_alarm_emulation():
    """MPAS's recurring alarm rings from its first time on and, reset late,
    rings again at the next whole interval from its first time; the
    interval division and set_times' token walk as the Fortran's."""
    from woof.hex.mpas_ocean import analysis_v842 as am
    a = am._Alarm(600, 600)
    assert not a.ringing(300) and a.ringing(600) and a.ringing(900)
    a.reset(900)
    assert not a.ringing(1100) and a.ringing(1200)
    once = am._Alarm(300)
    assert once.ringing(600)
    once.reset(600)
    assert not once.ringing(900)
    assert am._interval_division(0, 600) == (0, 0)
    assert am._interval_division(600, 600) == (1, 0)
    assert am._interval_division(1500, 600) == (2, 300)
    assert am._interval_division(5, 0) == (0, 0)
    assert am._tokens(" initial_time ; 0001-01-01_00:05:00", 2) == (["initial_time", "0001-01-01_00:05:00"], True)
    assert am._tokens("a;b;c", 2) == (["a", "b"], False)
    assert am._tokens("a", 2) == (["a"], False)


# ---------------------------------------------------------------- transectTransport


def _transects(path: Path, source: Path, n_transects: int, groups) -> None:
    """A transects file with ``n_transects`` copies of ``source``'s transect
    and ``groups`` ([(name, [1-based transects])])."""
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    with sio._Source(source) as ds:
        masks = np.asarray(ds.variables["transectEdgeMasks"][...])
        signs = np.asarray(ds.variables["transectEdgeMaskSigns"][...])
    n_edges, width = len(masks), max(len(t) for _, t in groups)

    def text(names):
        out = np.zeros((len(names), 64), "S1")
        for i, name in enumerate(names):
            out[i, :len(name)] = [c.encode() for c in name]
        return out

    in_group = np.zeros((len(groups), width), np.int32)
    for i, (_, members) in enumerate(groups):
        in_group[i, :len(members)] = members
    data = {"transectEdgeMasks": (np.repeat(masks, n_transects, 1), ("nEdges", "nTransects")),
            "transectEdgeMaskSigns": (np.repeat(signs, n_transects, 1), ("nEdges", "nTransects")),
            "transectNames": (text([f"t{i + 1}" for i in range(n_transects)]), ("nTransects", "StrLen")),
            "transectGroupNames": (text([name for name, _ in groups]), ("nTransectGroups", "StrLen")),
            "nTransectsInGroup": (np.array([len(t) for _, t in groups], np.int32), ("nTransectGroups",)),
            "transectsInGroup": (in_group, ("nTransectGroups", "maxTransectsInGroup"))}
    dims = [("nEdges", n_edges, False), ("nTransects", n_transects, False), ("nTransectGroups", len(groups), False),
            ("maxTransectsInGroup", width, False), ("StrLen", 64, False)]
    out = sio._start(path, dims, [], [(k, v.dtype, d, {}) for k, (v, d) in data.items()], container="cdf2")
    for name, (value, _) in data.items():
        out.put_fixed(name, value)
    sio.finish_outputs(path)


def _transect_run(tmp_path: Path, mode: str, group: str, transects: Path | None = None, streams: str | None = None,
                  names: bool = False):
    """The channel r4 transect case in ``mode`` with the namelist's group
    ``group`` and the transects file ``transects`` (the fixture's when None);
    ``names``: the stream reads the whole var_struct (the text fields too)."""
    from woof.hex.mpas_ocean import run_v842
    native = FIXTURE / "transect_transport" / "channel" / "r4"
    work = tmp_path / "run"
    work.mkdir(parents=True)
    text = (native / "namelist.ocean").read_text(encoding="utf-8")
    text, n = re.subn(r"^(\s*config_AM_transectTransport_transect_group\s*=).*$", rf"\g<1> '{group}'", text,
                      flags=re.M)
    assert n == 1
    (work / "namelist.ocean").write_text(text + f"&woof\n    config_physics_mode = '{mode}'\n/\n", encoding="utf-8")
    if streams is None:
        streams = (native / "streams.ocean").read_text(encoding="utf-8")
    if names:
        streams, n = re.subn(r'(<stream name="transects"[^>]*>).*?(</stream>)',
                             r'\g<1>\n\t<var_struct name="transects"/>\n\g<2>', streams, flags=re.S)
        assert n == 1
    (work / "streams.ocean").write_text(streams, encoding="utf-8")
    if transects is None:
        transects = native / "transects.nc"
    if transects != work / "transects.nc":
        (work / "transects.nc").write_bytes(transects.read_bytes())
    run_v842.run(namelist=work / "namelist.ocean", input=STREAM_FIXTURE / "channel" / "r4" / "init.nc",
                 streams=work / "streams.ocean", out=work / "out")
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    return sio.read_output(work / "out" / "transectTransport.nc")


@requires_gpu
def test_the_transects_in_correct_mode(tmp_path):
    """Correct mode ('all'): three copies of the fixture's transect, group
    'pair' holding transects 3 and 1, are summed in their own rows (v8.4.2
    would add them at positions 1 and 2); the default 'all', which no group
    names, takes every transect. Each computed row is the native words."""
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    want = sio.read_output(FIXTURE / "transect_transport" / "channel" / "r4" / "transectTransport.nc")
    path = tmp_path / "three.nc"
    _transects(path, FIXTURE / "transect_transport" / "channel" / "r4" / "transects.nc", 3,
               [("pair", [3, 1]), ("one", [2])])
    for group, rows in (("pair", (0, 2)), ("all", (0, 1, 2))):
        got = _transect_run(tmp_path / group, "correct", group, path, names=True)
        assert got["xtime"] == want["xtime"]
        for name in ("transectVolumeTransport", "transectVolumeTransportZ"):
            assert got[name].shape[1] == 3, name
            for row in range(3):
                if row in rows:
                    assert word_mismatches(got[name][:, row], want[name][:, 0]) == 0, (group, name, row)
                else:
                    assert not np.any(got[name][:, row]), (group, name, row)
    assert np.any(want["transectVolumeTransportZ"])


@requires_gpu
def test_transect_transport_refusals(tmp_path):
    from woof.hex.mpas_ocean import analysis_v842 as am
    native = FIXTURE / "transect_transport" / "channel" / "r4"
    streams = (native / "streams.ocean").read_text(encoding="utf-8")
    # no transects input stream
    without = re.sub(r'<stream name="transects".*?</stream>\n', "", streams, flags=re.S)
    assert without != streams
    with pytest.raises(ConfigurationRefusal, match="config_AM_transectTransport_enable"):
        _transect_run(tmp_path / "none", "exact", "all", streams=without)
    # exact mode: no group of the name (the default 'all': v8.4.2 reads an unset index), the text
    # fields read (v8.4.2's SMIOL cannot), more than one transect
    with pytest.raises(ConfigurationRefusal, match="config_AM_transectTransport_transect_group"):
        _transect_run(tmp_path / "unset", "exact", "all")
    with pytest.raises(ConfigurationRefusal, match="streams.transects"):
        _transect_run(tmp_path / "text", "exact", "", names=True)
    path = tmp_path / "three.nc"
    _transects(path, native / "transects.nc", 3, [("", [1, 2, 3])])
    with pytest.raises(ConfigurationRefusal, match=am.TRANSECT_GROUP_KEY):
        _transect_run(tmp_path / "three", "exact", "", path)
    # correct mode: a name no group has that is not 'all' or ''
    with pytest.raises(ConfigurationRefusal, match="config_AM_transectTransport_transect_group"):
        _transect_run(tmp_path / "unknown", "correct", "nope")
    # a group naming a transect outside the file
    path = tmp_path / "outside.nc"
    _transects(path, native / "transects.nc", 1, [("all", [2])])
    with pytest.raises(ConfigurationRefusal, match="transectsInGroup"):
        _transect_run(tmp_path / "outside", "correct", "all", path, names=True)
