"""The climate analysis members of ``woof hex ocean run``, word for word against v8.4.2's ocean_model.

The reference is MPAS-Model v8.4.2's own forward mode with the members on (``tools/mpas_ocean_native/
make_climate_fixture.py``, which names the groups and cases; the fixture is committed in
tests/data/oracles/mpas_ocean_native_climate, PROVENANCE.md). Exact mode; at RKIND 8 with WOOF_GLIBC239_LIBM64=1
(skipped without it). Each correction is run on a fixture case too: it moves the fields it governs and no other.

What these catch: a sum in another order than MPAS's block-local loops; a depth level, a bottom level or a time
level off by one; edge fields left in the block's order; a member's bins or masks read other than MPAS reads them.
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
FIXTURE = ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native_climate"
STREAM_FIXTURE = ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native"
BOTH = ("r4", "r8")
#: group -> case -> (mesh, output files, records)
GROUPS = {
    "high_frequency": {
        "basin": ("basin", ("highFrequencyOutput.nc",), 4),
        "varres": ("varres", ("highFrequencyOutput.nc",), 3),
        "channel_rk4": ("channel", ("highFrequencyOutput.nc",), 3),
    },
}
CASES = [(g, c) for g, cases in GROUPS.items() for c in cases]


def _init(mesh: str, precision: str) -> Path:
    return (FIXTURE / "init" if mesh == "basin" else STREAM_FIXTURE) / mesh / precision / "init.nc"


def _run(group: str, case: str, precision: str, tmp_path: Path, extra: str = "", mode: str = "exact",
         settings: dict | None = None, **kwargs) -> dict:
    """The case's run: each member's output file as ``{file: fields}``."""
    from woof.hex.mpas_ice import rkind
    from woof.hex.mpas_ocean import run_v842, stream_io_v842 as sio
    if precision == "r8" and mode == "exact" and not rkind.trig64():
        pytest.skip("RKIND 8: exact mode needs WOOF_GLIBC239_LIBM64=1")
    mesh, outputs, _ = GROUPS[group][case]
    native = FIXTURE / group / case / precision
    text = (native / "namelist.ocean").read_text(encoding="utf-8")
    for name, value in (settings or {}).items():
        text, n = re.subn(rf"^(\s*{name}\s*=).*$", rf"\g<1> {value}", text, flags=re.M)
        assert n == 1, name
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "namelist.ocean").write_text(
        text + f"&woof\n    config_physics_mode = '{mode}'\n{extra}/\n", encoding="utf-8")
    streams = kwargs.pop("streams", native / "streams.ocean")
    run_v842.run(namelist=tmp_path / "namelist.ocean", input=_init(mesh, precision), streams=streams,
                 out=tmp_path / "out", **kwargs)
    return {name: sio.read_output(tmp_path / "out" / name) for name in outputs}


def _native(group: str, case: str, precision: str, name: str) -> dict:
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    return sio.read_output(FIXTURE / group / case / precision / name)


def _moved(got: dict, want: dict) -> set:
    """The fields whose words, shape or kind differ."""
    assert set(got) == set(want), set(got) ^ set(want)
    return {k for k, w in want.items()
            if (got[k] != w if not isinstance(w, np.ndarray)
                else got[k].dtype != w.dtype or got[k].shape != w.shape or word_mismatches(got[k], w))}


def test_fixture_is_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (FIXTURE / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    files = {str(p.relative_to(FIXTURE)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in FIXTURE.glob("*/*/*/*")}
    assert recorded == files
    assert {n for n in files if not n.startswith("init/")} == {
        f"{g}/{c}/{p}/{n}" for g, c in CASES for p in BOTH
        for n in ("namelist.ocean", "streams.ocean", *GROUPS[g][c][1])}


@requires_gpu
@pytest.mark.parametrize("group,case", CASES)
@pytest.mark.parametrize("precision", BOTH)
def test_the_members_run_word_for_word(tmp_path, group, case, precision):
    got = _run(group, case, precision, tmp_path)
    for name, fields in got.items():
        want = _native(group, case, precision, name)
        assert len(want["xtime"]) == GROUPS[group][case][2]
        assert not _moved(fields, want), name


# ---------------------------------------------------------------- highFrequencyOutput

HF = "highFrequencyOutput.nc"


def test_the_depth_levels():
    """The basin's levels just above each depth; a grid that ends above a depth; a thick first level."""
    from woof.hex.mpas_ocean.climate_v842 import hf_levels
    ref = np.array([50.0, 100.0, 180.0, 260.0, 600.0, 900.0, 1900.0, 2100.0, 3000.0])
    assert hf_levels(ref, False) == hf_levels(ref, True) == (2, 3, 5, 7)
    shallow = np.arange(1, 11) * 100.0
    assert hf_levels(shallow, False) == (1, 2, 7, 1)
    assert hf_levels(shallow, True) == (1, 2, 7, 10)
    assert hf_levels(np.array([20.0, 40.0]), True) == (2, 2, 2, 2)
    assert hf_levels(np.array([300.0, 800.0]), False)[1] == 0
    assert hf_levels(np.array([300.0, 800.0]), True) == (1, 1, 1, 2)


@requires_gpu
@pytest.mark.parametrize("case,correction,fields", [
    ("varres", "woof_hf_level_search = 'grid'", {f"{t}Avg{r}" for t in ("temperature", "salinity")
                                                 for r in ("0700to2000", "2000toBottom")}),
    ("basin", "woof_hf_layer_average_weight = 'layer'", {f"{t}Avg0100to0250" for t in ("temperature", "salinity")}),
    ("basin", "woof_hf_dry_edge_velocity = 'zero'",
     {f"{d}VelAt250m" for d in ("normal", "zonal", "meridional")}
     | {f"{d}AreaWeightedCellVelAt250m" for d in ("zonal", "meridional")}
     | {f"{d}BaroclinicVelAt250m" for d in ("normal", "tangential", "zonal", "meridional")}),
    ("basin", "woof_hf_transport_divergence = 'computed'", {"divergenceTransportVelAt250m"}),
])
def test_the_high_frequency_corrections(tmp_path, case, correction, fields):
    """Each correction moves its own fields only, to what the column's words give."""
    got = _run("high_frequency", case, "r4", tmp_path, f"    {correction}\n")[HF]
    want = _native("high_frequency", case, "r4", HF)
    assert _moved(got, want) == fields
    if "level_search" in correction:
        assert (got["temperatureAvg2000toBottom"] == np.float32(-1.0e34)).all()    # nothing below 2000 m
        assert (want["temperatureAvg2000toBottom"] > 0).all()
    elif "weight" in correction:
        # a weighted average lies within the column's range; v8.4.2's leaves it (the level above is thinner)
        wet = got["temperatureAvg0100to0250"] > -1.0e33
        assert wet.all()
        top, below = got["temperatureAvgTopto0100"], got["temperatureAvg0250to0700"]
        deep = below > -1.0e33
        assert deep.any() and (got["temperatureAvg0100to0250"] <= top).all()
        assert (got["temperatureAvg0100to0250"][deep] >= below[deep]).all()
        assert (want["temperatureAvg0100to0250"] < got["temperatureAvg0100to0250"]).all()
    elif "dry_edge" in correction:
        # v8.4.2's startup record: fill values on three edges, a NaN in the cell they surround
        assert (want["normalVelAt250m"][0] < -1.0e33).sum() == 3
        assert np.isnan(want["zonalAreaWeightedCellVelAt250m"][0]).sum() == 1
        for name in fields:
            assert np.abs(got[name]).max() < 1.0, name
            ordinary = np.abs(want[name]) < 1.0
            if name.startswith("normal"):
                assert np.array_equal(got[name][ordinary], want[name][ordinary]), name
    else:
        assert (want["divergenceTransportVelAt250m"] == 0).all()
        assert np.abs(got["divergenceTransportVelAt250m"]).max() > 0


def test_a_first_level_below_250_m_is_refused_in_exact_mode():
    """v8.4.2 reads level 0 there; the refusal comes at the member's set-up, before any kernel."""
    pytest.importorskip("cupy")
    from woof.hex.mpas_ocean.climate_v842 import HighFrequencyOutput
    mesh = {"nCells": 1, "nEdges": 1, "nVertices": 1, "nVertLevels": 2, "refBottomDepth": np.array([300.0, 800.0])}
    pools = {"mesh": mesh, "state": {"layerThickness": np.zeros((2, 2))}, "diagnostics": {}, "tracers": {}}
    with pytest.raises(ConfigurationRefusal, match="woof_hf_level_search = 'grid'"):
        HighFrequencyOutput(pools=pools, config={}, configs={"config_physics_mode": "exact"})


@requires_gpu
def test_high_frequency_refusals(tmp_path):
    for key in ("woof_hf_level_search", "woof_hf_layer_average_weight", "woof_hf_dry_edge_velocity",
                "woof_hf_transport_divergence"):
        with pytest.raises(ConfigurationRefusal, match=key):
            _run("high_frequency", "varres", "r4", tmp_path / key, f"    {key} = 'no'\n", n_steps=1)


def test_the_member_pool_has_mpas_shapes():
    """Every field v8.4.2 wrote is allocated, on cells, edges and vertices alike."""
    from woof.hex.mpas_ocean import analysis_v842 as am
    want = _native("high_frequency", "varres", "r4", HF)
    with_mesh = _native_dims(_init("varres", "r4"))
    shapes = am._pool_shapes("highFrequencyOutputAM", with_mesh["nVertLevels"], with_mesh["nCells"],
                             {d: with_mesh[d] for d in ("nEdges", "nVertices")})
    single = {n: s for n, s in shapes.items() if len(s) == 1}
    assert {n for n in want if n != "xtime" and not n.startswith(("temperature", "salinity"))} == set(single)
    for name, shape in single.items():
        assert want[name].shape == (3, shape[0] - 1), name
    assert all(s == (with_mesh["nCells"] + 1, 2) for n, s in shapes.items() if n not in single)


def _native_dims(path: Path) -> dict:
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    with sio._Source(path) as ds:
        return sio._dims(ds)
