"""Column units above 256 levels: sources, bounds and prices (no device).

``woof.core.column_workspace.FRAME_UNITS`` compile the source they always did
to 256 levels, and above it the same source with the column arrays in a
device workspace.  The words are graded on a device in
``test_wsm_wdm_1024_levels_gpu.py``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from woof.core import column_workspace as cw


@pytest.fixture(autouse=True)
def _cuda_card(monkeypatch):
    """The card these prices and sources are for; a Metal case names its own."""
    from woof import backend
    monkeypatch.setattr(backend, "active", lambda: "cuda")

DEEP = 1024
#: Defines a unit always compiles with.
_EXTRA = {"wdm7": (("WDM_HAIL", 1),), "wdm7_refl": (("WDM_HAIL", 1),)}


@pytest.mark.parametrize("unit", sorted(cw.FRAME_UNITS))
def test_only_the_storage_changes_in_the_deep_source(unit):
    from woof.core.kernels import module_source_int_defines as source

    macro = cw.FRAME_UNITS[unit]
    extra = _EXTRA.get(unit, ())
    for cap in (64, 256):
        assert "gpuwm_cws" not in source(unit, ((macro, cap),) + extra)
    frame = source(unit, ((macro, DEEP),) + extra)
    deep = source(unit, cw.unit_defines(unit, DEEP) + extra)
    before, after = frame.splitlines(), deep.splitlines()
    added = [line for line in after if line not in set(before)]
    # Every line the route writes is a pointer, an entry signature, its
    # column index or the prelude.
    allowed = re.compile(r"gpuwm_c|GPUWM_C|__shared__ char|^\{$|^\}$|column arrays in|"
                         r"contiguous slot|blockIdx\.x \* blockDim\.x")
    # Goddard's views are declared one per statement; joined again they are
    # the shipped line.
    joined = re.compile(r"\};GArray<\w+,\d> (?=\w+=\{)")
    added = [line for line in added
             if joined.sub("},", line) == line
             or joined.sub("},", line) not in set(before)]
    assert deep.count("=gpuwm_cws_param;") >= 1 and "gpuwm_cws(0ull)" in deep
    assert added and all(allowed.search(line) for line in added), [
        line for line in added if not allowed.search(line)][:3]
    assert not re.search(r"\w\s*\[[^\]\n]*\b(?:%s|KMAX)\b" % macro,
                         cw._strip_comments(deep))


def test_the_route_refuses_what_it_cannot_move():
    with pytest.raises(ValueError, match="cannot move"):
        cw.unit_to_workspace(
            'float a[WSM3_KMAX];\nstatic const float b[2][WSM3_KMAX] = {0};\n'
            'extern "C" __global__ void f(int n)\n{\n'
            'int c = blockIdx.x * blockDim.x + threadIdx.x;\n}\n', "wsm3", 512)
    with pytest.raises(ValueError, match="one-thread-per-column"):
        cw.unit_to_workspace(
            'extern "C" __global__ void f(int n)\n{\n    float a[WSM3_KMAX];\n}\n',
            "wsm3", 512)
    with pytest.raises(ValueError, match="own level tiers"):
        cw.unit_defines("wsm3", 200)


def test_the_bounds_and_the_registry_say_1024():
    import woof
    from woof import physics_vertical_contract as contract
    from woof.core import wdm6_constants as wdm
    from woof.core import wsm3_constants as wsm3
    from woof.core import wsm6_constants as wsm6

    for bounds in (wsm3.WSM3_VERTICAL_LEVEL_BOUNDS,
                   wsm6.WSM5_VERTICAL_LEVEL_BOUNDS,
                   wsm6.WSM6_VERTICAL_LEVEL_BOUNDS,
                   contract.WSM7_VERTICAL_LEVEL_BOUNDS,
                   wdm.WDM5_VERTICAL_LEVEL_BOUNDS,
                   wdm.WDM6_VERTICAL_LEVEL_BOUNDS,
                   wdm.WDM7_VERTICAL_LEVEL_BOUNDS):
        assert bounds == (2, DEEP)
    for fn in (wsm3.wsm3_level_tier, wsm6.wsm5_level_tier,
               wdm.wdm5_level_tier, wdm.wdm6_level_tier):
        assert fn(256) == 256 and fn(257) == 288 and fn(DEEP) == DEEP
        with pytest.raises(ValueError):
            fn(DEEP + 1)
    options = json.loads((Path(woof.__file__).parent
                          / "physics_registry_v2.json").read_text())[
                              "components"]["microphysics"]["options"]
    for key in ("wsm3-mp3", "wsm5-mp4", "wsm6-mp6", "wsm7-mp24",
                "wdm5-mp14", "wdm6-mp16", "wdm7-mp26"):
        row = options[key]
        assert row["consumers"]["vertical_level_bounds"]["maximum"] == DEEP
        assert row["compatible_previous_vertical_level_bounds"] == [[2, 256]]


@pytest.mark.parametrize("key, before", [
    ("kessler-mp1", [None, 256]), ("lin-mp2", [2, 512]),
    ("milbrandt2mom-mp9", [3, 256]), ("morrison-mp10", [2, 256]),
    ("sbu-ylin-mp13", [1, 256]), ("nssl2-mp18", [3, 256])])
def test_the_other_microphysics_rows_say_1024(key, before):
    import woof
    options = json.loads((Path(woof.__file__).parent
                          / "physics_registry_v2.json").read_text())[
                              "components"]["microphysics"]["options"]
    assert options[key]["consumers"]["vertical_level_bounds"]["maximum"] == DEEP
    assert options[key]["compatible_previous_vertical_level_bounds"] == [before]


@pytest.mark.parametrize("mp, unit, slope", [
    (10, "morrison", 16), (9, "milbrandt2", 8), (40, "morrison_aero", 12),
    (56, "ntu", 36)])
def test_the_memory_gate_prices_a_longer_profile(mp, unit, slope):
    from test_deep_columns import _experiment
    from woof.core import preflight as pf

    row = pf.KERNEL_MAX_LOCAL_SIZE_BYTES[unit]
    assert pf.kernel_local_frame_bytes(_experiment(256, mp))[unit] == row
    assert pf.kernel_local_frame_bytes(_experiment(DEEP, mp))[unit] == (
        row + slope * (DEEP - 256))


def test_lin_keeps_its_frame_to_512_levels():
    assert not cw.uses_workspace(512, "lin") and cw.uses_workspace(513, "lin")
    assert cw.workspace_bytes("lin", 512, 64) == 0


@pytest.mark.parametrize("mp, unit", [(3, "wsm3"), (4, "wsm5"), (24, "wsm7"),
                                      (14, "wdm5"), (26, "wdm7"),
                                      (1, "kessler"), (2, "lin"),
                                      (13, "sbu_ylin"), (18, "nssl2")])
def test_the_memory_gate_prices_the_workspace_and_not_the_deep_frame(mp, unit):
    from test_deep_columns import _experiment
    from woof.core import preflight as pf

    exp = _experiment(DEEP, mp)
    columns = int(exp.root.run.nx) * int(exp.root.run.ny)
    held = pf.generated_column_workspace_bytes(exp)
    assert held >= cw.workspace_bytes(unit, DEEP, columns) > 0
    # The workspace frame or the shipped tier's recorded row, whichever is
    # larger: never a frame that grows with the depth.
    assert pf.kernel_local_frame_bytes(exp)[unit] == max(
        cw.WORKSPACE_FRAME_BYTES[unit], pf.KERNEL_MAX_LOCAL_SIZE_BYTES.get(unit, 0))
    assert pf.generated_column_workspace_bytes(_experiment(256, mp)) == 0


def test_thompson_reflectivity_is_priced_only_where_it_launches():
    from dataclasses import replace

    from test_deep_columns import _experiment
    from woof.core import preflight as pf

    def held(mp, version="wrf_461", history_s=3600.0, run_s=7200.0):
        exp = _experiment(300, mp)
        domains = tuple(replace(dc, history_interval_s=history_s, run=replace(
            dc.run, thompson_version=version)) for dc in exp.domains)
        return pf.generated_column_workspace_bytes(
            replace(exp, domains=domains, run_seconds=run_s))

    assert held(8) > 0
    assert held(8, run_s=60.0) == 0                 # no history frame comes due
    assert held(28) == held(38) == 0                # their own unit's kernel
    assert held(28, "wrf_39_noaa") > 0


@pytest.mark.parametrize("mp", [6, 16])
def test_the_deep_wsm6_and_wdm6_tiles_stay_near_two_gib(mp):
    from test_deep_columns import _experiment
    from woof.core import preflight as pf
    from woof.core.wdm6_constants import wdm6_tile_limit
    from woof.core.wsm6_constants import wsm6_tile_limit

    price = (pf.wsm6_column_workspace_bytes if mp == 6
             else pf.wdm6_column_workspace_bytes)
    limit = wsm6_tile_limit if mp == 6 else wdm6_tile_limit
    assert limit(256) is None and limit(DEEP) % 32 == 0
    assert 0 < price(_experiment(DEEP, mp)) <= 2 << 30


def test_goddards_zeroed_arrays_still_start_from_zero():
    from woof.core.kernels import module_source_int_defines as source

    deep = source("goddard", cw.unit_defines("goddard", DEEP))
    assert deep.count("gpuwm_z = 0") == 3 and "sf[4]={0};" in deep


def test_the_memory_gate_prices_goddards_workspace():
    from datetime import datetime
    from woof.config import RunConfig
    from woof.core import preflight as pf
    from woof.experiment import experiment_from_run_config

    def exp(nz, nx=8):
        return experiment_from_run_config(RunConfig(
            nx=nx, ny=6, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=10.0,
            run_seconds=10.0, ra_lw_physics=5, ra_sw_physics=5),
            datetime(2026, 1, 1))
    assert pf.generated_column_workspace_bytes(exp(256)) == 0
    assert pf.kernel_local_frame_bytes(exp(256))["goddard"] > 256 * 1500
    assert pf.generated_column_workspace_bytes(exp(DEEP)) == cw.workspace_bytes(
        "goddard", DEEP, 48)
    assert pf.kernel_local_frame_bytes(exp(DEEP))["goddard"] < 65536
    # One radiation chunk is resident, however wide the domain.
    from dataclasses import replace
    # A route that hands the adapter no chunk launches 128, so no less is priced.
    wide = exp(DEEP, nx=80)
    for chunk, launched in ((8, 128), (200, 200), (3125, 480)):
        assert pf.generated_column_workspace_bytes(replace(wide, column_chunk=chunk)) == cw.workspace_bytes(
            "goddard", DEEP, launched)


@pytest.mark.parametrize("nx, ny", [(8, 6), (100, 100)])
def test_the_sase_price_covers_its_whole_blocks(nx, ny):
    """SASE's launcher passes its block grid, so columns round up to 128."""
    from woof.core.sase_limits import THREADS_PER_BLOCK

    launched = -(-nx * ny // THREADS_PER_BLOCK) * THREADS_PER_BLOCK
    held = cw.chunk_columns("sase", DEEP, launched) * cw.stride_bytes("sase", DEEP)
    assert cw.workspace_bytes("sase", DEEP, nx * ny) == held


def test_goddard_takes_the_workspace_sooner_on_metal(monkeypatch):
    from woof import backend
    from woof.core import preflight as pf  # noqa: F401  (imports before the switch)

    assert not cw.uses_workspace(200, "goddard") and cw.uses_workspace(257, "goddard")
    assert cw.workspace_bytes("goddard", 200, 64) == 0
    monkeypatch.setattr(backend, "active", lambda: "mlx")
    assert not cw.uses_workspace(128, "goddard") and cw.uses_workspace(129, "goddard")
    assert cw.unit_defines("goddard", 200) == (("GDD_MAX_LEVELS", 256), (cw.WORKSPACE_DEFINE, 1))
    assert cw.workspace_bytes("goddard", 200, 64) == 64 * cw.stride_bytes("goddard", 256)
    assert cw.workspace_bytes("goddard", 200, 64, "cuda") == 0  # a Mac that sizes a CUDA card
    assert not cw.uses_workspace(1024, "wsm7") and not cw.uses_workspace(200, "wsm5")


def test_metal_prices_thread_memory_for_wsm7_and_wdm7(monkeypatch):
    from test_deep_columns import _experiment
    from woof import backend
    from woof.core import preflight as pf, wsm_family

    deep = wsm_family.local_frame_bytes(24, DEEP)
    assert deep == cw.WORKSPACE_FRAME_BYTES["wsm7"]
    card = pf.card_local_memory_profile(24)
    assert card.backend == "cuda"

    def priced(mp):
        exp = _experiment(DEEP, mp)
        return pf.kernel_local_memory_bytes(exp, profile=card), pf.column_workspace_bytes(exp, profile=card)

    on_cuda = {mp: priced(mp) for mp in (24, 26)}
    monkeypatch.setattr(backend, "active", lambda: "mlx")
    at = {24: wsm_family.local_frame_bytes(24, 256), 26: pf.WDM7_TIER_FRAME.frame_bytes(256)}
    for mp, unit in ((24, "wsm7"), (26, "wdm7")):
        exp = _experiment(DEEP, mp)
        assert cw.workspace_bytes(unit, DEEP, 10**6) == 0
        assert 3.9 * at[mp] < pf.kernel_local_frame_bytes(exp)[unit] < 4.1 * at[mp]
        assert priced(mp) == on_cuda[mp]  # a Mac that sizes a CUDA card keeps CUDA's rule


@pytest.mark.parametrize("nz, columns, block, want", [
    (50, 200, 64, [(4, 64)]), (256, 200, 64, [(4, 64)]), (50, 200, 32, [(7, 32)]),
    (1024, 200, 64, [(3, 32), (3, 32), (1, 32)])])
def test_the_launch_shape(nz, columns, block, want, monkeypatch):
    """At or below 256 levels the caller's block; above, 32s in chunks of a multiple of 32."""
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(empty=lambda *a, **k: None, uint8=None))
    monkeypatch.setattr(cw, "chunk_columns", lambda *a: 96)
    seen = []
    cw.launch_columns(lambda grid, size, args: seen.append((grid[0], size[0])), "wsm5", nz, columns, (), block=block)
    assert seen == want
