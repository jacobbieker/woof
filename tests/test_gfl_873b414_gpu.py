"""GPU module replay of WRF v4.8.0 GFL on 72 real columns captured from native WRF v4.8.0 strict.

The breakage it prevents: a transcription, support-header or launcher change
that moves any word of the scheme's output. The oracle
(tests/data/oracles/gfl_wrf480_strict239, PROVENANCE.txt) holds a captured
cu_grell_freitas_li call (NCAR CONUS 12 km benchmark input, step 3) for 72
columns (48 raining, 24 of them whose words move with the gamma function) and
two POST files from the referee's own objects: glibc 2.39 (the referee as
built) and the same objects linked with a correctly rounded tgammaf.

* Strict proof mode against a glibc 2.39 referee (GPUWM_WRF_EXACT=1, the
  default GPUWM_WRF_GLIBC): every word equals the referee's.
* Every other mode uses the engine's correctly rounded gamma: every word equals
  the correctly rounded referee's, and the glibc 2.39 words differ only in the
  columns where the two native POST files differ.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "tests/data/oracles/gfl_wrf480_strict239"


def _replay(cp, gfl, tile=1, order=None, files=("pre", "post_native_crgamma", "post_native_glibc239"), oracle=ORACLE,
            thin_layer_downdraft=False, closed_heat=False, cloud=None):
    """Run the captured call (its 72 columns repeated ``tile`` times, or the captured columns ``order`` lists, in
    that order); return got, want, ncol, the oracle. ``cloud``: grid cloud water and ice in every word, with
    RunConfig.gf_grid_cloud on."""
    sys.path.insert(0, str(ROOT / "tools/gfl_873b414"))
    from replay_gfl import read_pre, read_post, LEVEL_IN, SURF_IN, SURF_INOUT, INT_INOUT, LEVEL_INOUT
    from woof import wrf_exact

    d, a, shape = read_pre(oracle / f"{files[0]}.bin")
    ni, nk, nj = shape
    want_cr = read_post(oracle / f"{files[1]}.bin", shape)
    want_glibc = read_post(oracle / f"{files[2]}.bin", shape)
    ncol = ni

    def lev(x):
        if order is not None:
            return cp.ascontiguousarray(cp.asarray(x[0].T[order]))
        return cp.ascontiguousarray(cp.asarray(np.tile(x[0].T, (tile, 1))))

    def srf(x):
        if order is not None:
            assert x[0].ndim == 1
            return cp.ascontiguousarray(cp.asarray(x[0][order]))
        return cp.ascontiguousarray(cp.asarray(np.tile(x[0], tile)))

    f = {n: lev(a[n]) for n in LEVEL_IN + ("rqvften", "rthften", "rthblten", "rqvblten", "rthraten",
                                          "gdc", "gdc2") + LEVEL_INOUT}
    f.update({n: srf(a[n]) for n in SURF_IN + SURF_INOUT + ("kpbl",) + INT_INOUT})
    for n, typ in (("itimestep", cp.int32), ("ichoice_deep", cp.int32), ("ishallow_g3", cp.int32),
                   ("dt", cp.float32), ("dxcell", cp.float32), ("xlv", cp.float32), ("cp", cp.float32),
                   ("g", cp.float32), ("r_v", cp.float32)):
        f[n] = cp.asarray([d[n]], dtype=typ)
    if cloud is not None:
        f.update({n: cp.full_like(f["t"], cloud) for n in gfl.CLOUD_FIELDS})
    out = gfl.launch_columns(f, ncol=ncol * tile if order is None else len(order), nz=d["kte"],
                             vertical=(d["kms"], d["kme"], d["kds"], d["kde"], d["kts"], d["kte"]),
                             thin_layer_downdraft=thin_layer_downdraft, closed_heat=closed_heat,
                             grid_cloud=cloud is not None)
    got = {n: cp.asnumpy(f[n]).T[None] for n in ("gdc", "gdc2") + LEVEL_INOUT}
    got.update({n: cp.asnumpy(f[n])[None] for n in SURF_INOUT + INT_INOUT})
    referee_gamma = wrf_exact.ENABLED and not wrf_exact.referee_correctly_rounded_trig()
    return got, (want_glibc if referee_gamma else want_cr), want_cr, want_glibc, ncol, referee_gamma, out


@pytest.mark.gpu
def test_gfl_replays_the_native_wrf480_columns_word_for_word():
    cp = pytest.importorskip("cupy")
    from woof.core import gfl_873b414 as gfl

    got, want, want_cr, want_glibc, ncol, referee_gamma, _ = _replay(cp, gfl)
    columns = json.loads((ORACLE / "columns.json").read_text())
    assert columns["columns"] == ncol
    different = {n: int(np.count_nonzero(got[n].view(np.uint32) != want[n].view(np.uint32))) for n in got}
    assert sum(different.values()) == 0, different
    if referee_gamma:
        return
    gamma_columns = np.zeros(ncol, bool)
    for n in got:
        x, y = want_cr[n].view(np.uint32), want_glibc[n].view(np.uint32)
        gamma_columns |= (x != y).reshape(-1, ncol).any(axis=0) if x.ndim == 3 else (x != y)[0]
    for n in got:
        moved = (got[n].view(np.uint32) != want_glibc[n].view(np.uint32))
        moved = moved.reshape(-1, ncol).any(axis=0) if moved.ndim == 3 else moved[0]
        assert not (moved & ~gamma_columns).any(), n
    assert gamma_columns.sum() == columns["gamma_sensitive"]


@pytest.mark.gpu
def test_gfl_columns_that_spill_keep_every_word(monkeypatch):
    """A column deeper than its scratch share continues in the host spill pool, word for word.

    The breakage it prevents: upstream 1.1.7 spilled to the CUDA device heap
    (in-kernel malloc/free), which Metal does not have, so every Metal unit with
    the GFL lane failed to translate. The pool replaces it on both backends.
    Here the share is cut to 8 KiB so every column spills (the captured columns
    need 15-43 KB), and the 72 columns run four times (288 columns, three
    slabs) so pool entries past the first slab can be taken; every word must
    still equal the oracle's.
    """
    cp = pytest.importorskip("cupy")
    from woof.core import gfl_873b414 as gfl

    share = 8192
    monkeypatch.setattr(gfl, "_share_bytes", lambda storage, compute: share)
    monkeypatch.setattr(gfl, "SPILL_SHARES", 16)
    tile = 4
    got, want, _, _, ncol, _, out = _replay(cp, gfl, tile=tile)
    highwater = cp.asnumpy(out["scratch_highwater"])
    spilled = int((highwater > share).sum())
    assert out["share_bytes"] == share and spilled > 128, highwater
    # Every column returned its pool entry when it ended.
    assert not cp.asnumpy(gfl._SPILL_MAP[cp.cuda.runtime.getDevice()]).any()
    for n in got:
        for k in range(tile):
            part = got[n][..., k * ncol:(k + 1) * ncol]
            assert np.array_equal(part.view(np.uint32), want[n].view(np.uint32)), (n, k)


@pytest.mark.gpu
def test_gfl_pool_entries_return_so_more_columns_spill_than_entries(monkeypatch):
    """Over a launch more columns spill than the pool has entries, few at once: every word exact.

    The breakage it prevents: a thread kept its pool entry for the whole launch, so
    a deep-column launch (the 256 MiB cap holds 384 entries at nz=256, 1920 at nz=49,
    against tens of thousands of threads) trapped once that many threads had ever
    spilled. Entries now return when their column ends; the limit is the columns
    spilling at the same moment.

    The captured columns need one of two scratch depths; the share sits between
    them, so only the deeper columns spill. One block runs (128 threads, 4 warps,
    each taking 32 consecutive columns at a time), and every aligned 32-column
    window holds 8 deep columns at rotating lanes: at most 32 spill at once, 32
    entries, while 144 spill over the launch, at lanes across the whole block.
    """
    cp = pytest.importorskip("cupy")
    from woof.core import gfl_873b414 as gfl

    _, _, _, _, ncol, _, base = _replay(cp, gfl)
    need = cp.asnumpy(base["scratch_highwater"]).astype(np.int64)        # each captured column's need
    deep, shallow = np.flatnonzero(need == need.max()), np.flatnonzero(need < need.max())
    share = int(need[shallow].max()) // 16 * 16 + 16
    assert deep.size and shallow.size and share < need.max()
    window, lanes, per_window, windows = 32, 128, 8, 18
    entries = per_window * (lanes // window)
    order, d, s = [], 0, 0
    for w in range(windows):
        hot = {(w * per_window + i) % window for i in range(per_window)}  # the lanes that spill rotate
        for lane in range(window):
            if lane in hot:
                order.append(deep[d % deep.size]); d += 1
            else:
                order.append(shallow[s % shallow.size]); s += 1
    order = np.asarray(order)
    monkeypatch.setattr(gfl, "_share_bytes", lambda storage, compute: share)
    monkeypatch.setattr(gfl, "SPILL_SHARES", 16)
    monkeypatch.setattr(gfl, "_SCRATCH", {})
    monkeypatch.setattr(gfl, "_SPILL", {})
    monkeypatch.setattr(gfl, "_scratch_blocks", lambda *a, **k: 1)
    pool = gfl._spill_pool
    monkeypatch.setattr(gfl, "_spill_pool", lambda device, spill_bytes, slabs: (pool(device, spill_bytes, slabs)[0],
                                                                                 entries))
    got, want, _, _, _, _, out = _replay(cp, gfl, order=order)
    spilled = cp.asnumpy(out["scratch_highwater"]) > share
    assert out["blocks"] == 1 and out["share_bytes"] == share
    assert int(spilled.sum()) == windows * per_window >= 4 * entries         # oversubscribed over the launch
    assert all(int(spilled[w:w + window].sum()) == per_window for w in range(0, order.size, window))
    assert not cp.asnumpy(gfl._SPILL_MAP[cp.cuda.runtime.getDevice()]).any()
    for n in got:
        assert np.array_equal(got[n].view(np.uint32), want[n][..., order].view(np.uint32)), n


@pytest.mark.gpu
@pytest.mark.parametrize("levels", (95, 400))
def test_gfl_follows_the_referee_after_its_downdraft_gamma_overflows(levels):
    """Six captured columns on thin layers, where module_cu_gfl_deep.F90:5395 overflows and WRF carries NaN on.

    The breakage it prevents: gf_max and gf_min kept a NaN first operand where the referee's
    maxss/minss return the second, so columns WRF leaves finite came back NaN (two of these six
    at 95 levels). A NaN equals any NaN here; every other word is compared bit for bit.
    """
    cp = pytest.importorskip("cupy")
    from woof.core import gfl_873b414 as gfl

    got, want, *_ = _replay(cp, gfl, oracle=ORACLE.with_name("gfl_wrf480_overflow"),
                            files=(f"pre_{levels}", f"post_{levels}_crgamma", f"post_{levels}_glibc239"))
    for n in got:
        x, y = got[n], want[n]
        same = x.view(np.uint32) == y.view(np.uint32)
        if x.dtype.kind == "f":
            same |= np.isnan(x) & np.isnan(y)
        assert same.all(), (n, np.argwhere(~same)[:4].tolist())
    assert bool(np.isnan(want["rthcuten"]).any()) == (levels == 400)


@pytest.mark.gpu
@pytest.mark.parametrize("levels", (49, 95, 400))
def test_the_thin_layer_downdraft_changes_only_the_columns_wrf_loses(levels):
    """RunConfig.gf_thin_layer_downdraft (FQ33): every column finite, and WRF's words in each column WRF finishes."""
    cp = pytest.importorskip("cupy")
    from woof.core import gfl_873b414 as gfl

    where = {} if levels == 49 else dict(
        oracle=ORACLE.with_name("gfl_wrf480_overflow"),
        files=(f"pre_{levels}", f"post_{levels}_crgamma", f"post_{levels}_glibc239"))
    got, want, *_ = _replay(cp, gfl, thin_layer_downdraft=True, **where)
    lost = np.isnan(want["rthcuten"]).any(axis=(0, 1))
    assert lost.any() == (levels == 400)
    for n in got:
        assert np.isfinite(got[n]).all(), n
        assert np.array_equal(got[n][..., ~lost].view(np.uint32), want[n][..., ~lost].view(np.uint32)), n
    if lost.any():
        assert (got["pratec"][..., lost] > 0).all()


@pytest.mark.gpu
@pytest.mark.parametrize("levels", (49, 95, 400))
def test_the_thin_layer_downdraft_with_the_closed_heat_budget(levels):
    """Both edits of the scheme's text together, a kernel of its own: every column is
    finite, the columns WRF finishes keep the words of the closed budget alone, and the budget acts where it rains.
    No captured column rains at 95 levels, and at 400 only the three that WRF loses."""
    cp = pytest.importorskip("cupy")
    from woof.core import gfl_873b414 as gfl

    where = {} if levels == 49 else dict(
        oracle=ORACLE.with_name("gfl_wrf480_overflow"),
        files=(f"pre_{levels}", f"post_{levels}_crgamma", f"post_{levels}_glibc239"))
    closed, want, *_ = _replay(cp, gfl, closed_heat=True, **where)
    thin, *_ = _replay(cp, gfl, thin_layer_downdraft=True, **where)
    both, *_ = _replay(cp, gfl, closed_heat=True, thin_layer_downdraft=True, **where)
    lost = np.isnan(want["rthcuten"]).any(axis=(0, 1))
    assert lost.any() == (levels == 400)
    assert np.isnan(closed["rthcuten"][..., lost]).any(axis=(0, 1)).all()       # the budget alone does not save them
    rains = (thin["pratec"] > 0).reshape(-1, lost.size).any(axis=0)
    assert rains.any() == (levels != 95)
    assert (both["rthcuten"] != thin["rthcuten"])[..., rains].any() == rains.any()
    for n in both:
        assert np.isfinite(both[n]).all(), n
        assert np.array_equal(both[n][..., ~lost].view(np.uint32), closed[n][..., ~lost].view(np.uint32)), n
    if lost.any():
        assert (both["pratec"][..., lost] > 0).all()


@pytest.mark.gpu
def test_the_edits_together_in_fast_numerics():
    """Where a forecast runs them: strict numerics leaves the budget open."""
    pytest.importorskip("cupy")
    from _numerics_child import run
    run(__file__, ["test_the_thin_layer_downdraft_with_the_closed_heat_budget",
                   "test_the_grid_cloud_on_thin_layers",
                   "test_a_run_hands_the_correction_to_the_kernel"], "fast", "0", timeout=5400)  # cold kernel builds


@pytest.mark.gpu
@pytest.mark.parametrize("key", ("zero_cloud", "grid_cloud"))
def test_the_grid_cloud_gives_the_words_of_wrf_handed_the_same_cloud(key):
    """RunConfig.gf_grid_cloud (FQ39): 4.8.1's scheme with its driver's qc3d = qi3d = 0 read from the model instead."""
    cp = pytest.importorskip("cupy")
    from woof import wrf_exact
    from woof.core import gfl_873b414 as gfl

    # As in _replay: strict takes glibc 2.39's tgammaf, fast the correctly rounded one; the oracle holds WRF with each.
    gamma = "_glibc239" if wrf_exact.ENABLED and not wrf_exact.referee_correctly_rounded_trig() else ""
    data = np.load(ORACLE.with_name("gfl_wrf481_grid_cloud") / "columns.npz")
    surface = ("htop", "hbot", "xmb_shallow", "raincv", "pratec", "k22_shallow", "kbcon_shallow", "ktop_shallow")
    levels = ("gdc", "gdc2", "rthcuten", "rqvcuten", "rqccuten", "rqicuten", "rucuten", "rvcuten")
    moved = (data["zero_cloud" + gamma] != data["grid_cloud" + gamma]).any(axis=1)
    assert moved.sum() == 32
    for step in np.unique(data["itimestep"]):
        columns = np.flatnonzero(data["itimestep"] == step)
        shape = (columns.size, data["u"].shape[1])
        f = {}
        for n in gfl.FIELDS + (gfl.CLOUD_FIELDS if key == "grid_cloud" else ()):
            dtype = cp.int32 if n in gfl.INTEGER_FIELDS else cp.float32
            if n == "itimestep":
                f[n] = cp.asarray([step], dtype=dtype)
            elif n in gfl.SCALAR_FIELDS:
                f[n] = cp.asarray(data[n], dtype=dtype)
            elif n in surface + levels:
                f[n] = cp.zeros(shape[:1] if n in surface else shape, dtype=dtype)
            else:
                f[n] = cp.asarray(data[n][columns], dtype=dtype)
        gfl.launch_columns(f, ncol=columns.size, nz=shape[1] - 1, grid_cloud=key == "grid_cloud")
        got = np.concatenate([cp.asnumpy(f[n]).reshape(columns.size, -1).view(np.uint32) for n in surface + levels], axis=1)
        assert np.array_equal(got, data[key + gamma][columns])


@pytest.mark.gpu
@pytest.mark.parametrize("levels", (49, 95, 400))
def test_the_grid_cloud_on_thin_layers(levels):
    """Without cloud the switch gives WRF's words; with it and both other edits, as a forecast in correct mode runs
    the scheme, every column stays finite."""
    cp = pytest.importorskip("cupy")
    from woof.core import gfl_873b414 as gfl

    where = {} if levels == 49 else dict(
        oracle=ORACLE.with_name("gfl_wrf480_overflow"),
        files=(f"pre_{levels}", f"post_{levels}_crgamma", f"post_{levels}_glibc239"))
    got, want, *_ = _replay(cp, gfl, cloud=0.0, **where)
    for n in got:
        same = got[n].view(np.uint32) == want[n].view(np.uint32)
        if got[n].dtype.kind == "f":
            same |= np.isnan(got[n]) & np.isnan(want[n])        # 400 levels: WRF's own NaN columns, any NaN
        assert same.all(), n
    got = _replay(cp, gfl, cloud=1e-5, thin_layer_downdraft=True, closed_heat=True, **where)[0]
    for n in got:
        assert np.isfinite(got[n]).all(), n


@pytest.mark.gpu
def test_the_native_words_hold_in_fast_numerics():
    """Fast is the production default and the battery pins strict: the same words, NaN columns included, in a fast child."""
    pytest.importorskip("cupy")
    from _numerics_child import run
    run(__file__, ["test_gfl_replays_the_native_wrf480_columns_word_for_word",
                   "test_gfl_follows_the_referee_after_its_downdraft_gamma_overflows",
                   "test_the_thin_layer_downdraft_changes_only_the_columns_wrf_loses",
                   "test_the_grid_cloud_gives_the_words_of_wrf_handed_the_same_cloud",
                   "test_the_grid_cloud_on_thin_layers"], "fast", "0", timeout=5400)  # cold kernel builds


@pytest.mark.gpu
def test_a_run_hands_the_correction_to_the_kernel(monkeypatch):
    """The flags above are launch arguments: a run in correct mode passes them all, the budget in fast numerics only."""
    pytest.importorskip("cupy")
    from woof import numerics
    from woof.core import gfl_873b414 as gfl
    import test_gf_active_column_gpu as route
    given, launch = [], gfl.launch_lane_columns

    def seen(*args, **kwargs):
        given.append((kwargs.get("thin_layer_downdraft"), kwargs.get("closed_heat"), kwargs.get("grid_cloud")))
        return launch(*args, **kwargs)
    monkeypatch.setattr(gfl, "launch_lane_columns", seen)
    route._run(monkeypatch, None)
    assert given and set(given) == {(True, numerics.mode() == "fast", True)}
