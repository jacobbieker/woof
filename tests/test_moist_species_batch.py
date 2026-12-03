"""advance_scalars_stage's batched coupled update (moist._SpeciesBatch, one
bandwidth_glue.cu glue_update_scalars launch per set of species) stores the
words of the per-species update and ring exclusion it replaces, word for
word, and its slots stay inside the memory bound of woof.core.moist_batch."""

import numpy as np
import pytest

from woof.config import RunConfig

import _numerics_child


def _hostile(rng, shape):
    from test_moist import _hostile_f32
    return _hostile_f32(rng, int(np.prod(shape))).reshape(shape)


class _State:
    """The two things _SpeciesBatch asks of a DomainState."""

    def __init__(self, cp, shape):
        self.p = cp.zeros(shape, cp.float32)
        self._slots = {}

    def scratch(self, shape, name):
        return self._slots.setdefault(name, self.p.__class__(shape, np.float32))


@pytest.mark.gpu
@pytest.mark.parametrize("sz", [0, 1, 3])
@pytest.mark.parametrize("rows", [2, 3, 32])
def test_flush_matches_the_per_species_update(sz, rows):
    """Every flag combination (msft, clamp, ring) with and without physics and
    fixed tendencies, over hostile words (subnormals, signed zeros, NaN
    payloads, infinities), more species than rows so a full set flushes
    mid-stage, and one operand the table cannot take (strided)."""
    cp = pytest.importorskip("cupy")
    from woof.core import moist

    rng = np.random.default_rng(20261128 + 7 * sz + rows)
    nz, ny, nx = 5, 9, 11
    shape = (nz, ny, nx)

    def dev(s):
        return cp.asarray(_hostile(rng, s))

    c1h, c2h = dev((nz,)), dev((nz,))
    mu0, mu, msft = dev((ny * nx,)), dev((ny * nx,)), dev((ny * nx,))
    dt_eff = float(np.float32(20.0 / 3.0))
    cases = []
    for k in range(2 * 2 * 2 * 2 * 2):
        has_msf, clamp, ring, has_phys, has_fixed = (
            bool(k & 1), bool(k & 2), bool(k & 4), bool(k & 8), bool(k & 16))
        cases.append(dict(q=dev(shape), q0=dev(shape), tend=dev(shape),
                          physics=dev(shape) if has_phys else None,
                          fixed=dev(shape) if has_fixed else None,
                          msft=has_msf, clamp=clamp, ring=ring))
    # A strided q0 the table cannot take: add() runs it on the spot.
    wide = dev((nz, ny, 2 * nx))
    cases.append(dict(q=dev(shape), q0=wide[:, :, ::2], tend=dev(shape),
                      physics=None, fixed=None, msft=True, clamp=True,
                      ring=True))

    want = []
    for c in cases:
        q, tend = c["q"].copy(), c["tend"].copy()
        if c["ring"]:
            moist._exclude_specified_ring_advection(tend, sz)
        moist._update_scalar_in_place(
            q, c["q0"], tend, c1h, c2h, mu0, mu, dt_eff,
            msft=msft if c["msft"] else None, physics=c["physics"],
            fixed=c["fixed"], clamp=c["clamp"])
        want.append(q)

    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=3000., dy=3000., ztop=10000.,
                    dt=1., run_seconds=60., moist=True, mp_physics=10)
    batch = moist._SpeciesBatch(_State(cp, shape), cfg, rows, c1h=c1h,
                                c2h=c2h, mu0_row=mu0, mu_row=mu,
                                msft_row=msft, dt_eff=dt_eff, spec_zone=sz)
    for c in cases:
        tend_plane, _ = batch.reserve(fold=False)
        tend_plane[...] = c["tend"]
        batch.add(c["q"], c["q0"], tend_plane, msft=c["msft"],
                  physics=c["physics"], fixed=c["fixed"], clamp=c["clamp"],
                  ring=c["ring"])
    batch.flush()
    for k, (c, w) in enumerate(zip(cases, want)):
        got = cp.asnumpy(c["q"]).view(np.uint32)
        assert np.array_equal(got, cp.asnumpy(w).view(np.uint32)), k


def _morrison_state(cfg, seed):
    import cupy as cp
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest

    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: np.full_like(z, 300.),
                           cfg.p_surf, cfg.ztop)
    state = init_at_rest(cfg, coord, base)
    rng = np.random.default_rng(seed)
    shape = (cfg.nz, cfg.ny, cfg.nx)
    for name in ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni", "ns", "ng"):
        if getattr(state, name, None) is None:
            continue
        scale = 1e-2 if name.startswith("q") else 1e4
        value = cp.asarray(rng.uniform(0., scale, shape).astype(np.float32))
        getattr(state, name)[...] = value
        getattr(state, name + "0")[...] = value
    return state


def _fluxes(cp, state, seed):
    rng = np.random.default_rng(seed)
    return tuple(cp.asarray(rng.uniform(-3e4, 3e4, a.shape).astype(np.float32))
                 for a in (state.u, state.v, state.w))


@pytest.mark.gpu
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("budget_mb", ["", "1"])
def test_stage_words_match_the_per_species_loop(final, budget_mb, monkeypatch):
    """A whole Morrison stage, batched (every species in one set, and a
    1 MiB budget that splits the ten species into sets) against the
    per-species loop (WOOF_MOIST_SPECIES_BATCH_MB=0), on every transported
    field's words.  WRF-exact never batches."""
    cp = pytest.importorskip("cupy")
    from woof.core import moist, moist_batch
    from woof.wrf_exact import ENABLED as WRF_EXACT

    cfg = RunConfig(nx=40, ny=36, nz=12, dx=3000., dy=3000., ztop=12000.,
                    dt=10., run_seconds=60., moist=True, mp_physics=10)
    words = {}
    for mode in ("0", budget_mb):
        monkeypatch.setenv("WOOF_MOIST_SPECIES_BATCH_MB", mode)
        rows = moist_batch.species_batch_rows(cfg)
        assert (rows == 0) == (mode == "0" or WRF_EXACT), (mode, rows)
        if budget_mb == "1" and rows:
            assert rows < moist_batch._transported_count(cfg)
        state = _morrison_state(cfg, 3)
        ru, rv, ww = _fluxes(cp, state, 4)
        moist.advance_scalars_stage(state, cfg, ru, rv, ww,
                                    dt_eff=float(np.float32(10. / 3.)),
                                    final=final, apply_relax=True)
        words[mode] = {name: cp.asnumpy(getattr(state, name)).view(np.uint32)
                       for name in ("qv", "qc", "qr", "qi", "qs", "qg", "nr",
                                    "ni", "ns", "ng")
                       if getattr(state, name, None) is not None}
    assert words["0"].keys() == words[budget_mb].keys()
    for name, want in words["0"].items():
        assert np.array_equal(words[budget_mb][name], want), name


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_identity_holds_in_each_numerics_mode(numerics, exact):
    """The identity claims above, in fast, strict and WRF-exact child
    processes (tests/_numerics_child.py).  WRF-exact takes the per-species
    WRF route, so there it pins that the batch stays out of the way."""
    _numerics_child.run(__file__, ["test_flush_matches_the_per_species_update",
                                   "test_stage_words_match_the_per_species_loop"],
                        numerics, exact)


def test_rows_are_bounded_by_the_budget(monkeypatch):
    from woof.core import moist_batch

    cfg = RunConfig(nx=400, ny=360, nz=60, dx=3000., dy=3000., ztop=20000.,
                    dt=10., run_seconds=60., moist=True, mp_physics=10)
    field = 4 * 60 * 360 * 400
    for mb in ("", "64", "16", "0"):
        monkeypatch.setenv("WOOF_MOIST_SPECIES_BATCH_MB", mb)
        shapes = moist_batch.scratch_shapes(cfg)
        total = sum(int(np.prod(s)) * 4 for s in shapes.values())
        assert total <= moist_batch.budget_bytes()
        rows = moist_batch.species_batch_rows(cfg)
        if rows:
            assert 2 <= rows <= min(moist_batch.MAX_ROWS,
                                    moist_batch._transported_count(cfg))
            assert shapes[moist_batch.TEND_SLOT] == (rows, 60, 360, 400)
        else:
            assert shapes == {}
    monkeypatch.setenv("WOOF_MOIST_SPECIES_BATCH_MB", "")
    assert moist_batch._transported_count(cfg) == 10
    import woof.wrf_exact
    # WRF-exact mode never batches (moist_batch.species_batch_rows returns 0)
    # A large domain (state >= LARGE_DOMAIN_BYTES) is held to a sixty-fourth
    # of its own state.
    from woof.core.device_inventory import state_array_shapes
    state = 4 * sum(int(np.prod(s)) for s in state_array_shapes(cfg).values())
    assert state >= moist_batch.LARGE_DOMAIN_BYTES
    cap = min(256 << 20, state >> 6)
    expected = 0 if woof.wrf_exact.ENABLED else min(
        10, cap // (field * (2 if moist_batch.fold_planes(cfg) else 1)))
    if expected < 2:
        expected = 0
    assert moist_batch.species_batch_rows(cfg) == expected


def test_admission_shrinks_the_batch_to_the_card(monkeypatch):
    """A card the batched envelope overruns is priced with a smaller batch,
    down to none, and a card with room keeps the full one."""
    from woof.core import moist_batch, preflight
    from woof.core.preflight import EXTERNAL_MARGIN_BYTES

    cfg = RunConfig(nx=40, ny=36, nz=20, dx=3000., dy=3000., ztop=20000.,
                    dt=10., run_seconds=60., moist=True, mp_physics=10)
    assert moist_batch.species_batch_rows(cfg) >= 2
    seen = []

    class _Est:
        def __init__(self, nbytes):
            self.peak_envelope_bytes = nbytes
            self.alloc_estimate_bytes = 0

    def fake(exp, **kw):
        seen.append(moist_batch.budget_bytes())
        return _Est(1000 + (moist_batch.budget_bytes() >> 10))

    monkeypatch.setattr(preflight, "_estimate_experiment", fake)
    full = 1000 + (moist_batch.configured_budget_bytes() >> 10)
    roomy = preflight.estimate_experiment(
        None, card_free_bytes=full + EXTERNAL_MARGIN_BYTES)
    assert roomy.peak_envelope_bytes == full and len(seen) == 1
    seen.clear()
    tight = preflight.estimate_experiment(
        None, card_free_bytes=1000 + (32 << 10) + EXTERNAL_MARGIN_BYTES)
    assert tight.peak_envelope_bytes <= 1000 + (32 << 10)
    assert seen == sorted(seen, reverse=True) and seen[-1] <= 32 << 20
    seen.clear()
    none = preflight.estimate_experiment(
        None, card_free_bytes=EXTERNAL_MARGIN_BYTES)
    assert none.peak_envelope_bytes == 1000 and seen[-1] == 0
    assert moist_batch.budget_bytes() == moist_batch.configured_budget_bytes()
