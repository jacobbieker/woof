"""Rain and ice through a partial-depth band's interface (carry_fallout).

woof/core/partial_nest_fall.py: the parent's fallout through the interface,
measured per species in its microphysics, is what its levels above lost, and
the band's top level gains it over the parent step's child steps; Kessler
under Thompson takes it as rain with the heat of fusion.  Off, nothing is
bound; the default is on in correct mode.  Restart is tests/test_partial_nest_restart.py's falling case.
"""

from dataclasses import replace

import numpy as np
import pytest
from conftest import requires_gpu
from test_partial_nest_run import _skip_strict


@pytest.fixture(autouse=True)
def _unstable_schemes_run(monkeypatch):
    """A scheme refused for a runaway (UNSTABLE) keeps its tests of one step."""
    from woof.core import partial_nest_fall
    monkeypatch.setattr(partial_nest_fall, "UNSTABLE", {})


PAIRS = {"thompson": (8, 8), "kessler": (1, 1), "kessler_under_thompson": (8, 1),
         "thompson_aerosol": (28, 28), "thompson_hail": (38, 38), "morrison": (10, 10), "wsm6": (6, 6),
         "wdm5": (14, 14), "wdm6": (16, 16), "wdm7": (26, 26),
         "wsm3": (3, 3), "wsm5": (4, 4), "wsm7": (24, 24),
         "milbrandt": (9, 9), "nssl": (18, 18),
         "lin": (2, 2), "goddard": (7, 7), "sbu_ylin": (13, 13), "goddard_3ice": (97, 97),
         **{f"p3_{mp}": (mp, mp) for mp in (50, 51, 52, 53)}}
P3 = (50, 51, 52, 53)
INLINE = (2, 3, 4, 6, 7, 13, 14, 16, 24, 26, 97)
#: Their remap loses what falls in a column's top two levels.
OPEN_TOP = (6, 14, 16, 26)
#: falling_band's numbers per kg of their species.
NUMBER_PER_MASS = {8: {"qr": 1.5e6, "qi": 1e9},
                   28: {"qr": 1.5e6, "qi": 1e9, "qc": 1e11},
                   38: {"qr": 1.5e6, "qi": 1e9, "qc": 1e11, "qg": 1e6},
                   10: {"qr": 1.5e6, "qi": 1e9, "qs": 1e7, "qg": 1e6},
                   9: {"qr": 1.5e6, "qi": 1e9, "qs": 1e7, "qg": 1e6, "qh": 1e5},
                   18: {"qr": 1.5e6, "qi": 1e9, "qs": 1e7, "qg": 1e6, "qh": 1e5, "qc": 1e11},
                   50: {"qr": 1.5e6, "qi": 1e7},
                   **{mp: {"qr": 1.5e6, "qi": 1e7, "qc": 1e11} for mp in (51, 53)},
                   52: {"qr": 1.5e6, "qi": 1e7, "qi2": 1e6, "qc": 1e11},
                   2: {}, 3: {}, 4: {}, 6: {}, 7: {}, 13: {}, 24: {}, 97: {},
                   14: {"qr": 1.5e6}, 16: {"qr": 1.5e6}, 26: {"qr": 1.5e6}}
SURFACE = {3: "wsm3_conservative_surface", 4: "wsm5_conservative_surface",
           24: "wsm7_conservative_surface", 6: "wsm6_conservative_surface", 16: "wdm6_conservative_surface"}
WATER = ("qv", "qc", "qr", "qi", "qi2", "qs", "qg", "qh")
ICE = ("qi", "qi2", "qs", "qg", "qh")


def _water(state):
    return [n for n in WATER if getattr(state, n, None) is not None]


def falling_band(parent_mp, child_mp, *, build=None, **band):
    """The urban LES band (``build``'s, a function that returns it) with rain
    and ice in the parent above and below its interface."""
    from woof.core.partial_nest_fall import FALLING, NUMBER_OF
    from woof.verify.partial_nest_envelope import build_urban_les
    nest = (build or build_urban_les)(
        physics=dict(moist=True, moist_cq=True, mp_physics=parent_mp),
        child_physics=dict(mp_physics=child_mp),
        band_overrides=dict(dict(feedback=1), **band))[0]
    p, k = nest.parent, nest.k
    above = slice(k - 2, k + 4)
    p.qr[above] = 2e-3
    for name, q in {"qs": 5e-4, "qi": 1e-3 if parent_mp in P3 else 1e-4, "qi2": 5e-4, "qg": 1e-3, "qh": 5e-4}.items():
        if name in FALLING[parent_mp]:
            getattr(p, name)[above] = q
    if parent_mp in (9, 18) + P3:
        for name, number in NUMBER_OF[parent_mp].items():
            getattr(p, number)[above] = NUMBER_PER_MASS[parent_mp][name] * getattr(p, name)[above]
        if parent_mp == 18:
            p.qvolg[above], p.qvolh[above] = p.qg[above] / 500.0, p.qh[above] / 800.0
        for c in ("", "2")[:(parent_mp in P3) + (parent_mp == 52)]:     # half rime, 400 kg/m3
            getattr(p, "qir" + c)[above] = 0.5 * getattr(p, "qi" + c)[above]
            getattr(p, "qib" + c)[above] = getattr(p, "qir" + c)[above] / 400.0
        if parent_mp == 53:                      # (N Z)**0.5 of exponential spheres, 500 kg/m3
            p.qzi[above] = 0.0171 * p.qi[above]
    elif "qr" in NUMBER_OF[parent_mp]:
        p.nr[above] = 2e3
    if parent_mp == 3:                           # its cloud water is ice, and falls, below 0 C
        p.qc[above] = 1e-4
    if parent_mp not in (1, 9, 18) + INLINE + P3:
        p.ni[above] = 1e5
    if parent_mp == 10:
        p.ns[above], p.ng[above] = 5e3, 1e3
    if parent_mp == 38:
        p.ng[above], p.qvolg[above] = 1e3, 2e-6
    if parent_mp in (10, 18, 28, 38) + P3:            # cloud water falls there too, in cloudy air
        import cupy as cp
        thb = p.thb if p.thb.ndim == 3 else p.thb[:, None, None]
        theta, sat = (thb + p.thp)[above], 0.0
        for _ in range(3):                       # thp holds theta_m where the run does
            t = theta / (1.0 + 1.608 * sat * bool(nest.pcfg.use_theta_m)) * (p.p[above] / 1e5) ** 0.2857
            es = 611.2 * cp.exp(17.67 * (t - 273.15) / (t - 29.65))
            sat = 0.622 * es / (p.p[above] - es)
        p.qv[above] = sat
        p.qc[above] = 1e-3
        if parent_mp != 50:                      # its droplet number is a constant
            getattr(p, NUMBER_OF[parent_mp].get("qc", "nc"))[above] = 1e8
    p.qr[above, :, ::2] *= np.float32(0.5)       # not uniform, in x or in y
    p.qr[above, ::3] *= np.float32(0.7)
    return nest


def _freeze(nest):
    """Air above the interface cold enough for the scheme's ice.  WSM3's ``qc``
    is ice, and falls, below 0 C only."""
    if int(nest.pcfg.mp_physics) == 3:
        nest.parent.thp[nest.k - 2:] -= 60.0
    if int(nest.pcfg.mp_physics) == 9:
        # WRF loses cloud ice above 0 C: it empties qi, then limits the melt to what
        # qi holds (module_mp_milbrandt2mom.F:2042 and 2607-2615).  So -1.5 C, every level:
        # above the -3 to -8 C where riming makes splinters.
        p, above = nest.parent, slice(nest.k - 2, None)
        thb = p.thb if p.thb.ndim == 3 else p.thb[:, None, None]
        cold = 271.65 / (p.p[above] / 1e5) ** 0.2857
        if nest.pcfg.use_theta_m:
            cold = cold * (1.0 + 1.608 * p.qv[above])
        p.thp[above] = cold - thb[above]
    return nest


def _host(a):
    import cupy as cp
    return cp.asnumpy(a).astype(np.float64)


def _column_water(s):
    """Water of each column of a state (kg m-2)."""
    mu = _host(s.mub2d) + _host(s.mup)
    mass = ((_host(s.c1h)[:, None, None] * mu + _host(s.c2h)[:, None, None])
            * np.abs(_host(s.dnw))[:, None, None]) / 9.81
    return sum((mass * _host(getattr(s, n))).sum(axis=0) for n in _water(s))


def _water_above(nest):
    """Dry-mass weighted water above the interface per footprint cell (Pa)."""
    p, w = nest.parent, nest.fall.window
    # The parent's own dry layer mass, not the one the flux is formed with.
    mu = (_host(p.mub2d) + _host(p.mup))[w[1:]]
    mass = ((_host(p.c1h)[w[0], None, None] * mu + _host(p.c2h)[w[0], None, None])
            * np.abs(_host(p.dnw))[w[0], None, None])
    return sum((mass * _host(getattr(p, n)[w])).sum(axis=0) for n in _water(p))


def test_what_is_not_measured_is_refused_by_name():
    from types import SimpleNamespace as NS
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_fall import refuse
    with pytest.raises(PartialNestRefused, match="wrf_39_noaa"):
        refuse(*(NS(mp_physics=28, thompson_version="wrf_39_noaa"),) * 2)
    with pytest.raises(PartialNestRefused, match="p3_backend"):
        refuse(*(NS(mp_physics=50, p3_backend="reference"),) * 2)
    for conserves in (True, False):
        wdm7 = NS(mp_physics=26, wdm7_version="wrf_481", wdm7_rain_fall_conserves_water=conserves)
        if conserves:
            refuse(wdm7, wdm7)
        else:
            with pytest.raises(PartialNestRefused, match="wdm7_rain_fall_conserves_water = false"):
                refuse(wdm7, wdm7)
    for pair in PAIRS.values():
        refuse(NS(mp_physics=pair[0]), NS(mp_physics=pair[1]))
    for pair in ((5, 5), (4, 6), (28, 8), (1, 8)):
        with pytest.raises(PartialNestRefused, match="carry_fallout"):
            refuse(NS(mp_physics=pair[0]), NS(mp_physics=pair[1]))


def test_milbrandt_yau_is_refused_with_the_reason(tmp_path, monkeypatch):
    """Its two-way band made 1.2 kg/kg of hail at its top and stopped the run."""
    from types import SimpleNamespace as NS
    from woof.config import RunConfig
    from woof.core import partial_nest_fall as fall
    from woof.core.partial_nest import PartialNestRefused
    from test_partial_nest_run import _band
    monkeypatch.undo()                           # the schemes a run refuses
    assert set(fall.UNSTABLE) == {9}
    with pytest.raises(PartialNestRefused, match="mp_physics 9: .*without limit"):
        fall.refuse(NS(mp_physics=9), NS(mp_physics=9))
    my = RunConfig(nx=30, ny=30, nz=20, dx=1e3, dy=1e3, ztop=1e4, dt=6.0,
                   run_seconds=60.0, moist=True, mp_physics=9)
    if not _exact():
        on, note = fall.default_choice(_band(feedback=1), my, my)
        assert not on and "without limit" in note
        assert "turns it on" not in note and "Leave the key out" not in note
    # A checkpoint written with the key says that it cannot go on.
    from woof.core.model import restart_identity_payload
    from woof.io import restart
    written = _loaded(tmp_path, "k_top = 21, carry_fallout = true", mp=9)
    parts = {"experiment_identity": restart_identity_payload(written)}
    monkeypatch.setattr(restart, "read_restart_header",
                        lambda path: {"experiment_fingerprint_components": parts})
    for asked in (written, _loaded(tmp_path, mp=9)):
        with pytest.raises(PartialNestRefused, match="cannot be resumed; start a new forecast"):
            fall.keep_checkpoint_fallout(asked, tmp_path / "c.npz")


def _exact():
    from woof import correct_mode
    return correct_mode.STRICT or correct_mode.exact_run()


def test_a_kessler_band_that_takes_the_fallout_holds_its_parent():
    from types import SimpleNamespace as NS
    from woof.core.partial_nest import band_holds_parent, two_way_kept_ice_note
    from test_partial_nest_run import _band
    kessler, thompson = NS(mp_physics=1, nest_keeps_parent_ice=True), NS(mp_physics=8)
    on = _band(carry_fallout=True)
    assert band_holds_parent(on, thompson, kessler)
    assert two_way_kept_ice_note(on, thompson, kessler) is None
    for band, child in ((_band(), kessler), (_band(carry_fallout=True, feedback=0), kessler),
                        (on, NS(mp_physics=8, nest_keeps_parent_ice=True)),
                        (on, NS(mp_physics=1, nest_keeps_parent_ice=False))):
        assert not band_holds_parent(band, thompson, child)
    assert "carry_fallout = true" in two_way_kept_ice_note(_band(), thompson, kessler)[0]
    zeroed = NS(mp_physics=1, nest_keeps_parent_ice=False)
    assert "nest_keeps_parent_ice = true" in two_way_kept_ice_note(on, thompson, zeroed)[0]


def _loaded(tmp_path, table="k_top = 21", d02="", mp=8):
    from test_experiment import _write
    from woof.experiment import load_experiment
    return load_experiment(_write(
        tmp_path, shared=f"moist = true\nmoist_cq = true\nmp_physics = {mp}",
        d02=f"partial_nest = {{ {table} }}\n{d02}"))


def test_the_default_follows_the_mode_and_the_schemes(tmp_path, monkeypatch):
    _skip_strict()
    from woof import correct_mode
    from woof.config import RunConfig
    from woof.core.model import restart_identity_payload
    from woof.core.partial_nest_fall import default_choice
    from test_partial_nest_run import _band
    thompson = RunConfig(nx=30, ny=30, nz=20, dx=1e3, dy=1e3, ztop=1e4, dt=6.0,
                         run_seconds=60.0, moist=True, mp_physics=8)
    kessler, ferrier, dry = (replace(thompson, mp_physics=n) for n in (1, 5, 0))
    band = _band(feedback=1)
    assert default_choice(band, thompson, thompson) == (True, None)
    assert default_choice(band, kessler, kessler) == (True, None)
    assert default_choice(band, thompson, kessler) == (True, None)
    zeroed = replace(kessler, nest_keeps_parent_ice=False)
    on, note = default_choice(band, thompson, zeroed)
    assert not on and "nest_keeps_parent_ice = false" in note
    assert default_choice(_band(feedback=0), thompson, zeroed) == (True, None)
    on, note = default_choice(band, ferrier, ferrier)
    assert not on and "are lost" in note and "from the parent too" in note
    assert "not measured for mp_physics 5" in note and "full-depth nest" in note
    # WSM6's kernel measures at one level per column: of two bands over the
    # same columns the second one goes without, as before.
    wsm6 = replace(thompson, mp_physics=6)
    first = replace(band, k_top=band.k_top + 2, carry_fallout=True)
    on, note = default_choice(band, wsm6, wsm6, (first,))
    assert not on and "different k_top" in note
    beside = replace(first, i_parent_start=first.i_parent_start + first.nx // first.parent_grid_ratio)
    for other in (beside, replace(first, carry_fallout=False), replace(first, k_top=band.k_top)):
        assert default_choice(band, wsm6, wsm6, (other,)) == (True, None)
    assert default_choice(band, thompson, thompson, (first,)) == (True, None)
    for mp in (3, 4, 9, 13, 14, 18, 50, 51, 52, 53):
        wdm = replace(thompson, mp_physics=mp)
        on, note = default_choice(band, wdm, wdm)
        assert not on and "carry_fallout = true turns it on" in note
        assert "not measured" not in note
    for mp in (2, 6, 7, 10, 16, 24, 26, 28, 38, 97):
        scheme = replace(thompson, mp_physics=mp)
        assert default_choice(band, scheme, scheme) == (True, None)
    assert "from the parent too" not in default_choice(_band(feedback=0), ferrier, ferrier)[1]
    assert default_choice(band, dry, dry) == (False, None)
    exact = replace(thompson, woof_quirk_corrections="none")
    assert default_choice(band, exact, exact) == (False, None)
    with monkeypatch.context() as m:
        m.setenv(correct_mode.EXACT_RUN_ENV, "1")
        assert default_choice(band, thompson, thompson) == (False, None)
    faithful = _loaded(tmp_path, d02='woof_quirk_corrections = "none"')
    assert faithful.domain(2).partial_nest.carry_fallout is False
    # Through the loader: what the file says wins, and off keeps the identity
    # of a checkpoint written before the key.
    off = _loaded(tmp_path, "k_top = 21, carry_fallout = false")
    assert off.domain(2).partial_nest.carry_fallout is False
    assert "carry_fallout" not in repr(restart_identity_payload(off))
    assert _loaded(tmp_path).domain(2).partial_nest.carry_fallout is True
    assert _loaded(tmp_path, mp=4).domain(2).partial_nest.carry_fallout is False
    with pytest.raises(Exception, match="carry_fallout with mp_physics 5"):
        default_on = _loaded(tmp_path, "k_top = 21, carry_fallout = true", mp=5)
        from woof.core.partial_nest_fall import refuse
        refuse(default_on.domain(1).run, default_on.domain(2).run)


def test_a_resume_keeps_the_checkpoints_setting(tmp_path, monkeypatch):
    from woof.core.model import restart_identity_payload
    from woof.core.partial_nest import PartialNestRefused
    from woof.core.partial_nest_fall import keep_checkpoint_fallout
    from woof.io import restart
    from woof.prepared_domain_tree_forecast import sealed_extension_identity_components
    off = _loaded(tmp_path, "k_top = 21, carry_fallout = false")
    on = _loaded(tmp_path, "k_top = 21, carry_fallout = true")
    assert keep_checkpoint_fallout(on, None) is on
    unset = _loaded(tmp_path)                     # on by default
    unset_off = _loaded(tmp_path, d02='woof_quirk_corrections = "none"')
    assert unset.domain(2).partial_nest == on.domain(2).partial_nest
    sealed = sealed_extension_identity_components
    for written, asked in ((off, unset), (on, unset_off), (on, on), (on, unset), (off, off)):
        for parts in ({"experiment_identity": restart_identity_payload(written)},
                      sealed(written, {})):
            monkeypatch.setattr(restart, "read_restart_header",
                                lambda path: {"experiment_fingerprint_components": parts})
            kept = keep_checkpoint_fallout(asked, tmp_path / "c.npz")
            assert (kept.domain(2).partial_nest.carry_fallout
                    is written.domain(2).partial_nest.carry_fallout)
            if asked is not unset_off:
                assert restart_identity_payload(kept) == restart_identity_payload(written)
                assert sealed(kept, {}) == sealed(written, {})
    for written, asked in ((off, on), (on, off)):
        header = {"experiment_identity": restart_identity_payload(written)}
        monkeypatch.setattr(restart, "read_restart_header",
                            lambda path: {"experiment_fingerprint_components": header})
        with pytest.raises(PartialNestRefused, match="sets carry_fallout"):
            keep_checkpoint_fallout(asked, tmp_path / "c.npz")


def test_a_resume_without_the_fallout_warns_of_the_kept_ice(tmp_path, monkeypatch):
    from woof import explain
    from woof.core.model import restart_identity_payload
    from woof.core.partial_nest_fall import keep_checkpoint_fallout
    from woof.io import restart
    said = []
    monkeypatch.setattr(explain, "warn", lambda text, **k: said.append(text))
    child = "mp_physics = 1\nnest_keeps_parent_ice = true"
    on = _loaded(tmp_path, d02=child)
    assert on.domain(2).partial_nest.carry_fallout and int(on.domain(2).partial_nest.feedback)
    parts = {"experiment_identity": restart_identity_payload(
        _loaded(tmp_path, "k_top = 21, carry_fallout = false", d02=child))}
    monkeypatch.setattr(restart, "read_restart_header",
                        lambda path: {"experiment_fingerprint_components": parts})
    for two_way in (0, 1):                        # [experiment] feedback
        said.clear()
        keep_checkpoint_fallout(replace(on, feedback=two_way), tmp_path / "c.npz")
        assert "the resumed run keeps it" in said[0] and len(said) == 1 + two_way
    assert "keeps its own ice" in said[1]


def test_woof_go_resumes_a_run_recorded_with_the_other_setting(tmp_path):
    from woof.experiment import experiment_config_document
    from woof.go_cli import _setting_differences
    recorded = experiment_config_document(_loaded(tmp_path, "k_top = 21, carry_fallout = false"))
    _loaded(tmp_path)
    (config,) = tmp_path.glob("*.toml")
    assert _setting_differences(config, recorded) == []
    _loaded(tmp_path, "k_top = 20")
    assert [d.split(":")[0] for d in _setting_differences(config, recorded)] == [
        "domains[1].partial_nest.k_top"]


def test_a_bundle_serves_either_setting(tmp_path):
    from woof.ingest.prepared_cache import (compare_prepared_domain_config,
                                            prepared_domain_config_identity)
    off, on = (prepared_domain_config_identity(
        _loaded(tmp_path, f"k_top = 21, carry_fallout = {v}").domain(2)) for v in ("false", "true"))
    assert off == on
    older = dict(off, partial_nest=dict(off["partial_nest"], carry_fallout=False))
    assert compare_prepared_domain_config(older, on)[1] == []


@requires_gpu
@pytest.mark.gpu
def test_off_binds_nothing():
    _skip_strict()
    from woof.core.partial_nest_fall import ATTR
    nest = falling_band(8, 8)
    assert nest.fall is None and not hasattr(nest.parent, ATTR)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_the_band_gains_what_the_parent_drops(pair):
    _skip_strict()
    from woof.core.constants import CP, P0, RCP
    from woof.core.microphysics import apply as apply_microphysics
    from woof.core.partial_nest_fall import LFUS, NUMBER_OF, fields_of
    parent_mp, child_mp = PAIRS[pair]
    nest = _freeze(falling_band(parent_mp, child_mp, carry_fallout=True))
    fall, c = nest.fall, nest.child
    before = _water_above(nest)
    apply_microphysics(nest.parent, nest.pcfg, float(nest.pcfg.dt))
    lost = before - _water_above(nest)
    flux = {n: _host(v) for n, v in fall.flux.items()}
    fell = sum(v for n, v in flux.items() if n in WATER)
    # Columns only exchange water through their faces: the levels above lost
    # what fell, whatever changed phase there.
    assert fell.min() > 0.0
    np.testing.assert_allclose(fell, lost, rtol=2e-3)
    if parent_mp != 1:
        assert all(flux[n].max() > 0.0 for n in ("qr",) + ICE if n in flux)
        for q, n in NUMBER_OF[parent_mp].items():
            if q == "qc" and parent_mp in (28, 38):
                # Thompson's cloud water settles in the lowest 500 m only.
                assert not flux[q].any() and not flux[n].any()
                continue
            assert (flux[n][flux[q] > 0] > 0).all()
            # Each number falls with its own species: a few times off its
            # number per mass above at most, where the species differ by tens.
            here = flux[q] > 1e-3 * flux[q].max()
            per_mass = NUMBER_PER_MASS[parent_mp][q]
            if (parent_mp, q) == (9, "qi"):      # new crystals and riming change it before they fall
                at = (nest.k,) + nest.fall.window[1:]
                per_mass = (_host(getattr(nest.parent, n)[at]) / _host(getattr(nest.parent, q)[at]))[here]
            ratio = flux[n][here] / flux[q][here] / per_mass
            assert 0.1 < ratio.min() and ratio.max() < 10.0, (q, n, ratio.min(), ratio.max())
        if parent_mp == 38:
            np.testing.assert_allclose(flux["qvolg"], 2e-3 * flux["qg"], rtol=0.1)
        if parent_mp == 18:                      # filled at 500 and 800 kg/m3
            np.testing.assert_allclose(flux["qvolg"] * 500.0, flux["qg"], rtol=0.15)
            np.testing.assert_allclose(flux["qvolh"] * 800.0, flux["qh"], rtol=0.15)
        if parent_mp in P3:                      # filled as half rime
            for cat in ("", "2")[:1 + (parent_mp == 52)]:
                assert flux["ni" + cat].max() > 0.0
                np.testing.assert_allclose(flux["qir" + cat], 0.5 * flux["qi" + cat], rtol=0.3)
                np.testing.assert_allclose(flux["qib" + cat] * 400.0, flux["qir" + cat], rtol=0.3)
        if parent_mp == 53:                      # Z itself, not the (N Z)**0.5 of the state
            per_mass = flux["qzi"] / flux["qi"] / (0.0171 ** 2 / NUMBER_PER_MASS[53]["qi"])
            assert 0.5 < per_mass.min() and per_mass.max() < 10.0, (per_mass.min(), per_mass.max())
        if parent_mp in (10, 18) + P3:
            assert flux["qc"].max() > 0.0

    top, r = nest.k - 1, nest.band.parent_grid_ratio
    names = [n for n in dict.fromkeys(WATER + fields_of(parent_mp) + ("thp",)) if getattr(c, n, None) is not None]
    if parent_mp == 53:                          # as much ice there as enters, of another Z per N
        c.qi[top], c.ni[top], c.qzi[top] = 2e-6, 10.0, 5e-8
    old = {n: _host(getattr(c, n)) for n in names}
    exner = (_host(c.p[top]) / P0) ** RCP
    for _ in range(fall.ratio + 1):               # one too many adds nothing
        fall.enter()
    gain = {n: _host(getattr(c, n)) - old[n] for n in names}
    for n in names:                               # the top level alone, no ring
        assert not gain[n][:top].any(), n
        assert not gain[n][top][0].any() and not gain[n][top][:, -1].any(), n
    mass = ((_host(c.c1h)[top] * (_host(c.mub2d) + _host(c.mup)) + _host(c.c2h)[top])
            * abs(float(c.dnw[top])))
    inner = (slice(1, -1), slice(1, -1))
    entered = np.kron(fell, np.ones((r, r)))
    got = sum(gain[n][top] for n in names if n in WATER) * mass
    np.testing.assert_allclose(got[inner], entered[inner], rtol=2e-3)
    if child_mp == parent_mp:
        assert not gain["thp"].any()
        if parent_mp == 53:                      # held as (N Z)**0.5; Z is what enters
            ni, was = _host(c.ni), old["ni"]
            assert flux["qzi"].min() > 0.0
            gain["qzi"] = _host(c.qzi) ** 2 / np.maximum(ni, 1e-14) - old["qzi"] ** 2 / np.maximum(was, 1e-14)
        for n in fields_of(parent_mp):
            np.testing.assert_allclose((gain[n][top] * mass)[inner],
                                       np.kron(flux[n], np.ones((r, r)))[inner],
                                       rtol=2e-2, atol=1e-6 * max(flux[n].max(), 1e-30))
        return
    ice = np.kron(sum(flux[n] for n in ICE if n in flux), np.ones((r, r)))
    heat = -gain["thp"][top] * exner * CP * mass
    np.testing.assert_allclose(heat[inner], LFUS * ice[inner], rtol=2e-2)


def test_wsm6_compiles_its_own_text_without_a_band():
    from woof.core import kernels, physics_fast
    fall = ((kernels.WSM6_FALL_DEFINE, 1),)
    for tier in ((), (("WSM6_PLM_SURFACE", 1),)):
        text = kernels.module_source_int_defines("wsm6", tier)
        assert "kfall" not in text and "fallout" not in text
        measured = kernels.module_source_int_defines("wsm6", tier + fall)
        assert measured.count("fall_level[col]") == 1
        # What the tier rewrites: a signature, a call and a loop's brace.
        gone = {line.strip() for line in text.splitlines()} - {
            line.strip() for line in measured.splitlines()}
        assert gone == {"float *ws, int col0)", "wsb, (int)blockDim.x);",
                        "for (int k = 0; k < nz; ++k)"}
        for call in ("wsm6_nislfv(nz, c, denc", "wmax(rq1[k] / denk, 0.0f)"):
            assert measured.count(call) == text.count(call) > 0
    fast = (("WSM6_FAST_F32", 1), ("WSM6_MIN_BLOCKS", 5))
    assert "kfall" not in physics_fast.unit_source("wsm6", fast)
    assert physics_fast.unit_source("wsm6", fast + fall).count("fall_level[col]") == 1


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("dt", [None, 300.0])
@pytest.mark.parametrize("mp", INLINE)
def test_measuring_an_inline_scheme_leaves_its_words(mp, fast, dt, monkeypatch):
    """With and without the band's measurement, one step and one of several
    minor steps, in the ordinary and the fast unit."""
    if mp not in (6, 24) and fast:
        pytest.skip("only WSM6 and WSM7 have a fast unit")
    _skip_strict()
    from woof.core import regional_speed
    from woof.core.microphysics import apply as apply_microphysics
    from woof.core.partial_nest_fall import ATTR, INLINE_ATTR
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda *a, **k: fast)
    end = []
    for measured in (True, False):
        nest = _freeze(falling_band(mp, mp, carry_fallout=measured))
        p = nest.parent
        assert hasattr(p, ATTR) is hasattr(p, INLINE_ATTR) is measured
        apply_microphysics(p, nest.pcfg, dt or float(nest.pcfg.dt))
        end.append({n: _host(getattr(p, n)) for n in _water(p) + ["thp"] + [r for r in ("effc", "effi", "effs") if hasattr(p, r)]}
                   | {n: _host(v) for n, v in p._scratch.items() if n.startswith("mp_")})
        if measured:
            assert all(v.max() > 0.0 for v in nest.fall.flux.values())
    for n in end[0]:
        np.testing.assert_array_equal(end[0][n], end[1][n], err_msg=n)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp", INLINE)
def test_each_species_of_an_inline_scheme_is_booked_as_itself(mp):
    """Parent columns that hold one falling species each: that species is
    what falls there.  And the band's own call runs the open-top unit."""
    _skip_strict()
    from woof.core.microphysics import apply as apply_microphysics
    from woof.core.partial_nest_fall import FALLING, OPEN_TOP_ATTR
    nest = _freeze(falling_band(mp, mp, carry_fallout=True))
    assert getattr(nest.child, OPEN_TOP_ATTR) and not hasattr(nest.parent, OPEN_TOP_ATTR)
    p, above, species = nest.parent, slice(nest.k - 2, nest.k + 4), FALLING[mp]
    for n, name in enumerate(species):
        q = getattr(p, name)
        q[...] = 0.0
        q[above, :, n::len(species)] = 1e-3
    apply_microphysics(p, nest.pcfg, float(nest.pcfg.dt))
    flux = {n: _host(v) for n, v in nest.fall.flux.items()}
    total, first = sum(flux[n] for n in species), nest.fall.window[2].start
    for n, name in enumerate(species):
        mine = slice((n - first) % len(species), None, len(species))
        assert (flux[name][:, mine] > 0.9 * total[:, mine]).all(), name
        assert total[:, mine].min() > 0.0, name


@pytest.mark.parametrize("unit,tier", [
    ("wdm6", ()), ("wdm6", (("WDM6_PLM_SURFACE", 1),)), ("wdm5", ()), ("wdm5", (("WDM5_KMAX", 256),)),
    ("wdm5", (("WDM5_KMAX", 512), ("GPUWM_COLUMN_WORKSPACE", 1))),
    ("wdm7", (("WDM6_KMAX", 64), ("WDM_HAIL", 1))),
    ("wdm7", (("WDM6_KMAX", 512), ("GPUWM_COLUMN_WORKSPACE", 1), ("WDM_HAIL", 1))),
    ("wsm3", ()), ("wsm3", (("WSM3_KMAX", 512), ("GPUWM_COLUMN_WORKSPACE", 1))),
    ("wsm5", (("WSM5_KMAX", 64), ("WSM6_FAST_F32", 1))), ("wsm7", (("WSM7_KMAX", 64),)),
    ("lin", ()), ("lin", (("LIN_KMAX", 512),)), ("sbu_ylin", ()), ("gsfcgce", ()), ("gsfcgce4ice", ()),
    ("milbrandt2", ())])
def test_a_column_unit_keeps_its_own_text_without_a_band(unit, tier):
    from woof.core import kernels
    fall, top = ((kernels.BAND_FALL_DEFINE, 1),), ((kernels.BAND_OPEN_TOP_DEFINE, 1),)
    text = kernels.module_source_int_defines(unit, tier)
    assert "kfall" not in text and "fall_level" not in text
    for table, asked in ((kernels.BAND_FALL_EDITS, fall), (kernels.BAND_OPEN_TOP_EDITS, top)):
        if unit not in table:
            with pytest.raises(ValueError, match="not a tier"):
                kernels.module_source_int_defines(unit, tier + asked)
            continue
        band = kernels.module_source_int_defines(unit, tier + asked)
        # What each edit takes out of the text is what it says, and no more.
        gone = {line.strip() for line in text.splitlines()} - {line.strip() for line in band.splitlines()}
        said = [line.strip() for old, _ in table[unit] for line in old.splitlines() if line.strip()]
        other = [line for line in gone if not any(part in line for part in said)]
        assert all("gpuwm_col0" in line for line in other) and len(other) <= 1
    with pytest.raises(ValueError, match="not a tier"):
        kernels.module_source_int_defines("wsm6", fall)


def test_only_the_open_top_tier_changes_wsm6s_remap():
    from woof.core import kernels, physics_fast
    old, new = kernels.WSM6_OPEN_TOP_EDIT
    tier = ((kernels.WSM6_OPEN_TOP_DEFINE, 1),)
    fast = (("WSM6_FAST_F32", 1), ("WSM6_MIN_BLOCKS", 5))
    for source, base in ((kernels.module_source_int_defines, ()), (physics_fast.unit_source, fast)):
        for more in ((), ((kernels.WSM6_FALL_DEFINE, 1),)):
            plain, open_top = source("wsm6", base + more), source("wsm6", base + more + tier)
            assert plain.count(old) == 1 and new not in plain
            assert open_top.count(new) == 1 and old not in open_top


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("filled", [True, False])
@pytest.mark.parametrize("mp", OPEN_TOP)
def test_an_open_top_keeps_the_columns_water(mp, fast, filled, monkeypatch):
    """Graupel up to the last level: WRF's remap loses what falls in the top
    two levels and the tier keeps it, as does the ordinary unit where repairs
    are compiled (woof.physics_repairs).  With those levels empty the tier gives
    WRF's words."""
    if mp not in (6, 24) and fast:
        pytest.skip("only WSM6 and WSM7 have a fast unit")
    _skip_strict()
    from woof.core import regional_speed
    from woof.core.microphysics import apply as apply_microphysics
    from woof.core.partial_nest_fall import OPEN_TOP_ATTR
    from woof.physics_repairs import repairs_on
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda *a, **k: fast)
    end = []
    for open_top in (False, True):
        nest = falling_band(mp, mp, carry_fallout=False)
        c, cfg = nest.child, replace(nest.ccfg, **({SURFACE[mp]: True} if mp in SURFACE else {}))
        c.qs[...] = 5e-4
        if mp != 14:
            c.qg[...] = 2e-3
        if not filled:
            for n in _water(c)[1:]:
                getattr(c, n)[-6:] = 0.0
            c.qv[-6:] *= 0.2
        if open_top:
            setattr(c, OPEN_TOP_ATTR, True)
        before = _column_water(c)
        apply_microphysics(c, cfg, float(cfg.dt))
        rain = _host(c._scratch["mp_rainnc"])
        end.append(((_column_water(c) + rain - before) / before,
                    {n: _host(getattr(c, n)) for n in _water(c) + ["thp"]}))
    (wrf, words), (kept, tier_words) = end
    assert np.abs(kept).max() < 1e-4
    if filled and repairs_on():
        assert np.abs(wrf).max() < 1e-4           # FALL_FINDS_LID: the ordinary unit keeps it too
    elif filled:
        assert wrf[5:-5, 5:-5].max() < -1e-3      # the ring keeps its words
    else:
        for n in words:
            np.testing.assert_array_equal(words[n], tier_words[n], err_msg=n)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp", sorted({pair[0] for pair in PAIRS.values()}))
def test_what_enters_the_top_level_falls_out_of_it(mp):
    """Rain in the band's last level alone: some of it is a level lower after
    one call, and the column keeps its water."""
    _skip_strict()
    from woof.core.microphysics import apply as apply_microphysics
    from woof.core.partial_nest_fall import NUMBER_OF
    nest = falling_band(mp, mp, carry_fallout=True)
    c, top = nest.child, nest.k - 1
    for n in _water(c)[1:]:
        getattr(c, n)[...] = 0.0
    c.qr[top] = 2e-3
    if "qr" in NUMBER_OF[mp]:
        getattr(c, NUMBER_OF[mp]["qr"])[top] = 2e3
    before = _column_water(c)
    apply_microphysics(c, nest.ccfg, float(nest.ccfg.dt))
    inner = (slice(5, -5), slice(5, -5))
    q, rain = _host(c.qr), _host(c._scratch["mp_rainnc"])
    assert q[top][inner].max() < 2e-3 and q[top - 1][inner].min() > 1e-6
    assert np.abs((_column_water(c) + rain - before) / before)[inner].max() < 2e-3


# Fall speeds (m/s) that 1 g/kg of each kind (0.1 g/kg of cloud ice) can have.
# P3's second category (qi2) holds large unrimed crystals here: snow's speeds.
FALL_SPEED = {"qi": (0.1, 1.5), "qi2": (0.3, 2.5), "qs": (0.3, 2.5), "qg": (1.0, 12.0), "qh": (2.0, 20.0)}


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mp", sorted({pair[0] for pair in PAIRS.values()} - {1, 3}))
def test_ice_in_the_top_level_falls_out_of_it(mp):
    """As above for each kind of ice the scheme lets fall, alone, at -15 C:
    every one has its own fall loop.  The column is dry, so all water in the
    level below fell there, also what sublimated since."""
    _skip_strict()
    from woof.core.microphysics import apply as apply_microphysics
    from woof.core.partial_nest_fall import FALLING, NUMBER_OF
    nest = falling_band(mp, mp, carry_fallout=True)
    c, top, dt = nest.child, nest.k - 1, float(nest.ccfg.dt)
    thb = c.thb if c.thb.ndim == 3 else c.thb[:, None, None]
    phb = _host(c.phb if c.phb.ndim == 1 else c.phb[:, 20, 20])
    depth = float(phb[top + 1] - phb[top]) / 9.81
    inner = (slice(5, -5), slice(5, -5))
    kinds = [n for n in ICE if n in FALLING[mp]]
    assert kinds
    for n in kinds:
        c.thp[...] = 258.15 / (c.p / 1e5) ** 0.2857 - thb
        for name in _water(c) + [m for m in NUMBER_OF[mp].values() if m]:
            getattr(c, name)[...] = 0.0
        for volume in ("qvolg", "qvolh"):
            if getattr(c, volume, None) is not None:
                getattr(c, volume)[...] = 0.0
        amount = 1e-3 if n != "qi" else 1e-4
        getattr(c, n)[top] = amount
        number = NUMBER_OF[mp].get(n)
        if number is not None:
            getattr(c, number)[top] = NUMBER_PER_MASS[mp][n] * amount
        if n == "qg" and getattr(c, "qvolg", None) is not None:
            c.qvolg[top] = amount / 500.0
        if n == "qh" and getattr(c, "qvolh", None) is not None:
            c.qvolh[top] = amount / 800.0
        before, rained = _column_water(c), _host(c._scratch["mp_rainnc"]).copy()
        apply_microphysics(c, nest.ccfg, dt)
        below = sum(_host(getattr(c, name))[top - 1][inner] for name in _water(c))
        speed = below / amount * depth / dt
        slow, fast = FALL_SPEED[n]
        assert slow < speed.min() and speed.max() < fast, (n, speed.min(), speed.max())
        rain = _host(c._scratch["mp_rainnc"]) - rained
        # Against what fell, not against the column: one step moves < 1 %.
        lost = ((_column_water(c) + rain - before) / before)[inner] * amount / below
        assert np.abs(lost).max() < 0.05, (n, np.abs(lost).max())


@requires_gpu
@pytest.mark.gpu
def test_p3s_fused_path_measures_the_same_fallout():
    """``p3_backend = "fused"`` runs other launches: the same bits must fall."""
    _skip_strict()
    from dataclasses import replace
    from woof.core.microphysics import apply as apply_microphysics
    flux = {}
    for backend in ("cuda", "fused"):
        nest = falling_band(53, 53, carry_fallout=True)
        apply_microphysics(nest.parent, replace(nest.pcfg, p3_backend=backend), float(nest.pcfg.dt))
        flux[backend] = {n: _host(v) for n, v in nest.fall.flux.items()}
    assert flux["fused"]["qi"].min() > 0.0
    for n, v in flux["cuda"].items():
        np.testing.assert_array_equal(flux["fused"][n], v, err_msg=n)


@requires_gpu
@pytest.mark.gpu
def test_a_number_per_volume_is_carried_per_kilogram():
    """Milbrandt-Yau and NSSL let numbers per m3 fall (their masses are per
    kg): a level's loss is divided by its own density, not the interface's."""
    _skip_strict()
    from woof.core.partial_nest_fall import after, before
    nest = falling_band(9, 9, carry_fallout=True)
    fall, p, k = nest.fall, nest.parent, nest.k
    p.alt[k:] = np.float32(0.8)
    p.alt[k + 1] = np.float32(1.6)
    p.qr[k:], p.nr[k:] = np.float32(1e-3), np.float32(1e3)
    before(p)
    p.qr[k:k + 2] -= np.float32(2e-4)
    p.nr[k] -= np.float32(100.0)
    p.nr[k + 1] -= np.float32(50.0)
    after(p)
    mass = _host(fall.mass)[:2, 0, 0]
    np.testing.assert_allclose(_host(fall.flux["qr"]), 2e-4 * (mass[0] + mass[1]), rtol=1e-3)
    np.testing.assert_allclose(_host(fall.flux["nr"]), 100 * 0.8 * mass[0] + 50 * 1.6 * mass[1], rtol=1e-3)


@requires_gpu
@pytest.mark.gpu
def test_the_graupel_volume_is_counted_at_the_interfaces_density():
    """Its fallout adds up over dz and not over mass: what leaves the last
    level of a column whose density halves is the flux at that level times
    the density at the interface."""
    _skip_strict()
    import cupy as cp
    from woof.core.constants import G
    nest = falling_band(38, 38, carry_fallout=True)
    fall, p, k = nest.fall, nest.parent, nest.k
    nz = p.qg.shape[0]
    alt = cp.linspace(1.0, 2.0, nz - k, dtype=np.float32)
    p.alt[k:] = alt[:, None, None]
    volume = cp.zeros_like(p.qg)
    fall.before_tendencies({"qvolg": volume}, 0)
    out, dt = 1e-6, 5.0                           # m/s m3/kg out of the last level
    volume[-1] = -out * G / (fall.mass[-1, 0, 0] * alt[-1])
    fall.after_tendencies({"qvolg": volume}, 0, dt)
    np.testing.assert_allclose(_host(fall.flux["qvolg"]), out * dt * G, rtol=1e-5)


@requires_gpu
@pytest.mark.gpu
def test_morrisons_fallout_does_not_depend_on_its_column_chunks(monkeypatch):
    _skip_strict()
    from woof.core import morrison, morrison_constants
    from woof.core.microphysics import apply as apply_microphysics
    flux = []
    for chunk in (None, 37):
        if chunk:
            for module in (morrison, morrison_constants):
                monkeypatch.setattr(module, "work_chunk_columns", lambda ncol, nz=None: chunk)
        nest = falling_band(10, 10, carry_fallout=True)
        apply_microphysics(nest.parent, nest.pcfg, float(nest.pcfg.dt))
        flux.append({n: _host(v) for n, v in nest.fall.flux.items()})
    for n, whole in flux[0].items():
        assert whole.max() > 0.0, n
        np.testing.assert_array_equal(whole, flux[1][n])


@requires_gpu
@pytest.mark.gpu
def test_the_held_parent_keeps_its_words_below_the_interface():
    """The parent's scheme leaves the levels and columns a Kessler band feeds
    back as they were, runs above them and beside them as without the hold,
    and drops the same water through the interface."""
    _skip_strict()
    from types import SimpleNamespace as NS
    from woof.core.microphysics import apply as apply_microphysics
    from woof.core.nest_held import ATTR, window
    from woof.core.partial_nest_run import PartialNestCoupler
    names = [n for n in WATER if n != "qh"] + ["ni", "nr", "thp"]      # Thompson 8 has no hail
    end, flux, start = {}, {}, {}
    for held in (False, True):
        nest = falling_band(8, 1, carry_fallout=True)
        p = nest.parent
        node = NS(state=nest.child, cfg=NS(grid_id=2, run=nest.ccfg))
        coupler = PartialNestCoupler(nest, node=node)
        assert coupler.holds_parent_microphysics
        k, js, is_ = window(coupler)[1]
        assert k == slice(0, nest.k)
        if held:
            setattr(p, ATTR, (window(coupler),))
        start = {n: _host(getattr(p, n)) for n in names}
        apply_microphysics(p, nest.pcfg, float(nest.pcfg.dt))
        end[held] = {n: _host(getattr(p, n)) for n in names}
        end[held]["rain"] = _host(p.existing_scratch("mp_rainnc"))
        flux[held] = {n: _host(v) for n, v in nest.fall.flux.items()}
    for n in names:
        inside = np.zeros(start[n].shape, bool)
        inside[k, js, is_] = True
        assert (end[True][n][inside] == start[n][inside]).all(), n
        assert (end[True][n][~inside] == end[False][n][~inside]).all(), n
    assert (end[False]["qr"][k, js, is_] != start["qr"][k, js, is_]).any()
    assert not end[True]["rain"][js, is_].any()
    for n in flux[True]:
        assert (flux[True][n] == flux[False][n]).all(), n


@requires_gpu
@pytest.mark.gpu
def test_the_parents_rain_under_a_holding_band_is_the_bands():
    """Through execute_experiment: RAINNC under the band is the mean of the
    band's, and RAINNCV what the band rained in the last parent step."""
    _skip_strict()
    from test_partial_nest_restart import _tree
    from woof.core.model import execute_experiment
    from woof.core.nest_held import surface_window
    nest = falling_band(8, 1, carry_fallout=True)
    nest.child.qr[:3] = 2e-3
    totals = []
    model = _tree((nest,), name="held", seconds=6.0, restart_s=6.0, time_step=0, fract=(3, 10))
    coupler = model.node(2).coupler
    commit = coupler.feedback_commit

    def noted(node):
        commit(node)
        totals.append(_host(nest.child.existing_scratch("mp_rainnc")))
    coupler.feedback_commit = noted
    execute_experiment(model, validate_state=False, pool_trim_per_period=False)
    slc = surface_window(coupler)
    r = nest.band.parent_grid_ratio

    def mean(a):
        a = a.reshape(a.shape[0] // r, r, a.shape[1] // r, r).mean(axis=(1, 3))
        j0, i0 = nest.band.j_parent_start - 1, nest.band.i_parent_start - 1
        whole = np.zeros((nest.pcfg.ny, nest.pcfg.nx))
        whole[j0:j0 + a.shape[0], i0:i0 + a.shape[1]] = a
        return whole[slc]
    rain = _host(nest.parent.existing_scratch("mp_rainnc"))[slc]
    assert rain.min() > 0.0
    np.testing.assert_allclose(rain, mean(totals[-1]), rtol=1e-5)
    np.testing.assert_allclose(_host(nest.parent.existing_scratch("mp_rainncv"))[slc],
                               mean(totals[-1] - totals[-2]), rtol=1e-3, atol=1e-6)


@requires_gpu
@pytest.mark.gpu
def test_the_parents_reflectivity_under_a_band_is_its_schemes():
    """A band feeds no 3-D diagnostic back, so the parent's REFL_10CM is not
    held, whether its slot existed before the call or not."""
    _skip_strict()
    from woof.core.microphysics import _capture_spec_zone_ring, _restore_spec_zone_ring
    nest = falling_band(8, 1, carry_fallout=True)
    p, k = nest.parent, nest.k
    held = (("nest2", (slice(0, k), slice(2, 4), slice(2, 5)), (2, 3)),)
    qr = _host(p.qr)
    for _ in range(2):                            # no slot at first, then one
        saved, slots = _capture_spec_zone_ring(p, (), held)
        p.qr[...] = 7.0
        p.scratch(p.qr.shape, "refl_10cm")[...] = 7.0
        _restore_spec_zone_ring(p, (held[0][1],), saved, slots)
        assert (_host(p.existing_scratch("refl_10cm")) == 7.0).all()
        now = _host(p.qr)
        assert (now[held[0][1]] == qr[held[0][1]]).all()
        assert (now[k:] == 7.0).all()


@requires_gpu
@pytest.mark.gpu
def test_rain_rising_out_of_a_holding_band_leaves_at_the_bands_value():
    _skip_strict()
    from types import SimpleNamespace as NS
    import cupy as cp
    from woof.core.partial_nest_run import ChildTop
    for child_mp in (1, 8):
        nest = falling_band(8, child_mp, carry_fallout=True)
        c, top = nest.child, nest.k - 1
        assert nest.holds_parent is (child_mp == 1)
        ww = cp.full((nest.k + 1,) + c.mup.shape, -2.0, dtype=cp.float32)
        ww[:, :, ::2] = 3.0                       # every other column sinks
        for name in ("qv", "qr"):
            getattr(c, name)[top] = 2e-3
        nest.q_above[...] = 0.0                   # frozen above
        ChildTop.scalars_before(NS(nest=nest), 0, ww)
        mean = float(nest.iface.fnp) * np.float32(2e-3)
        up = {n: _host(nest.q_flux[nest.species.index(n)])[:, 1::2] / -2.0 for n in ("qv", "qr")}
        down = _host(nest.q_flux[nest.species.index("qr")])[:, ::2] / 3.0
        np.testing.assert_allclose(up["qv"], mean, rtol=1e-5)
        np.testing.assert_allclose(up["qr"], 2e-3 if child_mp == 1 else mean, rtol=1e-5)
        np.testing.assert_allclose(down, mean, rtol=1e-5)
