# WOOF-OPTIN: gotm
"""GOTM in woof's E3SM v3.2.0 ocean, word for word against E3SM's step with its own GOTM.

    WOOF_ENABLE_GOTM=1 pixi run -e default python -m pytest optional/gotm/tests

The fixture is ``../oracle/cases.py``'s; ``WOOF_GOTM_SOURCE`` (GOTMcode at the commit in ../NOTICE.md) adds the check
that the kernels are the translation of that source.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from woof import optin

REASON = optin.unavailable_reason("gotm")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "oracle"))

import cases as gotm  # noqa: E402

TOP = ("diagnostics/vertViscTopOfCell", "diagnostics/vertDiffTopOfCell", "diagnostics/vertViscTopOfEdge",
       "state/gotmVertViscTopOfCell@2", "state/gotmVertDiffTopOfCell@2")


@pytest.fixture(scope="module", autouse=True)
def _device():
    import cupy as cp
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"no device: {error}")


@pytest.fixture(scope="module")
def reference():
    held = gotm.load()
    for name, ref in held.items():
        assert str(ref.pop("digest")) == gotm.digest(gotm.make_case(name)), f"{name}: not the fixture's inputs"
    negative = held.pop(gotm.NEGATIVE)
    assert set(held) == set(gotm.CASES)
    return {**held, gotm.NEGATIVE: negative}


def _different(out, ref):
    from woof.verify.measure_common import word_mismatches
    return {name: n for name in ref if (n := word_mismatches(out[name], ref[name]))}


@pytest.mark.parametrize("name", list(gotm.CASES))
def test_each_case_is_word_exact_in_exact_mode(tmp_path, reference, name):
    assert set(reference[name]) == set(gotm.KEEP)
    assert not _different(gotm.run_woof(gotm.make_case(name), tmp_path), reference[name])


def test_the_cases_differ_and_are_numbers(reference):
    seen = set()
    for name, ref in reference.items():
        if name == gotm.NEGATIVE:
            continue
        # a zero length at a boundary gives an infinite dissipation there, in E3SM too
        assert not any(np.isnan(ref[key]).any() for key in ref), name
        assert all(np.isfinite(ref[key][:-1]).all() for key in ref if "Diss" not in key and "Epsb" not in key), name
        seen.add(ref["state/gotmVertViscTopOfCell@2"].tobytes() + ref["state/gotmDissTopOfCell@2"].tobytes())
    assert len(seen) == len(gotm.CASES)


def test_columns_run_in_any_batch(tmp_path, reference, monkeypatch):
    from woof_gotm import mixing
    monkeypatch.setattr(mixing, "BATCH", 7)
    assert not _different(gotm.run_woof(gotm.make_case("keps_canuto_a"), tmp_path), reference["keps_canuto_a"])


@pytest.mark.parametrize(("name", "old", "new"), [
    ("keps_canuto_a", "V(F_EPS, i) = gotm_max(V(F_EPS, i), epslim);", ";"),
    ("mellor_yamada", "gotm_max(k_min, V(F_TKE, i))", "V(F_TKE, i)"),
    ("keps_quasi_waves", "return glibc_pow(", "return 0.5 * glibc_pow("),
])
def test_a_changed_kernel_is_seen(tmp_path, reference, monkeypatch, name, old, new):
    from woof_gotm import mixing
    source = mixing.module_source()
    head, mark, body = source.partition("#define COLUMN_ARGS")  # not the shared pow's own text
    assert old in body, old
    monkeypatch.setattr(mixing, "module_source", lambda: head + mark + body.replace(old, new))
    for cache in (mixing._module_on, mixing._model):
        cache.cache_clear()
    try:
        assert _different(gotm.run_woof(gotm.make_case(name), tmp_path), reference[name])
    finally:
        for cache in (mixing._module_on, mixing._model):
            cache.cache_clear()


def test_the_surface_correction_changes_the_top_interface_only(tmp_path, reference):
    """woof_e3sm_gotm_surface: E3SM's surface coefficients are another column's; no solve reads them."""
    name = "keps_canuto_a"
    out = gotm.run_woof(gotm.make_case(name), tmp_path, woof_e3sm_gotm_surface="zero")
    changed = _different(out, reference[name])
    assert changed and set(changed) <= set(TOP)
    cells = gotm.make_case(name)["dims"]["nCells"]
    for key in changed:
        assert np.array_equal(out[key][:, 1:], reference[name][key][:, 1:]), key
    assert not out["diagnostics/vertDiffTopOfCell"][:cells, 0].any()
    assert reference[name]["diagnostics/vertDiffTopOfCell"][:cells, 0].any()


def test_redis_vertical_term_survives_in_correct_mode(tmp_path, reference):
    """woof_e3sm_gotm_redi: E3SM adds Redi's k33 term first and GOTM zeroes it."""
    name, key = "keps_flux_waves", "diagnostics/vertDiffTopOfCell"
    out = gotm.run_woof(gotm.make_case(name), tmp_path, woof_e3sm_gotm_redi="keep")
    gain = out[key][:-1, 1:] - reference[name][key][:-1, 1:]
    assert (gain >= 0.0).all() and (gain > 0.0).any()
    assert not _different({key: out[key] for key in gotm.KEEP if "gotm" in key},
                          {key: reference[name][key] for key in gotm.KEEP if "gotm" in key})
    assert np.abs(out["tracers/activeTracers@2"] - reference[name]["tracers/activeTracers@2"])[:-1].max() > 0.0


def _up_and_down(nn, h, tke, i):
    """How far a parcel at interface ``i`` (from the bottom) can go: up, where its energy is used up with the buoyancy
    held through each layer; down, as GOTM sums it."""
    up = work = buoyancy = 0.0
    for j in range(i + 1, len(h)):
        buoyancy += nn[j - 1] * 0.5 * (h[j] + h[j - 1])
        if work + buoyancy * h[j] >= tke and j < len(h) - 1:
            up += (tke - work) / buoyancy
            break
        work += buoyancy * h[j]
        up += h[j]
    down = work = buoyancy = 0.0
    for j in range(i - 1, 0, -1):
        buoyancy += nn[j] * 0.5 * (h[j + 1] + h[j])
        work -= buoyancy * h[j]
        if work >= tke:
            if j == i - 1:
                down = np.sqrt(2.0 * tke / nn[i]) if nn[i] > 1e-8 else h[i]
            else:
                down -= (work - tke) / buoyancy
            break
        down += h[j]
    return up, down


def test_the_length_is_a_number_in_correct_mode(tmp_path, reference, monkeypatch):
    """woof_e3sm_gotm_length: E3SM's is the root of a negative number at a few interfaces, and spreads."""
    import cupy as cp
    woof_gotm = optin.load("gotm")
    build, given = woof_gotm.coefs_build, {}

    def coefs_build(**kw):
        given["h"], given["nn"] = (cp.asnumpy(x).copy() for x in (kw["layer_thickness"],
                                                                 kw["diagnostics"]["BruntVaisalaFreqTop"]))
        build(**kw)
    from woof.verify.measure_common import word_mismatches
    name, key = gotm.NEGATIVE, "state/gotmLengthTopOfCell@2"
    case, ref = gotm.make_case(name), reference[name]
    exact = gotm.run_woof(case, tmp_path)
    for field in gotm.KEEP:  # E3SM's words, and its NaNs in the same places (a NaN's sign is the processor's)
        bad = np.isnan(ref[field])
        assert np.array_equal(bad, np.isnan(exact[field])), field
        assert not word_mismatches(np.where(bad, 0.0, exact[field]), np.where(bad, 0.0, ref[field])), field
    monkeypatch.setattr(woof_gotm, "coefs_build", coefs_build)
    out = gotm.run_woof(case, tmp_path, woof_e3sm_gotm_length="layer")
    cells = case["dims"]["nCells"]
    assert not any(np.isnan(out[field][:-1]).any() for field in gotm.KEEP)
    bad = np.isnan(ref[key][:cells])
    assert bad.any() and np.isnan(ref["tracers/activeTracers@2"]).any()
    columns = bad.any(axis=1)
    for field in (f for f in gotm.KEEP if f.startswith(("state/gotm", "tracers/"))):
        assert not word_mismatches(out[field][:cells][~columns], ref[field][:cells][~columns]), field
    changed = ~bad & (out[key][:cells] != ref[key][:cells])
    lowest = case["pools"]["mesh"]["maxLevelCell"][:cells] - 1
    # at the lowest interface ld is zero: E3SM's -0.0 became the length of the least dissipation, every other column's 0
    assert all(k == lowest[c] and out[key][c, k] == 0.0 for c, k in zip(*np.nonzero(changed), strict=True))
    for c, k in zip(*np.nonzero(bad), strict=True):
        n = int(lowest[c]) + 1
        h = np.append(0.0, given["h"][c, :n][::-1])
        nn = np.append(0.0, given["nn"][c, :n][::-1])
        tke = out["state/gotmTKETopOfCell@2"][c, k]
        up, down = _up_and_down(nn, h, tke, n - k)
        limit = np.sqrt(2.0 * 0.53**2 * tke / nn[n - k]) if nn[n - k] > 0.0 else np.inf
        assert out[key][c, k] == pytest.approx(min(np.sqrt(up * down), limit), rel=1e-6)


@pytest.mark.parametrize("search", ["gotm", "energy"])
@pytest.mark.parametrize("name", ["bougeault_andre", gotm.NEGATIVE])
def test_the_length_stays_a_number_step_after_step(tmp_path, name, search):
    """Without the correction NaN spreads through both runs, the stable columns' too from the second step."""
    case = gotm.make_case(name)
    pools = case["pools"]
    for _ in range(4):
        out = gotm.run_woof(case, tmp_path, woof_e3sm_gotm_length="layer", woof_e3sm_gotm_length_search=search)
        assert not any(np.isnan(out[field][:-1]).any() for field in gotm.KEEP)
        for field in (*gotm.STATE, "normalVelocity", "layerThickness"):
            pools["state"][field] = out[f"state/{field}@2"].copy()
        pools["tracers"]["activeTracers"] = out["tracers/activeTracers@2"].copy()


def _by_energy(nn, h, tke, i):
    """How far a parcel at interface ``i`` (from the bottom) can go up and down: in each direction until its energy is
    used up, with the buoyancy held through each layer. Two rules are GOTM's: the last layer is taken whole, and a
    parcel stopped in its first layer goes sqrt(2 tke / N2), or that layer where there is no stratification."""
    out = []
    for layers, last, step in ((range(i + 1, len(h)), len(h) - 1, -1), (range(i, 0, -1), 1, 1)):
        far = work = buoyancy = 0.0
        for j in layers:
            face = j - 1 if step < 0 else j  # the interface the parcel enters layer j through
            buoyancy += nn[face] * 0.5 * (h[j] + h[j + step])
            if work + buoyancy * h[j] >= tke and j != last:
                if j != layers[0]:
                    far += (tke - work) / buoyancy
                else:
                    far = np.sqrt(2.0 * tke / nn[i]) if nn[i] > 1e-8 else h[i]
                break
            work += buoyancy * h[j]
            far += h[j]
        out.append(far)
    return out


@pytest.mark.parametrize("limited", [True, False])
@pytest.mark.parametrize("name", ["bougeault_andre", gotm.NEGATIVE])
def test_the_length_is_the_parcels_reach_in_correct_mode(tmp_path, monkeypatch, name, limited):
    """woof_e3sm_gotm_length_search: every interface's length against the two searches done here."""
    import cupy as cp
    woof_gotm = optin.load("gotm")
    from woof_gotm import mixing
    build, given = woof_gotm.coefs_build, {}

    def coefs_build(**kw):
        given["h"], given["nn"] = (cp.asnumpy(x).copy() for x in (kw["layer_thickness"],
                                                                 kw["diagnostics"]["BruntVaisalaFreqTop"]))
        build(**kw)
        given["scalars"] = mixing.model(kw["configs"], kw["length_layer"], kw["length_search"])[1]
    monkeypatch.setattr(woof_gotm, "coefs_build", coefs_build)
    case = gotm.make_case(name)
    if not limited:
        assert "length_lim = .true." in case["namelist"]
        case["namelist"] = case["namelist"].replace("length_lim = .true.", "length_lim = .false.")
    out = gotm.run_woof(case, tmp_path, woof_e3sm_gotm_length="layer", woof_e3sm_gotm_length_search="energy")
    assert all(np.isfinite(out[field][:-1]).all() for field in gotm.KEEP)
    v, seen = given["scalars"], 0
    assert bool(v["length_lim"]) == limited
    for c in range(case["dims"]["nCells"]):
        n = int(case["pools"]["mesh"]["maxLevelCell"][c])
        h, nn = (np.append(0.0, given[key][c, :n][::-1]) for key in ("h", "nn"))
        for i in range(1, n):
            tke = out["state/gotmTKETopOfCell@2"][c, n - i]
            length = np.sqrt(np.prod(_by_energy(nn, h, tke, i)))
            assert length > 0.0
            if limited and nn[i] > 0.0:
                length = min(length, np.sqrt(2.0 * v["galp"]**2 * tke / nn[i]))
            length = min(length, v["cde"] * tke**1.5 / v["eps_min"])
            assert out["state/gotmLengthTopOfCell@2"][c, n - i] == pytest.approx(length, rel=1e-6), (c, i)
            seen += 1
    assert seen > 100


def test_both_searches_agree_in_an_even_column():
    """The test's own rule: sqrt(2 tke / N2) either way at mid-depth, and never past the ends."""
    n, dz = 400, 0.1
    h, nn = np.full(n + 1, dz), np.full(n + 1, 1e-4)
    up, down = _by_energy(nn, h, 1.25e-3, n // 2)
    assert up == pytest.approx(down) == pytest.approx(5.0, abs=dz)
    assert _by_energy(nn, h, 1.25e-3, 1)[1] == pytest.approx(dz)


def test_the_length_correction_leaves_sound_columns_alone(tmp_path, reference):
    name = "bougeault_andre"
    assert not _different(gotm.run_woof(gotm.make_case(name), tmp_path, woof_e3sm_gotm_length="layer"), reference[name])


def test_the_corrections_are_on_in_correct_mode():
    from woof import quirk_corrections
    for key, exact, correct in (("woof_e3sm_gotm_surface", "module", "zero"), ("woof_e3sm_gotm_redi", "lost", "keep"),
                                ("woof_e3sm_gotm_length", "negative", "layer"),
                                ("woof_e3sm_gotm_length_search", "gotm", "energy")):
        assert quirk_corrections.option({"config_physics_mode": "exact"}, key) == exact
        assert quirk_corrections.option({}, key) == correct


def test_a_cold_start_takes_gotms_minimum_state(tmp_path):
    from woof_gotm import mixing
    case = gotm.make_case("keps_cold_start")
    path = tmp_path / "gotmturb.nml"
    path.write_text(case["namelist"], encoding="ascii")
    import cupy as cp
    n = case["dims"]["nCells"]
    state = {name: cp.full((n + 1, 3), 7.0) for name in mixing.STATE}
    mixing.cold_start(mesh={"nCellsArray": [n]}, state=state, configs={"config_gotm_namelist_file": str(path)})
    held = {name: cp.asnumpy(value) for name, value in state.items()}
    assert (held["gotmTKETopOfCell"][:n] == 1e-6).all() and (held["gotmVertViscTopOfCell"][:n] == 1e-6).all()
    assert all((value[n] == 7.0).all() for value in held.values())


def test_refusals_by_name(tmp_path):
    from woof.hex.errors import ConfigurationRefusal
    from woof.hex.mpas_ocean_e3sm import split_step

    def config(groups=None, text=None, **options):
        case = gotm.make_case("keps_canuto_a")
        path = tmp_path / "gotmturb.nml"
        path.write_text(gotm.namelist(groups or gotm.CASES["keps_canuto_a"][0]) if text is None else text,
                        encoding="ascii")
        return {**case["config"], "config_physics_mode": "exact", "config_gotm_namelist_file": str(path), **options}

    split_step.check_config(config())
    for match, bad in (
            ("config_use_cvmix", config(config_use_cvmix=True)),
            ("config_gotm_namelist_file", config(config_gotm_namelist_file=str(tmp_path / "none.nml"))),
            ("woof_e3sm_gotm_surface", config(woof_e3sm_gotm_surface="other")),
            ("woof_e3sm_gotm_redi", config(woof_e3sm_gotm_redi="other")),
            ("woof_e3sm_gotm_length", config(woof_e3sm_gotm_length="other")),
            ("woof_e3sm_gotm_length_search", config(woof_e3sm_gotm_length_search="other"))):
        with pytest.raises(ConfigurationRefusal, match=match):
            split_step.check_config(bad)
    keps = gotm.CASES["keps_canuto_a"][0]
    for match, groups in (("turb_method", {"turbulence": {"turb_method": 1}}),
                          ("len_scale_method", {"turbulence": {"turb_method": 3, "len_scale_method": 11}}),
                          ("epsb_method", {"scnd": {**keps["scnd"], "epsb_method": 2}}),
                          ("scnd_coeff", {"scnd": {**keps["scnd"], "scnd_coeff": 8}})):
        with pytest.raises(ConfigurationRefusal, match=match):
            split_step.check_config(config(gotm._with(keps, **groups)))
    whole = gotm.namelist(keps)
    for text in ("&turbulence\n/\n", *(whole.replace("&bc\n", f"&bc\n  {entry}\n") for entry in (
            "unknown = 1,", "ubc_type 2", "ubc_type(1) = 2,", "ubc_type = 1_4,", "ubc_type = 1 2,"))):
        with pytest.raises(ConfigurationRefusal, match="config_gotm_namelist_file"):
            split_step.check_config(config(text=text))


def test_columns_of_two_levels_are_refused(tmp_path):
    from woof.hex.errors import ConfigurationRefusal
    case = gotm.make_case("keps_canuto_a")
    case["pools"]["mesh"]["maxLevelCell"][0] = 2
    with pytest.raises(ConfigurationRefusal, match="fewer than three levels"):
        gotm.run_woof(case, tmp_path)


def test_the_kernels_are_the_sources_translation():
    source = os.environ.get("WOOF_GOTM_SOURCE")
    if not source:
        pytest.skip("WOOF_GOTM_SOURCE names no GOTM source")
    subprocess.run([sys.executable, str(ROOT / "tools" / "translate.py"), source, "--check"], check=True)
