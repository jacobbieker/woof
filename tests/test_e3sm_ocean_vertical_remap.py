"""The E3SM ocean lane's vertical remap without its external library.

E3SM remaps with PPR, whose licence keeps it out of this repository
(woof/hex/mpas_ocean_e3sm/vertical_remap.py), so these tests hold what is
here: the refusals, the add-on's door, and the grids and velocities of a step
run with a stand-in add-on. The remap's own words are held by the add-on's
tests (branch addon/ppr).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean_e3sm import split_step, vertical_remap
from woof.verify import e3sm_ocean_split_step_oracle as oo

ROOT = Path(__file__).resolve().parents[1]
REMAP = {"config_vert_advection_method": "remap"}
STAND_IN = '''
INTERFACE = {interface}
CALLS = []


def remap(fields, depth_now, depth_new, top, bottom, *, order, limiter):
    """Leaves every field as it is, and keeps what it was given."""
    CALLS.append(([f.shape for f in fields], *(a.get() for a in (depth_now, depth_new, top, bottom)), order, limiter))
'''


@pytest.fixture
def add_on(tmp_path, monkeypatch):
    """Writes a stand-in add-on, names it in the environment and pins its digest."""
    def install(interface=vertical_remap.INTERFACE, name="addon"):
        package = tmp_path / name / "woof_ppr"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(STAND_IN.format(interface=interface))
        monkeypatch.setenv("WOOF_ENABLE_PPR", "1")
        monkeypatch.setenv("WOOF_PPR_DIR", str(tmp_path / name))
        monkeypatch.setattr(vertical_remap, "DIGEST", vertical_remap.digest(tmp_path / name))
        return tmp_path / name

    monkeypatch.setattr(sys, "path", list(sys.path))
    held = sys.modules.pop("woof_ppr", None)
    vertical_remap._load.cache_clear()
    yield install
    vertical_remap._load.cache_clear()
    sys.modules.pop("woof_ppr", None)
    if held is not None:
        sys.modules["woof_ppr"] = held


def _config(**extra):
    return {**oo.make_case("remap", "split_defaults", {})["config"], **REMAP, **extra}


def test_the_remap_is_refused_with_its_terms_and_source(monkeypatch):
    monkeypatch.delenv("WOOF_ENABLE_PPR", raising=False)
    monkeypatch.delenv("WOOF_PPR_DIR", raising=False)
    with pytest.raises(ConfigurationRefusal, match="config_vert_advection_method") as caught:
        split_step.check_config(_config())
    text = str(caught.value)
    for said in ("no compensation", "arrangement with its author", "addon/ppr", "WOOF_ENABLE_PPR=1", "WOOF_PPR_DIR"):
        assert said in text, said
    split_step.check_config(_config(config_vert_advection_method="flux-form"))


def test_the_door_checks_the_directory_the_digest_and_the_interface(add_on, tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_ENABLE_PPR", "1")
    monkeypatch.delenv("WOOF_PPR_DIR", raising=False)
    with pytest.raises(ConfigurationRefusal, match="WOOF_PPR_DIR is not set"):
        vertical_remap.addon()
    monkeypatch.setenv("WOOF_PPR_DIR", str(tmp_path / "none"))
    with pytest.raises(ConfigurationRefusal, match="holds no woof_ppr package"):
        vertical_remap.addon()
    root = add_on()
    code = root / "woof_ppr" / "__init__.py"
    held = code.read_text()
    code.write_text(held + "# another word\n")
    with pytest.raises(ConfigurationRefusal, match="not the one this version is tested with"):
        vertical_remap.addon()
    code.write_text(held)
    before = list(sys.path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WOOF_PPR_DIR", "addon")  # checked once: a later chdir does not lose it
    module = vertical_remap.addon()
    monkeypatch.chdir(root)
    assert vertical_remap.addon() is module and sys.path == before
    add_on(name="second")
    with pytest.raises(ConfigurationRefusal, match="already imported from"):
        vertical_remap.addon()


def test_another_interface_is_refused(add_on):
    add_on(interface=vertical_remap.INTERFACE + 1)
    with pytest.raises(ConfigurationRefusal, match="has interface"):
        vertical_remap.addon()


def test_what_e3sm_or_the_lane_does_not_run_is_refused_by_name(add_on):
    add_on()
    split_step.check_config(_config())
    for knob, value in (("config_vert_advection_method", "other"), ("config_vert_remap_order", 4),
                        ("config_remap_limiter", "other"), ("config_vert_remap_interval", 2),
                        ("config_use_freq_filtered_thickness", True)):
        with pytest.raises(ConfigurationRefusal, match=knob):
            split_step.check_config(_config(**{knob: value}))
    with pytest.raises(ConfigurationRefusal, match="RK4"):
        split_step.check_config(_config(config_time_integrator="RK4"))


@pytest.mark.parametrize("extra", [{}, oo.AB2_BASE, oo.SI_BASE], ids=["split", "ab2", "si"])
def test_a_step_hands_over_the_z_star_grids(add_on, extra):
    pytest.importorskip("cupy")
    add_on()
    case = oo.make_case("remap", "split_defaults", {**REMAP, **extra, "config_vert_remap_order": 5,
                                                    "config_remap_limiter": "weno"})
    out = split_step.run_case(case)
    calls = sys.modules["woof_ppr"].CALLS
    (edge_shapes, *edges), (cell_shapes, now, new, top, bottom, order, limiter) = calls
    m, vm = case["pools"]["mesh"], case["pools"]["verticalMesh"]
    nc, ne, nl = (case["dims"][k] for k in ("nCells", "nEdges", "nVertLevels"))
    assert edge_shapes == [(ne, nl)] and cell_shapes == [(nc, nl, case["dims"]["nTracers"])]
    assert (order, limiter) == (5, "weno") == tuple(edges[4:])
    lag, h = out["state/layerThicknessLag@2"], out["state/layerThickness@2"]
    assert (h[-1] == 0).all()
    for c in range(nc):
        k0, k1 = top[c] - 1, bottom[c]
        assert (now[c, k1:] == m["bottomDepth"][c]).all() and (new[c, k1:] == m["bottomDepth"][c]).all()
        total = lag[c, k0:k1].sum()
        np.testing.assert_allclose(h[c, k0:k1], vm["restingThickness"][c, k0:k1] * total / m["bottomDepth"][c],
                                   rtol=1e-13)
        assert (h[c, :k0] == 0).all() and (h[c, k1:] == 0).all()
        assert now[c, k0] == new[c, k0]
        np.testing.assert_allclose(np.diff(now[c, k0:k1 + 1]), lag[c, k0:k1], rtol=1e-9)
        # the vertical velocity is the interfaces' move over the step
        w = (np.cumsum(lag[c, k0:k1][::-1]) - np.cumsum(h[c, k0:k1][::-1]))[::-1] / case["dt"]
        np.testing.assert_allclose(out["diagnostics/vertVelocityTop"][c, k0:k1], w, atol=1e-10)
    e_now, e_new, e_top, e_bottom = edges[:4]
    cells = np.asarray(m["cellsOnEdge"]) - 1
    for e in np.flatnonzero(e_bottom >= e_top):
        k0, k1 = e_top[e] - 1, e_bottom[e]
        a, b = cells[e]
        np.testing.assert_allclose(np.diff(e_new[e, k0:k1 + 1]), 0.5 * (h[a, k0:k1] + h[b, k0:k1]), rtol=1e-9)
        assert e_now[e, k1] == now[a, k1] and e_new[e, k1] == new[a, k1]
    # the layers are Lagrangian: nothing crosses them
    assert (out["diagnostics/vertAleTransportTop"] == 0).all()


def test_no_part_of_the_library_is_in_the_repository_or_a_distribution():
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "optional", "woof", "tools", "tests"],
                            capture_output=True, text=True)
    if listed.returncode:
        pytest.skip("not a git checkout")
    files = listed.stdout.split()
    assert files
    assert [f for f in files if f.startswith("optional/ppr/") or "ppr_1d" in f or "woof_ppr" in f] == []
    for f in files:
        if f.startswith(("optional/", "woof/", "tools/e3sm", "tools/mpas")) and f.endswith(
                (".py", ".cu", ".cuh", ".F90", ".f90", ".F", ".cpp", ".rs")):
            text = (ROOT / f).read_text(encoding="utf-8", errors="ignore").lower()
            assert not any(routine in text for routine in ("rmap1d", "imap1d", "pqmfn", "ppmfn", "wenoi")), f


def test_an_add_on_placed_in_the_checkout_stays_out_of_git_and_the_distributions():
    if not (ROOT / "RELEASE-EXCLUDE.txt").is_file() or not (ROOT / ".gitignore").is_file():
        pytest.skip("needs the development tree")
    assert "/optional/ppr/" in (ROOT / ".gitignore").read_text().splitlines()
    # setup.py drops these from every wheel and sdist
    assert "optional/ppr/**" in (ROOT / "RELEASE-EXCLUDE.txt").read_text().splitlines()
