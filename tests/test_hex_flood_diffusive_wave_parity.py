"""woof.hex.flood.diffusive_wave against the gfortran oracle of t-route's pinned diffusive.f90.

The fixture (tests/fixtures/flood/diffusive_wave/cases.npz, tools/flood_oracle/diffusive_wave) holds five
synthetic networks: one reach, a compound-floodplain reach driven over bankfull, a Y junction with normal and
with given outlet depth, and an eleven-reach tree (eight routed, three boundary reaches).  Exact mode must
give the oracle's binary64 words at every node and step.  The word tests here run on the host lane
(WOOF_BACKEND=host: the CUDA source compiled as host C++); tests/test_hex_flood_diffusive_wave_gpu.py runs
the same comparison on CUDA and Metal.  The rest needs no device.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from woof.hex.flood import diffusive_wave as dw

FIXTURE = Path(__file__).parent / "fixtures" / "flood" / "diffusive_wave"
CASES = ("single", "floodplain", "y_junction", "y_junction_given_depth", "tree")
FIELDS = ("discharge", "depth", "elevation", "initial_elevation")


def load_case(name):
    data = np.load(FIXTURE / "cases.npz")
    prefix = f"{name}/"
    case = {key[len(prefix):]: data[key] for key in data.files if key.startswith(prefix)}
    network = {key[4:]: value for key, value in case.items() if key.startswith("net_")}
    return network, case


def run_case(name, mode="exact"):
    """Every step's (discharge, depth, elevation, initial elevation) on the installed backend, host arrays."""
    import cupy as cp
    network, case = load_case(name)
    model = dw.DiffusiveWaveNetwork(network, dt=float(case["dt"]), mode=mode, dsbc=int(case["dsbc"]))
    out = {key: [] for key in FIELDS}
    for step in range(case["lateral"].shape[0]):
        depth = cp.asarray(case["downstream_depth"][step]) if int(case["dsbc"]) == 1 else None
        q, d = model.step(cp.asarray(case["lateral"][step]), cp.asarray(case["upstream"][step]), depth)
        model.check()
        out["discharge"].append(q.get())
        out["depth"].append(d.get())
        out["elevation"].append(model.water_surface.get())
        out["initial_elevation"].append(model.initial_water_surface.get())
    return {key: np.stack(value) for key, value in out.items()}, case


def mismatches(got, case):
    bad = []
    for key in FIELDS:
        want = case[key]
        differ = got[key].view(np.uint64) != want.view(np.uint64)
        if differ.any():
            step, node = np.argwhere(differ)[0]
            bad.append(f"{key}: {int(differ.sum())} words differ, first step {step} node {node}: "
                       f"{got[key][step, node]!r} vs oracle {want[step, node]!r}")
    return bad


def _host_lane():
    pytest.importorskip("cupy")
    from woof import backend
    if backend.active() != "host":
        pytest.skip("the host lane (WOOF_BACKEND=host); devices: tests/test_hex_flood_diffusive_wave_gpu.py")


def test_fixture_is_the_recorded_oracle_output():
    sums = dict(reversed(line.split()) for line in (FIXTURE / "SHA256SUMS").read_text().splitlines() if line)
    assert hashlib.sha256((FIXTURE / "cases.npz").read_bytes()).hexdigest() == sums["cases.npz"]
    build = (FIXTURE / "oracle-build.txt").read_text()
    assert "-g -O2 -fPIC -fbounds-check" in build
    assert "f63dc35b6634eeb1f97929705f69598c14885e7540fe4957633db661b478591b" in build


@pytest.mark.parametrize("name", CASES)
def test_exact_mode_is_the_oracle_word_for_word_on_the_host_lane(name):
    _host_lane()
    got, case = run_case(name)
    assert not mismatches(got, case)


def test_correct_mode_equals_exact_where_no_correction_applies():
    """One reach, normal-depth outlet, positive flows: C1-C3 change nothing, so the words are the oracle's."""
    _host_lane()
    got, case = run_case("single", mode="correct")
    assert not mismatches(got, case)


def _run(network, case, mode):
    import cupy as cp
    model = dw.DiffusiveWaveNetwork(network, dt=float(case["dt"]), mode=mode)
    out = []
    for step in range(case["lateral"].shape[0]):
        q, d = model.step(cp.asarray(case["lateral"][step]), cp.asarray(case["upstream"][step]))
        model.check()
        out.append(np.stack([q.get(), d.get()]))
    return np.stack(out)


def test_correct_mode_floors_each_reach_at_its_own_bottom_node():
    """The source floors reach j's initial water surface at node ncomp_j of the outlet reach (C1).  With a
    weir in the outlet reach that floor is above the tributaries' water, so exact and correct mode part;
    correct mode stays finite."""
    _host_lane()
    network, case = load_case("tree")
    network = {key: value.copy() for key, value in network.items()}
    top = network["reach_node_offsets"][-2]
    network["bed_elevation"][top + 2:top + 6] += 6.0
    exact, correct = _run(network, case, "exact"), _run(network, case, "correct")
    assert np.isfinite(correct).all()
    assert (exact.view(np.uint64) != correct.view(np.uint64)).any()


def test_correct_mode_runs_where_exact_mode_refuses():
    _host_lane()
    _, case = load_case("tree")
    network = _shorter_outlet(_tree())
    case = {**case, "lateral": case["lateral"][:, :network["bed_elevation"].size]}
    got = _run(network, case, "correct")
    assert np.isfinite(got).all() and (got[:, 0] > 0).all()


def _tree():
    network, _ = load_case("tree")
    return network


def _shorter_outlet(network):
    """The tree with its outlet reach cut from 8 nodes to 3 (other reaches have up to 6)."""
    offsets = network["reach_node_offsets"].copy()
    keep = np.r_[0:offsets[-2] + 3]
    out = {key: (value[keep] if value.shape == network["bed_elevation"].shape else value.copy())
           for key, value in network.items()}
    offsets[-1] = offsets[-2] + 3
    out["reach_node_offsets"] = offsets
    return out


def test_exact_mode_refuses_reaches_longer_than_the_outlet_reach():
    network = _shorter_outlet(_tree())
    with pytest.raises(NotImplementedError, match=r"oldY\(ncomp, nlinks\).*C1"):
        dw.plan(network, mode="exact")
    dw.plan(network, mode="correct")


def test_a_boundary_reach_cannot_be_an_outlet():
    """So the last reach (the largest index) is always routed, and the source's floor reach exists."""
    network, _ = load_case("single")
    network = dict(network)
    network["reach_node_offsets"] = np.r_[network["reach_node_offsets"], network["reach_node_offsets"][-1]]
    network["reach_downstream"] = np.r_[network["reach_downstream"], -1]
    with pytest.raises(ValueError, match="boundary reach 2 is an outlet"):
        dw.plan(network, mode="correct")


def test_exact_mode_refuses_given_depth_with_several_outlets():
    network, _ = load_case("y_junction")
    network = dict(network)
    network["reach_downstream"] = np.array([2, 3, -1, 4, -1])
    with pytest.raises(NotImplementedError, match="C3"):
        dw.plan(network, mode="exact", dsbc=1)
    dw.plan(network, mode="exact", dsbc=2)
    dw.plan(network, mode="correct", dsbc=1)


@pytest.mark.parametrize("option", dw.NOT_PORTED)
def test_options_not_ported_are_refused_by_name(option):
    network, _ = load_case("single")
    with pytest.raises(NotImplementedError, match=option):
        dw.DiffusiveWaveNetwork(network, dt=300.0, **{option: object()})


def test_unknown_network_arrays_are_refused_by_name():
    network, _ = load_case("single")
    network = {**network, "x_bathy": np.zeros(3)}
    with pytest.raises(NotImplementedError, match="x_bathy"):
        dw.plan(network)


@pytest.mark.parametrize("change, message", [
    (lambda n: n["reach_downstream"].__setitem__(1, 0), "larger index"),
    (lambda n: n["top_width"].__setitem__(2, 1.0), "top_width"),
    (lambda n: n["side_slope"].__setitem__(0, 0.0), "side_slope"),
    (lambda n: n["dx"].__setitem__(0, 0.0), "dx"),
])
def test_invalid_networks_are_refused(change, message):
    network, _ = load_case("single")
    network = {key: value.copy() for key, value in network.items()}
    change(network)
    with pytest.raises(ValueError, match=message):
        dw.plan(network)


def test_corrections_and_pin_are_documented():
    doc = dw.__doc__
    assert dw.SOURCE_PIN in doc
    for correction in dw.CORRECTIONS:
        assert f"* {correction}:" in doc
    for option in ("natural bathymetry", "crosswalk", "assimilation", "ubcd"):
        assert option in doc
