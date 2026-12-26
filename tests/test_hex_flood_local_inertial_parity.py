"""woof.hex.flood.local_inertial against its NumPy reference, and the scheme's synthetic physics checks.

Local inertial has no upstream code: the reference is :class:`HostReference`, written from Bates et al. (2010)
and de Almeida et al. (2012) in the kernel's operation order.  The fixture (tests/fixtures/flood/local_inertial,
tools/flood_oracle/local_inertial/gen_cases.py) pins the reference's words for five synthetic rasters in both
modes and both precisions.  The reference must reproduce them on any host (pure NumPy); the kernel must give
them on the host lane here (WOOF_BACKEND=host: the CUDA source compiled as host C++) and on CUDA and Metal in
tests/test_hex_flood_local_inertial_gpu.py.  The physics checks run on the reference, whose words the kernels
share: a dam break against Ritter's solution (a sanity check), rain on a tilted plane, a closed-basin mass
budget and a sloping channel draining through a free-outflow edge.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from woof.hex.flood import local_inertial as li

FIXTURE = Path(__file__).parent / "fixtures" / "flood" / "local_inertial"
CASES = ("dam_break", "tilted_rain", "closed_basin", "channel", "draining_mound")
MODES = ("exact", "correct")
DTYPES = ("float32", "float64")
FIELDS = ("depth", "qx", "qy", "max_depth")
EDGE_ORDER = ("west", "east", "south", "north")
G = li.GRAVITY


def load_case(name):
    data = np.load(FIXTURE / "cases.npz")
    prefix = f"{name}/"
    return {key[len(prefix):]: data[key] for key in data.files if key.startswith(prefix)}


def kwargs(case, mode, dtype):
    boundaries = {edge: float(s) for edge, s in zip(EDGE_ORDER, case["slopes"]) if s > 0}
    return dict(dx=float(case["dx"]), dy=float(case["dy"]), manning_n=case["manning_n"], mask=case["mask"],
                mode=mode, alpha=float(case["alpha"]), h_dry=float(case["h_dry"]), boundaries=boundaries or None,
                dtype=dtype, initial_depth=case["initial_depth"])


def run_device(name, mode, dtype):
    """The kernel's final (depth, qx, qy, max_depth) and last-step substep count on the installed backend."""
    import cupy as cp
    case = load_case(name)
    model = li.LocalInertial(case["dem"], **kwargs(case, mode, dtype))
    source = cp.asarray(case["source"].astype(dtype))
    for _ in range(int(case["steps"])):
        model.step(source, float(case["dt"]))
    return dict(zip(FIELDS, model.to_host())), model.diagnostics(), case


def mismatches(got, case, mode, dtype):
    bad = []
    for key in FIELDS:
        want = case[f"{mode}/{dtype}/{key}"]
        if got[key].dtype != want.dtype or got[key].shape != want.shape:
            bad.append(f"{key}: {got[key].dtype}{got[key].shape} vs {want.dtype}{want.shape}")
            continue
        differ = got[key].view(f"u{want.itemsize}") != want.view(f"u{want.itemsize}")
        if differ.any():
            first = tuple(int(i) for i in np.argwhere(differ)[0])
            bad.append(f"{key}: {int(differ.sum())} words differ, first {first}: {got[key][first]!r} vs "
                       f"reference {want[first]!r}")
    return bad


def _host_lane():
    pytest.importorskip("cupy")
    from woof import backend
    if backend.active() != "host":
        pytest.skip("the host lane (WOOF_BACKEND=host); devices: tests/test_hex_flood_local_inertial_gpu.py")


def test_fixture_is_the_recorded_reference_output():
    sums = dict(reversed(line.split()) for line in (FIXTURE / "SHA256SUMS").read_text().splitlines() if line)
    assert hashlib.sha256((FIXTURE / "cases.npz").read_bytes()).hexdigest() == sums["cases.npz"]
    assert "HostReference" in (FIXTURE / "reference-build.txt").read_text()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", CASES)
def test_the_reference_reproduces_the_fixture_words_on_this_host(name, mode, dtype):
    case = load_case(name)
    ref = li.HostReference(case["dem"], **kwargs(case, mode, dtype))
    for _ in range(int(case["steps"])):
        ref.step(case["source"].astype(dtype), float(case["dt"]))
    got = dict(zip(FIELDS, (ref.h, ref.qx, ref.qy, ref.h_max)))
    assert not mismatches(got, case, mode, dtype)
    assert ref.substeps == int(case[f"{mode}/{dtype}/substeps"])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", CASES)
def test_kernel_is_the_reference_word_for_word_on_the_host_lane(name, mode, dtype):
    _host_lane()
    got, diag, case = run_device(name, mode, dtype)
    assert not mismatches(got, case, mode, dtype)
    assert diag == {"substeps": int(case[f"{mode}/{dtype}/substeps"]), "substep_limit_hit": 0}


def test_device_volume_and_outflow_on_the_host_lane():
    _host_lane()
    import cupy as cp
    case = load_case("channel")
    model = li.LocalInertial(case["dem"], **kwargs(case, "correct", "float64"))
    ref = li.HostReference(case["dem"], **kwargs(case, "correct", "float64"))
    for _ in range(3):
        model.step(cp.asarray(case["source"]), float(case["dt"]))
        ref.step(case["source"], float(case["dt"]))
    assert model.volume().dtype == np.float64 and model.volume().shape == ()
    assert float(model.volume()) == pytest.approx(ref.volume(), rel=1e-13)
    assert float(model.outflow_volume()) == pytest.approx(ref.outflow, rel=1e-13)
    assert float(model.outflow_volume()) > 0
    model.step(None, 10.0)


# ---- physics on the reference (the kernels share its words) ----

def ritter(x, t, h0):
    """Ritter's dam-break depth on a dry, flat, frictionless bed (dam at x = 0)."""
    c = math.sqrt(G * h0)
    return np.where(x <= -c * t, h0, np.where(x >= 2 * c * t, 0.0, 4.0 / (9.0 * G) * (c - x / (2 * t)) ** 2))


@pytest.mark.parametrize("mode", MODES)
def test_dam_break_is_near_ritters_solution(mode):
    """A sanity check in the papers' sense, not a convergence claim: without the advection term the front lags
    Ritter's (it moves at 2 sqrt(g h0)); the depth profile, the depth at the dam and the rarefaction are close."""
    nx, dx, t, h0 = 400, 0.5, 10.0, 1.0
    x = (np.arange(nx) + 0.5) * dx - 100.0
    ref = li.HostReference(np.zeros((1, nx)), initial_depth=np.where(x < 0, h0, 0.0)[None], dx=dx, dy=dx,
                           manning_n=0.0, mode=mode, dtype="float64")
    ref.step(np.zeros((1, nx)), t)
    h, exact = ref.h[0], ritter(x, t, h0)
    assert np.abs(h - exact).sum() / exact.sum() < 0.2
    assert 0.35 < h[nx // 2] < 0.65                      # Ritter: 4/9 h0 at the dam
    assert np.all(np.abs(h[x < -45.0] - h0) < 1e-6)      # ahead of the rarefaction (-sqrt(g h0) t = -31 m)
    front = x[h > 1e-3].max()
    assert 0.25 * 2 * math.sqrt(G * h0) * t < front < 2 * math.sqrt(G * h0) * t
    assert ref.volume() == pytest.approx(h0 * 100.0 * dx, rel=1e-13)


def test_ci2_keeps_depth_non_negative_where_exact_mode_goes_negative():
    nx, dx = 400, 0.5
    x = (np.arange(nx) + 0.5) * dx - 100.0
    out = {}
    for mode in MODES:
        ref = li.HostReference(np.zeros((1, nx)), initial_depth=np.where(x < 0, 1.0, 0.0)[None], dx=dx, dy=dx,
                               manning_n=0.0, mode=mode, dtype="float64")
        ref.step(np.zeros((1, nx)), 10.0)
        out[mode] = ref
    assert out["exact"].h.min() < -1e-3
    assert out["correct"].h.min() >= 0.0
    assert out["exact"].volume() == pytest.approx(out["correct"].volume(), rel=1e-13)


@pytest.mark.parametrize("mode", MODES)
def test_rain_on_a_tilted_plane_reaches_kinematic_steady_state(mode):
    """1e-5 m/s on a 0.1 % plane draining east: the outflow matches the rain and the lower half's depth the
    kinematic sheet-flow depth (q = rain * distance, h = (q n / sqrt(S))^(3/5))."""
    ny, nx, dx, slope, rain, n = 4, 20, 10.0, 0.001, 1e-5, 0.03
    xx = np.mgrid[0:ny, 0:nx][1]
    ref = li.HostReference((nx - xx) * dx * slope, dx=dx, dy=dx, manning_n=n, mode=mode, dtype="float64",
                           boundaries={"east": slope})
    source = np.full((ny, nx), rain)
    for _ in range(36):
        ref.step(source, 600.0)
    before = ref.outflow
    ref.step(source, 600.0)
    assert (ref.outflow - before) / 600.0 == pytest.approx(rain * ny * nx * dx * dx, rel=1e-2)
    kinematic = ((rain * (np.arange(nx) + 1) * dx) * n / math.sqrt(slope)) ** 0.6
    lower = slice(nx // 2, nx)
    assert np.all(np.abs(ref.h[:, lower] - kinematic[lower]) < 0.1 * kinematic[lower])


@pytest.mark.parametrize("dtype, tol", [("float32", 2e-6), ("float64", 1e-13)])
@pytest.mark.parametrize("mode", MODES)
def test_closed_basin_conserves_mass(mode, dtype, tol):
    case = load_case("closed_basin")
    ref = li.HostReference(case["dem"], **kwargs(case, mode, dtype))
    source = case["source"].astype(dtype)
    added = 0.0
    for _ in range(10):
        ref.step(source, 120.0)
        added += float(np.sum(source[case["mask"]].astype(np.float64))) * 120.0 * 25.0
    assert ref.volume() == pytest.approx(added, rel=tol)
    assert ref.outflow == 0.0
    assert np.all(ref.h[~case["mask"]] == 0)
    if mode == "correct":
        assert ref.h.min() >= 0.0


@pytest.mark.parametrize("mode", MODES)
def test_sloping_channel_drains_at_normal_depth_through_a_free_edge(mode):
    """3 m3/s into a 15 m wide, 0.2 % channel (walls are masked cells): steady outflow equals the inflow and the
    mid-reach depth is Manning's normal depth."""
    ny, nx, dx, slope, n, flow = 5, 60, 5.0, 0.002, 0.035, 3.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    source = np.zeros((ny, nx))
    source[1:4, 0] = flow / 3.0 / (dx * dx)
    ref = li.HostReference((nx - xx) * dx * slope, dx=dx, dy=dx, manning_n=n, mask=(yy > 0) & (yy < ny - 1),
                           mode=mode, dtype="float64", boundaries={"east": slope})
    for _ in range(30):
        ref.step(source, 300.0)
    before = ref.outflow
    ref.step(source, 300.0)
    assert (ref.outflow - before) / 300.0 == pytest.approx(flow, rel=1e-3)
    normal = (flow / (3 * dx) * n / math.sqrt(slope)) ** 0.6
    assert ref.h[1:4, nx // 2] == pytest.approx(np.full(3, normal), rel=1e-2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
def test_a_lake_at_rest_stays_at_rest(mode, dtype):
    rng = np.random.default_rng(3)
    dem = rng.integers(0, 9, (8, 9)) / 8.0          # exact in both precisions, so z + h is exactly 2
    ref = li.HostReference(dem, initial_depth=(2.0 - dem), dx=3.0, dy=4.0, manning_n=0.03, mode=mode, dtype=dtype)
    h0 = ref.h.copy()
    ref.step(np.zeros(dem.shape), 60.0)
    assert np.all(ref.qx == 0) and np.all(ref.qy == 0)
    assert np.array_equal(ref.h, h0)


def test_substeps_follow_eq_12():
    """A flat lake 2 m deep, dx = 10 m, dy = 12 m: dt_sub = 0.5 * 10 / sqrt(g * 2), the last one the remainder."""
    ref = li.HostReference(np.zeros((3, 3)), initial_depth=np.full((3, 3), 2.0), dx=10.0, dy=12.0, manning_n=0.03,
                           alpha=0.5, mode="exact", dtype="float64")
    ref.step(np.zeros((3, 3)), 100.0)
    assert ref.substeps == math.ceil(100.0 / (0.5 * 10.0 / math.sqrt(G * 2.0)))
    dry = li.HostReference(np.zeros((3, 3)), dx=10.0, dy=10.0, manning_n=0.03, dtype="float64")
    dry.step(np.zeros((3, 3)), 100.0)
    assert dry.substeps == 1


def test_ci1_is_the_only_change_where_ci2_does_not_bind():
    """A deep sloshing lake never drains a cell: correct mode with theta = 1 gives exact mode's words, and the
    default theta (0.7) does not."""
    yy, xx = np.mgrid[0:6, 0:10]
    dem = 0.1 * yy
    depth = 3.0 + 0.2 * (xx - 4.5) / 4.5 - dem
    runs = {}
    for label, mode, theta in (("exact", "exact", None), ("theta1", "correct", 1.0), ("ci1", "correct", None)):
        ref = li.HostReference(dem, initial_depth=depth, dx=5.0, dy=5.0, manning_n=0.02, mode=mode, theta=theta,
                               dtype="float64")
        for _ in range(3):
            ref.step(np.zeros(dem.shape), 20.0)
        runs[label] = np.concatenate([ref.h.ravel(), ref.qx.ravel(), ref.qy.ravel()])
    assert np.array_equal(runs["exact"].view(np.uint64), runs["theta1"].view(np.uint64))
    assert not np.array_equal(runs["exact"], runs["ci1"])


def test_draining_mound_leaves_through_every_free_edge():
    case = load_case("draining_mound")
    ref = li.HostReference(case["dem"], **kwargs(case, "correct", "float64"))
    start = ref.volume()
    for _ in range(int(case["steps"])):
        ref.step(case["source"], float(case["dt"]))
    assert ref.outflow > 0
    assert ref.volume() + ref.outflow == pytest.approx(start, rel=1e-12)
    assert ref.qx[:, 0].min() < 0 < ref.qx[:, -1].max()
    assert ref.qy[0, :].min() < 0 < ref.qy[-1, :].max()


# ---- inputs and documentation ----

def test_exact_mode_refuses_theta():
    with pytest.raises(ValueError, match="CI1"):
        li.prepare(np.zeros((2, 2)), dx=1.0, dy=1.0, manning_n=0.03, mode="exact", theta=0.7)
    li.prepare(np.zeros((2, 2)), dx=1.0, dy=1.0, manning_n=0.03, mode="exact", theta=1.0)


@pytest.mark.parametrize("change, message", [
    ({"alpha": 0.8}, "alpha"),
    ({"alpha": 0.0}, "alpha"),
    ({"theta": 1.5}, "theta"),
    ({"dx": 0.0}, "dx and dy"),
    ({"mode": "fast"}, "mode"),
    ({"dtype": "float16"}, "dtype"),
    ({"boundaries": {"up": 0.01}}, "unknown boundary"),
    ({"boundaries": {"east": 0.0}}, "east"),
    ({"manning_n": -0.01}, "manning_n"),
    ({"mask": np.ones((3, 2), bool)}, "mask"),
])
def test_invalid_inputs_are_refused(change, message):
    args = {"dx": 1.0, "dy": 1.0, "manning_n": 0.03, **change}
    with pytest.raises(ValueError, match=message):
        li.prepare(np.zeros((2, 2)), **args)


def test_papers_corrections_and_no_gpl_source_are_documented():
    doc = li.__doc__
    for paper in ("Bates", "de Almeida", "Hunter", "eq. (11)", "eq. (12)"):
        assert paper in doc
    assert "No LISFLOOD-FP or other GPL source" in doc
    for correction in li.CORRECTIONS:
        assert f"* {correction}:" in doc
    assert "* CI3: none." in doc
    kernel = (Path(li.__file__).with_suffix(".cu")).read_text()
    assert "No GPL source was read or used" in kernel
