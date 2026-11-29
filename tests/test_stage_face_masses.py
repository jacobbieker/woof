"""ieva.stage_face_masses' one-launch faces (face_mass.cu stage_mass_faces and
stage_mass_faces_wrf) store the words of the averaging launches and slice
copies they replace, word for word, on every face."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import _numerics_child


def _host(shape, seed):
    rng = np.random.default_rng(seed)
    host = (rng.standard_normal(shape) * 1.0e4 + 9.0e4).astype(np.float32)
    flat = host.reshape(-1)
    flat[::7] = (rng.standard_normal(flat[::7].size) * 1.0e-39).astype(np.float32)
    flat[3::11] = -0.0
    return host


def _reference_faces(mu, edge_x, edge_y):
    from woof.core.state import mu_at_u_faces, mu_at_v_faces
    mux = mu_at_u_faces(mu)
    muy = mu_at_v_faces(mu)
    if edge_x:
        mux[:, 0] = mu[:, 0]
        mux[:, -1] = mu[:, -1]
    if edge_y:
        muy[0, :] = mu[0, :]
        muy[-1, :] = mu[-1, :]
    return mux, muy


def _reference_wrf_faces(mp, mb, edge_x, edge_y):
    half = np.float32(0.5)
    mux0 = half * (((mp + cp.roll(mp, 1, axis=1)) + mb) + cp.roll(mb, 1, axis=1))
    muy0 = half * (((mp + cp.roll(mp, 1, axis=0)) + mb) + cp.roll(mb, 1, axis=0))
    mux = cp.concatenate((mux0, mux0[:, :1]), axis=1)
    muy = cp.concatenate((muy0, muy0[:1]), axis=0)
    if edge_x:
        for face, column in ((0, 0), (-1, -1)):
            m, b = mp[:, column], mb[:, column]
            mux[:, face] = half * (((m + m) + b) + b)
    if edge_y:
        for face, row in ((0, 0), (-1, -1)):
            m, b = mp[row], mb[row]
            muy[face] = half * (((m + m) + b) + b)
    return mux, muy


def _same(a, b):
    return np.array_equal(cp.asnumpy(a).view(np.uint32), cp.asnumpy(b).view(np.uint32))


@pytest.mark.parametrize("shape", [(12, 15), (1, 9), (7, 1), (120, 150), (33, 47)])
@pytest.mark.parametrize("edges", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_stage_mass_faces_matches_the_averages_and_copies(shape, edges):
    from woof.core.state import stage_mass_faces_device
    mu = cp.asarray(_host(shape, 5))
    got = stage_mass_faces_device(mu, *edges)
    want = _reference_faces(mu, *edges)
    assert got is not None
    assert _same(got[0], want[0]) and _same(got[1], want[1])


@pytest.mark.parametrize("shape", [(12, 15), (1, 9), (7, 1), (120, 150), (33, 47)])
@pytest.mark.parametrize("edges", [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_stage_mass_faces_wrf_matches_the_roll_chain(shape, edges):
    from woof.core.state import stage_mass_faces_device
    mp = cp.asarray(_host(shape, 7) - np.float32(9.0e4))
    mb = cp.asarray(_host(shape, 11))
    got = stage_mass_faces_device(mp, *edges, base=mb)
    want = _reference_wrf_faces(mp, mb, *edges)
    assert got is not None
    assert _same(got[0], want[0]) and _same(got[1], want[1])


def test_operands_the_kernel_does_not_take_fall_back():
    from woof.core.state import stage_mass_faces_device
    mu = cp.asarray(_host((6, 8), 1))
    assert stage_mass_faces_device(mu[:, ::2], 1, 1) is None
    assert stage_mass_faces_device(mu.astype(cp.float64), 1, 1) is None
    assert stage_mass_faces_device(mu, 1, 1, base=mu[:5]) is None
    assert stage_mass_faces_device(np.zeros((6, 8), np.float32), 1, 1) is None


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_identity_holds_in_each_numerics_mode(numerics, exact):
    """The identity claims above, in fast, strict and WRF-exact child
    processes (tests/_numerics_child.py)."""
    _numerics_child.run(__file__, ["test_stage_mass_faces_matches_the_averages_and_copies",
                                   "test_stage_mass_faces_wrf_matches_the_roll_chain"],
                        numerics, exact)


@pytest.mark.parametrize("shape", [(2, 2), (5, 9), (120, 150), (17, 3)])
@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_uh_edge_copies_match_the_slice_copies(shape, count):
    """uh_diag.boundary_copies' one launch (uh_diag.cu uh_edge_copies)
    against WRF's x-then-y slice copies on each running maximum."""
    from woof.core.uh_diag import boundary_copies
    hosts = [_host(shape, 20 + k) for k in range(count)]
    for host in hosts:
        host[0, 0] = np.float32(-7.0)
    want = [h.copy() for h in hosts]
    for w in want:
        w[:, 0] = w[:, 1]
        w[0, :] = w[1, :]
    devs = [cp.asarray(h) for h in hosts]
    boundary_copies(*devs)
    for dev, w in zip(devs, want):
        assert np.array_equal(cp.asnumpy(dev).view(np.uint32), w.view(np.uint32))
