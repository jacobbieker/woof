"""MAV wake graph with a cycle: a deterministic break, not a refusal.

WRF's MAV (phys/module_wind_mav.F, 4.6.1 to 4.8.1) tests each turbine pair
in its own frame, rotated to the mean of the two hub winds plus the arm's
dtheta. Where the hub winds turn across a farm, turbines can each lie
upstream of the next all the way round: A wakes B, B wakes C, ..., and the
last wakes A. sort_turb's DO WHILE then never ends (WRF hangs). woof used
to refuse the run at the end with status -2 per arm; it now removes, per
stall, the cycle edge with the smallest axial distance and goes on, and
counts the removed edges in the receipt. A strict WRF process
(GPUWM_WRF_EXACT=1) still refuses: WRF has no answer to match there.

The geometry is synthetic: a ring of turbines whose hub winds are tangent
to the ring, so every turbine is upstream of the next.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests.conftest import requires_gpu

F = np.float32
D = F(107.0)


def _ring(n, side_diameters, *, tangent=True):
    """n turbines on a regular polygon of side ``side_diameters`` D. With
    ``tangent`` the hub wind at vertex t blows along the edge (t-1 -> t), so
    the graph is the ring itself; otherwise a uniform westerly (acyclic)."""
    side = side_diameters * float(D)
    radius = side / (2.0 * math.sin(math.pi / n))
    phi = 2.0 * math.pi * np.arange(n) / n
    xt = (radius * np.cos(phi)).astype(F)
    yt = (radius * np.sin(phi)).astype(F)
    if tangent:
        angle = phi - 2.0 * math.pi / n + math.pi / 2.0 + math.pi / n
        u, v = (9.0 * np.cos(angle)).astype(F), (9.0 * np.sin(angle)).astype(F)
    else:
        u, v = np.full(n, F(9.0)), np.zeros(n, F)
    return xt, yt, u, v


def _curves(nt):
    speeds = np.arange(3.0, 26.0, 1.0, dtype=F)
    n = speeds.size
    ws, tc, pc = (np.zeros((100, nt), F) for _ in range(3))
    ws[:n] = speeds[:, None]
    tc[:n] = np.clip(0.82 - 0.02 * (speeds - 3.0), 0.1, 0.82)[:, None]
    pc[:n] = np.clip(0.46 - 0.012 * (speeds - 3.0), 0.05, 0.46)[:, None]
    return np.full(nt, n, np.int32), ws, tc, pc


def _run(n, side, model, *, tangent=True, break_cycles=None):
    import cupy as cp
    from woof.core.wind_mav import MavWorkspace

    xt, yt, uh, vh = _ring(n, side, tangent=tangent)
    nz = 20
    shape = (nz, 1, n)
    nv, ws, tc, pc = _curves(n)
    diameter = np.full(n, D)
    area = (F(np.pi) / F(4)) * (diameter * diameter)
    g = lambda a: cp.asarray(np.ascontiguousarray(a))  # noqa: E731
    w = MavWorkspace(shape, g(np.arange(n, dtype=np.int32)), g(xt), g(yt), g(np.full(n, F(83.5))),
                     g(diameter), g(area), g(nv), g(ws), g(tc), g(pc),
                     g(np.full(n, F(0.13))), g(np.full(n, F(0.05))),
                     dx=750.0, dt=5.0, correction=0.25, model=model, overlap=4)
    if break_cycles is not None:
        w.break_cycles = break_cycles
    zw = np.repeat((20.0 * np.arange(nz + 1, dtype=F))[:, None], n, axis=1).astype(F)
    col = lambda a: g(np.repeat(a[None, :], nz, axis=0).reshape(nz, 1, n))  # noqa: E731
    atmosphere = dict(u=col(uh), v=col(vh), dz=g(np.full((nz, 1, n), F(20.0))),
                      z_interface=g(zw.reshape(nz + 1, 1, n)))
    du, dv = cp.zeros(shape, cp.float32), cp.zeros(shape, cp.float32)
    qke = cp.ones(shape, cp.float32)
    land = cp.full((1, n), 2.0, cp.float32)  # offshore
    w.apply(atmosphere, land, cp.ones((1, n), cp.float32), cp.zeros((1, n), cp.float32),
            du, dv, qke, qke.copy())
    nup = cp.asnumpy(w.iwork).reshape(w.arms, -1)[:, :n]
    frontier = [m != 3 or w.strict for m in cp.asnumpy(w.model)]
    return dict(status=cp.asnumpy(w.status), dropped=cp.asnumpy(w.dropped), edges=nup.sum(axis=1),
                ul=cp.asnumpy(w.ul), ui=cp.asnumpy(w.ui), du=cp.asnumpy(du),
                power=cp.asnumpy(w.turbine_power), frontier=np.array(frontier), strict=w.strict)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("model", [1, 2, 7])
def test_tangent_ring_is_a_cycle_that_is_broken_deterministically(model):
    first = _run(16, 4.0, model)
    if first["strict"]:
        pytest.skip("a strict WRF process refuses a cyclic graph (WRF never ends)")
    assert not np.any(first["status"]), first["status"]
    # every frontier arm met the ring and broke it; GM's fast path has no frontier
    assert np.all(first["dropped"][first["frontier"]] >= 1), first["dropped"]
    assert not np.any(first["dropped"][~first["frontier"]])
    ul, ui = first["ul"], first["ui"]
    assert np.all(np.isfinite(ul)) and np.all(ul <= ui * F(1.0001))
    # the wakes are still there: all but the turbine whose edge was cut are slowed
    for arm in np.flatnonzero(first["frontier"]):
        assert np.count_nonzero(ul[arm] < ui[arm]) >= 16 - first["dropped"][arm], arm
    assert np.isfinite(first["du"]).all() and first["power"].sum() > 0
    second = _run(16, 4.0, model)
    for name in ("ul", "du", "power", "dropped"):
        assert np.array_equal(np.ascontiguousarray(first[name]).view(np.uint32 if first[name].dtype == F else np.int32),
                              np.ascontiguousarray(second[name]).view(np.uint32 if second[name].dtype == F else np.int32)), name


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("model", [1, 2])
def test_refusal_names_the_cycle_and_the_break_removes_only_counted_edges(model):
    refused = _run(16, 4.0, model, break_cycles=False)
    assert np.all(refused["status"] == -2), refused["status"]
    assert not np.any(refused["dropped"])
    broken = _run(16, 4.0, model, break_cycles=True)
    # the graph is the same one; the break removes exactly the edges it counts
    assert np.array_equal(refused["edges"] - broken["edges"], broken["dropped"])


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("model", [1, 2, 7])
def test_acyclic_graph_is_unchanged_by_the_cycle_break(model):
    on = _run(16, 4.0, model, tangent=False, break_cycles=True)
    off = _run(16, 4.0, model, tangent=False, break_cycles=False)
    assert not np.any(on["status"]) and not np.any(off["status"])
    assert not np.any(on["dropped"])
    assert np.any(on["edges"] > 0)
    for name in ("ul", "du", "power"):
        assert np.array_equal(on[name].view(np.uint32), off[name].view(np.uint32)), name

