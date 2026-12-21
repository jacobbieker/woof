"""WRF-Solar EPS on the MPAS suite route: the MYNN and Noah seats and the
Deng w factor (woof/hex/mpasphys/wrfsolar_eps_v842.py).

The seats call the WRF route's hook statements (woof/core/wrfsolar_eps.py,
held to compiled WRF 4.8.1) on the slot's own arrays.  These tests hold the
seats to the same statements on the same words: a seat's output equals the
hook run directly on [level, cell] copies.  A pattern is one value per cell
(no mesh is needed; the pattern's mesh law is
tests/test_wrfsolar_eps_pattern_oracle.py's).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import wrfsolar_eps as eps
from woof.hex.mpasphys import wrfsolar_eps_v842 as hexeps

FAC = {"pert_mynn": (1.0, 0.5, 2.0, 1.5), "pert_noah": (1.0, 2.0, 3.0, 0.5),
       "pert_deng": (1.0, 1.0, 2.0, 0.4)}


class _Provider:
    def __init__(self, cp, ncell, switches, w_factor_fix=False):
        rng = np.random.default_rng(7)
        names = {n for s in switches for n in eps.CONSUMED[s]}
        self.values = {n: cp.asarray(rng.uniform(-0.4, 0.4, ncell).astype(np.float32))
                       for n in names}
        self.options = SimpleNamespace(factors=lambda s: FAC[s] if s in switches else None)
        self.w_factor_fix = w_factor_fix

    def level_patterns(self, columns=None):
        return {n: eps.Pattern(v[:columns].reshape(1, 1, -1)) for n, v in self.values.items()}


def _session(cp, ncell, *switches, **kw):
    return SimpleNamespace(wrfsolar_eps=_Provider(cp, ncell, switches, **kw))


def _fortran(cp, a):
    """A [cell, level] Fortran-ordered driver array holding ``a`` [level, cell]."""
    return cp.asfortranarray(cp.asarray(a).T)


@pytest.mark.parametrize("ncell, nz", [(37, 9), (130, 24)])
@pytest.mark.parametrize("tkeadvect", [False, True])
def test_the_mynn_seat_is_the_hook_on_the_driver_arrays(ncell, nz, tkeadvect):
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(ncell + nz)
    start = {"th": rng.uniform(280, 320, (nz, ncell)), "qv": rng.uniform(-1e-4, 2e-2, (nz, ncell)),
             "qc": rng.uniform(-1e-5, 1e-3, (nz, ncell)), "qke": rng.uniform(0, 3, (nz, ncell)),
             "qke_adv": rng.uniform(0, 3, (nz, ncell))}
    start = {k: v.astype(np.float32) for k, v in start.items()}
    session = _session(cp, ncell, "pert_mynn")
    fields = {k: _fortran(cp, v) for k, v in start.items()}
    add, remove = hexeps.mynn_pair(session, tkeadvect=tkeadvect)
    saved = add(fields)
    mid = {k: cp.asnumpy(v.T) for k, v in fields.items()}
    # what MYNN would have done: move the TKE field
    tke = "qke_adv" if tkeadvect else "qke"
    fields[tke][...] = fields[tke] * np.float32(0.9)
    moved = cp.asnumpy(fields[tke].T)
    remove(fields, saved)
    # the same statements on [level, 1, cell] copies
    pats = session.wrfsolar_eps.level_patterns(ncell)
    ref = {k: cp.asarray(v.reshape(nz, 1, ncell)) for k, v in start.items()}
    tmp = eps.mynn_add(pats, FAC["pert_mynn"], th=ref["th"], qv=ref["qv"], qc=ref["qc"], qke=ref[tke])
    for k in ("th", "qv", "qc", tke):
        assert np.array_equal(cp.asnumpy(ref[k]).reshape(nz, ncell).view(np.uint32),
                              mid[k].view(np.uint32)), k
    ref[tke] = cp.asarray(moved.reshape(nz, 1, ncell))
    eps.mynn_remove(pats, FAC["pert_mynn"], tmp, th=ref["th"], qv=ref["qv"], qc=ref["qc"], qke=ref[tke])
    for k in ("th", "qv", "qc", tke):
        assert np.array_equal(cp.asnumpy(ref[k]).reshape(nz, ncell).view(np.uint32),
                              cp.asnumpy(fields[k].T).view(np.uint32)), k
    if tkeadvect:
        # module_pbl_driver.F:2421, qke = qke_adv
        assert np.array_equal(cp.asnumpy(fields["qke"]), cp.asnumpy(fields["qke_adv"]))
    else:
        assert np.array_equal(cp.asnumpy(fields["qke_adv"].T), start["qke_adv"])


@pytest.mark.parametrize("ncell, nz", [(37, 9), (130, 24)])
def test_the_noah_seat_is_the_hook_on_the_level_first_fields(ncell, nz):
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(ncell)
    start = {"qv": rng.uniform(0, 2e-2, (nz, ncell)), "t": rng.uniform(250, 310, (nz, ncell)),
             "smois": rng.uniform(-0.1, 1.1, (4, ncell)), "tslb": rng.uniform(260, 300, (4, ncell))}
    start = {k: v.astype(np.float32) for k, v in start.items()}
    session = _session(cp, ncell, "pert_noah")
    fields = {k: cp.asarray(v) for k, v in start.items()}
    add, remove = hexeps.noah_pair(session)
    saved = add(fields)
    pats = session.wrfsolar_eps.level_patterns(ncell)
    ref = {k: cp.asarray(v) for k, v in start.items()}
    views = dict(qv1=ref["qv"][0], t1=ref["t"][0], smois=ref["smois"].reshape(4, 1, ncell),
                 tslb=ref["tslb"].reshape(4, 1, ncell))
    tmp = eps.noah_add(pats, FAC["pert_noah"], **views)
    for k in start:
        assert np.array_equal(cp.asnumpy(ref[k]).view(np.uint32), cp.asnumpy(fields[k]).view(np.uint32)), k
    # only the lowest level of qv and t is touched
    assert np.array_equal(cp.asnumpy(fields["qv"][1:]), start["qv"][1:])
    remove(fields, saved)
    eps.noah_remove(pats, FAC["pert_noah"], tmp, **views)
    for k in start:
        assert np.array_equal(cp.asnumpy(ref[k]).view(np.uint32), cp.asnumpy(fields[k]).view(np.uint32)), k


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("fix", [False, True])
def test_the_hex_deng_seat_takes_the_mode_w_factor(fix, planar):
    cp = pytest.importorskip("cupy")
    ncell, nl = 21, 6
    session = _session(cp, ncell, "pert_deng", w_factor_fix=fix)
    p = session.wrfsolar_eps.values["W"]
    # the Deng service's (level, 1, cell) copies (shcu_deng_v842.deng_mpas), or [level, cell]
    mid = () if planar else (1,)
    w = cp.ones((nl + 1, *mid, ncell), cp.float32)
    hexeps.deng_inputs(session, qv=cp.full((nl, *mid, ncell), 0.01, cp.float32),
                       qc=cp.zeros((nl, *mid, ncell), cp.float32), w=w)
    f = np.float32(FAC["pert_deng"][3] if fix else FAC["pert_deng"][2])
    want = np.float32(1) + cp.asnumpy(p) * f
    w = w.reshape(nl + 1, ncell)
    assert np.array_equal(cp.asnumpy(w[1:nl]), np.broadcast_to(want, (nl - 1, ncell)))
    assert np.all(cp.asnumpy(w[[0, nl]]) == 1)


def test_no_switch_no_seat():
    cp = pytest.importorskip("cupy")
    session = _session(cp, 8, "pert_thom")
    assert hexeps.mynn_pair(session, tkeadvect=False) is None
    assert hexeps.noah_pair(session) is None
    assert hexeps.mynn_pair(SimpleNamespace(), tkeadvect=False) is None


def test_the_options_resolve_and_the_seats_are_checked():
    o = hexeps.resolve({"wrfsolar_eps": {"config_multi_perturb": True, "config_pert_mynn": True,
                                         "config_pert_mynn_qke": 1.0, "config_pert_noah": True}})
    assert set(o.switches) == {"pert_mynn", "pert_noah"}
    from woof.hex.mpasphys.driver_v842 import Backend
    good = SimpleNamespace(wrfsolar_eps=o, service_backends={},
                           selectors={"pbl": "bl_mynn", "land_surface": "sf_noah"},
                           backends={"pbl": Backend.HEX_CUDA, "land_surface": Backend.HEX_CUDA})
    hexeps.check(good)
    for selectors, words in (({"pbl": "bl_ysu", "land_surface": "sf_noah"}, "config_pbl_scheme"),
                             ({"pbl": "bl_mynn", "land_surface": "sf_noahmp"}, "config_lsm_scheme")):
        with pytest.raises(ValueError, match=words):
            hexeps.check(SimpleNamespace(**{**vars(good), "selectors": selectors}))
    with pytest.raises(ValueError, match="hex-cuda"):
        hexeps.check(SimpleNamespace(**{**vars(good), "backends": {"pbl": "cpu",
                                                                   "land_surface": Backend.HEX_CUDA}}))
