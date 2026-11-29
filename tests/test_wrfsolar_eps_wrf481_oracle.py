"""WRF-Solar EPS MYNN and Noah hooks against compiled WRF v4.8.1, word for word.

tests/data/oracles/wrfsolar_eps_wrf481 is tools/wrfsolar_eps_wrf481_oracle's
record: the PBL and surface drivers' unmodified
Add_/Remove_multi_perturb_pbl_perturbations (MYNN, both bl_mynn_tkeadvect
branches) and Add_/Remove_multi_perturb_lsm_perturbations (Noah), gfortran
-O0 -ffp-contract=off on x86-64, over 128 columns x 24 levels x 4 soil
layers and six sets of namelist factors.  The perturbation fields are
inputs.  Every output word must be equal (woof/core/wrfsolar_eps.py,
woof/core/kernels/wrfsolar_eps.cu).

The same build ran the v4.7.1 harness (FARMS, Deng, Thompson, icloud = 3)
on the v4.8.1 tree and reproduced tests/data/oracles/wrfsolar_eps byte for
byte; test_the_v481_build_reproduced_the_v471_record holds the receipt to
it, so tests/test_wrfsolar_eps_wrf471_oracle.py grades those four hooks
against v4.8.1 too.
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof.core import wrfsolar_eps as eps

DATA = Path(__file__).parent / "data" / "oracles" / "wrfsolar_eps_wrf481"
DATA471 = Path(__file__).parent / "data" / "oracles" / "wrfsolar_eps"
PERTS = ("QVAPOR", "QCLOUD", "TH", "TKE", "SMOIS", "TSOIL")


def _read():
    receipt = (DATA / "receipt.txt").read_text()
    for name in ("inputs481.bin", "eps481.out.bin"):
        digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert f"{digest}  {name}" in receipt, name
    raw = np.fromfile(DATA / "inputs481.bin", dtype=np.uint8)
    ni, nk, ns, ncase = (int(v) for v in raw[:16].view("<i4"))
    pos = 16
    fac = raw[pos:pos + 4 * 8 * ncase].view("<f4").reshape(ncase, 8)
    pos += 4 * 8 * ncase
    kme = nk + 1

    def take(shape):
        nonlocal pos
        n = int(np.prod(shape))
        a = raw[pos:pos + 4 * n].view("<f4").reshape(shape)
        pos += 4 * n
        return a
    perts = {name: take((kme, ni)) for name in PERTS}
    state = {name: take((kme, ni)) for name in ("qv", "qc", "th", "t", "qke", "qke_adv")}
    post = {name: take((kme, ni)) for name in ("qv", "qc", "th", "qke", "qke_adv")}
    soil = {name: take((ns, ni)) for name in ("smois", "tslb")}
    lsm = {name: take((ns, ni)) for name in ("smois", "tslb")}
    assert pos == raw.size
    out = np.fromfile(DATA / "eps481.out.bin", dtype="<f4")
    return dict(ni=ni, nk=nk, ns=ns, ncase=ncase, fac=fac, perts=perts,
                state=state, post=post, soil=soil, lsm=lsm, out=out)


@pytest.fixture(scope="module")
def record():
    return _read()


class _Out:
    def __init__(self, out):
        self.out, self.pos = out, 0

    def take(self, n):
        a = self.out[self.pos:self.pos + n]
        self.pos += n
        return a


def _dev(a):
    return cp.asarray(np.ascontiguousarray(a, dtype=np.float32))


def _same(got, want, what, total):
    got = cp.asnumpy(got).ravel()
    want = np.asarray(want, dtype=np.float32).ravel()
    assert got.size == want.size, what
    bad = np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))
    assert bad.size == 0, (what, bad.size, bad[:5], got[bad[:5]], want[bad[:5]])
    total[0] += want.size


def test_the_v481_build_reproduced_the_v471_record():
    """The v4.8.1 build's FARMS/Deng/Thompson/icloud = 3 cuts, inputs and
    outputs carry the v4.7.1 record's digests."""
    r481 = (DATA / "receipt.txt").read_text()
    r471 = (DATA471 / "receipt.txt").read_text()
    assert "wrf v4.8.1 commit e209f84" in r481
    for name in ("eps_rad_cut.F90", "eps_shcu_cut.F90", "eps_mp_cut.F90",
                 "eps_cld3_cut.F90", "inputs.bin", "eps.out.bin"):
        m = re.search(rf"(?m)^([0-9a-f]{{64}})  {re.escape(name)}$", r471)
        assert m, name
        assert f"{m.group(1)}  {name}" in r481, name


def test_the_record_reaches_every_clamp(record):
    out = record["out"]
    assert (np.signbit(out) & (out == 0)).sum() > 100
    sm = record["soil"]["smois"]
    assert (sm == 1.0).sum() > 0 and (np.signbit(sm) & (sm == 0)).sum() > 0
    assert (sm > 1.0).sum() > 0 and (sm < 0).sum() > 0
    p = record["perts"]["SMOIS"][:record["nk"]]
    assert ((1 + p * 4.0) < 0).sum() > 0
    qke = record["state"]["qke"]
    assert ((qke > 0) & (qke < 1e-4)).sum() > 0


@pytest.mark.parametrize("exact", ["0", "1"])
def test_every_hook_word(record, monkeypatch, exact):
    monkeypatch.setenv("GPUWM_WRF_EXACT", exact)
    ni, nk, ns = record["ni"], record["nk"], record["ns"]
    perts = {name: eps.Pattern(_dev(a[:nk].reshape(nk, 1, ni)))
             for name, a in record["perts"].items()}
    o = _Out(record["out"])
    m3, s3 = ni * nk, ni * ns
    s, post, soil, lsm = record["state"], record["post"], record["soil"], record["lsm"]
    total = [0]

    def mass(src, k):
        return _dev(src[k][:nk].reshape(nk, 1, ni))

    for c in range(record["ncase"]):
        f = record["fac"][c]
        for advect in (False, True):
            tke = "qke_adv" if advect else "qke"
            a = {k: mass(s, k) for k in ("qv", "qc", "th")}
            q = mass(s, tke)
            tmp = eps.mynn_add(perts, f[0:4], qke=q, **a)
            for k in ("qv", "qc", "th"):
                _same(a[k], o.take(m3), f"mynn add {k} advect={advect} case {c}", total)
            _same(q, o.take(m3), f"mynn add {tke} case {c}", total)
            _same(tmp, o.take(m3), f"mynn add qke_tmp advect={advect} case {c}", total)
            b = {k: mass(post, k) for k in ("qv", "qc", "th")}
            q = mass(post, tke)
            eps.mynn_remove(perts, f[0:4], tmp, qke=q, **b)
            for k in ("qv", "qc", "th"):
                _same(b[k], o.take(m3), f"mynn remove {k} advect={advect} case {c}", total)
            # under bl_mynn_tkeadvect WRF copies qke_adv into qke
            _same(q, o.take(m3), f"mynn remove qke advect={advect} case {c}", total)
            if advect:
                _same(q, o.take(m3), f"mynn remove qke_adv case {c}", total)
        # Noah
        qv = _dev(s["qv"][:nk].reshape(nk, 1, ni))
        t = _dev(s["t"][:nk].reshape(nk, 1, ni))
        sm = _dev(soil["smois"].reshape(ns, 1, ni))
        ts = _dev(soil["tslb"].reshape(ns, 1, ni))
        saved = eps.noah_add(perts, f[4:8], qv1=qv[0], t1=t[0], smois=sm, tslb=ts)
        _same(qv[0], o.take(ni), f"noah add qv case {c}", total)
        _same(t[0], o.take(ni), f"noah add t case {c}", total)
        _same(sm, o.take(s3), f"noah add smois case {c}", total)
        _same(ts, o.take(s3), f"noah add tslb case {c}", total)
        _same(saved[0], o.take(s3), f"noah add smois_tmp case {c}", total)
        _same(saved[1], o.take(s3), f"noah add tslb_tmp case {c}", total)
        sm = _dev(lsm["smois"].reshape(ns, 1, ni))
        ts = _dev(lsm["tslb"].reshape(ns, 1, ni))
        eps.noah_remove(perts, f[4:8], saved, qv1=qv[0], t1=t[0], smois=sm, tslb=ts)
        _same(qv[0], o.take(ni), f"noah remove qv case {c}", total)
        _same(t[0], o.take(ni), f"noah remove t case {c}", total)
        _same(sm, o.take(s3), f"noah remove smois case {c}", total)
        _same(ts, o.take(s3), f"noah remove tslb case {c}", total)
    assert o.pos == record["out"].size
    assert total[0] == record["out"].size
