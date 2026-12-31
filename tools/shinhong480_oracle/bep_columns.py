#!/usr/bin/env python3
"""WRF 4.8.x Shin-Hong under BEP/BEP+BEM (flag_bep): column corpus and replay.

    python -m tools.shinhong480_oracle.bep_columns corpus OUT.bin
    python -m tools.shinhong480_oracle.bep_columns compare IN.bin WRF-OUT.bin REPORT.json [rural_drag]

WRF 4.8.0 moved Shin-Hong into physics_mmm (bl_shinhong.F90) with a flag_bep
arm: module_pbl_driver.F hands it the BEP/BEP+BEM source terms as it hands
YSU, and the scheme drops its own surface heat and moisture flux
((1 - bepswitch)*hfx), divides the diffusion by the building volume fraction
and scales it by the unobstructed face fraction, adds the implicit/explicit
urban terms to the three solves and takes the urban share out of its
first-level drag (bl_shinhong.F90:596-648, 1276-1335, 1383-1432, 1560-1627).

``corpus`` builds the columns from the YSU BEP oracle fixture
(tests/data/oracles/urban/bep/ysu_bep/columns: 24 columns, 40 levels, the
forcing module_sf_noahdrv.F's BEP couple leaves, rural cases included)
with Shin-Hong's extra inputs: a TKE profile, corf 1e-4, no ocean current,
topo_wind off.  Arms: shinhong_nonlocal_flux on (default), off (the YSU
counter-gradient flux), and scu mixing with KE dissipation, each at 500 m
and 3 km.  Records are run_shinhong480_columns.F90's v2 layout with header
word 7 = 1 and a BEP block after it, which run_shinhong_bep_columns.F90
reads:

    float32[nz] x 10   a_u a_v a_t a_q b_u b_v b_t b_q sf vl
    float32            frc_urb2d

a_e/b_e/dlg/dl_u are part of the handoff but the scheme only copies them
(bl_shinhong.F90:611-618); the driver passes zeros.

``compare`` runs woof.core.shinhong.launch_shinhong_480 (wrf_481) with the
BEP terms and compares every output word with the native objects'.
``rural_drag`` runs the correction arm (RunConfig.shinhong_bep_rural_drag)
against the patched objects (build_bep.sh).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.shinhong480_oracle.columns import (  # noqa: E402
    F32, LEVELS, SCALARS, _bytes, _cooling, compare, read_wrf_out)

FIXTURE = (Path(__file__).resolve().parents[2] / "tests" / "data" / "oracles"
           / "urban" / "bep" / "ysu_bep" / "columns")
BEP_TERMS = ("a_u_bep", "a_v_bep", "a_t_bep", "a_q_bep", "b_u_bep",
             "b_v_bep", "b_t_bep", "b_q_bep", "sf_bep", "vl_bep")
ARMS = {"default": 1, "ysu-cg": 0, "scu-dissip": 7}
SPACINGS = (500.0, 3000.0)


def _fixture():
    def get(name, shape):
        a = np.fromfile(FIXTURE / f"{name}.bin", "<f4")
        return a.reshape(shape, order="F").astype(F32)
    nz = int(np.fromfile(FIXTURE / "meta_nz.bin", "<f4")[0])
    n = int(np.fromfile(FIXTURE / "meta_ncase.bin", "<f4")[0])
    dt = F32(np.fromfile(FIXTURE / "meta_dt.bin", "<f4")[0])
    lev = {k: get(k, (n, nz)) for k in (
        "ux", "vx", "tx", "qvx", "qcx", "qix", "p2d", "pi2d", "dz8w",
        *BEP_TERMS)}
    lev["p2di"] = get("p2di", (n, nz + 1))
    sfc = {k: get(k, (n,)) for k in (
        "frc_urb2d", "psfc", "znt", "ust", "hfx", "qfx", "wspd", "br",
        "psim", "psih", "xland", "u10", "v10")}
    return nz, n, dt, lev, sfc


def corpus():
    nz, n, dt, lev, sfc = _fixture()
    k = np.arange(1, nz + 1, dtype=np.float64)
    tke = (0.4 * np.exp(-k / 6.0) + 0.005).astype(F32)
    out = []
    for arm, flags in ARMS.items():
        for dx in SPACINGS:
            for i in range(n):
                theta = (lev["tx"][i] / lev["pi2d"][i]).astype(F32)
                r = {"nz": nz, "flags": flags, "family": 900, "base": i,
                     "topo": 0, "arm": arm,
                     "u": lev["ux"][i], "v": lev["vx"][i], "theta": theta,
                     "pi": lev["pi2d"][i],
                     "t": (theta * lev["pi2d"][i]).astype(F32),
                     "qv": lev["qvx"][i], "qc": lev["qcx"][i],
                     "qi": lev["qix"][i], "p": lev["p2d"][i],
                     "dz": lev["dz8w"][i], "tke": tke.copy(),
                     "p_interface": lev["p2di"][i]}
                r["rthraten"] = (_cooling(r) if arm == "scu-dissip"
                                 else np.zeros(nz, F32))
                s = {name: F32(0.0) for name in SCALARS}
                s.update(dt=dt, dx=F32(dx), dy=F32(dx), corf=F32(1.0e-4),
                         ctopo=F32(1.0), ctopo2=F32(1.0))
                for name in ("psfc", "znt", "ust", "hfx", "qfx", "wspd",
                             "br", "psim", "psih", "xland", "u10", "v10"):
                    s[name] = sfc[name][i]
                r["scalars"] = s
                r["bep"] = {t: lev[t][i] for t in BEP_TERMS}
                r["frc_urb2d"] = sfc["frc_urb2d"][i]
                out.append(r)
    return out


def write_bep(recs, path):
    with open(path, "wb") as fh:
        for i, r in enumerate(recs):
            fh.write(struct.pack("<8i", r["nz"], r["flags"], r["family"],
                                 r["base"], r["topo"], i, 1, 0))
            fh.write(np.asarray([r["scalars"][k] for k in SCALARS],
                                "<f4").tobytes())
            for name in LEVELS:
                a = np.asarray(r[name], "<f4")
                assert a.shape == (r["nz"],), (name, a.shape)
                fh.write(a.tobytes())
            fh.write(np.asarray(r["p_interface"], "<f4").tobytes())
            for name in BEP_TERMS:
                fh.write(np.asarray(r["bep"][name], "<f4").tobytes())
            fh.write(np.asarray([r["frc_urb2d"]], "<f4").tobytes())


def read_bep(path):
    b = _bytes(path)
    o = 0
    recs = []
    while o < len(b):
        h = struct.unpack_from("<8i", b, o); o += 32
        nz = h[0]
        assert h[6] == 1, "not a BEP record"
        sc = np.frombuffer(b, "<f4", len(SCALARS), o); o += 4 * len(SCALARS)
        r = {"nz": nz, "flags": h[1], "family": h[2], "base": h[3],
             "topo": h[4], "case": h[5],
             "scalars": dict(zip(SCALARS, sc.astype(F32)))}
        for name in LEVELS:
            r[name] = np.frombuffer(b, "<f4", nz, o).astype(F32); o += 4 * nz
        r["p_interface"] = np.frombuffer(b, "<f4", nz + 1, o).astype(F32)
        o += 4 * (nz + 1)
        r["bep"] = {}
        for name in BEP_TERMS:
            r["bep"][name] = np.frombuffer(b, "<f4", nz, o).astype(F32)
            o += 4 * nz
        r["frc_urb2d"] = F32(np.frombuffer(b, "<f4", 1, o)[0]); o += 4
        recs.append(r)
    return recs


def run_port(recs, *, generation="wrf_481", rural_drag=False):
    """launch_shinhong_480 with the BEP terms, one launch per (dx, flags)."""
    import cupy as cp
    from woof.core.shinhong import launch_shinhong_480
    groups = {}
    for i, r in enumerate(recs):
        key = (r["nz"], float(r["scalars"]["dt"]), float(r["scalars"]["dx"]),
               r["flags"])
        groups.setdefault(key, []).append(i)
    res = [None] * len(recs)
    for (nz, dt, dx, flags), idx in sorted(groups.items()):
        n = len(idx)

        def lev(name, src=None):
            a = np.stack([(recs[i] if src is None else recs[i][src])[name]
                          for i in idx], axis=1)
            return cp.asarray(np.ascontiguousarray(a.reshape(nz, 1, n)))

        def sfc(name):
            a = np.asarray([recs[i]["scalars"][name] for i in idx], F32)
            return cp.asarray(np.ascontiguousarray(a.reshape(1, n)))

        pin = np.stack([recs[i]["p_interface"] for i in idx], axis=1)
        pin = cp.asarray(np.ascontiguousarray(pin.reshape(nz + 1, 1, n)))
        frc = cp.asarray(np.asarray([recs[i]["frc_urb2d"] for i in idx],
                                    F32).reshape(1, n))
        out = launch_shinhong_480(
            lev("u"), lev("v"), lev("theta"), lev("qv"), lev("qc"),
            lev("qi"), lev("p"), pin, lev("pi"), lev("dz"), lev("tke"),
            rthraten=lev("rthraten"), dx=dx,
            nonlocal_flux=bool(flags & 1), scu_mixing=bool(flags & 2),
            ke_dissipation=bool(flags & 4), generation=generation,
            uoce=sfc("uoce"), voce=sfc("voce"),
            bep={t: lev(t, "bep") for t in BEP_TERMS}, frc_urb2d=frc,
            bep_rural_drag=rural_drag,
            psfc=sfc("psfc"), znt=sfc("znt"), ust=sfc("ust"),
            hfx=sfc("hfx"), qfx=sfc("qfx"), wspd=sfc("wspd"), br=sfc("br"),
            psim=sfc("psim"), psih=sfc("psih"), xland=sfc("xland"),
            u10=sfc("u10"), v10=sfc("v10"), corf=sfc("corf"), dt=dt)
        host = {k: cp.asnumpy(v) for k, v in out.items()}
        for j, i in enumerate(idx):
            res[i] = {k: (v[:, 0, j] if v.ndim == 3 else v[0, j])
                      for k, v in host.items()}
    return res


def _main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    if argv[1] == "corpus":
        write_bep(corpus(), argv[2])
        return 0
    if argv[1] == "compare":
        recs = read_bep(argv[2])
        port = run_port(recs, rural_drag=len(argv) > 5
                        and argv[5] == "rural_drag")
        rep = compare(recs, read_wrf_out(argv[3], recs), port)
        Path(argv[4]).write_text(json.dumps(rep, indent=1, default=float))
        print(json.dumps({k: rep[k] for k in ("columns", "words",
                                              "different")}))
        return 0 if rep["different"] == 0 else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
