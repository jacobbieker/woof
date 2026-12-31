"""Write the IFS gravity-wave drag oracle fixtures tests/data/ifs_gwd_oracle/ (README.md here).

Columns: the six OpenIFS SCM states of tests/data/openifs_scm_oracle (BOMEX and TWPICE at records
0, 1 and 48) on the IFS L137 grid and on an L69 grid made from every other L137 half level, each
under eight wind variants (scaled, rotated and with a uniform jet added) and drawn subgrid-orography
parameters (standard deviation, anisotropy, orientation, slope), latitude and grid spacing.  The
oracle (run_ifs_gwd, build.sh) returns GWDRAG's coefficients and GWDRAG_WMS's tendencies and fluxes.
One .npz per grid, written byte-reproducibly; manifest.json records their sha256.

  <scm-work>/env/.pixi/envs/default/bin/python -I tools/ifs_gwd_oracle/generate.py <scm-work>
"""
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCM = ROOT / "tests" / "data" / "openifs_scm_oracle"
OUT = ROOT / "tests" / "data" / "ifs_gwd_oracle"
RG, RA, P0 = 9.80665, 6371229.0, 101325.0
TSTEP = 450.0
VARIANTS = 8


def npz_bytes(arrays):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, member.getvalue(), compresslevel=9)
    return buf.getvalue()


def vtable(path):
    text = Path(path).read_text()
    def block(name, nxt):
        body = text.split(name + "(0)=", 1)[1]
        if nxt:
            body = body.split(nxt, 1)[0]
        return np.array([float(x) for x in re.findall(r"[-+0-9.eE]+", body.replace("/", " "))])
    return block("DVALH", "DVBH"), block("DVBH", None)


def base_columns():
    cols = []
    for stem in ("bomex", "twpice"):
        with np.load(SCM / f"{stem}.npz") as d:
            for r in range(3):
                cols.append({k: d[k][r].copy() for k in ("pressure_h", "pressure_f", "height_f", "t", "u", "v")}
                            | {"precip": float(d["conv_rain"][r] + d["stra_rain"][r])})
    return cols


def to_grid(col, keep):
    """Every kept half level; full-level pressure the half-level mean, fields linear in ln p."""
    ph = col["pressure_h"][keep]
    pf = 0.5 * (ph[:-1] + ph[1:])
    x, out = np.log(col["pressure_f"]), {"aph": ph, "ap": pf}
    for k in ("t", "u", "v", "height_f"):
        out[k] = np.interp(np.log(pf), x, col[k])
    return out


def columns(keep, rng):
    cols = []
    for base in base_columns():
        g = to_grid(base, keep)
        for _ in range(VARIANTS):
            a = rng.uniform(-np.pi, np.pi)
            s = rng.choice([0.5, 1.0, 2.0, 3.0])
            jet = rng.choice([0.0, 8.0, 20.0])
            u = s * (np.cos(a) * g["u"] - np.sin(a) * g["v"]) + jet * np.cos(a)
            v = s * (np.sin(a) * g["u"] + np.cos(a) * g["v"]) + jet * np.sin(a)
            dx = rng.choice([1.5e3, 4e3, 9e3, 25e3, 80e3])
            cols.append({
                "aph": g["aph"], "ap": g["ap"], "geo": RG * g["height_f"], "t": g["t"], "u": u, "v": v,
                "hstd": rng.choice([0.0, 30.0, 80.0, 200.0, 450.0, 900.0]) * rng.uniform(0.8, 1.2),
                "gamma": rng.uniform(0.05, 1.0), "theta": rng.uniform(-np.pi / 2, np.pi / 2),
                "sig": rng.uniform(0.002, 0.08), "gelat": np.deg2rad(rng.uniform(-75.0, 75.0)),
                "gaw": (dx / (2.0 * RA)) ** 2 / np.pi, "precip": base["precip"]})
    return cols


def run(exe, namelist, vah, vbh, cols):
    ncol, klev = len(cols), len(vah) - 1
    stpre = 0.5 * ((vah[:-1] + vbh[:-1] * P0) + (vah[1:] + vbh[1:] * P0))
    lev = lambda k: np.stack([c[k] for c in cols], axis=1)      # (nlev, ncol): Fortran (ncol, nlev)
    col = lambda k: np.array([c[k] for c in cols], dtype=np.float64)
    blob = (np.array([ncol, klev], np.int32).tobytes() + vah.tobytes() + vbh.tobytes() + stpre.tobytes()
            + np.float64(TSTEP).tobytes()
            + b"".join(lev(k).tobytes() for k in ("aph", "ap", "geo", "t", "u", "v"))
            + b"".join(col(k).tobytes() for k in ("hstd", "gamma", "theta", "sig", "gelat", "gaw", "precip")))
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "in.bin").write_bytes(blob)
        subprocess.run([str(exe), str(Path(tmp, "in.bin")), str(Path(tmp, "out.bin")), str(namelist)],
                       check=True, cwd=tmp, stdout=subprocess.DEVNULL)
        raw = Path(tmp, "out.bin").read_bytes()
    ints = np.frombuffer(raw[:16], np.int32)
    vals = np.frombuffer(raw[16:], np.float64)
    out, at = {"gtphygwwms": vals[:1].copy()}, 1
    for name, shape in (("soteu", (klev, ncol)), ("sotev", (klev, ncol)), ("sobeta", (klev, ncol)),
                        ("gamma_out", (ncol,)), ("tenu", (klev, ncol)), ("tenv", (klev, ncol)),
                        ("fluxu", (klev + 1, ncol)), ("fluxv", (klev + 1, ncol))):
        n = int(np.prod(shape))
        out[name] = vals[at:at + n].reshape(shape).copy()
        at += n
    assert at == vals.size
    out.update(nktopg=ints[0:1].copy(), ngwdlim=ints[1:2].copy(), ngwdtop=ints[2:3].copy(),
               nlaunch=ints[3:4].copy())
    inputs = {"vah": vah, "vbh": vbh, "stpre": stpre, "tstep": np.array([TSTEP])}
    inputs.update({k: lev(k) for k in ("aph", "ap", "geo", "t", "u", "v")})
    inputs.update({k: col(k) for k in ("hstd", "gamma", "theta", "sig", "gelat", "gaw", "precip")})
    return inputs, out


def main(work):
    work = Path(work).resolve()
    exe, namelist = work / "ifs_gwd" / "run_ifs_gwd", work / "ifs_gwd" / "namelist"
    vah, vbh = vtable(work / "expt" / "scm_openifs" / "48r1" / "scm-ancillary" / "vtable_L137")
    assert vah.size == vbh.size == 138
    grids = {"L137": np.arange(138), "L69": np.r_[np.arange(0, 137, 2), 137]}
    rng = np.random.default_rng(20261231)
    shas = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, keep in grids.items():
        inputs, out = run(exe, namelist, vah[keep], vbh[keep], columns(keep, rng))
        assert all(np.all(np.isfinite(a)) for a in out.values())
        blob = npz_bytes({**{"in_" + k: v for k, v in inputs.items()}, **{"out_" + k: v for k, v in out.items()}})
        (OUT / f"{name}.npz").write_bytes(blob)
        shas[f"{name}.npz"] = hashlib.sha256(blob).hexdigest()
    manifest = {
        "oracle": "OpenIFS CY48R1.1 GWDRAG (Lott-Miller subgrid orography) and GWDRAG_WMS "
                  "(Warner-McIntyre-Scinocca non-orographic) from libarpifs.DP of "
                  "tools/openifs_scm_oracle/build.sh (ecmwf-ifs/openifs 91bac08f, Apache-2.0), setup by "
                  "SUGWD/SUGWWMS with their defaults, called by tools/ifs_gwd_oracle/run_ifs_gwd.F90",
        "sha256": shas,
        "layout": "level arrays (nlev, ncol), index 0 the model top; column arrays (ncol,)",
        "inputs": {"vah, vbh": "half-level hybrid A (Pa) and B, top to surface",
                   "stpre": "reference full-level pressure 0.5 (A+B p0 above + below), p0 = 101325 Pa "
                            "(SUGWD's NGWDLIM and SUGWWMS's launch level read it)",
                   "tstep": "model step (s); GWDRAG_WMS runs at gtphygwwms",
                   "aph": "half-level pressure Pa (nlev+1)", "ap": "full-level pressure Pa",
                   "geo": "full-level geopotential m2 s-2", "t": "K", "u, v": "m s-1",
                   "hstd": "subgrid orography standard deviation m", "gamma": "anisotropy",
                   "theta": "orientation rad", "sig": "mean slope", "gelat": "latitude rad",
                   "gaw": "grid-box area / (4 pi RA^2); GWDRAG_WMS's grid length 2 RA sqrt(pi gaw)",
                   "precip": "surface precipitation kg m-2 s-1 (unused with NGAUSS = 2)"},
        "outputs": {"soteu, sotev": "explicit SSO tendency m s-2", "sobeta": "implicit SSO coefficient s-1 "
                    "(VDF: du/dt = soteu - sobeta u)", "gamma_out": "anisotropy as GWDRAG leaves it",
                    "tenu, tenv": "non-orographic tendencies m s-2", "fluxu, fluxv": "non-orographic "
                    "momentum flux Pa (nlev+1)", "nktopg, ngwdlim, ngwdtop, nlaunch, gtphygwwms": "setup"},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(OUT, shas)


if __name__ == "__main__":
    main(sys.argv[1])
