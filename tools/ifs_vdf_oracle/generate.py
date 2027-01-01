"""Write the IFS vertical-diffusion oracle fixtures tests/data/ifs_vdf_oracle/ (README.md here).

Reads the VDFMAIN calls run_cases.sh recorded (<scm-work>/ifs_vdf/runs/<case>/vdf.bin) and keeps, per case,
the first call of each boundary-layer type the case reaches and its last call (at most four).  One .npz per
grid (L91, L137), written byte-reproducibly; manifest.json records their sha256.

  <scm-work>/env/.pixi/envs/default/bin/python -I tools/ifs_vdf_oracle/generate.py <scm-work>
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dumpread  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "data" / "ifs_vdf_oracle"
CASES = ("BOMEX", "TWPICE", "DYCOMS", "STABLE", "DRYCBL", "MOISTCBL", "WINDY", "NIGHT")
# Carbon, vegetation-assimilation, chemistry and DDH fields (no atmospheric effect with KTRAC = 0).
DROP = {"PANDAYVT", "PANFMVT", "PCGPP", "PCREC", "PDHTLS", "PDHTSS", "PDHTTS", "PDHTIS", "PDHCO2S", "PDHVEGS",
        "PEXDIAG", "PCM1", "PTENC", "PCFLX", "PCFLXO", "PDDVLC", "PAN", "PAG", "PRD", "PRSOIL_STR", "PRECO",
        "PCO2FLUX", "PCH4FLUX", "PAE", "PAM1", "KDHFCO2S", "KDHFTIS", "KDHFTLS", "KDHFTSS", "KDHFTTS",
        "KDHFVEGS", "KDHVCO2S", "KDHVTIS", "KDHVTLS", "KDHVTSS", "KDHVTTS", "KDHVVEGS",
        "PTKE1", "PTKEE"}  # TKE is off; the caller's arrays hold whatever memory held
# VDFMAIN never sets the lowest level of PKM: it keeps the caller's memory, which differs run to run.
UNSET_LOWEST = {("excu", "PKM"), ("out", "PKM")}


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
    import re
    text = Path(path).read_text()
    a_txt, b_txt = text.split("DVBH(0)=")
    num = re.compile(r"[-+]?\d+\.\d*(?:[eE][-+]?\d+)?|[-+]?\d+\.")
    return (np.array([float(x) for x in num.findall(a_txt.split("DVALH(0)=")[1])]),
            np.array([float(x) for x in num.findall(b_txt)]))


def pick(calls):
    seen, keep = set(), []
    for i, c in enumerate(calls):
        t = int(c["excu"]["KPBLTYPE"][0])
        if i > 0 and t not in seen:
            seen.add(t)
            keep.append(i)
    if len(calls) - 1 not in keep:
        keep.append(len(calls) - 1)
    return keep[:4]


def column(a):
    """One column of a recorded field: KLON (=1) dropped, remaining dims kept, column axis appended."""
    a = np.asarray(a)
    if a.ndim == 0:
        return a[None]
    return np.moveaxis(a, 0, -1)


def main(work):
    work = Path(work)
    runs = work / "ifs_vdf" / "runs"
    ver = work / "expt" / "scm_openifs" / "48r1"
    grids = {}
    for case in CASES:
        calls = dumpread.read(runs / case / "vdf.bin")
        for i in pick(calls):
            c = calls[i]
            klev = int(c["in"]["KLEV"])
            g = grids.setdefault(klev, {"case": [], "call": [], "fields": {}})
            g["case"].append(case)
            g["call"].append(i)
            for stage, d in c.items():
                for name, v in d.items():
                    if name in DROP:
                        continue
                    v = column(v)
                    if (stage, name) in UNSET_LOWEST:
                        v = v.copy()
                        v[-1] = np.nan
                    g["fields"].setdefault(f"{stage}.{name}", []).append(v)
    shas = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for klev, g in sorted(grids.items()):
        arrays = {k: np.concatenate(v, axis=-1) for k, v in g["fields"].items()}
        a, b = vtable(ver / "scm-ancillary" / f"vtable_L{klev}")
        arrays["grid.vah"], arrays["grid.vbh"] = a, b
        arrays["meta.case"] = np.array(g["case"])
        arrays["meta.call"] = np.array(g["call"], np.int32)
        blob = npz_bytes(arrays)
        name = f"L{klev}.npz"
        (OUT / name).write_bytes(blob)
        shas[name] = hashlib.sha256(blob).hexdigest()
    manifest = {
        "oracle": "OpenIFS CY48R1.1 VDFMAIN (ecmwf-ifs/openifs 91bac08f, Apache-2.0) as called by the SCM's "
                  "VDFOUTER in MASTER_scm.DP of tools/openifs_scm_oracle/build.sh, recorded by an instrumented "
                  "copy (tools/ifs_vdf_oracle: instrument.py, vdfdump.F90, build.sh; same compile flags, SCM "
                  "output byte-identical with and without it); every case with the IFS flux boundary condition "
                  "(NAM1C LSFCFLX), 450 s step",
        "cases": {"BOMEX, TWPICE, DYCOMS": "ECMWF 48r1 SCM package (TWPICE fluxes set to -20/-120 W m-2)",
                  "STABLE, DRYCBL, MOISTCBL, WINDY, NIGHT": "constructed by tools/ifs_vdf_oracle/cases.py"},
        "keys": "<stage>.<Fortran name>: in = VDFMAIN's INTENT(IN/INOUT) arguments at entry; setup = "
                "NJKT1-6, RVDIFTS, RLAM, REPQMI, LWDS, LLSFCFLX, ZEXTSHF/ZEXTLHF; sfc = SURFEXCDRIVER's "
                "outputs (the surface seam); flx, dpbl, plume, pbltype, excu, tofd, dif, incr, pp = the "
                "fields after each VDFMAIN section; out = INTENT(OUT/INOUT) arguments at exit; grid.vah/vbh = "
                "the level set's half-level A (Pa) and B, top to surface; meta.case/call = source",
        "layout": "Fortran dims with KLON dropped and the column axis last: level arrays (nlev, ncol), "
                  "half-level arrays declared 0:KLEV as (nlev+1, ncol) from index 0, tile arrays (ntiles, ncol), "
                  "scalars (ncol,); logicals as int32 0/1",
        "unset": "VDFMAIN never sets the lowest level of ZCFH (snan) or of PKM (recorded as NaN here) nor PEVAPMU "
                 "at entry (snan); TKE fields are not kept",
        "selection": "per case the first call of each KPBLTYPE reached after the first and the last call "
                     "(at most four)",
        "sha256": shas,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for klev, g in sorted(grids.items()):
        print(f"L{klev}: {len(g['case'])} columns {list(zip(g['case'], g['call']))}")


if __name__ == "__main__":
    main(sys.argv[1])
