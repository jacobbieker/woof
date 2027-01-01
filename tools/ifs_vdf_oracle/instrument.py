"""Writes the instrumented copy of OpenIFS CY48R1.1 VDFMAIN that tools/ifs_vdf_oracle records with.

    python -I tools/ifs_vdf_oracle/instrument.py <openifs>/ifs-source/arpifs/phys_ec/vdfmain.F90 <out.F90>

The copy differs from the original only by ``USE VDFDUMP`` and ``CALL DUMP...`` statements at the stage
boundaries below; they read variables and never write them, so the copy computes what the original does
(build.sh checks this: SCM output files with and without the copy are byte-identical).  Every dummy
argument with INTENT(IN)/INTENT(INOUT) is recorded at entry (stage ``in``) and every INTENT(OUT)/(INOUT)
one at exit (stage ``out``); the stages in between record the surface seam and the intermediate fields
a port is checked against.  No OpenIFS source is kept in WOOF: the copy is made at build time from the
cached OpenIFS tree.
"""
from __future__ import annotations

import re
import sys

DECL = re.compile(r"^\s*(REAL|INTEGER|LOGICAL)\s*\(KIND=\w+\)\s*,\s*INTENT\((IN|OUT|INOUT)\)\s*::\s*(\w+)\s*(\(([^)]*)\))?\s*$",
                  re.I)
LOGICAL_ARG = re.compile(r"^\s*LOGICAL\s*,\s*INTENT\((IN|OUT|INOUT)\)\s*::\s*(\w+)\s*(\(([^)]*)\))?\s*$", re.I)

# (anchor text, where, stage, expressions).  ``where`` is "before" or "after" the anchor line; an
# "after" anchor that ends a continued CALL is matched on the call's last line.
STAGES = [
    ("!*         2.  Compute all surface related quantities", "before", "setup", [
        "YDMODEL%YRML_PHY_EC%YRECUMF%NJKT1", "YDMODEL%YRML_PHY_EC%YRECUMF%NJKT2",
        "YDMODEL%YRML_PHY_EC%YRECUMF%NJKT3", "YDMODEL%YRML_PHY_EC%YRECUMF%NJKT4",
        "YDMODEL%YRML_PHY_EC%YRECUMF%NJKT5", "YDMODEL%YRML_PHY_EC%YRECUMF%NJKT6",
        "RVDIFTS", "RLAM", "REPQMI", "MERGE(1_JPIM,0_JPIM,LWDS)", "MERGE(1_JPIM,0_JPIM,LLSFCFLX)",
        "MERGE(1_JPIM,0_JPIM,LVDFTRAC)", "MERGE(1_JPIM,0_JPIM,YDSPP_CONFIG%LSPP)", "ZEXTSHF", "ZEXTLHF",
        "ZEPSILON"]),
    ("& LSICOUP=LSICOUP )", "after", "sfc", [
        "PSSRFLTI", "ZQSTI", "ZDQSTI", "ZCPTSTI", "ZCFHTI", "ZCFQTI", "ZCSATTI", "ZCAIRTI", "ZCPTSTIU",
        "ZCSATTIU", "ZCAIRTIU", "ZRAQTI", "ZTSRF", "ZLAMSK", "PKH(:,KLEV)", "ZRAQ", "ZCFM(:,KLEV)", "ZKMFL",
        "ZKHFL", "ZKQFL", "PEVAPSNW", "ZZ0MW", "ZZ0HW", "ZZ0QW", "ZBLEND", "ZZCPTS", "ZZQSA", "ZZBUOM",
        "ZZZDL", "PZ0M", "PZ0H", "PTSKTI", "PUSTRTI", "PVSTRTI", "PAHFSTI", "PEVAPTI"]),
    ("!*         5.5  BOUNDARY LAYER HEIGHT FOR DIANOSTICS ONLY", "before", "flx", [
        "ZKHFL", "ZKQFL", "ZKMFL", "ZSLGM1", "ZQTM1", "ZSLGSM1", "ZCPTGZ", "ZSLGE", "ZQTE"]),
    ("!*         5.6  PARCEL UPDRAFT", "before", "dpbl", ["PBLH"]),
    ("!* correction for unstable PBL if only PBLTYPE=1 is found but cloud/fog  do exist", "before", "plume", [
        "ZKHVFL", "ZMFLX", "ZSLGUH", "ZQTUH", "ZUUH", "ZVUH", "PZINV", "IINV", "ICBASE", "ICTOP",
        "ZCLDBASE", "PRI", "PEIS", "KPBLTYPE", "PBLH", "LLAND"]),
    ("!*         5.7  EXCHANGE COEFFICIENTS ABOVE THE SURFACE LAYER", "before", "pbltype", [
        "PZINV", "IINV", "ICBASE", "ICTOP", "KPBLTYPE", "ZCFM(:,KLEV)"]),
    ("!*         5.8  MASS FLUX MODIFICATIONS", "before", "excu", [
        "PKH", "PKM", "PRI", "ZCFM", "ZCFH", "PZINV", "KPBLTYPE", "ZCLDBASE"]),
    ("!*         6.     SOLVE ADVECTION-DIFFUSION EQUATION", "before", "tofd", ["ZTOFDC", "ZMFLX"]),
    ("!*         6.3  INCREMENTATION OF U AND V TENDENCIES, STORAGE OF", "before", "dif", [
        "ZUDIF", "ZVDIF", "ZDTUTOFD", "ZDTVTOFD", "ZDTUSO", "ZDTVSO", "ZDTUVDF", "ZDTVVDF", "ZSLGDIF",
        "ZQTDIF", "ZSLGEVDF", "ZQTEVDF", "ZTSKTIH", "ZTSKTITE", "ZTSKTIP1", "PEVAPTI", "PAHFSTI", "ZAHFLTI",
        "PFLTRTI", "ZG0", "ZEVAPUTI", "PEVAPMU"]),
    ("!*         7.     SURFACE FLUXES - TILES", "before", "incr", [
        "ZSLGE", "ZQTE", "ZSLGEWODIS", "PVOM", "PVOL", "PVDIS", "PVDISG", "PSTRTU", "PSTRTV", "PSTRSOU",
        "PSTRSOV", "ZSTRTOFDU", "ZSTRTOFDV", "PTOFDU", "PTOFDV", "PDISGW3D"]),
    ("PDIFTL  (KIDIA:KFDIA,KLEV) = 0.0_JPRB", "before", "pp", [
        "ZFBLEND", "PDIFTS(:,KLEV)", "PDIFTQ(:,KLEV)", "PUST", "PAHFSTI", "PEVAPTI", "PUSTRTI", "PVSTRTI",
        "PTSKTI", "ZTSKTIP1"]),
]


def main(src: str, dst: str) -> None:
    lines = open(src).read().split("\n")
    zero_lb = set(re.findall(r"\b([A-Z][A-Z0-9_]*)\(KLON,0:KLEV\)", "\n".join(lines)))
    args = []  # (name, intent, rank)
    for line in lines:
        m = DECL.match(line)
        if m:
            name, intent, dims = m.group(3).upper(), m.group(2).upper(), m.group(5)
            args.append((name, intent, 0 if dims is None else dims.count(",") + 1))
            continue
        m = LOGICAL_ARG.match(line)
        if m:
            args.append((m.group(2).upper(), m.group(1).upper(), -1))

    def call(expr: str, label: str | None = None) -> str:
        label = label or expr
        base = re.match(r"\w+", expr).group(0)
        whole = expr == base
        if whole and base in zero_lb:
            return f"CALL DUMP('{label}', {expr}, 0_JPIM)"
        return f"CALL DUMP('{label}', {expr})"

    def block(stage: str, exprs: list[str]) -> list[str]:
        out = [f"CALL DUMP_MARK('{stage}')"]
        for e in exprs:
            if e.startswith("MERGE("):
                label = re.search(r",(\w+(%\w+)*)\)$", e).group(1)
                out.append(f"CALL DUMP('{label}', {e})")
            elif "%" in e:
                out.append(f"CALL DUMP('{e.rsplit('%', 1)[1]}', {e})")
            else:
                out.append(call(e))
        return out

    entry = []
    for name, intent, rank in args:
        if intent in ("IN", "INOUT") and name not in ("YDMODEL",):
            entry.append(f"MERGE(1_JPIM,0_JPIM,{name})" if rank == -1 else name)
    exitv = [name for name, intent, rank in args if intent in ("OUT", "INOUT") and rank != -1]

    text = list(lines)
    out: list[str] = []
    used = set()
    i = 0
    while i < len(text):
        line = text[i]
        s = line.strip()
        if s.startswith("USE PARKIND1"):
            out.append(line)
            out.append("USE VDFDUMP        , ONLY : DUMP_MARK, DUMP")
            used.add("use")
            i += 1
            continue
        if s.startswith("ZEPSILON=100._JPRB*EPSILON(ZEPSILON)"):
            out.append(line)
            out.extend(block("in", ["KSTEP"] + [e for e in entry if e != "KSTEP"]))
            used.add("entry")
            i += 1
            continue
        if s == "END ASSOCIATE" and "exit" not in used:
            out.extend(block("out", exitv))
            used.add("exit")
        hit = False
        for anchor, where, stage, exprs in STAGES:
            if s.startswith(anchor) and stage not in used:
                if where == "before":
                    out.extend(block(stage, exprs))
                    out.append(line)
                else:
                    out.append(line)
                    out.extend(block(stage, exprs))
                used.add(stage)
                hit = True
                break
        if not hit:
            out.append(line)
        i += 1
    missing = {"use", "entry", "exit"} | {s[2] for s in STAGES}
    missing -= used
    if missing:
        raise SystemExit(f"anchors not found: {sorted(missing)}")
    open(dst, "w").write("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
