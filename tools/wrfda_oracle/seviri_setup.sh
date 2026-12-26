#!/bin/bash
# The 4D.6.A2 radiance lanes: add synthetic SEVIRI clear-sky radiances to a
# WRFDA run directory that run_fgat.sh or run_4dvar.sh has set up (cwd).
# Called by them when SEVIRI is set:
#   SEVIRI   a directory with seviri01.bufr .. seviri07.bufr (seviri_bufr.f90
#            from seviri_scene.py's pixelsNN.txt), scenes.npz and, for VarBC, VARBC.in
#   CRTM_COEFFS (default $W/crtm_coeffs) WRFDA 4.7.1's CRTM 2.3.0 coefficients
#   THIN_KM  (default 120) thinning_mesh for the one sensor
#   CRTM_IRLAND (default IGBP.IRland.EmisCoeff.bin) crtm_irland_coef: WRFDA stops
#            unless its classification is in the first guess's MMINLU (the
#            testdata's is MODIFIED_IGBP_MODIS_NOAH; WRFDA's default is USGS)
# Namelist: use_seviriobs, one sensor (MSG-3 SEVIRI: 12 3 21), CRTM with the
# K-matrix, clear sky, thinning, QC, the radiance ASCII diagnostics, and
# use_varbc when VARBC.in is there (else off).
# usage: seviri_setup.sh S   (S: the WRFDA tree, for radiance_info)
set -eux
S=${1:?usage: seviri_setup.sh <WRFDA tree>}
: "${SEVIRI:?SEVIRI is not set}"
for n in 1 2 3 4 5 6 7; do ln -sf "$SEVIRI/seviri0$n.bufr" "seviri0$n.bufr"; done
cp "$SEVIRI/scenes.npz" scenes.npz   # the same pixels for woof (seviri_scene.py)
ln -sfn "${CRTM_COEFFS:-$W/crtm_coeffs}" crtm_coeffs
[ -s crtm_coeffs/seviri_m10.SpcCoeff.bin ] || { echo "no seviri_m10 coefficients in crtm_coeffs" >&2; exit 2; }
ln -sfn "$S/var/run/radiance_info" radiance_info
VARBC=.false.
if [ -s "$SEVIRI/VARBC.in" ]; then cp "$SEVIRI/VARBC.in" VARBC.in; VARBC=.true.; fi
python3 - "$VARBC" "${THIN_KM:-120}" "${CRTM_IRLAND:-IGBP.IRland.EmisCoeff.bin}" <<'PY'
import re, sys
varbc, thin, irland = sys.argv[1:4]
want = {"wrfvar4": {"use_seviriobs": ".true."},
        "wrfvar14": {"rtminit_nsensor": "1", "rtminit_platform": "12", "rtminit_satid": "3", "rtminit_sensor": "21",
                     "thinning": ".true.", "thinning_mesh": thin, "qc_rad": ".true.", "write_iv_rad_ascii": ".true.",
                     "rtm_option": "2", "use_crtm_kmatrix": ".true.", "crtm_cloud": ".false.", "use_varbc": varbc,
                     "crtm_coef_path": "'./crtm_coeffs'", "crtm_irland_coef": f"'{irland}'"}}
out, group, seen = [], None, set()
for line in open("namelist.input").read().splitlines():
    s = line.strip()
    m = re.match(r"&(\w+)", s)
    if m:
        group = m.group(1).lower()
    elif s == "/" and group in want:
        out += [f"{k}={v}," for k, v in want[group].items() if (group, k) not in seen]
        seen |= {(group, k) for k in want[group]}
        group = None
    else:
        m = re.match(r"\s*(\w+)\s*=", line)
        if group in want and m and m.group(1).lower() in want[group]:
            k = m.group(1).lower()
            line = f"{k}={want[group][k]},"
            seen.add((group, k))
    out.append(line)
missing = [f"&{g} {k}" for g, kv in want.items() for k in kv if (g, k) not in seen]
if missing:
    sys.exit(f"namelist.input has no group for {missing}")
open("namelist.input", "w").write("\n".join(out) + "\n")
PY
grep -q "^use_seviriobs=.true.," namelist.input
