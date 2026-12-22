#!/usr/bin/env bash
# The regime of WRF v4.8.1's ice call, then its unmodified SFDDAGD with that regime and with regime 0.
#   bash run.sh WRF_4_8_1_SOURCE OUT_DIR      (GNU Fortran 13.3.0, glibc 2.39; python3 with numpy)
# Writes ice-regime-wrf481.json, the fixture tests/data/ice_regime_wrf481.json.
set -euo pipefail
wrf=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2"); here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); tools=$(dirname "$here")
gfortran --version | head -1 | grep -q ' 13\.3\.0' || { echo "needs GNU Fortran 13.3.0" >&2; exit 3; }
cd "$out"
flags="-cpp -ffree-form -ffree-line-length-none -O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -DRWORDSIZE=4"
sources="phys/ccpp_kind_types.F phys/physics_mmm/sf_sfclayrev.F90 phys/module_sf_sfclayrev.F share/module_model_constants.F phys/module_fdda_psufddagd.F"
objects=
for f in $sources; do o=$(basename "${f%.*}").o; gfortran $flags -c "$wrf/$f" -o "$o"; objects="$objects $o"; done
gfortran -O0 -ffree-form -ffree-line-length-none "$tools/sfclayrev_wrf480_oracle/run_sfclayrev480.F90" \
    ccpp_kind_types.o sf_sfclayrev.o module_sf_sfclayrev.o -o surface
# 4.8.1's SFDDAGD takes one more argument than 4.6.1's, the minutes since a restart (curr_mins2), for its clock.
sed 's/call sfddagd(1,dx,10.,coef,1,1,60,/call sfddagd(1,dx,10.,coef,coef,1,1,60,/' \
    "$tools/fdda_sfc_wrf461_oracle/surface_bridge.F90" > surface_bridge481.F90
grep -q 'coef,coef,1,1,60' surface_bridge481.F90
gfortran $flags surface_bridge481.F90 "$here/run_sfddagd.F90" \
    module_model_constants.o module_fdda_psufddagd.o -o nudging
python3 "$here/make_inputs.py" inputs.hex
./surface inputs.hex surface.hex .003 1
(cd "$wrf" && sha256sum $sources) > sources.sha256
python3 - "$out" <<'PY'
import json, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1])
inputs = {int(r[0]): r[1:] for r in (l.split() for l in (out / "inputs.hex").read_text().splitlines())}
regime = {}
for line in (out / "surface.hex").read_text().splitlines():
    row = line.split()
    if line.startswith("#") or row[0] != "1":        # arm 1: isfflx 1, no optional flux forms, no form drag
        continue
    words = row[7:]                                  # after arm, three switches, tofd, step, case
    regime[int(row[6])] = words
with open(out / "nudging-inputs.hex", "w") as f:
    for case, x in inputs.items():
        # regime, znt (the ice call's), u, v, theta (as t), t, qv, p
        f.write(f"{case:6d} " + " ".join((regime[case][8], regime[case][0], x[0], x[1], x[2], x[2], x[3], x[4])) + "\n")
subprocess.run([str(out / "nudging"), str(out / "nudging-inputs.hex"), str(out / "nudging.hex")], check=True)
tend = {int(r[0]): r[1:] for r in (l.split() for l in (out / "nudging.hex").read_text().splitlines())}
sources = dict(reversed(l.split()) for l in (out / "sources.sha256").read_text().splitlines())
json.dump({"wrf": "v4.8.1 e209f84a1a811424990a8f2f373a0b77c0d35f0d", "compiler": "GNU Fortran 13.3.0, glibc 2.39",
           "sources_sha256": sources,
           "columns": [{"inputs": inputs[c], "regime": regime[c][8], "znt": regime[c][0], "ice_regime": tend[c][:2],
                        "regime_0": tend[c][2:]} for c in sorted(inputs)]},
          open(out / "ice-regime-wrf481.json", "w"), indent=1)
PY
