#!/usr/bin/env bash
# Run the OpenIFS SCM oracle cases (after build.sh): BOMEX (trade-wind cumulus) and TWPICE (deep
# tropical convection), the first 6 h at the package's 450 s step, with the package's own namelists.
#
# The cases come from ECMWF's SCM test-case package for 48r1 (scm_openifs_48r1.tar.gz, about 28 MB),
# fetched once and checked against its sha256; it is not redistributed.  The ecmwf-ifs/scm-data
# GitHub repository is the tool that makes such input files from IFS analyses, not the cases.
#
#   tools/openifs_scm_oracle/run_cases.sh <work-dir>
set -euo pipefail
work=$(realpath -m "${1:?usage: run_cases.sh <work-dir>}")
url=https://openifs.ecmwf.int/data/scm/48r1/scm_openifs_48r1.tar.gz
sha=e87502d6050509d8b88ce5c26c7490ead75ad118ca824ee18a04bc330ebe7ebd
pixi=${PIXI:-$HOME/.pixi/bin/pixi}
set +u; eval "$(cd "$work/env" && "$pixi" shell-hook --frozen)"; set -u
mkdir -p "$work/dl" "$work/expt"
tarball="$work/dl/scm_openifs_48r1.tar.gz"
[ -f "$tarball" ] || curl -sSfL -o "$tarball" "$url"
echo "$sha  $tarball" | sha256sum -c --quiet
[ -d "$work/expt/scm_openifs/48r1/scm-cases" ] || tar -xzf "$tarball" -C "$work/expt"

export OIFS_HOME="$work/src/openifs" SCM_EXEC="$work/build/bin/MASTER_scm.DP"
export SCM_VERSIONDIR="$work/expt/scm_openifs/48r1"
export SCM_PROJDIR="$SCM_VERSIONDIR/scm-projects" SCM_RUNDIR="$SCM_VERSIONDIR/scm-projects/ref48r1"
export SCM_LOGFILE="$SCM_RUNDIR/scm_run_log.txt" OMP_NUM_THREADS=1
mkdir -p "$SCM_RUNDIR"
cd "$SCM_RUNDIR"
for case in BOMEX TWPICE; do
  rm -rf "scmout_${case}_oracle_450s"
  bash "$OIFS_HOME/scripts/scm/run.scm" -c "$case" -s "scm_in.${case}_137.nc" \
    -n "$SCM_VERSIONDIR/scm-cases/$case/namelist.$case" -t 450 -d h6 -x oracle -X "$SCM_EXEC" \
    > "run_$case.log" 2>&1
  grep -q "Single Column Model Completed Successfully" "run_$case.log"
  echo "$SCM_RUNDIR/scmout_${case}_oracle_450s"
done
