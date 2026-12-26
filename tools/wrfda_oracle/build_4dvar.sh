#!/bin/bash
# Build the WRFDA 4D-Var oracle (docs/dev/WRFDA-4DVAR-PLAN.md, PR 4D.0)
# inside wrf-oracle:u2404: WRFPLUS $VER, then WRFDA $VER configured with
# "4dvar" against it.  Both are GNU serial (configure option 17), so the
# runs are deterministic, and both promote reals to 8 bytes as WRFDA does.
#
# Steps, each idempotent on a fresh tree:
#   src      unpack the pinned tarball (checked by SHA-256) into
#            $W/src/WRFPLUSV$VER and $W/src/WRFDAV$VER-4dvar
#   wrfplus  ./configure wrfplus; ./compile wrfplus  (main/wrfplus.exe)
#   wrfda    ./configure 4dvar with WRFPLUS_DIR; ./compile all_wrfvar
#   dump     copy the 4dvar tree to WRFDAV$VER-4dvar-dump, clean it, hook
#            woof_dump.inc in and put the a_/g_ fields on auxhist streams
#            7 and 8 (apply_dump_patch.sh), and build it
# The pinned trees are never patched; only the -dump copy is.
# VER (default 4.8.1, the gate of record; 4.7.1 the earlier oracle) picks
# the release.  4.7.1 unpacks $W/src/v4.7.1.tar.gz (checked by SHA-256).
# 4.8.1 cannot: from 4.8 WRF's phys/ pulls NoahMP, MMM-physics, MYNN-EDMF,
# MYNN-SFC, TEMPO, GFL and fire_behavior in as git submodules, which the
# release asset lacks (and a tree that is not a git checkout cannot fetch:
# phys/Makefile's submodules target fails and WRFPLUS's physics never
# links).  So 4.8.1 copies CLONE, a recursive clone of tag v4.8.1, without
# its .git directories, and checks every file against MANIFEST
# (sha256sum format, relative to the tree; its own SHA-256 is pinned).
# usage: build_4dvar.sh src|wrfplus|wrfda|dump
#   J (default 6): make jobs for the wrfplus step (compile all_wrfvar
#   picks its own); RESUME=1 (wrfplus): keep the configured tree
#   and its objects, to finish a compile a killed compiler stopped
set -eux
STEP=${1:?usage: build_4dvar.sh src|wrfplus|wrfda|dump}
export HOME=/tmp NETCDF=/usr; JOBS=${J:-6}; unset J   # compile reads J as "-j N"
W=${W:-/d/scratch/wrfda}; W=$(cd "$W" && pwd); S=$W/src
VER=${VER:-4.8.1}
case "$VER" in
4.7.1) TAR=$S/v4.7.1.tar.gz
       TAR_SHA=11186188b033d26332e31769c1f7aff9349406920a7f72eeb256d5881f7223f4;;
4.8.1) CLONE=${CLONE:-/d/fortran/src/WRF-4.8.1-dl/git-v4.8.1}
       MANIFEST=${MANIFEST:-/d/fortran/src/WRF-4.8.1-dl/manifest-v4.8.1.sha256}
       MANIFEST_SHA=5cc4ba300b378f73837b8d8ec90bca7bd1a0b6e82c71fcda9c7ad27cdbe23697;;
*) echo "VER must be 4.7.1 or 4.8.1" >&2; exit 2;;
esac
PLUS=$S/WRFPLUSV$VER; DA=$S/WRFDAV$VER-4dvar
OPT=17   # GNU (gfortran/gcc), serial
here=$(cd "$(dirname "$0")" && pwd)
case "$STEP" in
src)
  if [ "$VER" = 4.7.1 ]; then echo "$TAR_SHA  $TAR" | sha256sum -c -
  else echo "$MANIFEST_SHA  $MANIFEST" | sha256sum -c -; fi
  for t in "$PLUS" "$DA"; do
    [ -e "$t" ] && { echo "$t exists; remove it to unpack again" >&2; exit 2; }
    x=$(mktemp -d "$S/.x.XXXXXX")
    if [ "$VER" = 4.7.1 ]; then
      tar xzf "$TAR" -C "$x"; mv "$x/WRFV$VER" "$t"
    else
      mkdir "$x/t"; tar -C "$CLONE" --exclude=.git -cf - . | tar -C "$x/t" -xf -
      (cd "$x/t" && sha256sum -c --quiet "$MANIFEST") || { echo "$CLONE does not match $MANIFEST" >&2; exit 1; }
      mv "$x/t" "$t"
    fi
    rmdir "$x"
  done
  ;;
wrfplus)
  cd "$PLUS"
  if [ "${RESUME:-0}" = 1 ] && [ -s configure.wrf ]; then
    echo "RESUME=1: keeping the configured tree and its objects (a retry after a killed compile)"
  else
    ./clean -a >/dev/null 2>&1 || true
    printf "%s\n" "$OPT" | ./configure wrfplus
  fi
  grep -q -- "-fdefault-real-8" configure.wrf || { echo "WRFPLUS is not built with 8-byte reals" >&2; exit 1; }
  rm -f main/wrfplus.exe main/libwrflib.a
  /usr/bin/time -v ./compile -j "$JOBS" wrfplus > "$W/build-wrfplus-$VER.log" 2>&1 || true
  if grep -q "Killed signal terminated program" "$W/build-wrfplus-$VER.log"; then
    echo "a compiler was killed (out of memory?): retry with RESUME=1 and a smaller J" >&2
  fi
  [ -x main/wrfplus.exe ] && [ -s main/libwrflib.a ] || { echo "WRFPLUS did not build: see $W/build-wrfplus-$VER.log" >&2; exit 1; }
  ls -la main/wrfplus.exe main/libwrflib.a
  ;;
wrfda|dump)
  [ -s "$PLUS/main/libwrflib.a" ] || { echo "build WRFPLUS first (build_4dvar.sh wrfplus)" >&2; exit 2; }
  export WRFPLUS_DIR=$PLUS
  if [ "$STEP" = dump ]; then
    [ -x "$DA/var/build/da_wrfvar.exe" ] || { echo "build the pinned 4dvar tree first (build_4dvar.sh wrfda)" >&2; exit 2; }
    rm -rf "$DA-dump"; cp -a "$DA" "$DA-dump"; cd "$DA-dump"
    # the patch edits the Registry (streams 7 and 8 on the a_/g_ fields),
    # which every module_domain user depends on: rebuild from a fresh
    # configure (a plain ./clean also drops var/build's source links)
    ./clean -a >/dev/null 2>&1 || true
    printf "%s\n" "$OPT" | ./configure 4dvar
    grep -q "VAR4D" configure.wrf || { echo "configure.wrf has no VAR4D: not a 4dvar build" >&2; exit 1; }
    bash "$here/apply_dump_patch.sh" "$DA-dump"
    LOG=$W/build-WRFDAV$VER-4dvar-dump.log
  else
    cd "$DA"
    ./clean -a >/dev/null 2>&1 || true
    printf "%s\n" "$OPT" | ./configure 4dvar
    grep -q "VAR4D" configure.wrf || { echo "configure.wrf has no VAR4D: not a 4dvar build" >&2; exit 1; }
    LOG=$W/build-WRFDAV$VER-4dvar.log
  fi
  rm -f var/build/da_wrfvar.exe
  /usr/bin/time -v ./compile all_wrfvar > "$LOG" 2>&1 || true
  [ -x var/build/da_wrfvar.exe ] || { echo "da_wrfvar.exe was not linked: see $LOG" >&2; exit 1; }
  ls -la var/build/da_wrfvar.exe
  ;;
*) echo "STEP must be src, wrfplus, wrfda or dump" >&2; exit 2;;
esac
