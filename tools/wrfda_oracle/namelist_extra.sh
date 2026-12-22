#!/bin/bash
# Insert the comma-terminated settings of WRFVAR7 / WRFVAR15 / WRFVAR16 / WRFVAR19 (e.g.
# WRFVAR16='alpha_hydrometeors=.true.,') into those groups of a WRFDA namelist, and set MP as its mp_physics.
# Every inserted key must then be there exactly once (a later line of the same key would override it).
# usage: [MP=6] [WRFVAR7=...] [WRFVAR15=...] [WRFVAR16=...] [WRFVAR19=...] namelist_extra.sh namelist.input
set -eu
NL=${1:?usage: namelist_extra.sh namelist.input}
if [ -n "${MP:-}" ]; then
  case "$MP" in *[!0-9]*) echo "MP must be a number" >&2; exit 2;; esac
  sed -i "s/^mp_physics=3,/mp_physics=${MP},/" "$NL"
  grep -q "^mp_physics=${MP}," "$NL" || { echo "mp_physics=$MP did not reach $NL" >&2; exit 2; }
fi
for g in 7 15 16 19; do
  v=WRFVAR$g; v=${!v:-}; v=${v// /}
  case "$v" in */*|*\&*|*\\*) echo "WRFVAR$g must not contain / & or \\" >&2; exit 2;; esac
  [ -z "$v" ] || sed -i "s/^&wrfvar$g\$/\&wrfvar$g\n${v//,/,\\n}/" "$NL"
  for kv in ${v//,/ }; do
    k=${kv%%=*}
    [ "$(grep -c "^[[:space:]]*$k[[:space:]]*=" "$NL")" = 1 ] \
      || { echo "namelist key $k is not in $NL exactly once" >&2; exit 2; }
  done
done
