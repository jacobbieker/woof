#!/bin/bash
# Make WRFDA 4.8.1's lightning reader run with num_fgat_time > 1 (FGAT and 4D-Var), for the woof lightning
# gates (docs/var.md "Lightning").  Unpatched, 4.8.1 stops in da_setup_obs_structures_lightning with
# "Fortran runtime error: End of record": 'ob', n, '.lightning' (14 characters) is written into
# filename(1:10).  Two more slot bugs follow it: the scan stores each file's own report count as
# plocal(n) (not the running total), and da_read_obs_lightning restarts nlocal at 0 for every file, so a
# later slot overwrites an earlier one.  This patch fixes the three as WRFDA's other types do it
# (cumulative plocal/ptotal, nlocal continuing from plocal(time-1)); one-slot 3D-Var is unchanged.
#
# usage: apply_lightning_patch.sh TREE   (a configured WRFDA 4.8.1 tree; then build.sh with INCREMENTAL=1)
set -eu
T=${1:?usage: apply_lightning_patch.sh TREE}
S=$T/var/da/da_setup_structures/da_setup_obs_structures_lightning.inc
R=$T/var/da/da_obs_io/da_read_obs_lightning.inc
grep -q "woof lightning FGAT patch" "$S" && { echo "already patched"; exit 0; }
[ "$(grep -c "write(filename(1:10), fmt='(a, i2.2, a)') 'ob', n,'.lightning'" "$S")" = 2 ] || { echo "$S: unexpected source" >&2; exit 2; }
[ "$(grep -c '^   nlocal = 0$' "$R")" = 1 ] || { echo "$R: unexpected source" >&2; exit 2; }
sed -i "s/write(filename(1:10), fmt='(a, i2.2, a)') 'ob', n,'.lightning'/write(filename(1:14), fmt='(a, i2.2, a)') 'ob', n,'.lightning'/" "$S"
# the FGAT scan loop: running totals, then the totals as nlocal/ntotal
sed -i '0,/^         iv%info(lightning)%plocal(n) = iv%info(lightning)%nlocal$/s//         iv%info(lightning)%plocal(n) = iv%info(lightning)%plocal(n-1) + iv%info(lightning)%nlocal ! woof lightning FGAT patch/' "$S"
sed -i '0,/^         iv%info(lightning)%ptotal(n) = iv%info(lightning)%ntotal$/s//         iv%info(lightning)%ptotal(n) = iv%info(lightning)%ptotal(n-1) + iv%info(lightning)%ntotal/' "$S"
sed -i '0,/^      end do$/s//      end do\n      iv%info(lightning)%nlocal = iv%info(lightning)%plocal(num_fgat_time)\n      iv%info(lightning)%ntotal = iv%info(lightning)%ptotal(num_fgat_time)/' "$S"
sed -i 's/^   nlocal = 0$/   nlocal = iv%info(lightning)%plocal(iv%time-1) ! woof lightning FGAT patch/' "$R"
grep -n "woof lightning FGAT patch\|filename(1:14)\|plocal(num_fgat_time)" "$S" "$R"
