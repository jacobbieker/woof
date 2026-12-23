#!/bin/bash
# Native MPAS-A v8.4.2 driver_cloudiness on captured inputs (the hex-cuda cloudiness slot's reference).
#
# Run inside the wrf-oracle container with the fortran tree mounted at /f, after `build.sh mpas` built
# MPAS-8.4.2 there (single precision, gfortran):
#   build_native_cloudiness_deck.sh WORKDIR            builds WORKDIR/deck
#   WORKDIR/deck INPUT.bin OUTPUT.bin                  one driver_cloudiness call
#
# Nothing in the scheme arithmetic is transcribed.  cal_cldfra3 (cld_fraction_thompson) and the rslf/rsif it
# calls are the native build's own objects (module_mp_thompson_cldfra3.o, mpas_atmphys_functions.o in
# libdycore.a), and the module state is the native mpas_atmphys_vars.  calc_cldincidence, calc_cldfraction and
# the loops of cloudiness_from_MPAS/cloudiness_to_MPAS are private to mpas_atmphys_driver_cloudiness, so their
# unchanged source lines are included here and compiled with the native build's flags (the pool lookups that
# surround them become dummy arguments).  The cal_cldfra3 call is the driver's own text.
#
# INPUT.bin (little endian stream): int32 nc, nz, scheme (0 cld_incidence, 1 cld_fraction,
#   2 cld_fraction_thompson), f_qc, f_qi; float32 config_len_disp; float32 qv, qc, qi, qs, t, pres, pres_hyd, rho
#   each [nCells][nVertLevels] (MPAS (k,i) order, k fastest); float32 meshDensity[nc], xland[nc].
# OUTPUT.bin: float32 diag_physics cldfrac, then qvrad_p, qcrad_p, qirad_p, qsrad_p, cldfrac_p, each in MPAS
#   (k,i) order; then dx_p[nc], xland_p[nc].
set -euo pipefail
W=$1; mkdir -p "$W"; cd "$W"
M=/f/src/MPAS-8.4.2
P=$M/src/core_atmosphere/physics
D=$P/mpas_atmphys_driver_cloudiness.F
# The loop bodies, from the first "do j = jts,jte" of each subroutine to the line before its end.
body() {
  awk -v name="$1" '
    $0 ~ "^ *subroutine " name "\\(" {inside=1; next}
    inside && $0 ~ "^ *end subroutine " name {exit}
    inside && !started && $0 ~ /^ *do j = jts,jte/ {started=1}
    started {print}' "$D"
}
body cloudiness_from_MPAS > from.inc
body cloudiness_to_MPAS > to.inc
awk '/^ *subroutine calc_cldincidence\(/{p=1} p{print} /^ *end subroutine calc_cldfraction/{exit}' "$D" > calc.inc
awk '/^ *call cal_cldfra3\( *&/{p=1} p{print} p && /^ *\) *$/{exit}' "$D" > cldfra3_call.inc
for f in from.inc to.inc calc.inc cldfra3_call.inc; do [ -s $f ]; done
grep -q 'dx_p(i,j)    = len_disp / meshDensity(i)\*\*0.25' from.inc
grep -q 'cldfrac(k,i) = cldfrac_p(i,k,j)' to.inc
grep -q 'end subroutine calc_cldfraction' calc.inc
grep -q 'gridkm = dx_p' cldfra3_call.inc

cat > deck_module.F <<'EOF'
 module deck_cloudiness
 use mpas_kind_types
 use mpas_atmphys_constants, only: ep_2
 use mpas_atmphys_vars
 implicit none
 private
 public:: deck_from_MPAS,deck_to_MPAS,calc_cldincidence,calc_cldfraction
 contains

 subroutine deck_from_MPAS(len_disp,meshDensity,xland,its,ite)
 integer,intent(in):: its,ite
 real(kind=RKIND),intent(in):: len_disp
 real(kind=RKIND),dimension(:),intent(in):: meshDensity,xland
 integer:: i,j,k
#include "from.inc"
 end subroutine deck_from_MPAS

 subroutine deck_to_MPAS(cldfrac,its,ite)
 integer,intent(in):: its,ite
 real(kind=RKIND),dimension(:,:),intent(inout):: cldfrac
 integer:: i,j,k
#include "to.inc"
 end subroutine deck_to_MPAS

#include "calc.inc"

 end module deck_cloudiness
EOF

cat > deck.F <<'EOF'
 program cloudiness_deck
 use mpas_kind_types
 use mpas_atmphys_vars
 use module_mp_thompson_cldfra3, only: cal_cldfra3
 use deck_cloudiness
 implicit none
 character(len=1024):: input,output
 integer:: nc,nz,scheme,iqc,iqi,i,k,n
 real(kind=RKIND):: len_disp
 real(kind=RKIND),allocatable:: prof(:,:,:),meshDensity(:),xland(:),cldfrac(:,:)

 call get_command_argument(1,input)
 call get_command_argument(2,output)
 open(10,file=trim(input),access='stream',form='unformatted',status='old',convert='little_endian')
 read(10) nc,nz,scheme,iqc,iqi,len_disp
 allocate(prof(nz,nc,8),meshDensity(nc),xland(nc),cldfrac(nz,nc))
 read(10) prof,meshDensity,xland
 close(10)

!MPAS tile bounds (mpas_atmphys_init_microphysics/physics_run_init): owned cells, nVertLevels+1 memory levels.
 ids=1; ide=nc; jds=1; jde=1; kds=1; kde=nz+1
 ims=1; ime=nc; jms=1; jme=1; kms=1; kme=nz+1
 its=1; ite=nc; jts=1; jte=1; kts=1; kte=nz
 f_qc = iqc /= 0
 f_qi = iqi /= 0
 allocate(dx_p(ims:ime,jms:jme),xland_p(ims:ime,jms:jme))
 allocate(qv_p(ims:ime,kms:kme,jms:jme),qc_p(ims:ime,kms:kme,jms:jme),qi_p(ims:ime,kms:kme,jms:jme))
 allocate(qs_p(ims:ime,kms:kme,jms:jme),t_p(ims:ime,kms:kme,jms:jme),pres_p(ims:ime,kms:kme,jms:jme))
 allocate(pres_hyd_p(ims:ime,kms:kme,jms:jme),rho_p(ims:ime,kms:kme,jms:jme))
 allocate(qvrad_p(ims:ime,kms:kme,jms:jme),qcrad_p(ims:ime,kms:kme,jms:jme),qirad_p(ims:ime,kms:kme,jms:jme))
 allocate(qsrad_p(ims:ime,kms:kme,jms:jme),cldfrac_p(ims:ime,kms:kme,jms:jme))
 do n = 1, 8
    do i = 1, nc
       do k = 1, nz
          select case(n)
             case(1); qv_p(i,k,1) = prof(k,i,n)
             case(2); qc_p(i,k,1) = prof(k,i,n)
             case(3); qi_p(i,k,1) = prof(k,i,n)
             case(4); qs_p(i,k,1) = prof(k,i,n)
             case(5); t_p(i,k,1) = prof(k,i,n)
             case(6); pres_p(i,k,1) = prof(k,i,n)
             case(7); pres_hyd_p(i,k,1) = prof(k,i,n)
             case(8); rho_p(i,k,1) = prof(k,i,n)
          end select
       enddo
    enddo
 enddo
 cldfrac = -999.

 call deck_from_MPAS(len_disp,meshDensity,xland,its,ite)
 select case(scheme)
    case(0)
      call calc_cldincidence(cldfrac_p,qcrad_p,qirad_p,f_qc,f_qi,its,ite)
    case(1)
      call calc_cldfraction(cldfrac_p,t_p,pres_p,qvrad_p,qcrad_p,qirad_p,qs_p,its,ite)
    case(2)
#include "cldfra3_call.inc"
    case default
      stop 'unknown scheme'
 end select
 call deck_to_MPAS(cldfrac,its,ite)

 open(11,file=trim(output),access='stream',form='unformatted',status='replace',convert='little_endian')
 write(11) cldfrac
 write(11) ((qvrad_p(i,k,1),k=1,nz),i=1,nc)
 write(11) ((qcrad_p(i,k,1),k=1,nz),i=1,nc)
 write(11) ((qirad_p(i,k,1),k=1,nz),i=1,nc)
 write(11) ((qsrad_p(i,k,1),k=1,nz),i=1,nc)
 write(11) ((cldfrac_p(i,k,1),k=1,nz),i=1,nc)
 write(11) dx_p(1:nc,1),xland_p(1:nc,1)
 close(11)
 end program cloudiness_deck
EOF

# The native build's own compile line for physics sources (build/mpas-atm.log).
FLAGS="-D_MPI -DCORE_ATMOSPHERE -DMPAS_NAMELIST_SUFFIX=atmosphere -DMPAS_EXE_NAME=atmosphere_model -DSINGLE_PRECISION
 -DMPAS_NATIVE_TIMERS -DMPAS_GIT_VERSION=v8.4.2 -DMPAS_BUILD_TARGET=gfortran -DMPAS_SMIOL_SUPPORT -DMPAS_USE_MPI_F08 -Dmpas
 -O3 -ffree-line-length-none -fconvert=big-endian -ffree-form"
INC="-I$M/src/framework -I$P -I$P/physics_wrf -I$P/physics_mmm -I$M/src/external/esmf_time_f90 -I$M/src/external/SMIOL"
mpif90 $FLAGS -cpp -c deck_module.F $INC
mpif90 $FLAGS -cpp -c deck.F $INC
mpif90 -O3 -o deck deck.o deck_module.o $P/physics_wrf/module_mp_thompson_cldfra3.o -L$M/src -ldycore -lops -lframework \
  -L$M/src/external/SMIOL -lsmiolf -lsmiol -L/usr/ -lnetcdf -L/f/build/pnetcdf/lib -lpnetcdf \
  -L$M/src/external/esmf_time_f90 -lesmf_time
gfortran --version | head -1 > compiler.txt
sha256sum "$D" $P/physics_wrf/module_mp_thompson_cldfra3.F $P/physics_wrf/module_mp_thompson_cldfra3.o \
  $P/mpas_atmphys_functions.F from.inc to.inc calc.inc cldfra3_call.inc > sha256.txt
cat compiler.txt
