! WOOF-OPTIN: wrfchem_pnnl
! A stand-in for phys/module_mixactivate.F's mixactivate with WRF's argument list: it writes what
! mosaic_mixactivate (chem/module_mixactivate_wrappers.F) hands it -- MOSAIC's aerosol description and the bulk
! hygroscopicity the wrapper computes -- and computes nothing.  mixactivate itself is graded by oracle/activate.
module module_mixactivate
contains
subroutine mixactivate(  msectional,            &
           chem, num_chem, qv, qc, qi, qndrop3d,         &
           temp, w, ddvel, idrydep_onoff,  &
           maxd_acomp, maxd_asize, maxd_atype, maxd_aphase,   &
           ncomp_aer, nsize_aer, ntype_aer, nphase_aer,  &
           numptr_aer, massptr_aer, dlo_sect, dhi_sect, sigmag_aer, dpvolmean_aer,  &
           dens_aer, mw_aer,               &
           waterptr_aer, hygro, ai_phase, cw_phase,              &
           ids,ide, jds,jde, kds,kde,                            &
           ims,ime, jms,jme, kms,kme,                            &
           its,ite, jts,jte, kts,kte,                            &
           rho, zm, dz8w, p_at_w, t_at_w, kvh,      &
           cldfra, cldfra_old, qsrflx,          &
           ccn1, ccn2, ccn3, ccn4, ccn5, ccn6, nsource,       &
           grid_id, ktau, dtstep, &
           f_qc, f_qi                       )
  use oracle_io
  implicit none
  integer, intent(in) :: grid_id, ktau, num_chem, msectional, idrydep_onoff
  integer, intent(in) :: ids,ide, jds,jde, kds,kde, ims,ime, jms,jme, kms,kme, its,ite, jts,jte, kts,kte
  integer :: maxd_aphase, nphase_aer, maxd_atype, ntype_aer, maxd_asize, maxd_acomp, nsize_aer(maxd_atype)
  integer, intent(in) :: ncomp_aer(maxd_atype), massptr_aer(maxd_acomp, maxd_asize, maxd_atype, maxd_aphase), &
       waterptr_aer(maxd_asize, maxd_atype), numptr_aer(maxd_asize, maxd_atype, maxd_aphase), ai_phase, cw_phase
  real, intent(in) :: dlo_sect(maxd_asize, maxd_atype), dhi_sect(maxd_asize, maxd_atype), &
       sigmag_aer(maxd_asize, maxd_atype), dens_aer(maxd_acomp, maxd_atype), mw_aer(maxd_acomp, maxd_atype), &
       dpvolmean_aer(maxd_asize, maxd_atype)
  real, intent(inout), dimension(ims:ime, kms:kme, jms:jme, num_chem) :: chem
  real, intent(in), dimension(ims:ime, kms:kme, jms:jme) :: qv, qc, qi, temp, w, rho, zm, dz8w, p_at_w, t_at_w, kvh
  logical, optional :: f_qc, f_qi
  real, intent(inout), dimension(ims:ime, kms:kme, jms:jme) :: qndrop3d, cldfra, cldfra_old
  real, intent(in) :: dtstep, ddvel(its:ite, jts:jte, num_chem)
  real, intent(in) :: hygro(its:ite, kts:kte, jts:jte, maxd_asize, maxd_atype)
  real, intent(out) :: qsrflx(ims:ime, jms:jme, num_chem)
  real, intent(out), dimension(ims:ime, kms:kme, jms:jme) :: nsource, ccn1, ccn2, ccn3, ccn4, ccn5, ccn6
  integer :: nc
  call oracle_put('maxd', (/ maxd_acomp, maxd_asize, maxd_atype, maxd_aphase /))
  call oracle_put('scalars', (/ msectional, ntype_aer, nphase_aer, ai_phase, cw_phase, num_chem /))
  call oracle_put('ncomp_aer', ncomp_aer)
  call oracle_put('nsize_aer', nsize_aer)
  call oracle_put('numptr_aer', numptr_aer)
  nc = maxval(ncomp_aer(1:ntype_aer))
  ! massptr_aer over the components the types carry (the rest are never read), (size, type) folded into one rank
  call oracle_put('massptr_aer', reshape(massptr_aer(1:nc, :, :, :), (/ nc, maxd_asize * maxd_atype, maxd_aphase /)))
  call oracle_put('waterptr_aer', waterptr_aer)
  call oracle_put('dlo_sect', dlo_sect)
  call oracle_put('dhi_sect', dhi_sect)
  call oracle_put('sigmag_aer', sigmag_aer)
  call oracle_put('dpvolmean_aer', dpvolmean_aer)
  call oracle_put('dens_aer', dens_aer(1:nc, :))
  call oracle_put('mw_aer', mw_aer(1:nc, :))
  call oracle_put('hygro', hygro(its, :, jts, :, :))
  qsrflx = 0.0; nsource = 0.0; ccn1 = 0.0; ccn2 = 0.0; ccn3 = 0.0; ccn4 = 0.0; ccn5 = 0.0; ccn6 = 0.0
end subroutine mixactivate
end module module_mixactivate
