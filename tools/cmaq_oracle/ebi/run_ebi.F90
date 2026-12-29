! CHEM (hrdriver.F) and its routines on a set of points read from a file, results written as fixtures.
!   run_ebi INPUT OUTDIR
! INPUT (stream): npts, step (s); then real(4) per point: ta, pres, qv, dens, ocean, surf zone, ice, rj(NPHOTAB),
! khetero(NHETERO), concentrations(NUMB_MECH_SPC); all in the mechanism's order.
program run_ebi
  use hgrd_defn; use vgrd_defn; use cgrid_spcs; use rxns_data; use rxns_function
  use hrdata, only: ebi_tmstep, yc, yc0, ycp, prod, loss, rki, rki_sav, rxrat, temp, atmpres, h2o, seawater
  use aerosol_chemistry, only: khetero
  use phot_mod, only: rj
  use centralized_io_module
  use utilio_defn, only: sec2time, logdev
  implicit none
  interface
    subroutine chem(cgrid, jdate, jtime, tstep)
      real, pointer :: cgrid(:, :, :, :)
      integer :: jdate, jtime, tstep(3)
    end subroutine
    subroutine hrg1(dtc); real(8), intent(in) :: dtc; end subroutine
    subroutine hrg2(dtc); real(8), intent(in) :: dtc; end subroutine
    subroutine hrg3(dtc); real(8), intent(in) :: dtc; end subroutine
    subroutine hrg4(dtc); real(8), intent(in) :: dtc; end subroutine
  end interface
  real, pointer :: cgrid(:, :, :, :)
  real, allocatable :: column(:), gas(:), rates(:)
  real(8), allocatable :: r8(:, :), work(:, :)
  character(1024) :: input, outdir
  integer :: npts, step, u, i, s, tstep(3), k, u2, place(numb_mech_spc)
  real(8) :: dtc
  call get_command_argument(1, input)
  call get_command_argument(2, outdir)
  open (newunit=logdev, file='/dev/null')
  open (newunit=u, file=trim(input), access='stream', form='unformatted', status='old')
  read (u) npts, step
  ncols = npts
  ! Species lists: gases first, then the particle species, as CGRID orders them.
  n_gc_spc = count(species_list%species_type == 'GC')
  n_ae_spc = count(species_list%species_type == 'AE')
  nspcsd = n_gc_spc + n_ae_spc + 1
  ae_strt = n_gc_spc + 2
  allocate (gc_spc(n_gc_spc), gc_molwt(n_gc_spc), ae_spc(n_ae_spc), ae_molwt(n_ae_spc))
  allocate (nr_spc(0), tr_spc(0), nr_molwt(0), tr_molwt(0))
  gc_spc = pack(species_list%chemistry_spc, species_list%species_type == 'GC')
  ae_spc = pack(species_list%chemistry_spc, species_list%species_type == 'AE')
  gc_molwt = real(pack(species_list%species_molwt, species_list%species_type == 'GC'), 4)
  ae_molwt = real(pack(species_list%species_molwt, species_list%species_type == 'AE'), 4)
  allocate (cgrid(npts, 1, 1, nspcsd), rj(npts, 1, 1, nphotab), khetero(nhetero, npts, 1, 1))
  allocate (ocean(npts, 1), szone(npts, 1), in_ice(npts, 1), in_ta(npts, 1, 1), in_qv(npts, 1, 1))
  allocate (in_dens(npts, 1, 1), in_pres(npts, 1, 1))
  allocate (column(7), rates(nphotab + nhetero), gas(numb_mech_spc), r8(nrxns, npts), work(numb_mech_spc*3 + nrxns, npts))
  cgrid = 0.0
  ! MAP_CHEMISTRY_SPECIES may run once only (hrinit calls it), so the places are counted here.
  k = 0; u2 = 0
  do s = 1, numb_mech_spc
    if (species_list(s)%species_type == 'GC') then
      k = k + 1; place(s) = k
    else
      u2 = u2 + 1; place(s) = ae_strt + u2 - 1
    end if
  end do
  do i = 1, npts
    read (u) column, rates, gas
    in_ta(i, 1, 1) = column(1); in_pres(i, 1, 1) = column(2); in_qv(i, 1, 1) = column(3)
    in_dens(i, 1, 1) = column(4); ocean(i, 1) = column(5); szone(i, 1) = column(6); in_ice(i, 1) = column(7)
    rj(i, 1, 1, :) = rates(1:nphotab)
    khetero(:, i, 1, 1) = rates(nphotab + 1:)
    do s = 1, numb_mech_spc
      cgrid(i, 1, 1, place(s)) = gas(s)
    end do
  end do
  close (u)
  tstep = sec2time(step)
  call chem(cgrid, 2026001, 0, tstep)
  if (any(place /= cgrid_index)) stop 7
  open (newunit=u, file=trim(outdir)//'/gas.f4', access='stream', form='unformatted', status='replace')
  do s = 1, numb_mech_spc
    write (u) cgrid(:, 1, 1, place(s))
  end do
  close (u)
  ! The routines on their own: RKI at every point, and one pass of the solver's routines at each point's
  ! starting concentrations (RXRAT, YCP of the four groups, PROD, LOSS).
  open (newunit=u, file=trim(input), access='stream', form='unformatted', status='old')
  read (u) npts, step
  dtc = ebi_tmstep
  ycp = 0.0d0; prod = 0.0d0; loss = 0.0d0
  do i = 1, npts
    read (u) column, rates, gas
    call one_point()
    r8(:, i) = rki
    work(1:nrxns, i) = rxrat
    k = nrxns
    work(k + 1:k + numb_mech_spc, i) = ycp;  k = k + numb_mech_spc
    work(k + 1:k + numb_mech_spc, i) = prod; k = k + numb_mech_spc
    work(k + 1:k + numb_mech_spc, i) = loss
  end do
  close (u)
  open (newunit=u, file=trim(outdir)//'/routines.f8', access='stream', form='unformatted', status='replace')
  write (u) r8, work
  close (u)
contains
  subroutine one_point()
    real(8) :: rr(1, nphotab), hh(1, nhetero)
    rr(1, :) = real(rates(1:nphotab), 8)
    hh(1, :) = real(rates(nphotab + 1:), 8)
    ! hrdriver's own statements for the scalars, with its module variables
    temp(1) = real(column(1), 8)
    atmpres(1) = real(1.0/101325.0, 8)*real(column(2), 8)
    h2o(1) = real(max((1.0e6*28.9628/18.0153)*column(3), 0.0), 8)
    seawater(1) = max(0.0d0, real((column(5) + column(6)) - column(7), 8))
    call calc_rconst(temp, atmpres, h2o, rr, hh, maxval(rr) > 0.0d0, seawater, rki_sav, 1)
    rki = rki_sav(1, :)
    yc = real(max(gas, 1.0e-30), 8)
    yc0 = yc
    ycp = 0.0d0
    call hrrates
    call hrg1(dtc); call hrg2(dtc); call hrg3(dtc); call hrg4(dtc)
    call hrprodloss
  end subroutine
end program
