! Runs CMAQ's own PHOT once.  Arguments: input file, output file, YYYYDDD, HHMMSS, step in seconds, columns, levels.
! Input (REAL(4)): 2-D lat lon height seaice snow part, land-use fractions (20), then 3-D fields [column, level].
! Output: coszen, 1 sun distance, 1 least stratosphere, albedo, total ozone, light at the ground, rates,
! resolved-sky rates, then cross sections and yields of the first column.
subroutine convcld_prop_acm(jdate, jtime, tstep)
  use oracle_inputs
  use phot_met_data
  use grid_conf
  implicit none
  integer, intent(in) :: jdate, jtime, tstep(3)
  integer :: k
  call clear_acm_cloud(jdate, jtime)  ! allocates on the first call, as the real routine's call does
  acm_clouds(:, 1) = in_part
  do k = 1, nlays
    acm_cfrac(k, :, 1) = in_sub(:, k, 1)
    acm_qc(k, :, 1) = in_sub(:, k, 2)
    acm_qi(k, :, 1) = in_sub(:, k, 3)
    acm_qr(k, :, 1) = in_sub(:, k, 4)
    acm_qg(k, :, 1) = in_sub(:, k, 5)
  end do
end subroutine
program run_phot
  use oracle_inputs
  use runtime_vars
  use grid_conf
  use centralized_io_module
  use elmo_data
  use utilio_defn
  use csqy_data, only: get_csqy, nwl_ref
  use phot_mod, only: rj, rj_res, etot_sfc_wl, min_strato3_frac
  use phot_met_data
  use photolysis_albedo, only: surface_albedo
  use rxns_data, only: nphotab
  implicit none
  interface
    subroutine phot(cgrid, jdate, jtime, dtstep)
      real, pointer :: cgrid(:, :, :, :)
      integer, intent(in) :: jdate, jtime, dtstep(:)
    end subroutine
    subroutine o3totcol(latitude, longitude, jdate, jtime, ozone)
      integer, intent(in) :: jdate, jtime
      real, intent(in) :: latitude, longitude
      real, intent(inout) :: ozone
    end subroutine
  end interface
  character(512) :: arg(7)
  real, pointer :: cgrid(:, :, :, :)
  real, allocatable :: plane(:), total(:), csz(:, :, :), qyz(:, :, :), column(:)
  integer :: i, k, w, step, mdate, mtime, u, seconds
  do i = 1, 7
    call get_command_argument(i, arg(i))
  end do
  read (arg(3), *) stdate
  read (arg(4), *) sttime
  read (arg(5), *) seconds
  read (arg(6), *) ncols
  read (arg(7), *) nlays
  allocate (in3(ncols, nlays, n3), in_cfrac3(ncols, nlays), in_seaice(ncols), in_snow(ncols), in_part(ncols), &
            in_aero(ncols, nlays, 7, 3), in_sub(ncols, nlays, 5), lat(ncols, 1), lon(ncols, 1), ht(ncols, 1), &
            lwmask(ncols, 1), lufrac(ncols, 1, 20), cgrid(ncols, 1, nlays, 2), total(ncols), &
            elmo_aod_550(ncols, 1), elmo_ext_550(ncols, 1, nlays))
  open (newunit=u, file=trim(arg(1)), access='stream', form='unformatted', status='old')
  read (u) lat, lon, ht, in_seaice, in_snow, in_part, lufrac, in3, in_cfrac3, cgrid, in_aero, in_sub
  close (u)
  lwmask = 1.0
  step = sec2time(seconds)
  call phot(cgrid, stdate, sttime, [step, step, step])
  mdate = stdate
  mtime = sttime
  call nextime(mdate, mtime, sec2time(seconds/2))
  do i = 1, ncols
    call o3totcol(lat(i, 1), lon(i, 1), mdate, mtime, total(i))
  end do
  allocate (csz(nlays, nwl_ref, nphotab), qyz(nlays, nwl_ref, nphotab))
  column = dens(1, 1, :)*((1.0e3*6.0221367e23/28.9628)*1.0e-6)
  call get_csqy(ta(1, 1, :), column, csz, qyz)
  open (newunit=u, file=trim(arg(2)), access='stream', form='unformatted', status='replace')
  write (u) cosine_zenith, dist_to_sun, min_strato3_frac, (surface_albedo(w, :, 1), w=1, nwl_ref), total, &
    etot_sfc_wl, rj, rj_res, csz, qyz
  close (u)
  write (*, *) 'min max coszen', minval(cosine_zenith), maxval(cosine_zenith), 'NO2 rate', maxval(rj(:, :, :, 4))
end program
