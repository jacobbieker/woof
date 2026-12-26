! The CRTM all-sky oracle: CRTM v2.4.1's own CRTM_Init, CRTM_Forward and CRTM_K_Matrix on columns
! read from a file, with no woof code between them (built by tools/crtm_allsky_oracle/build.sh).
!
!   crtm_allsky_oracle SENSOR COEFF_DIR CLOUDCOEFF_FILE INPUT OUTPUT
!
! INPUT (little-endian stream): int32 nprof, nlay, ncld, overlap, want_k, year, month, day,
! int32 cloud_type(ncld), then float64 level_p(nlay+1,nprof), p, t, q, o3 (nlay,nprof),
! sfc(7,nprof), geo(8,nprof), wc(nlay,ncld,nprof), re(nlay,ncld,nprof), cf(nlay,nprof)
! (Fortran order; the units and slots of woof/rtm/woof_crtm_shim.f90).
! OUTPUT: int32 status, nchan, then float64 bt, bt_clear, tcc (nchan,nprof) and, with want_k,
! k_t, k_q, k_o3 (nlay,nchan,nprof), k_tskin (nchan,nprof), k_wc, k_re (nlay,ncld,nchan,nprof),
! k_cf (nlay,nchan,nprof).
program crtm_allsky_oracle
  use CRTM_Module
  implicit none
  character(len=256) :: sensor, cfile
  character(len=2048) :: coeff, input, output
  integer :: nprof, nlay, ncld, overlap, want_k, ymd(3), err, nchan, m, l, n, u
  integer, allocatable :: kinds(:)
  real(8), allocatable :: level_p(:, :), p(:, :), t(:, :), q(:, :), o3(:, :), sfc(:, :), geo(:, :)
  real(8), allocatable :: wc(:, :, :), re(:, :, :), cf(:, :)
  type(CRTM_ChannelInfo_type) :: chinfo(1)
  type(CRTM_Atmosphere_type), allocatable :: atm(:), atm_k(:, :)
  type(CRTM_Surface_type), allocatable :: srf(:), srf_k(:, :)
  type(CRTM_Geometry_type), allocatable :: gm(:)
  type(CRTM_RTSolution_type), allocatable :: rts(:, :), rts_k(:, :)
  type(CRTM_Options_type), allocatable :: opt(:)

  call get_command_argument(1, sensor)
  call get_command_argument(2, coeff)
  call get_command_argument(3, cfile)
  call get_command_argument(4, input)
  call get_command_argument(5, output)
  open(newunit=u, file=trim(input), access='stream', form='unformatted', status='old')
  read(u) nprof, nlay, ncld, overlap, want_k, ymd
  allocate(kinds(ncld), level_p(nlay + 1, nprof), p(nlay, nprof), t(nlay, nprof), q(nlay, nprof), &
           o3(nlay, nprof), sfc(7, nprof), geo(8, nprof), wc(nlay, ncld, nprof), re(nlay, ncld, nprof), &
           cf(nlay, nprof))
  read(u) kinds, level_p, p, t, q, o3, sfc, geo, wc, re, cf
  close(u)

  err = CRTM_Init([sensor], chinfo, File_Path=trim(coeff)//'/', CloudCoeff_File=trim(cfile), &
                  Load_CloudCoeff=.true., Load_AerosolCoeff=.false., Quiet=.true.)
  if (err /= SUCCESS) stop 2
  nchan = CRTM_ChannelInfo_n_Channels(chinfo(1))
  allocate(atm(nprof), srf(nprof), gm(nprof), rts(nchan, nprof))
  call CRTM_Atmosphere_Create(atm, nlay, 2, ncld, 0)
  do m = 1, nprof
    atm(m)%Climatology = US_STANDARD_ATMOSPHERE
    atm(m)%Absorber_ID = [H2O_ID, O3_ID]
    atm(m)%Absorber_Units = [MASS_MIXING_RATIO_UNITS, VOLUME_MIXING_RATIO_UNITS]
    atm(m)%Level_Pressure(0:nlay) = level_p(:, m)
    atm(m)%Pressure = p(:, m)
    atm(m)%Temperature = t(:, m)
    atm(m)%Absorber(:, 1) = q(:, m)
    atm(m)%Absorber(:, 2) = o3(:, m)
    atm(m)%Cloud_Fraction = cf(:, m)
    do n = 1, ncld
      atm(m)%Cloud(n)%Type = kinds(n)
      atm(m)%Cloud(n)%Water_Content = wc(:, n, m)
      atm(m)%Cloud(n)%Effective_Radius = re(:, n, m)
    end do
    srf(m)%Land_Coverage = sfc(1, m)
    srf(m)%Water_Coverage = sfc(2, m)
    srf(m)%Snow_Coverage = sfc(3, m)
    srf(m)%Ice_Coverage = sfc(4, m)
    srf(m)%Land_Temperature = sfc(5, m)
    srf(m)%Water_Temperature = sfc(5, m)
    srf(m)%Snow_Temperature = sfc(5, m)
    srf(m)%Ice_Temperature = sfc(5, m)
    srf(m)%Wind_Speed = sfc(6, m)
    srf(m)%Wind_Direction = sfc(7, m)
    call CRTM_Geometry_SetValue(gm(m), Sensor_Zenith_Angle=geo(1, m), Sensor_Scan_Angle=geo(2, m), &
      Sensor_Azimuth_Angle=geo(3, m), Source_Zenith_Angle=geo(4, m), Source_Azimuth_Angle=geo(5, m), &
      Latitude=geo(6, m), Longitude=geo(7, m), Surface_Altitude=geo(8, m), &
      Year=ymd(1), Month=ymd(2), Day=ymd(3))
  end do
  if (overlap /= 0) then
    allocate(opt(nprof))
    opt%Overlap_Id = overlap
  end if
  if (want_k == 0) then
    if (overlap /= 0) then
      err = CRTM_Forward(atm, srf, gm, chinfo, rts, Options=opt)
    else
      err = CRTM_Forward(atm, srf, gm, chinfo, rts)
    end if
  else
    allocate(atm_k(nchan, nprof), srf_k(nchan, nprof), rts_k(nchan, nprof))
    call CRTM_Atmosphere_Create(atm_k, nlay, 2, ncld, 0)
    call CRTM_Atmosphere_Zero(atm_k)
    do m = 1, nprof
      do l = 1, nchan
        atm_k(l, m)%Cloud(:)%Type = kinds
      end do
    end do
    call CRTM_Surface_Zero(srf_k)
    call CRTM_RTSolution_Zero(rts_k)
    rts_k%Brightness_Temperature = 1.0_fp
    rts_k%Radiance = 0.0_fp
    if (overlap /= 0) then
      err = CRTM_K_Matrix(atm, srf, rts_k, gm, chinfo, atm_k, srf_k, rts, Options=opt)
    else
      err = CRTM_K_Matrix(atm, srf, rts_k, gm, chinfo, atm_k, srf_k, rts)
    end if
  end if

  open(newunit=u, file=trim(output), access='stream', form='unformatted', status='replace')
  write(u) err, nchan
  write(u) ((rts(l, m)%Brightness_Temperature, l = 1, nchan), m = 1, nprof)
  write(u) ((rts(l, m)%Tb_Clear, l = 1, nchan), m = 1, nprof)
  write(u) ((rts(l, m)%Total_Cloud_Cover, l = 1, nchan), m = 1, nprof)
  if (want_k /= 0) then
    write(u) ((atm_k(l, m)%Temperature(1:nlay), l = 1, nchan), m = 1, nprof)
    write(u) ((atm_k(l, m)%Absorber(1:nlay, 1), l = 1, nchan), m = 1, nprof)
    write(u) ((atm_k(l, m)%Absorber(1:nlay, 2), l = 1, nchan), m = 1, nprof)
    write(u) ((srf_k(l, m)%Land_Temperature + srf_k(l, m)%Water_Temperature &
               + srf_k(l, m)%Snow_Temperature + srf_k(l, m)%Ice_Temperature, l = 1, nchan), m = 1, nprof)
    write(u) (((atm_k(l, m)%Cloud(n)%Water_Content(1:nlay), n = 1, ncld), l = 1, nchan), m = 1, nprof)
    write(u) (((atm_k(l, m)%Cloud(n)%Effective_Radius(1:nlay), n = 1, ncld), l = 1, nchan), m = 1, nprof)
    write(u) ((atm_k(l, m)%Cloud_Fraction(1:nlay), l = 1, nchan), m = 1, nprof)
  end if
  close(u)
  err = CRTM_Destroy(chinfo)
end program crtm_allsky_oracle
