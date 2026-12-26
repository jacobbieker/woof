! WOOF-OPTIN: wrf-hydro
! Oracle harness for WRF-Hydro's own restart (HYDRO_RST) in the coupled
! WRF/WRF-Hydro exchange: the same compiled-whole wrf_cpl_HYDRO and hydro/
! tree as coupled_harness.F90 (MPP_LAND on one process), driven over the
! coupling cycles FIRST..LAST of coupled-inputs.txt with WRF's clock starting
! at START.  hydro.namelist decides the restart: rst_dt has HYDRO_out write
! HYDRO_RST.<date>_DOMAIN1 files (RESTART_OUT_nc), RESTART_FILE and rst_typ
! have HYDRO_ini read one back (RESTART_IN_nc) and the first wrf_cpl_HYDRO
! call skip WRF's soil fields when rst_typ = 1.  restart-run.txt holds
! START (YYYY-MM-DD_HH:MM:SS), then FIRST LAST.  After every cycle run the
! state coupled_harness.F90 records is written to restart-steps.csv.  Part
! of the WRF-Hydro opt-in (../LICENSE); no WRF-Hydro source is copied here.

program restart_oracle
  use mpi
  use module_domain
  use module_WRF_HYDRO, only: wrf_cpl_HYDRO
  use module_rt_data, only: rt_domain
  use module_gw_gw2d_data, only: gw2d
  use config_base, only: nlst
#ifdef WRF_HYDRO_NUDGING
  use module_stream_nudging, only: obsStaticStr_SoA, temporalPersistence
  use module_date_utils_nudging, only: geth_idts
#endif
  implicit none
  type(domain) :: grid
  integer :: nt, secs
  integer :: ix, jx, nsoil, ncycles, cyc, i, j, k, n, u, r, nl, first, last
  real :: hydro_dt
  integer :: bits, ierr
  logical :: gw2d_run
  real, allocatable :: smois(:, :, :, :), sh2o(:, :, :, :), infx(:, :, :), sold(:, :, :)

  call MPI_Init(ierr)
  ! as coupled_harness.F90: WRF 4.7.1's HYDRO_ini faults on the bucket's
  ! basin arrays under GWBASESWCRT = 3 unless they exist (zero length)
  inquire(file="gwhires.nc", exist=gw2d_run)
  if (gw2d_run) then
     allocate(rt_domain(1)%basns_area(0), rt_domain(1)%basnsInd(0))
  end if
  open(newunit=r, file="restart-run.txt", status="old")
  read(r, '(A19)') harness_time
  read(r, *) first, last
  close(r)
  open(newunit=u, file="coupled-inputs.txt", status="old")
  read(u, *) ix, jx, nsoil, ncycles, hydro_dt
  grid%s_we = 1; grid%e_we = ix + 1; grid%s_sn = 1; grid%e_sn = jx + 1
  grid%num_soil_layers = nsoil
  grid%sf_surface_physics = 2
  grid%num_nests = 0
  allocate(grid%zs(nsoil), grid%ivgtyp(ix, jx), grid%isltyp(ix, jx))
  allocate(grid%tslb(ix, nsoil, jx), grid%smois(ix, nsoil, jx), grid%sh2o(ix, nsoil, jx))
  allocate(grid%infxsrt(ix, jx), grid%soldrain(ix, jx), grid%sfcheadrt(ix, jx))
  allocate(smois(ix, nsoil, jx, ncycles), sh2o(ix, nsoil, jx, ncycles))
  allocate(infx(ix, jx, ncycles), sold(ix, jx, ncycles))
  do k = 1, nsoil
     read(u, *) bits
     grid%zs(k) = transfer(bits, 1.0)
  end do
  do j = 1, jx
     do i = 1, ix
        read(u, *) grid%ivgtyp(i, j), grid%isltyp(i, j)
     end do
  end do
  do cyc = 1, ncycles
     do j = 1, jx
        do i = 1, ix
           do k = 1, nsoil
              read(u, *) bits
              smois(i, k, j, cyc) = transfer(bits, 1.0)
              read(u, *) bits
              sh2o(i, k, j, cyc) = transfer(bits, 1.0)
           end do
           read(u, *) bits
           infx(i, j, cyc) = transfer(bits, 1.0)
           read(u, *) bits
           sold(i, j, cyc) = transfer(bits, 1.0)
        end do
     end do
  end do
  close(u)
  grid%tslb = 285.0
  grid%sfcheadrt = 0.0
  open(newunit=n, file="restart-steps.csv", status="replace")
  write(n, '(A)') "cycle,field,index,bits"
  do cyc = first, last
     grid%smois = smois(:, :, :, cyc)
     grid%sh2o = sh2o(:, :, :, cyc)
     grid%infxsrt = infx(:, :, cyc)
     grid%soldrain = sold(:, :, cyc)
     call wrf_cpl_HYDRO(hydro_dt, grid, 1, ix, 1, jx)
     do j = 1, jx
        do i = 1, ix
           do k = 1, nsoil
              call put(cyc, "smois", (k - 1) * ix * jx + (j - 1) * ix + i - 1, grid%smois(i, k, j))
              call put(cyc, "sh2o", (k - 1) * ix * jx + (j - 1) * ix + i - 1, grid%sh2o(i, k, j))
           end do
           call put(cyc, "sfcheadrt", (j - 1) * ix + i - 1, grid%sfcheadrt(i, j))
           call put(cyc, "infxsrt_rt", (j - 1) * ix + i - 1, rt_domain(1)%infxsrt(i, j))
        end do
     end do
     do j = 1, rt_domain(1)%jxrt
        do i = 1, rt_domain(1)%ixrt
           nl = (j - 1) * rt_domain(1)%ixrt + i - 1
           call put(cyc, "head_rt", nl, rt_domain(1)%overland%control%surface_water_head_routing(i, j))
           call put(cyc, "zwattablrt", nl, rt_domain(1)%subsurface%properties%zwattablrt(i, j))
           call put(cyc, "qstrmvolrt_acc", nl, rt_domain(1)%QSTRMVOLRT_ACC(i, j))
           call put(cyc, "qinflowbase", nl, rt_domain(1)%qinflowbase(i, j))
           call put(cyc, "to_lake", nl, rt_domain(1)%overland%streams_and_lakes%surface_water_to_lake(i, j))
           call put(cyc, "boundary_flux", nl, rt_domain(1)%overland%control%boundary_flux(i, j))
        end do
     end do
     if (allocated(gw2d(1)%ho)) then  ! GWBASESWCRT = 3
        do j = 1, rt_domain(1)%jxrt
           do i = 1, rt_domain(1)%ixrt
              nl = (j - 1) * rt_domain(1)%ixrt + i - 1
              call put(cyc, "gw_head", nl, gw2d(1)%ho(i, j))
              call put(cyc, "gw_excess", nl, gw2d(1)%excess(i, j))
              call put(cyc, "qsgwrt", nl, gw2d(1)%qsgwrt(i, j))
              call put(cyc, "qgw_chanrt", nl, gw2d(1)%qgw_chanrt(i, j))
              do k = 1, nsoil
                 call put(cyc, "smcrt", (k - 1) * rt_domain(1)%ixrt * rt_domain(1)%jxrt + nl, &
                      rt_domain(1)%subsurface%grid_transform%smcrt(i, j, k))
              end do
           end do
        end do
     end if
     if (nlst(1)%channel_option == 3) then
        do i = 1, rt_domain(1)%nlinks
           call put(cyc, "qlink1", i - 1, rt_domain(1)%qlink(i, 1))
           call put(cyc, "hlink", i - 1, rt_domain(1)%hlink(i))
           call put(cyc, "cvol", i - 1, rt_domain(1)%cvol(i))
        end do
     else                               ! Route_Link reaches (channel_option 1/2)
        do i = 1, rt_domain(1)%nlinksl
           call put(cyc, "qlink1", i - 1, rt_domain(1)%qlink(i, 1))
           call put(cyc, "qlink2", i - 1, rt_domain(1)%qlink(i, 2))
           call put(cyc, "hlink", i - 1, rt_domain(1)%hlink(i))
           call put(cyc, "qlateral", i - 1, rt_domain(1)%qlateral(i))
           call put(cyc, "velocity", i - 1, rt_domain(1)%velocity(i))
           if (allocated(rt_domain(1)%qloss)) call put(cyc, "qloss", i - 1, rt_domain(1)%qloss(i))
        end do
     end if
     do i = 1, rt_domain(1)%nlakes
        call put(cyc, "resht", i - 1, rt_domain(1)%resht(i))
        call put(cyc, "qlakeo", i - 1, rt_domain(1)%qlakeo(i))
        if (nlst(1)%channel_option /= 3) call put(cyc, "qlakei", i - 1, rt_domain(1)%qlakei(i))
     end do
     do i = 1, rt_domain(1)%numbasns
        call put(cyc, "z_gwsubbas", i - 1, rt_domain(1)%z_gwsubbas(i))
        call put(cyc, "qout_gwsubbas", i - 1, rt_domain(1)%qout_gwsubbas(i))
     end do
#ifdef WRF_HYDRO_NUDGING
     ! a WRF_HYDRO_NUDGING build: the reaches' last nudges and, with
     ! temporalPersistence, each gauge's lastObs window (times as seconds after
     ! 2000-01-01_00:00:00; 2147483647 for missingLastObsTime)
     do i = 1, rt_domain(1)%nlinksl
        call put(cyc, "nudge", i - 1, rt_domain(1)%nudge(i))
     end do
     if (temporalPersistence) then
        nt = size(obsStaticStr_SoA%lastObsDischarge, 1)
        do i = 1, size(obsStaticStr_SoA%usgsId)
           do k = 1, nt
              nl = (i - 1) * nt + k - 1
              call put(cyc, "lastobs_q", nl, obsStaticStr_SoA%lastObsDischarge(k, i))
              call put(cyc, "lastobs_mq", nl, obsStaticStr_SoA%lastObsModelDischarge(k, i))
              call put(cyc, "lastobs_qc", nl, obsStaticStr_SoA%lastObsQuality(k, i))
              if (obsStaticStr_SoA%lastObsTime(k, i) == '9999999999999999999') then
                 secs = 2147483647
              else
                 call geth_idts(obsStaticStr_SoA%lastObsTime(k, i), '2000-01-01_00:00:00', secs)
              end if
              write(n, '(I0,",",A,",",I0,",",I0)') cyc, "lastobs_time", nl, secs
           end do
        end do
     end if
#endif
     call put(cyc, "dtct", 0, nlst(1)%dtct)
  end do
  close(n)
  call MPI_Finalize(ierr)
contains
  subroutine put(cyc, name, idx, value)
    integer, intent(in) :: cyc, idx
    character(len=*), intent(in) :: name
    real, intent(in) :: value
    write(n, '(I0,",",A,",",I0,",",I0)') cyc, name, idx, transfer(value, 1)
  end subroutine
end program restart_oracle

! as coupled_harness.F90: nwmCheck's unresolved hydro_stop
subroutine hydro_stop(msg)
  use module_hydro_stop, only: stop_with => HYDRO_stop
  character(len=*) :: msg
  call stop_with(msg)
end subroutine hydro_stop
