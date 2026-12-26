! WOOF-OPTIN: noahmp-v5
! The Noah-MP glue oracle: MPAS-Model v8.4.2's own init_lsm_noahmp (mpas_atmphys_lsm_noahmpinit.F) and
! driver_lsm_noahmp (mpas_atmphys_driver_lsm_noahmp.F), with physics_noahmp, compiled at MPAS's native flags,
! on MPAS pools served from a dump (mpas_glue_stubs.F90).  UCAR's Noah-MP terms (optional/noahmp_v5/LICENSE).
!   nmp_glue_oracle init SETTINGS POOLS.dump            OUT.noahmpio.dump OUT.pools.dump
!   nmp_glue_oracle step SETTINGS POOLS.dump IN.noahmpio.dump OUT.noahmpio.dump OUT.pools.dump
! init runs in a directory holding NoahmpTable.TBL, as MPAS does.
program nmp_glue_oracle
  use mpas_kind_types
  use mpas_pool_routines
  use mpas_atmphys_vars, only: mpas_noahmp, xice_threshold
  use mpas_atmphys_manager, only: year, month, day, curr_julday
  use mpas_atmphys_lsm_noahmpinit, only: init_lsm_noahmp
  use mpas_atmphys_driver_lsm_noahmp, only: driver_lsm_noahmp
  use nmp_oracle_io
  implicit none
  type(mpas_pool_type) :: configs, mesh, state, diag, diag_physics, diag_physics_noahmp, output_noahmp, sfc_input
  type(mpas_clock_type) :: clock
  character(len=512) :: mode, settings, pools, src, dst_io, dst_pools
  integer, pointer :: ip
  real(kind=RKIND), pointer :: rp
  integer :: u, itimestep, ncells
  configs%name = 'configs'
  mesh%name = 'mesh'
  state%name = 'state'
  diag%name = 'diag'
  diag_physics%name = 'diag_physics'
  diag_physics_noahmp%name = 'diag_physics_noahmp'
  output_noahmp%name = 'output_noahmp'
  sfc_input%name = 'sfc_input'
  call get_command_argument(1, mode)
  call get_command_argument(2, settings)
  call get_command_argument(3, pools)
  call nmp_load_settings(trim(settings))
  call nmp_load_pools(trim(pools))
  call mpas_pool_get_dimension(configs, 'year', ip)
  year = ip
  call mpas_pool_get_dimension(configs, 'month', ip)
  month = ip
  call mpas_pool_get_dimension(configs, 'day', ip)
  day = ip
  call mpas_pool_get_config(configs, 'curr_julday', rp)
  curr_julday = rp
  call mpas_pool_get_config(configs, 'xice_threshold', rp)
  xice_threshold = rp
  if (trim(mode) == 'init') then
    call get_command_argument(4, dst_io)
    call get_command_argument(5, dst_pools)
    call init_lsm_noahmp(configs, mesh, clock, diag_physics, diag_physics_noahmp, output_noahmp, sfc_input)
  else if (trim(mode) == 'step') then
    call get_command_argument(4, src)
    call get_command_argument(5, dst_io)
    call get_command_argument(6, dst_pools)
    open(newunit=u, file=trim(src), access='stream', form='unformatted', status='old')
    call nmp_load_io(mpas_noahmp, u)
    close(u)
    call mpas_pool_get_dimension(configs, 'itimestep', ip)
    itimestep = ip
    call mpas_pool_get_dimension(mesh, 'nCellsSolve', ip)
    ncells = ip
    call driver_lsm_noahmp(configs, mesh, state, 1, diag, diag_physics, diag_physics_noahmp, output_noahmp, &
                           sfc_input, itimestep, 1, ncells)
  else
    stop 1
  end if
  open(newunit=u, file=trim(dst_io), access='stream', form='unformatted', status='replace')
  call nmp_dump_io(mpas_noahmp, u)
  close(u)
  call nmp_dump_pools(trim(dst_pools))
end program nmp_glue_oracle
