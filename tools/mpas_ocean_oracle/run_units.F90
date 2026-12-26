! Drive one of three MPAS-Ocean v8.4.2 units on one block and write every
! field word back: the standalone references of the units the forward
! oracles reach only through whole steps.
!
!   run_units INPUT.bin OUTPUT.bin
!
! INPUT.bin is written by woof.verify.mpas_ocean_units_oracle in
! oracle_stream.F90's layout (time level 2 is NAME@2).  The config
! oracle_unit names the unit:
!
!   'fraction_absorbed'        ocn_forcing_build_fraction_absorbed_array(mesh, state,
!                              diagnostics, forcing, err, oracle_time_level)
!                              (mpas_ocn_forcing.F verbatim)
!   'time_average_coupled'     oracle_n_accumulate times:
!                              ocn_time_average_coupled_accumulate(diagnostics, state,
!                              forcing, oracle_time_level); with oracle_reset first
!                              ocn_time_average_coupled_init(forcing)
!                              (mpas_ocn_time_average_coupled.F verbatim)
!   'freq_filtered_thickness'  ocn_tendency_init(err), ocn_high_freq_thickness_hmix_del2_init(err),
!                              ocn_tend_freq_filtered_thickness(tend, state, diagnostics,
!                              mesh, oracle_time_level)
!                              (mpas_ocn_tendency.F and
!                              mpas_ocn_high_freq_thickness_hmix_del2.F verbatim)

program run_units
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use ocn_constants
  use ocn_forcing
  use ocn_time_average_coupled
  use ocn_tendency
  use ocn_high_freq_thickness_hmix_del2
  use oracle_stream
  implicit none
  type(oracle_pools) :: pools
  type(oracle_field), allocatable :: fields(:)
  type(MPAS_pool_type), pointer :: meshPool, statePool, diagnosticsPool, forcingPool, tendPool
  real(kind=RKIND) :: dt
  integer :: err, i
  integer, pointer :: timeLevel, nAccumulate
  logical, pointer :: reset
  character(len=StrKIND), pointer :: unit
  character(len=1024) :: inPath, outPath

  call get_command_argument(1, inPath)
  call get_command_argument(2, outPath)
  call read_stream(inPath, dt, pools, fields)
  meshPool => pool_named(pools, 'mesh')
  statePool => pool_named(pools, 'state')
  diagnosticsPool => pool_named(pools, 'diagnostics')
  forcingPool => pool_named(pools, 'forcing')
  call ocn_constants_init(pools % configs, pools % packages)
  call mpas_pool_get_config(pools % configs, 'oracle_unit', unit)
  call mpas_pool_get_config(pools % configs, 'oracle_time_level', timeLevel)
  err = 0
  select case (trim(unit))
  case ('fraction_absorbed')
    call ocn_forcing_build_fraction_absorbed_array(meshPool, statePool, diagnosticsPool, forcingPool, err, timeLevel)
    if (err /= 0) stop 9
  case ('time_average_coupled')
    call mpas_pool_get_config(pools % configs, 'oracle_reset', reset)
    call mpas_pool_get_config(pools % configs, 'oracle_n_accumulate', nAccumulate)
    if (reset) call ocn_time_average_coupled_init(forcingPool)
    do i = 1, nAccumulate
      call ocn_time_average_coupled_accumulate(diagnosticsPool, statePool, forcingPool, timeLevel)
    end do
  case ('freq_filtered_thickness')
    tendPool => pool_named(pools, 'tend')
    call ocn_tendency_init(err)
    if (err /= 0) stop 13
    call ocn_high_freq_thickness_hmix_del2_init(err)
    if (err /= 0) stop 13
    call ocn_tend_freq_filtered_thickness(tendPool, statePool, diagnosticsPool, meshPool, timeLevel)
  case default
    stop 12
  end select
  call write_stream(outPath, fields)
end program run_units
