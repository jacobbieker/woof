! Drive one E3SM v3.2.0 MPAS-Ocean split step
! (ocn_time_integrator_split, mpas_ocn_time_integration_split.F, or with
! config_time_integrator = 'split_explicit_ab2' ocn_time_integrator_split_ab2,
! mpas_ocn_time_integration_split_ab2.F, or with 'split_implicit'
! ocn_time_integrator_si, mpas_ocn_time_integration_si.F; compiled verbatim) on one block
! and write every field word back: the reference the GPU port is held against.
!
!   run_split_step INPUT.bin OUTPUT.bin [mesh]
!
! With "mesh" the driver writes the stream back after ocn_meshCreate (the
! mesh fields that routine derives and stores in the pools) and stops there.
!
! INPUT.bin is written by woof.verify.e3sm_ocean_split_step_oracle in the
! v8.4.2 oracle's stream layout (tools/mpas_ocean_oracle/oracle_stream.F90);
! a field's time level 2 is the entry NAME@2.  Its configs are every
! non-analysis-member namelist option of E3SM's Registry.xml (the case's
! values over the registry defaults), so ocn_config_init finds each one.
!
! The driver follows ocn_forward_mode_init (mpas_ocn_forward_mode.F:189-511)
! from the point the streams have been read: ocn_config_init and
! ocn_constants_init, ocn_meshCreate, the land-ice flux, equation of state,
! diagnostics and subgrid inits, then every module init in that routine's
! order, with ocn_time_integration_split_init (or _split_ab2_init, or
! _si_init with the stream's dt: the cold start's barotropic split, the
! solver's tolerances and coefficients, the preconditioner) for
! ocn_timestep_init's split branch (with config_do_restart it computes the
! barotropic subcycle count and leaves the given barotropic and baroclinic
! velocities as they are; AB2's zeroes the velocity outside each edge's
! levels; without it, AB2's splits the velocity into its barotropic and
! baroclinic parts and its step takes the first-step branch, as the clock
! is not advanced).  ocn_init_routines_block's one-time preparation of a cold
! start (the -1e34 fill below the bottom, the reconstruction coefficients
! from the geometry, time level 2 copied from level 1) is not run: the
! stream gives the state and the coefficients, as the v8.4.2 oracle's does;
! the driver computes the starting state's diagnostics
! (ocn_diagnostic_solve at time level 1, as that routine does), then, as
! ocn_forward_mode_run does ahead of each ocn_timestep
! (mpas_ocn_forward_mode.F:713-744), the land-ice fluxes and the absorbed
! fractions (land ice or subglacial runoff only) and the eddy fields (the mixed layer depth,
! the buoyancy gradient with GM or the submesoscale eddies, the submesoscale
! eddies' velocity, the GM bolus velocity and the Redi slopes), and takes the
! step.  ocn_tracer_advection_init computes E3SM's advection stencils and
! coefficients from the geometry (computeDerivTwo); the driver then replaces
! them with the stream's (nAdvCellsForEdge, advCellsForEdge, advCoefs,
! advCoefs3rd, highOrderAdvectionMask), the inputs the v8.4.2 oracle gives,
! so the two oracles step the same tracer stencils.
program run_split_step
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_timekeeping
  use ocn_config
  use ocn_constants
  use ocn_mesh
  use ocn_diagnostics_variables
  use ocn_tendency
  use ocn_forcing
  use ocn_surface_bulk_forcing
  use ocn_surface_land_ice_fluxes
  use ocn_frazil_forcing
  use ocn_tidal_forcing
  use ocn_vel_forcing_topographic_wave_drag
  use ocn_vel_tidal_potential
  use ocn_thick_hadv
  use ocn_thick_vadv
  use ocn_thick_surface_flux
  use ocn_thick_ale
  use ocn_vel_hadv_coriolis
  use ocn_vel_vadv
  use ocn_vel_pressure_grad
  use ocn_vel_hmix
  use ocn_vel_forcing
  use ocn_vel_forcing_surface_stress
  use ocn_vel_self_attraction_loading
  use ocn_tracer_advection
  use ocn_tracer_advection_shared
  use ocn_tracer_hmix
  use ocn_tracer_hmix_redi
  use ocn_tracer_surface_flux_to_tend
  use ocn_tracer_short_wave_absorption
  use ocn_tracer_nonlocalflux
  use ocn_tracer_ecosys
  use ocn_tracer_DMS
  use ocn_tracer_MacroMolecules
  use ocn_tracer_ideal_age
  use ocn_tracer_CFC
  use ocn_equation_of_state
  use ocn_diagnostics
  use ocn_subgrid
  use ocn_submesoscale_eddies
  use ocn_vmix
  use ocn_gm
  use ocn_eddy_parameterization_helpers
  use ocn_vertical_advection
  use ocn_vertical_remap
  use ocn_stokes_drift
  use ocn_manufactured_solution
  use ocn_time_integration_split
  use ocn_time_integration_split_ab2
#ifndef SINGLE_PRECISION
  use ocn_time_integration_si  ! its dsqrt calls do not compile at RKIND 4
#endif
  use ocn_time_integration_rk4
  use oracle_stream
  implicit none
  type(oracle_pools) :: pools
  type(oracle_field), allocatable :: fields(:)
  type(domain_type), pointer :: domain
  type(MPAS_pool_type), pointer :: meshPool, ecosysFrazilForcing, statePool, forcingPool
  real(kind=RKIND) :: dt
  logical :: landIceStep
  integer :: err, ierr
  integer, dimension(:), pointer :: nAdvIn
  integer, dimension(:,:), pointer :: advCellsIn, maskIn
  real(kind=RKIND), dimension(:,:), pointer :: coefsIn, coefs3rdIn
  character(len=1024) :: inPath, outPath, mode

  call get_command_argument(1, inPath)
  call get_command_argument(2, outPath)
  call get_command_argument(3, mode)
  call read_stream(inPath, dt, pools, fields)
  allocate(domain)
  allocate(domain % blocklist)
  allocate(domain % blocklist % structs)
  allocate(domain % clock)
  allocate(domain % dminfo)
  domain % configs => pools % configs
  domain % packages => pools % packages
  domain % blocklist % configs => pools % configs
  domain % blocklist % dimensions => pool_named(pools, 'mesh')
  call stub_pool_put_subpool(domain % blocklist % structs, 'state', pool_named(pools, 'state'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'diagnostics', pool_named(pools, 'diagnostics'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'mesh', pool_named(pools, 'mesh'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'verticalMesh', pool_named(pools, 'verticalMesh'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'tend', pool_named(pools, 'tend'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'scratch', pool_named(pools, 'scratch'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'forcing', pool_named(pools, 'forcing'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'shortwave', pool_named(pools, 'swForcing'))
  meshPool => pool_named(pools, 'mesh')
  ! ocn_tend_tracer fetches the ecosystem frazil subpool whatever the
  ! tracer groups (mpas_ocn_tendency.F:705): an empty one, as Registry.xml
  ! declares it inside forcing
  allocate(ecosysFrazilForcing)
  call stub_pool_put_subpool(pool_named(pools, 'forcing'), 'ecosysFrazilForcing', ecosysFrazilForcing)

  err = 0
  ierr = 0
  call ocn_config_init(domain % configs)
  call ocn_constants_init(domain % configs, domain % packages)
  ! the framework sets the calendar before the clock; the tides' reference time reads it
  if (config_use_tidal_potential_forcing) call mpas_timekeeping_init(config_calendar_type)
  call mpas_set_clock(domain % clock, trim(config_start_time), trim(config_dt))
  call ocn_meshCreate(domain)
  if (trim(mode) == 'mesh') then
    call write_stream(outPath, fields)
    stop
  end if
  call ocn_surface_land_ice_fluxes_init(err); ierr = ior(ierr, err)
  call ocn_equation_of_state_init(domain, err); ierr = ior(ierr, err)
  call ocn_diagnostics_init(domain, err); ierr = ior(ierr, err)
  call ocn_subgrid_init(domain, err); ierr = ior(ierr, err)
  call ocn_vel_self_attraction_loading_init(domain, err); ierr = ior(ierr, err)
  if (trim(config_time_integrator) == 'split_explicit_ab2') then
    call ocn_time_integration_split_ab2_init(domain)
  else if (trim(config_time_integrator) == 'split_implicit') then
#ifdef SINGLE_PRECISION
    stop 'E3SM has no split-implicit step at RKIND 4: mpas_ocn_time_integration_si.F does not compile'
#else
    call ocn_time_integration_si_init(domain, dt)
#endif
  else if (trim(config_time_integrator) == 'RK4') then
    call ocn_time_integration_rk4_init(domain)
  else
    call ocn_time_integration_split_init(domain)
  end if
  call ocn_thick_hadv_init(err); ierr = ior(ierr, err)
  call ocn_thick_vadv_init(err); ierr = ior(ierr, err)
  call ocn_thick_surface_flux_init(err); ierr = ior(ierr, err)
  call ocn_thick_ale_init(err); ierr = ior(ierr, err)
  call ocn_vel_hadv_coriolis_init(err); ierr = ior(ierr, err)
  call ocn_vel_hmix_init(err); ierr = ior(ierr, err)
  call ocn_vel_pressure_grad_init(err); ierr = ior(ierr, err)
  call ocn_vel_vadv_init(err); ierr = ior(ierr, err)
  call ocn_vel_forcing_init(err); ierr = ior(ierr, err)
  call ocn_vel_forcing_surface_stress_init(err); ierr = ior(ierr, err)
  call ocn_surface_bulk_forcing_init(err); ierr = ior(ierr, err)
  call ocn_frazil_forcing_init(err); ierr = ior(ierr, err)
  call ocn_tidal_forcing_init(err); ierr = ior(ierr, err)
  call ocn_vel_tidal_potential_init(domain, err); ierr = ior(ierr, err)
  call ocn_forcing_init(err); ierr = ior(ierr, err)
  call ocn_tracer_hmix_init(err); ierr = ior(ierr, err)
  call ocn_tracer_hmix_redi_init(domain, err); ierr = ior(ierr, err)
  call ocn_tracer_surface_flux_init(err); ierr = ior(ierr, err)
  call ocn_tracer_advection_init(err); ierr = ior(ierr, err)
  call ocn_tracer_short_wave_absorption_init(domain, err); ierr = ior(ierr, err)
  call ocn_gm_init(domain, err); ierr = ior(ierr, err)
  call ocn_submesoscale_init(err); ierr = ior(ierr, err)
  call ocn_tracer_nonlocalflux_init(err); ierr = ior(ierr, err)
  call ocn_tracer_ecosys_init(domain, err); ierr = ior(ierr, err)
  call ocn_tracer_DMS_init(domain, err); ierr = ior(ierr, err)
  call ocn_tracer_MacroMolecules_init(domain, err); ierr = ior(ierr, err)
  call ocn_tracer_ideal_age_init(domain, err); ierr = ior(ierr, err)
  call ocn_tracer_CFC_init(domain, err); ierr = ior(ierr, err)
  call ocn_vmix_init(domain, err); ierr = ior(ierr, err)
  call ocn_tendency_init(err); ierr = ior(ierr, err)
  call ocn_vertical_advection_init(err); ierr = ior(ierr, err)
  if (trim(config_vert_advection_method) == 'remap') then
    call ocn_vertical_remap_init(err); ierr = ior(ierr, err)
  end if
  call ocn_stokes_drift_init(err); ierr = ior(ierr, err)
  call ocn_manufactured_solution_init(domain, err); ierr = ior(ierr, err)
  if (ierr /= 0) then
    print *, 'run_split_step: a module init failed'
    stop 13
  end if

  ! the stream's advection stencils and coefficients for E3SM's own
  call mpas_pool_get_array(meshPool, 'nAdvCellsForEdge', nAdvIn)
  call mpas_pool_get_array(meshPool, 'advCellsForEdge', advCellsIn)
  call mpas_pool_get_array(meshPool, 'advCoefs', coefsIn)
  call mpas_pool_get_array(meshPool, 'advCoefs3rd', coefs3rdIn)
  call mpas_pool_get_array(meshPool, 'highOrderAdvectionMask', maskIn)
  if (size(advCellsIn, 1) /= size(advCellsForEdge, 1) .or. size(nAdvIn) < size(nAdvCellsForEdge)) then
    print *, 'run_split_step: the stream''s advection stencils do not fit E3SM''s'
    stop 14
  end if
  nAdvCellsForEdge(:) = nAdvIn(1:size(nAdvCellsForEdge))
  advCellsForEdge(:,:) = advCellsIn(:, 1:size(advCellsForEdge, 2))
  advCoefs(:,:) = coefsIn(:, 1:size(advCoefs, 2))
  advCoefs3rd(:,:) = coefs3rdIn(:, 1:size(advCoefs3rd, 2))
  advMaskHighOrder(:,:) = real(maskIn(:, 1:size(advMaskHighOrder, 2)), RKIND)

  ! the diagnostics of the state the step starts from, as
  ! ocn_init_routines_block computes them before the first step
  call ocn_diagnostic_solve(dt, pool_named(pools, 'state'), pool_named(pools, 'forcing'), meshPool, &
       pool_named(pools, 'verticalMesh'), pool_named(pools, 'scratch'), pool_named(pools, 'tracers'))
  ! ocn_forward_mode_init runs the forcing's init after those diagnostics (mpas_ocn_forward_mode.F:320,
  ! 436): the wave drag's coefficients read layerThickEdgeMean
  if (config_use_topographic_wave_drag) then
    call ocn_vel_forcing_topographic_wave_drag_init(err)
    if (err /= 0) stop 16
  end if
  ! the eddy fields ocn_forward_mode_run computes before the step
  statePool => pool_named(pools, 'state')
  forcingPool => pool_named(pools, 'forcing')
  ! the forcing arrays it builds ahead of them (mpas_ocn_forward_mode.F:713-726), with land ice
  ! or subglacial runoff only: without, the absorbed fractions are the stream's
  landIceStep = trim(config_land_ice_flux_mode) /= 'off' .or. trim(config_subglacial_runoff_mode) /= 'off'
  if (landIceStep) then
    call ocn_forcing_build_fraction_absorbed_array(meshPool, statePool, forcingPool, err, 1)
  end if
  call ocn_frazil_forcing_build_arrays(domain, meshPool, forcingPool, statePool, err)
  if (landIceStep) then
    call ocn_surface_land_ice_fluxes_build_arrays(meshPool, forcingPool, pool_named(pools, 'scratch'), statePool, err)
    if (err /= 0) stop 15
    call ocn_surface_land_ice_fluxes_accumulate_fluxes(meshPool, forcingPool, statePool, dt, err)
  end if
  call ocn_tidal_forcing_build_array(domain, meshPool, forcingPool, statePool, err)
  call ocn_eddy_compute_mixed_layer_depth(statePool, forcingPool)
  if (config_use_GM .or. config_submesoscale_enable) call ocn_eddy_compute_buoyancy_gradient()
  if (config_submesoscale_enable) call ocn_submesoscale_compute_velocity()
  if (config_use_Redi .or. config_use_GM) &
    call ocn_gm_compute_Bolus_velocity(statePool, meshPool, pool_named(pools, 'scratch'), timeLevelIn=1)
  if (trim(config_time_integrator) == 'split_explicit_ab2') then
    call ocn_time_integrator_split_ab2(domain, dt)
  else if (trim(config_time_integrator) == 'split_implicit') then
#ifndef SINGLE_PRECISION
    call ocn_time_integrator_si(domain, dt)
#endif
  else if (trim(config_time_integrator) == 'RK4') then
    call ocn_time_integrator_rk4(domain, dt)
  else
    call ocn_time_integrator_split(domain, dt)
  end if
  call write_stream(outPath, fields)
end program run_split_step

! In place of libgfortran's MATMUL, whose words depend on the CPU: the build
! inlines MATMUL up to gfortran's size limit, so a call that arrives here is a
! build without -ffrontend-optimize or a matrix over the limit.
subroutine no_matmul_r4() bind(C, name='_gfortran_matmul_r4')
  error stop 'run_split_step: libgfortran MATMUL called'
end subroutine no_matmul_r4

subroutine no_matmul_r8() bind(C, name='_gfortran_matmul_r8')
  error stop 'run_split_step: libgfortran MATMUL called'
end subroutine no_matmul_r8
