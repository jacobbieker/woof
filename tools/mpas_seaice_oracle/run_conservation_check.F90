! Drive MPAS-Seaice v8.4.2's conservation-check analysis member over a run of
! steps and write its words after each: the reference the GPU port
! (woof.hex.mpas_seaice.conservation_check_v842) is held against.
!
!   run_conservation_check OUTPUT.bin RINGS INPUT_1.bin ... INPUT_K.bin
!
! mpas_seaice_conservation_check.F is compiled verbatim (build.sh).  Each
! INPUT_k.bin (woof.verify.mpas_seaice_conservation_oracle, in
! tools/mpas_ocean_oracle/oracle_stream.F90's layout) is the pools after step
! k: the driver builds one block from it, then, as seaice_core_run (and
! E3SM's ice_run_mct) does around a step, calls
! seaice_precompute_conservation_check and seaice_compute_conservation_check.
! The member's four structs (conservationCheckAM, ...Energy/Mass/SaltAM) are
! the driver's own and persist across the steps; performConservationPrecompute
! starts at the Registry's 1.  RINGS is a string of 0/1, one per step: the
! output stream's alarm.  After each step OUTPUT.bin gets 31 real words:
! performConservationPrecompute, the 12 accumulators and the 18 results, in
! the Registry's order.

program run_conservation_check
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_stream_manager, only: stub_alarm_ringing
  use seaice_conservation_check, only: seaice_precompute_conservation_check, seaice_compute_conservation_check
  use oracle_stream
  implicit none
  integer, parameter :: nWords = 30
  character(len=32), parameter :: words(nWords) = [character(len=32) :: &
       'accumulatedSurfaceHeatFlux', 'accumulatedOceanHeatFlux', 'accumulatedFreezingPotential', &
       'accumulatedSnowfallHeat', 'accumulatedLatentHeat', &
       'accumulatedRainfallRate', 'accumulatedSnowfallRate', 'accumulatedEvaporation', &
       'accumulatedFreshWater', 'accumulatedFrazilWater', &
       'accumulatedOceanSaltFlux', 'accumulatedFrazilSaltFlux', &
       'initialEnergy', 'finalEnergy', 'energyChange', 'netEnergyFlux', 'absoluteEnergyError', &
       'relativeEnergyError', &
       'initialMass', 'finalMass', 'massChange', 'netMassFlux', 'absoluteMassError', 'relativeMassError', &
       'initialSalt', 'finalSalt', 'saltChange', 'netSaltFlux', 'absoluteSaltError', 'relativeSaltError']
  ! the struct each word lives in: 1 energy, 2 mass, 3 salt
  integer, parameter :: owner(nWords) = [1,1,1,1,1, 2,2,2,2,2, 3,3, 1,1,1,1,1,1, 2,2,2,2,2,2, 3,3,3,3,3,3]
  character(len=24), parameter :: structNames(10) = [character(len=24) :: 'mesh', 'tracers', &
       'tracers_aggregate', 'icestate', 'shortwave', 'ocean_fluxes', 'atmos_fluxes', 'atmos_coupling', &
       'diagnostics', 'melt_growth_rates']
  type(oracle_pools) :: pools
  type(oracle_field), allocatable :: fields(:)
  type(domain_type), pointer :: domain
  type(MPAS_pool_type), pointer :: amPool
  type(MPAS_pool_type), pointer :: energyPool, massPool, saltPool
  integer, pointer :: perform
  real(kind=RKIND), pointer :: value(:)
  real(kind=RKIND), pointer :: one
  real(kind=RKIND) :: inputDt
  integer :: p, k, w, nSteps, err, u
  character(len=1024) :: outPath, rings, inPath

  call get_command_argument(1, outPath)
  call get_command_argument(2, rings)
  nSteps = command_argument_count() - 2
  if (len_trim(rings) /= nSteps) stop 11

  allocate(amPool, energyPool, massPool, saltPool, perform, value(nWords))
  perform = 1
  value = 0.0_RKIND
  call stub_pool_put_dimension(amPool, 'performConservationPrecompute', perform)
  do w = 1, nWords
     one => value(w)
     select case (owner(w))
     case (1)
        call stub_pool_put_array(energyPool, trim(words(w)), one)
     case (2)
        call stub_pool_put_array(massPool, trim(words(w)), one)
     case (3)
        call stub_pool_put_array(saltPool, trim(words(w)), one)
     end select
  end do

  open(newunit=u, file=trim(outPath), access='stream', form='unformatted', status='replace')
  do k = 1, nSteps
     call get_command_argument(k + 2, inPath)
     call read_stream(inPath, inputDt, pools, fields)
     allocate(domain)
     allocate(domain % blocklist)
     allocate(domain % blocklist % structs)
     allocate(domain % dminfo, domain % streamManager, domain % clock)
     domain % configs => pools % configs
     domain % blocklist % configs => pools % configs
     domain % blocklist % dimensions => pool_named(pools, 'mesh')
     domain % blocklist % packages => pools % packages
     do p = 1, size(structNames)
        call stub_pool_put_subpool(domain % blocklist % structs, trim(structNames(p)), &
             pool_named(pools, trim(structNames(p))))
     end do
     call stub_pool_put_subpool(domain % blocklist % structs, 'conservationCheckAM', amPool)
     call stub_pool_put_subpool(domain % blocklist % structs, 'conservationCheckEnergyAM', energyPool)
     call stub_pool_put_subpool(domain % blocklist % structs, 'conservationCheckMassAM', massPool)
     call stub_pool_put_subpool(domain % blocklist % structs, 'conservationCheckSaltAM', saltPool)
     stub_alarm_ringing = rings(k:k) == '1'
     call seaice_precompute_conservation_check(domain, 'conservationCheck', 1, err)
     if (err /= 0) stop 12
     call seaice_compute_conservation_check(domain, 'conservationCheck', 1, err)
     if (err /= 0) stop 13
     write(u) real(perform, RKIND), value
  end do
  close(u)
end program run_conservation_check
