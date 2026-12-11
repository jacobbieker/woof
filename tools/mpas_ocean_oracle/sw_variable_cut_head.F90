! The harness around the routines build.sh cuts verbatim (awk ranges) out of
! the pinned src/core_ocean/shared/mpas_ocn_tracer_short_wave_absorption_variable.F
! into ocn_sw_variable_cut.F: ocn_tracer_short_wave_absorption_variable_tend,
! ocn_tracer_short_wave_absorption_variable_init, ocn_get_variable_sw_fraction
! and ocn_get_os00_coeffs.  This header repeats the module's USE list less the
! modules only its monthly-forcing routines need (mpas_timekeeping,
! mpas_forcing, mpas_stream_manager, ocn_framework_forcing); those routines
! (ocn_init_shortwave_forcing_ohlmann, ocn_get_shortWaveData,
! ocn_shortwave_forcing_write_restart) read and interpolate the monthly
! chlorophyll, zenith-angle and clear-sky fields into swForcing, which the
! oracle's stream sets directly.  The init's call is the one stand-in here: it
! carries no arithmetic.
module ocn_tracer_short_wave_absorption_variable
   use mpas_derived_types
   use mpas_pool_routines
   use ocn_constants
   implicit none
   private
   save
   public :: ocn_tracer_short_wave_absorption_variable_tend, &
             ocn_tracer_short_wave_absorption_variable_init, &
             ocn_get_variable_sw_fraction,                   &
             ocn_get_os00_coeffs
contains
   subroutine ocn_init_shortwave_forcing_ohlmann(domain)
      type (domain_type) :: domain
      ! the monthly forcing group (MPAS_forcing): swForcing comes from the oracle's stream
   end subroutine ocn_init_shortwave_forcing_ohlmann
