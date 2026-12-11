! The harness around the routines build.sh cuts verbatim (awk ranges) out of
! the pinned src/core_ocean/shared/mpas_ocn_tracer_surface_restoring.F into
! ocn_surface_restoring_cut.F: ocn_tracer_surface_restoring_compute and
! ocn_tracer_surface_restoring_init.  This header repeats the module's USE
! list less the modules only its monthly salinity routines need
! (mpas_timekeeping, mpas_forcing, mpas_stream_manager,
! ocn_framework_forcing): ocn_get_surfaceSalinityData, which fills the
! salinity's restoring value from the monthly climatology (the oracle's
! stream sets it directly), and ocn_salinity_restoring_forcing_write_restart.
module ocn_tracer_surface_restoring
   use mpas_kind_types
   use mpas_derived_types
   use mpas_pool_routines
   use mpas_timer
   use ocn_constants
   implicit none
   private
   save
   public :: ocn_tracer_surface_restoring_compute, &
             ocn_tracer_surface_restoring_init
contains
