! The head of the module the init-mode oracle cuts out of
! mpas_ocn_init_routines.F (build.sh): ocn_init_routines_compute_mesh_scaling,
! verbatim, after the USE list it needs.  The rest of the module (the max
! level, the sign and index fields, the vertical coordinate, the block's
! initialisation) is the forward oracle's business.
module ocn_init_routines_cut
   use mpas_kind_types
   use mpas_derived_types
   use mpas_pool_routines
   implicit none
   private
   public :: ocn_init_routines_compute_mesh_scaling
   contains
