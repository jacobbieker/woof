! The head of the module the mesh-init oracle cuts out of mpas_seaice_mesh.F
! (build.sh): seaice_init_mesh, rescale_mesh, coriolis_parameter, init_boundary
! and the interior_* routines, verbatim, after the module's USE list.
module seaice_mesh
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_dmpar
  use mpas_log, only: mpas_log_write
  implicit none
  private
  save
  public :: seaice_init_mesh
contains
