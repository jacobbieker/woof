! The threading barrier and the spline-interpolation module the split step's
! and RK4's USE lists name.  GM (mpas_ocn_gm.F), ocn_reconstruct_gm_vectors and
! RK4 (mpas_ocn_time_integration_rk4.F) are the real routines (build.sh).

! RK4 USEs the spline module for the filtered-thickness reconstruction it does
! not call here
module mpas_spline_interpolation
  implicit none
end module mpas_spline_interpolation

! mpas_ocn_time_average_coupled.F calls the barrier without USE-ing
! mpas_threading: the external routine of that name (one thread)
subroutine mpas_threading_barrier()
end subroutine mpas_threading_barrier

! mpas_ocn_time_integration_rk4.F calls ocn_reconstruct_gm_vectors as an
! external (it does not USE ocn_diagnostics' copy, which the oracle cuts into
! split_gm_vectors): the external symbol, handing the pools to the cut routine
subroutine ocn_reconstruct_gm_vectors(diagnosticsPool, meshPool)
  use mpas_pool_routines
  use split_gm_vectors, only: cut_reconstruct_gm_vectors => ocn_reconstruct_gm_vectors
  implicit none
  type (mpas_pool_type), intent(in) :: diagnosticsPool, meshPool
  call cut_reconstruct_gm_vectors(diagnosticsPool, meshPool)
end subroutine ocn_reconstruct_gm_vectors
