! Drive MPAS v8.4.2's mpas_initialize_deriv_two (the quadratic fit's second
! derivatives, tracer advection's input) on one block and write every field
! word back.
!
!   run_deriv_two INPUT.bin OUTPUT.bin
!
! INPUT.bin is written by woof.verify.mpas_ocean_deriv_two_oracle in
! oracle_stream.F90's layout.  The routine, mpas_poly_fit_2, mpas_migs,
! mpas_elgs, mpas_sphere_angle, mpas_arc_length and mpas_arc_bisect are cut
! verbatim by build.sh (deriv/).  The mesh pool's configs on_a_sphere and
! sphere_radius ('mesh:on_a_sphere', 'mesh:sphere_radius') pick the sphere's
! or the plane's fit.
program run_deriv_two
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use mpas_tracer_advection_helpers
  use oracle_stream
  implicit none
  type(oracle_pools) :: pools
  type(oracle_field), allocatable :: fields(:)
  real(kind=RKIND), dimension(:,:,:), pointer :: derivTwo
  real(kind=RKIND) :: dt
  integer :: err
  character(len=1024) :: inPath, outPath

  call get_command_argument(1, inPath)
  call get_command_argument(2, outPath)
  call read_stream(inPath, dt, pools, fields)
  call mpas_pool_get_array(pool_named(pools, 'mesh'), 'derivTwo', derivTwo)
  err = 0
  call mpas_initialize_deriv_two(pool_named(pools, 'mesh'), derivTwo, err)
  if (err /= 0) stop 9
  call write_stream(outPath, fields)
end program run_deriv_two

! In place of libgfortran's MATMUL, whose words depend on the CPU: the build
! inlines MATMUL, so a call that arrives here is a build error.
subroutine no_matmul_r4() bind(C, name='_gfortran_matmul_r4')
  error stop 'run_deriv_two: MATMUL was not inlined'
end subroutine no_matmul_r4

subroutine no_matmul_r8() bind(C, name='_gfortran_matmul_r8')
  error stop 'run_deriv_two: MATMUL was not inlined'
end subroutine no_matmul_r8
