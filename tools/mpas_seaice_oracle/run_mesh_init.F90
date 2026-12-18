! Drive MPAS-Seaice v8.4.2's seaice_init_mesh (rescale_mesh, coriolis_parameter,
! init_boundary), cut verbatim out of mpas_seaice_mesh.F (build.sh,
! mesh_init_cut_head.F90): the reference the GPU port
! (woof.hex.mpas_seaice.mesh_init_v842) is held against.
!
!   run_mesh_init INPUT.bin OUTPUT.bin
!
! INPUT.bin is written by woof.verify.mpas_seaice_mesh_init_oracle in
! tools/mpas_ocean_oracle/oracle_stream.F90's layout: the mesh pool (with the
! configs mesh:on_a_sphere and mesh:sphere_radius), the boundary pool and the
! configs config_do_restart and config_calculate_coriolis.  One block (blockID
! 0).  OUTPUT.bin is every real and integer field's words in the input's order,
! then the mesh pool's sphere_radius after the call (one real word).

program run_mesh_init
  use mpas_kind_types
  use mpas_derived_types
  use mpas_pool_routines
  use seaice_mesh, only: seaice_init_mesh
  use oracle_stream
  implicit none
  type(oracle_pools) :: pools
  type(oracle_field), allocatable :: fields(:)
  type(domain_type), pointer :: domain
  real(kind=RKIND), pointer :: radius
  real(kind=RKIND) :: inputDt
  integer :: u
  character(len=1024) :: inPath, outPath

  call get_command_argument(1, inPath)
  call get_command_argument(2, outPath)
  call read_stream(inPath, inputDt, pools, fields)
  allocate(domain)
  allocate(domain % blocklist)
  allocate(domain % blocklist % structs)
  allocate(domain % streamManager)
  domain % configs => pools % configs
  domain % blocklist % configs => pools % configs
  domain % blocklist % dimensions => pool_named(pools, 'mesh')
  domain % blocklist % packages => pools % packages
  call stub_pool_put_subpool(domain % blocklist % structs, 'mesh', pool_named(pools, 'mesh'))
  call stub_pool_put_subpool(domain % blocklist % structs, 'boundary', pool_named(pools, 'boundary'))
  call seaice_init_mesh(domain)
  call write_stream(outPath, fields)
  call mpas_pool_get_config(pool_named(pools, 'mesh'), 'sphere_radius', radius)
  open(newunit=u, file=trim(outPath), access='stream', form='unformatted', position='append')
  write(u) radius
  close(u)
end program run_mesh_init
