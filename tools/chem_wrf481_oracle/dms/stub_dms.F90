! Declarations-only stand-ins for the registry-generated modules
! chem/module_gocart_dmsemis.F USEs (the DMS index and an empty config).
module module_state_description
  implicit none
  integer, parameter :: p_dms = 2, num_chem = 3
end module module_state_description

module module_configure
  implicit none
  type grid_config_rec_type
    integer :: dmsemis_opt = 1
  end type grid_config_rec_type
end module module_configure
