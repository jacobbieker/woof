! Stand-ins for the Registry-generated types and the namelist getters that
! convert_emiss.F's GOCART background section touches.  Nothing here
! computes: the grid holds the arrays convert_emiss reads (ht, znu) and
! writes (pb, dms_0, backg_*), and the getters hand back what dims.txt says.
module oracle_gocart_bg_stub
  implicit none
  ! Registry/registry.chem packages (chem_opt==300, 301, 402; dust_opt==1,
  ! dmsemis_opt==1).
  integer, parameter :: GOCART_SIMPLE = 300, GOCARTRACM_KPP = 301, &
                        CHEM_VOLC = 402, DUSTGOCART = 1, DMSGOCART = 1
  type config_t
    integer :: chem_opt = GOCART_SIMPLE, dmsemis_opt = 0, dust_opt = 0
  end type
  type grid_t
    real, allocatable :: pb(:,:,:), znu(:), ht(:,:), dms_0(:,:)
    real, allocatable :: backg_oh(:,:,:), backg_h2o2(:,:,:), backg_no3(:,:,:)
  end type
  real :: stub_p00 = 100000., stub_p_top = 5000.
contains
  subroutine wrf_debug(level, message)
    integer, intent(in) :: level
    character(len=*), intent(in) :: message
  end subroutine
  subroutine nl_get_base_pres(id, value)
    integer, intent(in) :: id
    real, intent(out) :: value
    value = stub_p00
  end subroutine
  subroutine nl_get_base_temp(id, value)
    integer, intent(in) :: id
    real, intent(out) :: value
    value = 290.
  end subroutine
  subroutine nl_get_base_lapse(id, value)
    integer, intent(in) :: id
    real, intent(out) :: value
    value = 50.
  end subroutine
  subroutine nl_get_p_top_requested(id, value)
    integer, intent(in) :: id
    real, intent(out) :: value
    value = stub_p_top
  end subroutine
end module oracle_gocart_bg_stub
