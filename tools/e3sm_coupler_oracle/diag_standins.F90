! Stand-ins for the E3SM v3.2.0 coupler modules seq_diag_mct reaches that
! need MCT (after mct_mod; diag_standins_base.F90 holds the rest): a
! component's domain, its export to the coupler (c2x) and the coupler's
! export to it (x2c). No arithmetic.
module component_type_mod
  use mct_mod, only: mct_aVect, mct_gGrid
  implicit none
  private
  public :: component_type, component_get_dom_cx, component_get_c2x_cx, component_get_x2c_cx
  type component_type
    type(mct_gGrid), pointer :: dom_cx => null()
    type(mct_aVect), pointer :: c2x_cx => null()
    type(mct_aVect), pointer :: x2c_cx => null()
  end type component_type
contains
  function component_get_dom_cx(comp) result(p)
    type(component_type), intent(in) :: comp
    type(mct_gGrid), pointer :: p
    p => comp % dom_cx
  end function component_get_dom_cx

  function component_get_c2x_cx(comp) result(p)
    type(component_type), intent(in) :: comp
    type(mct_aVect), pointer :: p
    p => comp % c2x_cx
  end function component_get_c2x_cx

  function component_get_x2c_cx(comp) result(p)
    type(component_type), intent(in) :: comp
    type(mct_aVect), pointer :: p
    p => comp % x2c_cx
  end function component_get_x2c_cx
end module component_type_mod
