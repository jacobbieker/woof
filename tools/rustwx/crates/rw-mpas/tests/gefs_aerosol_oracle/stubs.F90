! The three framework modules mpas_init_atm_vinterp.F and mpas_sort.F use, cut to what they reference.
module mpas_kind_types
   integer, parameter :: RKIND = selected_real_kind(6)
   integer, parameter :: StrKIND = 512
end module mpas_kind_types

module mpas_derived_types
   integer, parameter :: MPAS_LOG_ERR = 3
end module mpas_derived_types

module mpas_log
contains
   subroutine mpas_log_write(message, messageType, intArgs, realArgs)
      character(len=*), intent(in) :: message
      integer, intent(in), optional :: messageType
      integer, intent(in), optional :: intArgs(:)
      real, intent(in), optional :: realArgs(:)
      write(0,*) trim(message)
   end subroutine mpas_log_write
end module mpas_log
