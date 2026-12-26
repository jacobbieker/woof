! WOOF-OPTIN: noahmp-v5
! The two MPAS framework modules physics_noahmp uses, as the oracle needs them (UCAR's Noah-MP terms apply to
! this harness only as part of optional/noahmp_v5; the stubs themselves hold no Noah-MP code).
module mpas_kind_types
  implicit none
  integer, parameter :: RKIND = selected_real_kind(6)
  integer, parameter :: R8KIND = selected_real_kind(12)
  integer, parameter :: StrKIND = 512
  integer, parameter :: ShortStrKIND = 64
end module mpas_kind_types

module mpas_log
  implicit none
  integer, parameter :: MPAS_LOG_ERR = 1, MPAS_LOG_CRIT = 2, MPAS_LOG_WARN = 3
contains
  subroutine mpas_log_write(message, messageType, masterOnly, flushNow, intArgs, realArgs, logicArgs)
    character(len=*), intent(in) :: message
    integer, intent(in), optional :: messageType
    logical, intent(in), optional :: masterOnly, flushNow
    integer, dimension(:), intent(in), optional :: intArgs
    real, dimension(:), intent(in), optional :: realArgs
    logical, dimension(:), intent(in), optional :: logicArgs
    if (present(messageType)) then
      if (messageType == MPAS_LOG_CRIT) then
        write(0, '(a)') trim(message)
        stop 3
      end if
    end if
  end subroutine mpas_log_write
end module mpas_log
