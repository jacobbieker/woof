! WOOF-OPTIN: noahmp-v5
! The Noah-MP v5.0 column oracle: MPAS-Model v8.4.2's own physics_noahmp, compiled at MPAS's native flags, run on
! a NoahmpIO state that dump.py writes.  UCAR's Noah-MP terms (optional/noahmp_v5/LICENSE).
!   nmp_oracle init  OVERLAY.dump OUT.dump   NoahmpIOVarInitDefault, NoahmpReadTable, the overlay, NoahmpInitMain
!   nmp_oracle step  IN.dump      OUT.dump   one NoahmpDriverMain on the loaded state
!   nmp_oracle default OVERLAY.dump OUT.dump  the overlay (dimensions, iopt_*, llanduse), NoahmpIOVarInitDefault,
!                                             NoahmpReadTable: the state MPAS's init_lsm_noahmp has before
!                                             NoahmpInitMain (host_init.py's default_state)
program nmp_oracle
  use NoahmpIOVarType
  use NoahmpIOVarInitMod, only: NoahmpIOVarInitDefault
  use NoahmpReadTableMod, only: NoahmpReadTable
  use NoahmpInitMainMod, only: NoahmpInitMain
  use NoahmpDriverMainMod, only: NoahmpDriverMain
  use nmp_oracle_io
  implicit none
  type(NoahmpIO_type) :: io
  character(len=512) :: mode, src, dst
  integer :: u
  call get_command_argument(1, mode)
  call get_command_argument(2, src)
  call get_command_argument(3, dst)
  if (trim(mode) == 'init') then
    ! the overlay first carries the dimensions and options NoahmpIOVarInitDefault and the table reader need
    open(newunit=u, file=trim(src), access='stream', form='unformatted', status='old')
    call nmp_load_io(io, u)
    close(u)
    call NoahmpIOVarInitDefault(io)
    call NoahmpReadTable(io)
    open(newunit=u, file=trim(src), access='stream', form='unformatted', status='old')
    call nmp_load_io(io, u)
    close(u)
    call NoahmpInitMain(io)
  else if (trim(mode) == 'default') then
    open(newunit=u, file=trim(src), access='stream', form='unformatted', status='old')
    call nmp_load_io(io, u)
    close(u)
    call NoahmpIOVarInitDefault(io)
    call NoahmpReadTable(io)
  else if (trim(mode) == 'step') then
    open(newunit=u, file=trim(src), access='stream', form='unformatted', status='old')
    call nmp_load_io(io, u)
    close(u)
    call NoahmpDriverMain(io)
  else
    stop 1
  end if
  open(newunit=u, file=trim(dst), access='stream', form='unformatted', status='replace')
  call nmp_dump_io(io, u)
  close(u)
end program nmp_oracle
