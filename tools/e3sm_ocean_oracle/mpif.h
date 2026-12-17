! The MPI names E3SM v3.2.0's split-implicit step reads (one rank; the
! oracle has no MPI): the handles its MPI_Allreduce passes, which the
! stand-in in stubs_e3sm.F90 checks.  The values are this oracle's own.
      integer, parameter :: MPI_REAL8 = 1275070495
      integer, parameter :: MPI_SUM = 1476395011
      integer, parameter :: MPI_DOUBLE_COMPLEX = 1275072546
