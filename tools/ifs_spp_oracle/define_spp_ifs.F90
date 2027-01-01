! Oracle driver: OpenIFS CY48R1.1's own IFS SPP definition (spp_def_mod DEFINE_SPP_IFS, spp_gen_mod
! UPDATE_MU_SPP_PERTN), linked from libarpifs.DP of tools/openifs_scm_oracle/build.sh.  One line per defined
! perturbation: label, distribution, magnitudes, the Gaussian means IFS applies (exp(mu + xmag * pattern)), ln1,
! seed offsets, random-field count, radiation grid, the random field it shares, and the pattern's tau, sdev, xlcor.
! Reals are written as their IEEE binary64 bit patterns (Z16), so the fixture carries exact words.
PROGRAM DEFINE_SPP_IFS_ORACLE
USE PARKIND1,    ONLY : JPIM, JPRB
USE YOMHOOK,     ONLY : LHOOK
USE SPP_GEN_MOD, ONLY : SPP_MODEL, UPDATE_MU_SPP_PERTN
USE SPP_DEF_MOD, ONLY : DEFINE_SPP_IFS
IMPLICIT NONE
TYPE(SPP_MODEL) :: SM
INTEGER(KIND=JPIM) :: J, K
INTEGER(KIND=8) :: IW
LHOOK = .FALSE.
OPEN(99, FILE='/dev/null')
CALL DEFINE_SPP_IFS(SM, 99)
DO J = 1, SM%NDEF
  CALL UPDATE_MU_SPP_PERTN(SM%PNDEF(J))
  WRITE(*,'(A,1X,A,1X,I0,1X,I0,1X,L1,1X,I0,1X,L1)',ADVANCE='NO') 'PERT', TRIM(SM%PNDEF(J)%LABEL), &
   & SM%PNDEF(J)%IDISTR, SM%PNDEF(J)%NMAG, SM%PNDEF(J)%LN1, SM%PNDEF(J)%NRF, SM%PNDEF(J)%RADGRID
  WRITE(*,'(1X,A)',ADVANCE='NO') TRIM(SM%PNDEF(J)%RF_PERT_LABEL)
  DO K = 1, SM%PNDEF(J)%NMAG
    IW = TRANSFER(SM%PNDEF(J)%XMAG(K), IW)
    WRITE(*,'(1X,A,Z16.16)',ADVANCE='NO') 'x', IW
    IW = TRANSFER(SM%PNDEF(J)%MU(K), IW)
    WRITE(*,'(1X,A,Z16.16)',ADVANCE='NO') 'm', IW
  ENDDO
  DO K = 1, SM%PNDEF(J)%NOFF
    WRITE(*,'(1X,A,I0)',ADVANCE='NO') 's', SM%PNDEF(J)%NSEED_OFF(K)
  ENDDO
  IW = TRANSFER(SM%PNDEF(J)%TAU, IW);   WRITE(*,'(1X,A,Z16.16)',ADVANCE='NO') 'tau', IW
  IW = TRANSFER(SM%PNDEF(J)%SDEV, IW);  WRITE(*,'(1X,A,Z16.16)',ADVANCE='NO') 'sdev', IW
  IW = TRANSFER(SM%PNDEF(J)%XLCOR, IW); WRITE(*,'(1X,A,Z16.16)') 'xlcor', IW
ENDDO
END PROGRAM DEFINE_SPP_IFS_ORACLE
