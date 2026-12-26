"""Cut WRF 4.8.1's Ruiz-Arias split out of the radiation driver, unchanged.

    python3 extract.py WRF_SOURCE_ROOT OUT_DIR

Refuses any module_radiation_driver.F but the v4.8.1 bytes, and any cut
other than the sunlit-column body of the split
(module_radiation_driver.F:2896-2912).  The body is placed, byte for byte,
inside a two-loop subroutine over the same (i, j) indexing and the same
``real :: ioh,kt,airmass,kd`` declaration the driver has (:998).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

SHA256 = "5e92bef51e06fb40c6f7191ec93c898b7a5144dc8df2d465b610651d6f6bde1d"
FIRST, LAST = 2896, 2912  # IF (coszen(i,j).GT.1e-3) THEN ... ENDIF

HEAD = """subroutine wrf_ruiz_arias(n, solcon, coszen, swdown, ht, swddir, swddni, swddif)
   implicit none
   integer, intent(in) :: n
   real, intent(in) :: solcon
   real, dimension(n, 1), intent(in) :: coszen, swdown, ht
   real, dimension(n, 1), intent(inout) :: swddir, swddni, swddif
   real :: ioh,kt,airmass,kd
   integer :: i, j
   integer, parameter :: jts = 1, jte = 1, its = 1
   integer :: ite
   ite = n
        DO j=jts,jte
           DO i=its,ite
"""
TAIL = """           ENDDO
        ENDDO
end subroutine wrf_ruiz_arias
"""


def main(root: str, out: str) -> None:
    path = Path(root) / "phys" / "module_radiation_driver.F"
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{path}: sha256 {digest}, not WRF v4.8.1's {SHA256}")
    # Split on newlines only: str.splitlines also breaks at form feeds.
    lines = [line + "\n" for line in data.decode().split("\n")]
    body = lines[FIRST - 1:LAST]
    if ("IF (coszen(i,j).GT.1e-3) THEN" not in body[0]
            or body[-1].strip() != "ENDIF"
            or "swddni(i,j)=swddir(i,j)/max(coszen(i,j),1e-4)" not in body[-2]):
        raise SystemExit("the cut is not the Ruiz-Arias split body")
    if "real :: ioh,kt,airmass,kd" not in lines[998 - 1]:
        raise SystemExit("the driver's ioh,kt,airmass,kd declaration moved")
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "wrf_ruiz_arias.F90").write_text(HEAD + "".join(body) + TAIL)


if __name__ == "__main__":
    main(*sys.argv[1:])
