"""Copy the pinned fork lines the GEFS-Aerosols oracle compiles, unchanged.

ufs-community/MPAS-Model 85a3243e7d1a0c4256172e2e87750b4e6d4f107d (noaa/develop, pull request 320):
src/core_init_atmosphere/mpas_init_atm_cases.F, mpas_init_atm_vinterp.F and src/framework/mpas_sort.F.
Usage: python extract.py <MPAS-Model checkout at that commit> <work dir>
"""
import hashlib
import sys
from pathlib import Path

PIN = '85a3243e7d1a0c4256172e2e87750b4e6d4f107d'
SOURCES = {
    'src/core_init_atmosphere/mpas_init_atm_cases.F': '393b85ca4ec4d153bf9df489a590312210146a5d4d5be24820560641dff454f4',
}
# (include file, first line, last line) of mpas_init_atm_cases.F, 1-based and inclusive.
BLOCKS = (
    ('case7_combine.inc', 7519, 7543),  # init_atm_case_gfs: first-guess smoke/dust/unspc columns
    ('case7_interp.inc', 7584, 7600),   # init_atm_case_gfs: vertical interpolation, conv_aer_kg2ug
    ('case9_combine.inc', 9026, 9050),  # init_atm_case_lbc: the same columns
    ('case9_interp.inc', 9110, 9126),   # init_atm_case_lbc: vertical interpolation
    ('case9_below.inc', 9164, 9176),    # init_atm_case_lbc: below the first guess, the level above
)


def main(root, work):
    root, work = Path(root), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for name, digest in SOURCES.items():
        text = (root / name).read_bytes()
        if hashlib.sha256(text).hexdigest() != digest:
            raise SystemExit(f'{name} is not the {PIN[:8]} file')
    lines = (root / 'src/core_init_atmosphere/mpas_init_atm_cases.F').read_text().splitlines(keepends=True)
    for name, first, last in BLOCKS:
        (work / name).write_text(''.join(lines[first - 1:last]))
    for name in ('src/core_init_atmosphere/mpas_init_atm_vinterp.F', 'src/framework/mpas_sort.F'):
        (work / Path(name).name).write_bytes((root / name).read_bytes())


if __name__ == '__main__':
    main(*sys.argv[1:])
