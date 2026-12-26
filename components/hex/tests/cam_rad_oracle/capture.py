"""Build and run the gfortran MPAS-A v8.4.2 CAM witness capture.

Copies the pinned MPAS sources (SHA-256 from mpas-source-v842.json; never
modified), compiles run_columns.F90 through witness.py's capture adapter and
raw_tables.F90, and runs both beside the pinned tables. Outputs in the build
directory: cam-state.bin (pristine module state after camradinit),
cam-before.bin/cam-after.bin (every camrad argument), cam-state-after.bin,
raw-tables.bin (raw table words), init-constants.bin, translation-inventory.json
and capture.json (pins, compiler, output digests).

needs: gfortran, an MPAS-Model v8.4.2 tree, the five MPAS-Data c57dbc7 CAM
tables (MPAS or WRF run/ names).
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import witness  # noqa: E402

MANIFEST = (HERE.parents[3] / 'woof/hex/data/mpasphys-native/mpas-source-v842.json')
SOURCES = ('src/framework/mpas_kind_types.F', 'src/framework/mpas_constants.F',
           'src/framework/mpas_io_units.F', 'src/core_atmosphere/physics/mpas_atmphys_constants.F',
           'src/core_atmosphere/physics/physics_wrf/module_ra_cam_support.F',
           'src/core_atmosphere/physics/physics_wrf/module_ra_cam.F',
           'src/core_atmosphere/physics/mpas_atmphys_camrad_init.F')
#: MPAS name, WRF run/ name of the same pinned bytes (woof/data/cam3/README.md).
TABLES = (('CAM_ABS_DATA.DBL', 'CAM_ABS_DATA'), ('CAM_AEROPT_DATA.DBL', 'CAM_AEROPT_DATA'),
          ('OZONE_PLEV.TBL', 'ozone_plev.formatted'), ('OZONE_LAT.TBL', 'ozone_lat.formatted'),
          ('OZONE_DAT.TBL', 'ozone.formatted'))
FFLAGS = ('-O3 -cpp -DSINGLE_PRECISION -Dmpas -ffree-form -ffree-line-length-none -fconvert=big-endian '
          '-ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations')
OUTPUTS = ('cam-state.bin', 'cam-before.bin', 'cam-after.bin', 'cam-state-after.bin',
           'raw-tables.bin', 'init-constants.bin', 'native-columns.bin')

MAKEFILE = '''FC={fc}
FFLAGS={flags}
cam_columns: mpas_kind_types.o mpas_constants.o mpas_io_units.o framework_stubs.o mpas_atmphys_constants.o module_ra_cam_support.o module_ra_cam.o mpas_atmphys_camrad_init.o run_columns.o
\t$(FC) $(FFLAGS) -o $@ $^
cam_raw_tables: mpas_kind_types.o mpas_constants.o mpas_atmphys_constants.o raw_tables.o
\t$(FC) $(FFLAGS) -o $@ $^
mpas_kind_types.o: mpas_kind_types.F
\t$(FC) $(FFLAGS) -c $< -o $@
mpas_constants.o: mpas_constants.F mpas_kind_types.o
\t$(FC) $(FFLAGS) -c $< -o $@
mpas_io_units.o: mpas_io_units.F mpas_kind_types.o
\t$(FC) $(FFLAGS) -c $< -o $@
framework_stubs.o: framework_stubs.F90 mpas_kind_types.o
\t$(FC) $(FFLAGS) -c $< -o $@
mpas_atmphys_constants.o: mpas_atmphys_constants.F mpas_constants.o
\t$(FC) $(FFLAGS) -c $< -o $@
module_ra_cam_support.o: module_ra_cam_support.F framework_stubs.o mpas_io_units.o
\t$(FC) $(FFLAGS) -c $< -o $@
module_ra_cam.o: module_ra_cam.F module_ra_cam_support.o
\t$(FC) $(FFLAGS) -c $< -o $@
mpas_atmphys_camrad_init.o: mpas_atmphys_camrad_init.F module_ra_cam.o mpas_atmphys_constants.o
\t$(FC) $(FFLAGS) -c $< -o $@
run_columns.o: run_columns.F90 mpas_atmphys_camrad_init.o
\t$(FC) $(FFLAGS) -c $< -o $@
raw_tables.o: raw_tables.F90 mpas_atmphys_constants.o
\t$(FC) $(FFLAGS) -c $< -o $@
'''


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table_path(tables, mpas, wrf):
    """The MPAS-named table, else its WRF run/ twin."""
    path = Path(tables) / mpas
    return path if path.exists() else Path(tables) / wrf


def build(mpas_source, tables, build_dir, *, gfortran='gfortran', levels=26, variants=6):
    """Build and run the capture; returns the capture.json receipt."""
    manifest = json.loads(MANIFEST.read_text())
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    for key in SOURCES:
        source = Path(mpas_source) / key
        if _sha(source) != manifest['files'][key]['sha256']:
            raise ValueError(f'{source} is not the pinned MPAS v8.4.2 file')
        shutil.copyfile(source, build_dir / source.name)
    for name in ('framework_stubs.F90', 'run_columns.F90', 'raw_tables.F90'):
        shutil.copyfile(HERE / name, build_dir / name)
    for mpas, wrf in TABLES:
        source = table_path(tables, mpas, wrf).resolve()
        if _sha(source) != manifest['tables'][mpas]['sha256']:
            raise ValueError(f'{source} is not the pinned MPAS-Data {mpas}')
        link = build_dir / mpas
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(source)
    (build_dir / 'Makefile').write_text(MAKEFILE.format(fc=gfortran, flags=FFLAGS))
    witness.prepare(build_dir, build_dir, levels)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    subprocess.run(['make', '-s', 'cam_columns_capture', 'cam_raw_tables'], cwd=build_dir, check=True, env=env)
    for name in OUTPUTS[:4]:
        (build_dir / name).unlink(missing_ok=True)
    run = subprocess.run(['./cam_columns_capture', 'native-columns.bin', str(variants)], cwd=build_dir,
                         check=True, capture_output=True, text=True, env=env)
    records = [line for line in run.stdout.splitlines() if line.startswith('CAM_NATIVE_RECORDS=')]
    subprocess.run(['./cam_raw_tables'], cwd=build_dir, check=True, capture_output=True, env=env)
    compiler = subprocess.run([gfortran, '--version'], capture_output=True, text=True).stdout.splitlines()[0]
    receipt = dict(scope='gfortran MPAS-A v8.4.2 CAM witness capture (synthetic columns)',
                   mpas_model=manifest['pins']['mpas-model'], compiler=compiler, fflags=FFLAGS,
                   levels=levels, variants=variants,
                   native_records=int(records[-1].split('=')[1]) if records else None,
                   sources={k: manifest['files'][k]['sha256'] for k in SOURCES},
                   harness={n: _sha(HERE / n) for n in ('framework_stubs.F90', 'run_columns.F90',
                                                        'raw_tables.F90', 'witness.py', 'translate.py')},
                   tables={m: manifest['tables'][m]['sha256'] for m, _ in TABLES},
                   outputs={n: _sha(build_dir / n) for n in OUTPUTS})
    (build_dir / 'capture.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mpas-source', type=Path, required=True)
    p.add_argument('--tables', type=Path, required=True)
    p.add_argument('--build-dir', type=Path, required=True)
    p.add_argument('--gfortran', default=os.environ.get('GFORTRAN', 'gfortran'))
    p.add_argument('--levels', type=int, default=26)
    p.add_argument('--variants', type=int, default=6)
    a = p.parse_args()
    r = build(a.mpas_source, a.tables, a.build_dir, gfortran=a.gfortran, levels=a.levels, variants=a.variants)
    print(f"CAM capture records={r['native_records']} state={r['outputs']['cam-state.bin'][:12]}")
