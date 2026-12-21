"""rw-mpas CAM table decoder (rw_mpas_cam_tables_* ABI 1) for hex cam_rad_v842.

Layout and pin refusal need the built tools/cam_tables library and the tables.
Native agreement needs a gfortran capture (cam_rad_oracle/capture.py): an
existing build directory in WOOF_CAM_V842_CAPTURE, else gfortran plus
WOOF_MPAS_V842_SOURCE. The initialize() gate also needs CUDA (CuPy).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys import cam_rad_v842 as cam
from woof.hex.mpasphys import cam_tables_v842 as tables_v842

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'components/hex/tests/cam_rad_oracle'
STATE_RAW = ('ah2onw', 'eh2onw', 'ah2ow', 'cn_ah2ow', 'cn_eh2ow', 'ln_ah2ow', 'ln_eh2ow', 'kcb', 'wcb',
             'gcb', 'kdst', 'wdst', 'gdst', 'kbg', 'wbg', 'gbg', 'kvolc', 'wvolc', 'gvolc')


def _library():
    try:
        return tables_v842.library()
    except (FileNotFoundError, RuntimeError) as error:
        pytest.skip(f'rw-mpas CAM table library unavailable: {error}')


def _tables():
    for candidate in (os.environ.get('WOOF_CAM_V842_TABLES'), Path.home() / '.woof/tables/cam3'):
        if candidate and any((Path(candidate) / n).exists() for n in ('CAM_ABS_DATA.DBL', 'CAM_ABS_DATA')):
            return Path(candidate)
    try:
        return tables_v842.table_directory(offline=True)
    except Exception as error:  # noqa: BLE001 -- any missing/unfetchable table skips
        pytest.skip(f'pinned CAM tables unavailable offline: {error}')


@pytest.fixture(scope='module')
def views():
    with cam.RustTables(_library(), _tables(), ozone_levels=59, months=12) as owner:
        yield {name: tuple((a.copy(), *rest)) for name, (a, *rest) in owner.host_views().items()}


def _fortran(extent):
    return (1,) * len(extent), tuple(extent), tuple(math.prod(extent[:d]) for d in range(len(extent)))


def test_views_carry_the_mpas_layout(views):
    stage = {n: (k, r) for n, k, r in cam.STAGE_FIELDS['aer_optics_initialize'] + cam.STAGE_FIELDS['oznini']}
    expected = {n: _fortran(cam.STATE_LAYOUT[n][1]) for n in STATE_RAW}
    expected.update(rh_opac=_fortran((8,)), pin=_fortran((59,)), lat_ozone=_fortran((64,)),
                    ozmixin=_fortran((1, 59, 64, 12)))
    expected.update({n: _fortran((8, 19)) for n, _, r in cam.STAGE_FIELDS['aer_optics_initialize'] if r == 2})
    assert set(views) == set(expected)
    for name, (array, lower, extent, stride) in views.items():
        assert (lower, extent, stride) == expected[name], name
        assert cam.STATE_LAYOUT.get(name, (lower, extent, stride)) == (lower, extent, stride), name
        kind = stage.get(name, ('double',))[0]
        assert array.dtype == {'double': np.float64, 'float': np.float32}[kind], name
        assert array.size == math.prod(extent) and np.isfinite(array).all(), name
    # oznini keeps pin in hPa until its own multiplication (mpas_atmphys_camrad_init.F:792).
    assert 0 < views['pin'][0][0] < 1 and views['pin'][0][-1] > 900


def test_unpinned_table_is_refused(tmp_path):
    library, source = _library(), _tables()
    for mpas, wrf in zip(tables_v842.TABLES, ('CAM_ABS_DATA', 'CAM_AEROPT_DATA', 'ozone_plev.formatted',
                                               'ozone_lat.formatted', 'ozone.formatted')):
        path = source / mpas if (source / mpas).exists() else source / wrf
        (tmp_path / mpas).symlink_to(path.resolve())
    lat = (tmp_path / 'OZONE_LAT.TBL').read_bytes()
    (tmp_path / 'OZONE_LAT.TBL').unlink()
    (tmp_path / 'OZONE_LAT.TBL').write_bytes(lat.replace(b'0', b'1', 1))
    with pytest.raises(RuntimeError, match='OZONE_LAT.TBL.*SHA-256'):
        cam.RustTables(library, tmp_path, ozone_levels=59, months=12)
    with pytest.raises(RuntimeError, match='end of file'):
        cam.RustTables(library, source, ozone_levels=60, months=12)


@pytest.fixture(scope='module')
def capture(tmp_path_factory):
    given = os.environ.get('WOOF_CAM_V842_CAPTURE')
    if given:
        return Path(given)
    sys.path.insert(0, str(ROOT / 'tests'))
    from _oracle_toolchains import mpas_v842
    toolchain = mpas_v842('core_atmosphere')
    if toolchain is None:
        pytest.skip('needs WOOF_CAM_V842_CAPTURE, or gfortran and WOOF_MPAS_V842_SOURCE')
    sys.path.insert(0, str(ORACLE))
    import capture as native
    directory = tmp_path_factory.mktemp('cam-capture')
    native.build(toolchain[1], _tables(), directory, gfortran=toolchain[0])
    return directory


def _read(path, fields):
    sys.path.insert(0, str(ORACLE))
    from replay_cuda import read_value
    with path.open('rb') as stream:
        values = {f['name']: read_value(stream, f) for f in fields}
        assert not stream.read(1), path
    return values


def _schema(fields):
    return [dict(name=n, typ=k, dims=[':'] * r) for n, k, r in fields]


def test_views_are_the_gfortran_words(views, capture):
    raw = _read(capture / 'raw-tables.bin',
                [dict(name=n, typ='double' if a.dtype == np.float64 else 'float', dims=[':'] * len(e))
                 for n, (a, _, e, _) in views.items()])
    state = _read(capture / 'cam-state.bin', _schema(cam.STATE_FIELDS))
    for name, (array, *layout) in views.items():
        assert tuple(raw[name][1:]) == tuple(layout), name
        assert raw[name][0].tobytes() == array.tobytes(), name
        if name in STATE_RAW:  # pristine native module words after camradinit
            assert state[name][0].tobytes() == array.tobytes(), name


def _ulps(got, want):
    """(differing words, largest ULP distance) between two same-dtype float arrays."""
    view = {4: np.int32, 8: np.int64}[got.dtype.itemsize]
    a, b = got.view(view).astype(np.int64), want.view(view).astype(np.int64)
    diff = a != b
    if ((a < 0) != (b < 0))[diff].any():  # sign flip (incl. +-0): never within a ULP bound
        return int(diff.sum()), np.iinfo(np.int64).max
    return int(diff.sum()), int(np.abs(a - b).max())


#: Host lane only: the host C++ kernels call the platform libm (Apple libm on macOS) where the
#: CUDA kernels call CUDA's, so tables built through pow/exp/log differ from the gfortran capture
#: by a few ULP. Largest ULP distance allowed per table; every other word stays bitwise.
#:   estblh2o, estbl: 10**x and log10 in the Goff-Gratch saturation tables (esinti/radini)
#:   ksul, ksslt, kcphil: exp/log relative-humidity interpolation in aer_optics_initialize
HOST_LIBM_ULPS = dict(estblh2o=16, estbl=12, ksul=4, ksslt=4, kcphil=4)


def test_initialize_reproduces_native_module_state(capture):
    """CUDA: bitwise against the Linux/glibc gfortran capture (the exact-mode oracle).

    Host lane (WOOF_BACKEND=host): bitwise except HOST_LIBM_ULPS.
    """
    host_lane = os.environ.get('WOOF_BACKEND', '').strip().lower() == 'host'
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f'no CUDA device: {error}')
    nc, nv, na, no, nm, ns = 6, 26, 29, 59, 12, 12
    f32 = np.float32
    words = np.fromfile(capture / 'init-constants.bin', dtype='>f4').astype(f32)
    cpv, r_d, r_v, gravity, ep_2, stbolt, degrad = (f32(w) for w in words)

    def device(extent, values=None, dtype=np.float32):
        flat = np.zeros(math.prod(extent), dtype) if values is None else np.asarray(values, dtype).ravel(order='F')
        return cam.DeviceArray(cp.asarray(flat), *_fortran(extent))

    lat = (f32(-75.0) + np.arange(nc, dtype=f32) * f32(30.0)) * degrad  # run_columns.F90:48-51
    pressure = np.empty((nv, nc), f32)
    for k in range(nv):
        pressure[k, :] = f32(100000.) - f32(k) * f32(95000.) / f32(nv - 1)
    constants = dict(cp=cpv, r_d=r_d, r_v=r_v, gravity=gravity, ep_2=ep_2, stbolt=stbolt)
    aerosols = dict(naerlevels=na, ncells=nc, ncellssolve=nc, nvertlevels=nv, m_hybi=device((na, nc)),
                    m_psp=device((nc,)), pressure_b=device((nv, nc), pressure),
                    aerosolcn=device((ns, na, nc)), aerosolcp=device((ns, na, nc)),
                    idxsul_l=1, idxsslt_l=2, idxdustfirst_l=3, idxocpho_l=7, idxcarbonfirst_l=7,
                    idxbcpho_l=8, idxocphi_l=9, idxbcphi_l=10, idxbg_l=11, idxvolc_l=12, max_mxaerl=0)
    ozone = dict(ncells=nc, num_months=nm, levsiz=no, latcell=device((nc,), lat),
                 loncell=device((nc,)), pin=device((no,)), ozmixm=device((nm, no, nc)), degrad=degrad)
    state = cam.allocate_state(0)
    with tables_v842.open_tables(_tables()) as owner:
        tables = owner.upload(0)
    cam.initialize(state, tables, constants=constants, aerosols=aerosols, ozone=ozone,
                   reduce_max=lambda value: value)
    native = _read(capture / 'cam-state.bin', _schema(cam.STATE_FIELDS))
    host = state.metadata.get()
    offset, differing, compared = 0, [], 0
    for name, kind, rank in cam.STATE_FIELDS:
        if rank:
            got = state.values[name].storage.get()
            want = native[name][0]
            compared += got.size
            if got.tobytes() != want.astype(got.dtype).tobytes():
                count, ulps = _ulps(got, want.astype(got.dtype))
                if not (host_lane and name in HOST_LIBM_ULPS and ulps <= HOST_LIBM_ULPS[name]):
                    differing.append((name, count, ulps))
            offset += 18
            continue
        word = host[offset:offset + 1]
        got = (word.astype(np.uint32).view(np.float32)[0] if kind == 'float' else
               word.view(np.float64)[0] if kind == 'double' else
               bool(word[0]) if kind == 'bool' else int(word.view(np.int64)[0]))
        want = native[name]
        compared += 1
        if np.asarray(got).tobytes() != np.asarray(want, dtype=np.asarray(got).dtype).tobytes():
            differing.append(name)
        offset += 1
    assert not differing, (differing, compared)
