"""OB2 (W09): KF TPMIX2/TPMIX2DD index the lookup tables with IPTB/ITHTB unbounded.

module_cu_kfeta.F:2404-2431, 2691-2713.  Correct mode clamps IPTB to 1..219 and ITHTB to 1..249 (WRF's own
diagnostic bounds); exact mode keeps every read and refuses once one leaves the 110423-word buffer.  Host build
(g++, the cuda host shim, no GPU): the committed words (fixtures/ob2_kf_words.npz, three columns of the oracle
deck that the clamp changes), the exact-mode guard changing no word, and the buffer-leaving count.
"""
import ctypes as C
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import kain_fritsch_v842 as kf
from woof.hex.mpasphys.driver_v842 import resolve_namelist

from test_mpasphys_correct_mode_v842 import deck

HERE = Path(__file__).parent
FIXTURE = HERE / 'mpas_ob2_v842' / 'fixtures' / 'ob2_kf_words.npz'
SHIM = Path(kf.__file__).parent.parent / 'data' / 'mpasphys-maths' / 'cuda_host_shim.h'
sys.path.insert(0, str(HERE / 'kain_fritsch_oracle'))
from helpers import HELPER_SOURCE  # noqa: E402
from support import PARAMS  # noqa: E402

needs_gxx = pytest.mark.skipif(shutil.which('g++') is None, reason='host build needs g++')
PTR = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
IPTR = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
BPTR = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')


def build(tmp_path, name, source):
    text = (f'#include "{SHIM}"\n#define atomicAdd(p,v) (*(p)+=(v))\n' + kf.shared_math_source() + source + HELPER_SOURCE)
    cpp, so = tmp_path / f'{name}.cpp', tmp_path / f'{name}.so'
    cpp.write_text(text)
    subprocess.run(['g++', '-O1', '-ffp-contract=off', '-std=c++17', '-DKF_HOST_TEST', '-DKFDEV=', '-fPIC', '-shared',
                    str(cpp), '-o', str(so)], check=True, capture_output=True)
    lib = C.CDLL(str(so))
    lib.kf_host_tables.argtypes = [PTR, PTR]
    lib.kf_host_column.argtypes = [C.c_int, C.c_int, PTR, PTR, PTR, BPTR, PTR, IPTR, PTR, PTR]
    lib.kf_host_helper.argtypes = [C.c_int, PTR, PTR]
    table = np.empty(kf.TABLE_WORDS, np.float32)
    lib.kf_host_tables(table, PARAMS)
    return lib, table


@pytest.fixture(scope='module')
def libs(tmp_path_factory):
    path = tmp_path_factory.mktemp('kf_ob2')
    return {'raw': build(path, 'raw', kf.CUDA_SOURCE), 'exact': build(path, 'exact', kf.cuda_text(())),
            'correct': build(path, 'correct', kf.cuda_text(('OB2',)))}


def columns():
    z = np.load(FIXTURE)
    f0 = s0 = v0 = fl0 = p0 = 0
    for nz in z['nz']:
        n = int(nz)
        yield (n, z['fields'][f0:f0 + 10 * (n + 1)].reshape(10, n + 1), z['state'][s0:s0 + 7 * (n + 1)].reshape(7, n + 1),
               z['surface'][v0:v0 + 7], z['flags'][fl0:fl0 + 7], z['params'][p0:p0 + 16], s0, v0)
        f0 += 10 * (n + 1); s0 += 7 * (n + 1); v0 += 7; fl0 += 7; p0 += 16


def run(lib_table, n, f, s, v, flags, params):
    lib, table = lib_table
    ds, dv, a = s.copy(), v.copy(), np.zeros(1, np.uint8)
    lib.kf_host_column(n, 1, f.copy(), ds, dv, a, params.copy(), flags.copy(), table, np.empty(kf.WORKSPACE_ARRAYS * n + 1, np.float32))
    return ds, dv, a


def bits(x):
    return np.asarray(x, np.float32).view(np.uint32)


@needs_gxx
def test_committed_words_exact_unchanged_and_correct_clamped(libs):
    z = np.load(FIXTURE)
    changed = 0
    for n, f, s, v, flags, params, s0, v0 in columns():
        want_e = z['exact_state'][s0:s0 + 7 * (n + 1)].reshape(7, n + 1), z['exact_surface'][v0:v0 + 7]
        want_c = z['correct_state'][s0:s0 + 7 * (n + 1)].reshape(7, n + 1), z['correct_surface'][v0:v0 + 7]
        for name, want in (('raw', want_e), ('exact', want_e), ('correct', want_c)):
            ds, dv, _ = run(libs[name], n, f, s, v, flags, params)
            assert (bits(ds) == bits(want[0])).all() and (bits(dv) == bits(want[1])).all(), name
        changed += int((bits(want_e[0]) != bits(want_c[0])).sum() + (bits(want_e[1]) != bits(want_c[1])).sum())
    assert changed > 0


def call(lib_table, kind, x):
    lib, table = lib_table
    x = np.array(x, np.float32)
    # The exact build reads past the table on purpose; give those reads memory of ours, or they can segfault.
    padded = np.zeros(4 * table.size, np.float32)
    padded[:table.size] = table
    lib.kf_host_helper(kind, x, padded)
    return x


def pressure_for(table, iptb, frac=.25):
    """Pressure whose IPTB (module_cu_kfeta.F:2404-2406) is ``iptb``."""
    return np.float32(table[-1] + np.float32((iptb - 1 + frac) / table[-3]))


@needs_gxx
@pytest.mark.parametrize('kind,point', [(4, 'tpmix2'), (5, 'tpmix2dd')])
def test_counts_only_reads_that_leave_the_buffer_and_clamp_keeps_them_in(libs, kind, point):
    exact, correct = libs['exact'], libs['correct']
    lib, table = exact
    counter = C.c_uint.in_dll(lib, 'kf_oob')
    def args(p):
        thes = np.float32(table[110000 + 1] + 20)
        return ([p, thes, 99, .001, .01, .01, 99, 99, PARAMS[4], PARAMS[3]] if kind == 4 else [p, thes, 99, 99])
    for iptb, expected in ((100, False), (500, True)):
        counter.value = 0
        call(exact, kind, args(pressure_for(table, iptb)))
        assert (counter.value > 0) == expected, (point, iptb)
    # in range: exact and corrected words agree; past the table the clamp reads the last in-table cell
    inside = call(exact, kind, args(pressure_for(table, 100)))
    assert bits(inside).tolist() == bits(call(correct, kind, args(pressure_for(table, 100)))).tolist()
    past = call(correct, kind, args(pressure_for(table, 500)))
    assert np.isfinite(past).all()


def test_exact_text_is_the_upstream_read_behind_a_count():
    exact, fixed = kf.cuda_text(()), kf.cuda_text(('OB2',))
    assert exact.count('KF_OOB(') == 5 and 'KF_OOB(' not in fixed.replace('#define KF_OOB', '')
    assert fixed.count('kf_min(kf_max((int(tp) + 1), 1), 219)') == 2 and fixed.count('kf_min(kf_max((int(tth) + 1), 1), 249)') == 2
    plain = '\n'.join(l for l in exact.splitlines() if 'KF_OOB' not in l and 'kf_oob' not in l)
    from woof.hex.mpasphys.one_way_out import labelled
    assert plain.strip('\n') == labelled(kf.CUDA_SOURCE).strip('\n')


class FakeCupy:
    uint32 = np.uint32

    @staticmethod
    def ndarray(shape, dtype, memptr):
        return np.array([memptr], dtype)


@pytest.mark.parametrize('count,corrections,refuses', [(0, (), False), (2, (), True), (2, ('OB2',), False)])
def test_exact_mode_refuses_a_counted_overrun(monkeypatch, count, corrections, refuses):
    monkeypatch.setitem(sys.modules, 'cupy', FakeCupy)
    module = SimpleNamespace(get_global=lambda name: count if name == 'kf_oob' else None)
    if refuses:
        with pytest.raises(RuntimeError, match=r'2 time\(s\).*OB2'):
            kf.check_table_overrun(module, corrections)
    else:
        kf.check_table_overrun(module, corrections)


def test_OB2_settles_for_kain_fritsch_only():
    config = resolve_namelist(deck('convection_permitting', mode='correct', config_convection_scheme='cu_kain_fritsch',
                                   skip='RP1,RP3,WB3'), backends={'convection': 'hex-cuda'})
    assert config.selectors['convection'] == 'cu_kain_fritsch'
    assert 'OB2' in config.corrections and not any(g.finding == 'OB2' for g in config.gaps)
    assert 'OB2' not in resolve_namelist(deck(mode='correct')).corrections


def test_the_counter_reads_through_a_loaded_cuda_module():
    """A loaded cupy Module has get_global_var only; exact mode must still read (and refuse on) the counter."""
    cp = pytest.importorskip('cupy')
    import woof.backend
    if woof.backend.active() != 'cuda':
        pytest.skip('needs the CUDA backend')
    from woof.hex.mpasphys import kain_fritsch_v842, thompson_v842
    from woof.hex.mpasphys.deferred_checks_v842 import device_global
    module = thompson_v842.compile_module('__device__ unsigned int kf_oob[1];\n'
                                          'extern "C" __global__ void bump() { atomicAdd(kf_oob, 2u); }')
    assert not hasattr(module, 'get_global')
    kain_fritsch_v842.check_table_overrun(module, ())
    module.get_function('bump')((1,), (1,), ())
    assert int(device_global(module, 'kf_oob', cp.uint32)[0]) == 2
    with pytest.raises(RuntimeError, match='OB2'):
        kain_fritsch_v842.check_table_overrun(module, ())
