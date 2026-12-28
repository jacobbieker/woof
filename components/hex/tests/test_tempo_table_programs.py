"""The TEMPO table programs give the native reference's words on any host.

THE BREAKAGE: tempo_table_init and tempo_table_compute called the host C library's tgammaf. glibc 2.39
(Ubuntu 24.04) returns tgammaf(4) = 6.0000005 where the native reference host (glibc 2.43) returns 6, so on a
2.39 box 268,926 of 772,327 TEMPO table words moved and a strict hrrrv5 forecast (x1.2562, 2023-03-31 12Z, 1 h)
differed from native MPAS in 1,957,713 of 7,901,197 words, on a case that is bitwise on the reference host.
Both programs now evaluate the project's own correctly rounded gamma (rust/physics-tables/src/own_gamma.rs).

CPU tier. Runs the installed (or source-built) programs exactly as FrameworkInitializationRRFS.initialize_tempo_tables
feeds them, for every hail-aware / melting-reflectivity combination, and compares the SHA-256 of their output
with the words the native reference host produces (the words the RRFS framework replay matched, 0 different).
"""
import hashlib
import json
import math
import subprocess
import sys

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import framework_init_rrfs as fi
from woof.hex.mpasphys.rrfs.framework_rrfs import DATA

# SHA-256 of the programs' stdout on the native reference host (glibc 2.43), per (hailaware, melt).
INIT_SHA256 = {
    (False, False): 'd2417cea1316bdc04178749221f1d3c197bc452d81cf66127485f8765b18b217',
    (False, True): '24dcb36f90a568e948a67f2eda2e9700a388d389210f5d509c6f2d96f2f69569',
    (True, False): '42a47f28b7351e96b724f46e443d13cbe01cb15d8bb58d9035607b09781cb379',
    (True, True): '323c73d42cadb95d62986b595dded212b9153ee0ea3d614438892b5512947d35',
}
COMPUTE_SHA256 = 'db16d024461265ec706d7510373ea133f04e0ce8743d7a29951031b0a2870b66'


def _tools():
    from woof.hex.mpasphys.resources_build import PhysicsResourceError, default_cache, locate_decoders
    try:
        return locate_decoders(default_cache())
    except PhysicsResourceError as error:
        pytest.skip(str(error))


def _constants():
    tables = {}
    for name, row in json.loads((DATA / 'metadata.json').read_text())['tempo_constants'].items():
        words = np.array(row['words'], np.uint64 if row['dtype'] == 'float64' else np.uint32)
        value = words.view(np.dtype(row['dtype']).newbyteorder('<')).astype(row['dtype'])
        tables[name] = value.reshape(row['shape']) if row['shape'] else value.reshape(())
    return tables


def test_the_table_program_takes_no_arc_tangent_from_the_c_library():
    """THE BREAKAGE THIS PREVENTS (20 Dec 2026): glibc 2.36 (Debian 12) rounds atan differently from 2.39 and 2.43 for some arguments, and
    one of the 770,560 binary64 table words moved with it. The other functions the program takes give the same words under all three."""
    assert b'\0atan\0' not in _tools()['tempo_table_compute'].read_bytes()


@pytest.mark.xfail(sys.platform == 'darwin', strict=True,
                   reason='tempo_table_compute differs from the reference words under Apple libm; '
                          'framework_init_rrfs.tempo_compute_refusal refuses it on macOS')
@pytest.mark.parametrize('hail,melt', sorted(INIT_SHA256))
def test_tempo_tables_are_the_reference_words_on_this_host(hail, melt):
    tools, tables = _tools(), _constants()
    flags = np.array([hail, melt, True], '<i4')
    parts = [flags.tobytes()]
    parts += [np.float32(tables[name]).tobytes() for name in fi.TEMPO_CONSTANT_SCALARS]
    parts += [np.asarray(tables[name], np.float32).tobytes(order='F') for name in fi.TEMPO_CONSTANT_ARRAYS]
    raw = subprocess.run([str(tools['tempo_table_init'])], input=b''.join(parts), check=True,
                         capture_output=True).stdout
    offset = 0
    for name, dtype, shape in (*fi.TEMPO_DERIVED, *fi.TEMPO_HAIL_BINS, *(fi.TEMPO_RADAR_BINS if melt else ())):
        count = math.prod(shape) if shape else 1
        value = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
        offset += count * value.itemsize
        tables[name] = value.reshape(shape, order='F') if shape else value.reshape(())
    assert offset == len(raw)
    # The word that showed the defect: gamma(4) enters cig(2) (and ccg, crg, cgg) as exactly 6.
    assert tables['cig'][1] == np.float32(6.0)
    assert hashlib.sha256(raw).hexdigest() == INIT_SHA256[(hail, melt)]

    scalars, f32, f64 = fi.FrameworkInitializationRRFS.TEMPO_COMPUTE_INPUTS
    parts = [np.float32(tables[name]).tobytes() for name in scalars]
    parts += [np.asarray(tables[name], np.float32).tobytes(order='F') for name in f32]
    parts += [np.asarray(tables[name], np.float64).tobytes(order='F') for name in f64]
    raw = subprocess.run([str(tools['tempo_table_compute'])], input=b''.join(parts), check=True,
                         capture_output=True).stdout
    assert hashlib.sha256(raw).hexdigest() == COMPUTE_SHA256


def test_macos_refuses_the_tempo_compute_by_name():
    assert fi.tempo_compute_refusal('linux') is None
    assert 'macOS' in fi.tempo_compute_refusal('darwin')


def test_the_macos_refusal_names_the_glibc_tables_opt_in():
    from woof.hex.mpasphys.rrfs import tempo_glibc_tables as tg
    assert tg.VARIABLE in fi.tempo_compute_refusal('darwin')


class _Native:
    """The two table calls compute_tempo_tables makes, over a dict."""

    def __init__(self, tables):
        self.tables = tables

    def get_table(self, name):
        return (self.tables[name],)

    def put_table(self, name, value, lower=None, copy=True):
        self.tables[name] = value


def _compute_session():
    rng = np.random.default_rng(7)
    tables = {}
    scalars, f32, f64 = fi.FrameworkInitializationRRFS.TEMPO_COMPUTE_INPUTS
    for name in scalars:
        tables['module_mp_tempo_params.' + name] = np.float32(rng.random())
    for name in (*f32, *f64):
        tables['module_mp_tempo_params.' + name] = rng.random(5)
    session = fi.FrameworkInitializationRRFS.__new__(fi.FrameworkInitializationRRFS)
    session.native = _Native(tables)
    return session


def _payload(session):
    get = lambda name: session.native.tables['module_mp_tempo_params.' + name]
    scalars, f32, f64 = fi.FrameworkInitializationRRFS.TEMPO_COMPUTE_INPUTS
    parts = [np.float32(get(name)).tobytes() for name in scalars]
    parts += [np.asarray(get(name), np.float32).tobytes(order='F') for name in f32]
    parts += [np.asarray(get(name), np.float64).tobytes(order='F') for name in f64]
    return b''.join(parts)


def _as_macos(monkeypatch):
    refusal = fi.tempo_compute_refusal
    monkeypatch.setattr(fi, 'tempo_compute_refusal', lambda platform=None: refusal('darwin'))


def _words():
    count = sum(math.prod(shape) for _, shape in fi.FrameworkInitializationRRFS.TEMPO_COMPUTED_TABLES)
    return np.arange(count, dtype='<f8').tobytes()


def test_macos_without_the_opt_in_still_refuses(monkeypatch):
    from woof.core import mac_native_libm
    from woof.hex.mpasphys.rrfs import tempo_glibc_tables as tg
    monkeypatch.delenv(tg.VARIABLE, raising=False)
    monkeypatch.delenv(mac_native_libm.VARIABLE, raising=False)
    _as_macos(monkeypatch)
    with pytest.raises(ValueError, match=tg.VARIABLE):
        _compute_session().compute_tempo_tables()
    monkeypatch.setenv(mac_native_libm.VARIABLE, '0')
    with pytest.raises(ValueError, match=mac_native_libm.VARIABLE):
        _compute_session().compute_tempo_tables()


def test_the_opt_in_serves_the_glibc_hosts_words_byte_for_byte(monkeypatch, tmp_path):
    from woof.hex.mpasphys.rrfs import tempo_glibc_tables as tg
    session = _compute_session()
    words = _words()
    tg.write_entry(tmp_path, _payload(session), words, glibc='test')
    monkeypatch.setenv(tg.VARIABLE, str(tmp_path))
    _as_macos(monkeypatch)
    session.compute_tempo_tables()
    served = b''.join(np.asarray(session.native.tables['module_mp_tempo_params.' + name], '<f8')
                      .tobytes(order='F') for name, _ in fi.FrameworkInitializationRRFS.TEMPO_COMPUTED_TABLES)
    assert served == words


def test_the_opt_in_refuses_a_missing_or_altered_entry(monkeypatch, tmp_path):
    from woof.hex.mpasphys.rrfs import tempo_glibc_tables as tg
    session = _compute_session()
    payload = _payload(session)
    key = hashlib.sha256(payload).hexdigest()
    monkeypatch.setenv(tg.VARIABLE, str(tmp_path))
    _as_macos(monkeypatch)
    with pytest.raises(ValueError, match=key):
        session.compute_tempo_tables()
    assert (tmp_path / f'{key}.in').read_bytes() == payload
    words = bytearray(_words())
    tg.write_entry(tmp_path, payload, bytes(words))
    words[0] ^= 1
    (tmp_path / f'{key}.f64').write_bytes(bytes(words))
    with pytest.raises(ValueError, match='sha256 mismatch'):
        session.compute_tempo_tables()
    tg.write_entry(tmp_path, payload, bytes(words[:-8]))
    with pytest.raises(ValueError, match='bytes'):
        session.compute_tempo_tables()


def test_the_macos_refusal_names_the_native_libm_opt_in():
    from woof.core import mac_native_libm
    assert mac_native_libm.VARIABLE in fi.tempo_compute_refusal('darwin')


def _native_tool(monkeypatch, words):
    """tempo_table_compute faked: the bytes the run fed it, and ``words`` as its stdout."""
    from woof.hex.mpasphys import resources_build
    fed = []

    class _Done:
        stdout = words

    def run(command, input=None, **kwargs):
        fed.append(input)
        return _Done()
    monkeypatch.setattr(resources_build, 'locate_decoders', lambda cache: {'tempo_table_compute': 'tool'})
    monkeypatch.setattr(subprocess, 'run', run)
    return fed


def test_the_native_libm_opt_in_computes_the_tables_on_this_host(monkeypatch):
    from woof.core import mac_native_libm
    from woof.hex.mpasphys.rrfs import tempo_glibc_tables as tg
    monkeypatch.delenv(tg.VARIABLE, raising=False)
    monkeypatch.setattr(mac_native_libm, 'active', lambda *a, **k: True)
    _as_macos(monkeypatch)
    session = _compute_session()
    words = _words()
    fed = _native_tool(monkeypatch, words)
    session.compute_tempo_tables()
    assert fed == [_payload(session)]
    served = b''.join(np.asarray(session.native.tables['module_mp_tempo_params.' + name], '<f8')
                      .tobytes(order='F') for name, _ in fi.FrameworkInitializationRRFS.TEMPO_COMPUTED_TABLES)
    assert served == words


def test_the_glibc_tables_win_over_the_native_libm_opt_in(monkeypatch, tmp_path):
    from woof.core import mac_native_libm
    from woof.hex.mpasphys.rrfs import tempo_glibc_tables as tg
    session = _compute_session()
    words = _words()
    tg.write_entry(tmp_path, _payload(session), words, glibc='test')
    monkeypatch.setenv(tg.VARIABLE, str(tmp_path))
    monkeypatch.setattr(mac_native_libm, 'active', lambda *a, **k: True)
    _as_macos(monkeypatch)
    fed = _native_tool(monkeypatch, bytes(len(words)))
    session.compute_tempo_tables()
    assert fed == []
    served = b''.join(np.asarray(session.native.tables['module_mp_tempo_params.' + name], '<f8')
                      .tobytes(order='F') for name, _ in fi.FrameworkInitializationRRFS.TEMPO_COMPUTED_TABLES)
    assert served == words
