"""GFDL Eta radiation (ra_lw/sw_physics = 99) on columns of up to 1,024 layers.

Stock WRF has no 81-layer ceiling for this scheme: ``module_ra_gfdleta.F``
sizes its model-level arrays from ``kte``/``kme`` and its ``NL=81`` is the
ozone climatology's fixed pressure grid.  WOOF's transcription fixes the
per-column storage; the shipped units are generated at 81 and the deep tier
regenerates the identical lowering at 256 and 1,024 (woof.core.gfdleta_levels,
tools/gfdleta_wrf461_oracle/build_tier.py).  Claims:

1. The ladder, the contract bound, the registry and the tiers' layouts
   agree; the climatology stays on its 81 levels in every layout (no GPU).
2. Preflight prices the column workspace and the modules of the tier a grid
   runs at (no GPU).
3. Forcing a deep tier onto the WRF fixtures of 12 to 60 layers reproduces
   every initialization word of the shipped units and every ETARA output
   word of WRF.
4. Columns of 256 and 1,024 layers, and thin-layer columns of 95 and 1,024
   (80 of every 95 layers in the lowest 1.5 km), against byte-unmodified WRF
   4.6.1 at that depth (run_column_seed.F90; fixtures oracle-*.npz): in strict numerics
   (GPUWM_WRF_EXACT=1, run in a child process so the referee glibc binding
   is the fixture's) every CO2/ozone/table word of the initialization and
   every LW/SW output word is WRF's.  The default numerics stay finite and
   within a small relative distance of the same words.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures/gfdleta/column"
SHIPPED = 81
DEEP = (256, 1024)  # the deep tiers; the last is the ceiling
MAX = DEEP[-1]
# Fixture stem -> (layers, tier).
ORACLES = {'256': (256, 256), '1024': (1024, 1024), '95-thin': (95, 256), '1024-thin': (1024, 1024)}
NCOL = 8
gpu = pytest.mark.skipif(os.environ.get("GPUWM_NO_LOCAL_GPU") == "1", reason="CPU-only check")

# ETARA output names in run_column_seed's fields.csv -> column ABI field.
OUTPUTS = {'RTHRATEN': 'THRATEN', 'RTHRATENLW': 'THRATENLW', 'RTHRATENSW': 'THRATENSW',
           'CLDFRA': 'CLDFRA', 'GLW': 'GLW', 'GSW': 'GSW', 'SWDOWN': 'RSWIN',
           'SWDOWNC': 'RSWINC', 'RLWTOA': 'RLWTOA', 'RSWTOA': 'RSWTOA', 'CFRACL': 'CFRACL',
           'CFRACM': 'CFRACM', 'CFRACH': 'CFRACH', 'CZMEAN': 'CZMEAN', 'ACFRST': 'ACFRST',
           'ACFRCV': 'ACFRCV', 'HTOPR': 'HTOPR', 'HBOTR': 'HBOTR', 'CUPPT': 'CUPPT'}


def _shape_count(shape):
    return int(np.prod([int(v) for v in shape.split(',')])) if shape else 1


# --------------------------------------------------------------------------- CPU

@pytest.mark.parametrize("tier", DEEP)
def test_the_ladder_contract_registry_and_layouts_agree(tier):
    from woof.core import gfdleta_levels as lv
    from woof.physics_vertical_contract import GFDLETA_VERTICAL_LEVEL_BOUNDS

    assert [lv.maxl_tier(n) for n in (1, 60, 81, 82, 256, 257, 1024)] == [81, 81, 81, 256, 256, 1024, 1024]
    for bad in (0, 1025):
        with pytest.raises(ValueError):
            lv.maxl_tier(bad)
    assert GFDLETA_VERTICAL_LEVEL_BOUNDS == lv.VERTICAL_LEVEL_BOUNDS == (1, MAX)
    registry = json.loads((ROOT / "woof/physics_registry_v2.json").read_text())
    warning = " ".join(registry["components"]["radiation"]["options"]["wrf-gfdleta"]["warnings"])
    assert "tables allow at most 81" not in warning and "1,024-layer storage tier" in warning
    shipped, deep = lv.column_layout(SHIPPED), lv.column_layout(tier)
    assert [f['name'] for f in shipped['fields']] == [f['name'] for f in deep['fields']]
    for a, b in zip(shipped['fields'], deep['fields']):
        assert (a['count'], b['count']) in ((1, 1), (SHIPPED + 1, tier + 1)), a['name']
    for name, (kind, shape) in shipped['tables'].items():
        other = deep['tables'][name][1]
        if shape == f'{SHIPPED + 1},{SHIPPED + 1}':
            assert other == f'{tier + 1},{tier + 1}', name
        elif shape == str(SHIPPED + 1):
            assert other == str(tier + 1), name
        elif shape == str(SHIPPED) and name != 'PRGFDL':
            assert other == str(tier), name
        else:  # The ozone climatology (XDUO3N..., PRGFDL) and fixed tables.
            assert other == shape, name
    for maxl, layout in ((SHIPPED, shipped), (tier, deep)):
        words = sum(_shape_count(s) for _, s in layout['tables'].values())
        assert lv.init_layout(maxl)['table_bytes'] == 4 * words
    assert lv.init_layout(tier)['state_bytes'] == lv.init_layout(SHIPPED)['state_bytes']


@pytest.mark.parametrize("tier", DEEP)
def test_the_deep_co2_launch_unit_is_the_counted_storage_substitution(tier, monkeypatch):
    module = _build_tier(tier, monkeypatch)
    kernels = ROOT / "woof/core/kernels"
    assert module.co2_launch_unit((kernels / "gfdleta_co2_init.cu").read_text()) == \
        (kernels / f"gfdleta_co2_init_l{tier}.cu").read_text()


@pytest.mark.parametrize("nz,maxl", [(60, 81), (81, 81), (82, 256), (256, 256), (257, 1024), (1024, 1024)])
def test_preflight_prices_the_tier_the_grid_runs_at(nz, maxl):
    from woof.config import RunConfig
    from woof.core import gfdleta_levels as lv
    from woof.core import preflight

    cfg = RunConfig(nx=40, ny=50, nz=nz, dx=1000.0, dy=1000.0, ztop=30000.0,
                    dt=1.0, run_seconds=10.0, ra_physics=0, ra_lw_physics=99,
                    ra_sw_physics=99)
    shapes = preflight.gfdleta_column_shapes(cfg)
    assert preflight.physics_array_shapes(cfg)['radiation/gfdleta_tables'] == \
        (lv.init_layout(maxl)['table_bytes'] // 4,)
    layout = lv.column_layout(maxl)
    ncol = 40 * 50
    assert shapes['gfdleta/packed'][0] == (ncol, layout['float_count'] + layout['int_count'])
    assert shapes['gfdleta/column_work'][0] == (lv.column_slots(ncol, 3125, maxl), layout['scratch_bytes'])
    modules = preflight._radiation_kernel_modules(cfg, 1)
    mine = {lv.column_module(maxl), lv.co2_init_module(maxl)}
    every = {f(m) for m in lv.TIERS for f in (lv.column_module, lv.co2_init_module)}
    assert modules & every == mine


def test_the_config_admits_1024_layers_and_refuses_1025():
    from woof.config import ConfigurationRefused, RunConfig, validate_run_config

    def cfg(nz):
        return RunConfig(nx=8, ny=8, nz=nz, dx=1000.0, dy=1000.0,
                         ztop=30000.0, dt=1.0, run_seconds=10.0,
                         ra_physics=0, ra_lw_physics=99, ra_sw_physics=99)

    validate_run_config(cfg(MAX))
    with pytest.raises(ConfigurationRefused, match="GFDL Eta radiation requires 1 to 1024"):
        validate_run_config(cfg(MAX + 1))


@pytest.mark.parametrize("tier,slots", [(256, 563), (1024, 50)])
def test_the_slot_count_is_the_run_chunks_scratch_budget_at_every_tier(tier, slots):
    from woof.core import gfdleta_levels as lv
    shipped, deep = (lv.column_layout(m)['scratch_bytes'] for m in (SHIPPED, tier))
    assert lv.column_slots(10**6, 3125, SHIPPED) == 3125
    assert lv.column_slots(10**6, 3125, tier) == 3125 * shipped // deep == slots
    assert lv.column_slots(10**6, 3125, tier) * deep <= 3125 * shipped
    for maxl in (SHIPPED, tier):
        assert lv.column_slots(10, 3125, maxl) == 10
        assert lv.column_slots(10**6, 1, maxl) == 1
    assert lv.column_slots(10**6, 7, SHIPPED) == 7
    with pytest.raises(ValueError):
        lv.column_slots(10, 3125, 128)


def test_more_than_1024_layers_is_a_named_refusal():
    from woof.config import ConfigurationRefused
    from woof.core import gfdleta_levels as lv
    with pytest.raises(ConfigurationRefused, match="at most 1024 layers.*has 1025"):
        lv.maxl_tier(MAX + 1)


def _build_tier(maxl, monkeypatch):
    import importlib.util
    monkeypatch.setenv('GFDLETA_MAXL', str(maxl))
    spec = importlib.util.spec_from_file_location(
        f"gfdleta_build_tier_{maxl}", ROOT / "tools/gfdleta_wrf461_oracle/build_tier.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("maxl", [SHIPPED, *DEEP])
def test_the_init_layout_is_the_struct_sizes_of_the_generated_header(maxl, monkeypatch):
    """struct_bytes counts every dimension, alignment and tail padding; the
    device sizeof check is test_the_layouts_are_the_compiled_struct_sizes."""
    from woof.core import gfdleta_levels as lv
    module = _build_tier(maxl, monkeypatch)
    text = (ROOT / f"woof/core/kernels/gfdleta_co2_init{lv.suffix(maxl)}.cuh").read_text()
    assert {'table_bytes': module.struct_bytes(text, 'GDTable'),
            'scratch_bytes': module.struct_bytes(text, 'GDScratch'),
            'state_bytes': module.struct_bytes(text, 'GDInitState')} == lv.init_layout(maxl)
    probe = 'typedef struct { doublereal a; integer b[3][5]; real c; } P;'
    assert module.struct_bytes(probe, 'P') == 8 + 4 * 15 + 4 + 0  # 72, a multiple of 8
    assert module.struct_bytes('typedef struct { doublereal a; real c; } P;', 'P') == 16


# --------------------------------------------------------------------------- GPU helpers

def _tier_table_words(tables, n):
    """Initialized words of every table, Fortran order, trimmed to n layers."""
    import cupy as cp
    words = cp.asnumpy(tables.words)
    maxl = tables.maxl
    out = {}
    for name, (kind, shape) in tables.tier.layout['tables'].items():
        off, count = tables.tier.offsets[name]
        v = words[off:off + count]
        if shape == f'{maxl + 1},{maxl + 1}':
            v = v.reshape(maxl + 1, maxl + 1)[:n + 1, :n + 1].reshape(-1)
        elif shape == str(maxl + 1):
            v = v[:n + 1]
        elif shape == str(maxl) and name != 'PRGFDL':
            v = v[:n]
        if kind == 'INTEGER':
            v = v.view(np.int32).astype(np.float32).view(np.uint32)
        out[name] = v
    return out


def _deep_from_shipped(fixture, tier):
    """A shipped-ABI column fixture repacked into a deep tier's ABI."""
    from woof.core import gfdleta_levels as lv
    a, b = lv.column_layout(SHIPPED), lv.column_layout(tier)
    fa = fixture['floats'].view(np.uint32).reshape(NCOL, -1)
    ia = fixture['integers'].reshape(NCOL, -1)
    f = np.zeros((NCOL, b['float_count']), np.uint32)
    ints = np.zeros((NCOL, b['int_count']), np.int32)
    for x, y in zip(a['fields'], b['fields']):
        src, dst = (fa, f) if x['kind'] == 'real' else (ia, ints)
        dst[:, y['offset']:y['offset'] + x['count']] = src[:, x['offset']:x['offset'] + x['count']]
    from woof.core.gfdleta import _table_offsets
    oa, _ = _table_offsets(a)
    ob, total = _table_offsets(b)
    table = np.zeros(total, np.uint32)
    for name, (kind, shape) in a['tables'].items():
        (sa, ca), (sb, cb) = oa[name], ob[name]
        v = fixture['table'][sa:sa + ca]
        if shape == f'{SHIPPED + 1},{SHIPPED + 1}':
            t = table[sb:sb + cb].reshape(tier + 1, tier + 1)
            t[:SHIPPED + 1, :SHIPPED + 1] = v.reshape(SHIPPED + 1, SHIPPED + 1)
        else:
            table[sb:sb + ca] = v
    return f.view(np.float32), ints, table


def _run_columns(module, table, floats, ints, scratch_bytes):
    import cupy as cp
    from woof.core.kernels import get_kernel
    f = cp.asarray(floats)
    i = cp.asarray(ints)
    work = cp.empty((NCOL, scratch_bytes), cp.uint8)
    get_kernel(module, 'gd_radiation_columns')((1,), (32,), (cp.asarray(table), f, i, work, np.int32(NCOL)))
    return cp.asnumpy(f).view(np.uint32)


# --------------------------------------------------------------------------- GPU: ABI

_SIZEOF_PROBE = '''
extern "C" __global__ void woof_gfdleta_sizeof(unsigned long long *o) {
 o[0] = sizeof(GDTable); o[1] = sizeof(GDScratch); o[2] = WOOF_STATE_SIZE; }
'''


@gpu
@pytest.mark.parametrize("maxl", [SHIPPED, *DEEP])
def test_the_layouts_are_the_compiled_struct_sizes(maxl):
    """Host buffers are sized from the layout JSONs and the kernels index
    them by sizeof; the two agree exactly on this backend at both tiers."""
    import cupy as cp
    from woof.core import gfdleta_levels as lv
    from woof.core import kernels
    init, column = lv.init_layout(maxl), lv.column_layout(maxl)
    expected = {
        lv.co2_init_module(maxl): (init['table_bytes'], init['scratch_bytes'], init['state_bytes'],
                                   'sizeof(GDInitState)'),
        lv.column_module(maxl): (init['table_bytes'], column['scratch_bytes'], 0, '0'),
    }
    for module, (table, scratch, state, state_size) in expected.items():
        source = (kernels.module_source(module)
                  + _SIZEOF_PROBE.replace('WOOF_STATE_SIZE', state_size))
        unit = cp.RawModule(code=source, options=tuple(kernels.module_options(module)))
        out = cp.zeros(3, dtype=cp.uint64)
        unit.get_function('woof_gfdleta_sizeof')((1,), (1,), (out,))
        got = [int(v) for v in cp.asnumpy(out)]
        if module == lv.column_module(maxl):
            # assemble_column.py rounds the column slot up to 8 bytes; the
            # kernel strides by sizeof, so each slot is 4 bytes roomier.
            got[1] = (got[1] + 7) // 8 * 8
        assert got == [table, scratch, state], module


@gpu
def test_a_reused_adapter_refuses_another_layer_count():
    from types import SimpleNamespace
    from woof.core.gfdleta import GFDLEtaRadiation, _tier
    radiation = GFDLEtaRadiation(datetime(2001, 3, 21, 12), np.zeros((2, 2)), np.zeros((2, 2)))
    radiation.tables = SimpleNamespace(n=60, tier=_tier(SHIPPED))
    with pytest.raises(ValueError, match="built for 60 layers; this grid has 70"):
        radiation(atmosphere={'temperature': np.zeros((70, 2, 2), np.float32)},
                  fields={}, state=None, cfg=None)


# --------------------------------------------------------------------------- GPU: identity

@gpu
@pytest.mark.parametrize("n", [12, 60])
@pytest.mark.parametrize("co2tf", [0, 1])
@pytest.mark.parametrize("tier", DEEP)
def test_the_deep_tier_reproduces_every_initialization_word(n, co2tf, tier):
    import cupy as cp
    from woof.core.gfdleta import GFDLTables
    with np.load(FIX / f'init-{n}.npz') as z:
        args = (cp.asarray(z['sigma_full'][:n + 1]), cp.asarray(z['sigma_half'][:n]), 1000.)
        kw = dict(co2tf=co2tf, transmission=z['transmission'], start_time=datetime(2001, 3, 21, 12))
        shipped = GFDLTables(*args, **kw)
        deep = GFDLTables(*args, maxl=tier, **kw)
    assert (shipped.maxl, deep.maxl) == (SHIPPED, tier)
    a, b = _tier_table_words(shipped, n), _tier_table_words(deep, n)
    assert a.keys() == b.keys()
    bad = {k: int(np.count_nonzero(a[k] != b[k])) for k in a if not np.array_equal(a[k], b[k])}
    assert not bad, bad
    assert cp.asnumpy(shipped.solar_distance).tobytes() == cp.asnumpy(deep.solar_distance).tobytes()


@gpu
@pytest.mark.parametrize("n", [12, 24, 42, 60])
@pytest.mark.parametrize("tier", DEEP)
def test_the_deep_tier_reproduces_every_wrf_column_word(n, tier):
    """Every real word the deep unit writes equals the shipped unit's on this
    backend and numerics; in the WRF-exact build both are also WRF's words."""
    from woof.core import gfdleta_levels as lv
    from woof.core import kernels
    a, b = lv.column_layout(SHIPPED), lv.column_layout(tier)
    with np.load(FIX / f'columns-{n}.npz') as z:
        fixture = {k: z[k] for k in z.files}
    floats, ints, table = _deep_from_shipped(fixture, tier)
    got = _run_columns(lv.column_module(tier), table, floats, ints, b['scratch_bytes'])
    ref = _run_columns('gfdleta_column', fixture['table'],
                       fixture['floats'].view(np.float32).reshape(NCOL, -1),
                       fixture['integers'].reshape(NCOL, -1), a['scratch_bytes'])
    # Map each shipped-ABI real word to the same field and level in the deep ABI.
    deep_index = np.full(a['float_count'], -1, np.int64)
    for x, y in zip(a['fields'], b['fields']):
        if x['kind'] == 'real':
            deep_index[x['offset']:x['offset'] + x['count']] = y['offset'] + np.arange(x['count'])
    real = np.flatnonzero(deep_index >= 0)
    differ = np.argwhere(got[:, deep_index[real]] != ref[:, real])
    assert not len(differ), [(int(c) + 1, int(real[k]), f'{got[c, deep_index[real[k]]]:08X}',
                              f'{ref[c, real[k]]:08X}') for c, k in differ[:12]]
    if "-DGPUWM_GFDLETA_STRICT=1" in kernels.module_options(lv.column_module(tier)):
        words = got[fixture['columns'], deep_index[fixture['indices']]]
        bad = np.flatnonzero(words != fixture['reference'])
        assert not len(bad), [(str(fixture['fields'][k]), int(fixture['columns'][k]) + 1,
                               f'{words[k]:08X}', f'{fixture["reference"][k]:08X}') for k in bad[:12]]


# --------------------------------------------------------------------------- GPU: against WRF at depth

def _oracle_run(path):
    """Initialize from sigma and run the oracle's eight columns."""
    import cupy as cp
    from woof.core import gfdleta_levels as lv
    from woof.core.gfdleta import GFDLTables
    with np.load(path) as z:
        fx = {k: z[k] for k in z.files}
    n = int(fx['n'])
    tables = GFDLTables(cp.asarray(fx['sigma_full'].view(np.float32)),
                        cp.asarray(fx['sigma_half'].view(np.float32)), 1000., co2tf=1,
                        start_time=datetime(2001, 3, 21, 12))
    layout = tables.tier.layout
    fields = {x['name'].upper(): x for x in layout['fields']}
    f = np.zeros((NCOL, layout['float_count']), np.uint32)
    ints = np.zeros((NCOL, layout['int_count']), np.int32)
    names = fx['input_names']
    for field, column, idx, bits in zip(fx['input_field'], fx['input_column'],
                                        fx['input_index'], fx['input_bits']):
        d = fields[str(names[field])]
        target = f if d['kind'] == 'real' else ints.view(np.uint32)
        target[column - 1, d['offset'] + max(0, int(idx) - 1)] = bits
    got = _run_columns(tables.tier.column_module, tables.words, f.view(np.float32), ints,
                       layout['scratch_bytes'])
    table_words = _tier_table_words(tables, n)
    outputs = []
    onames = fx['output_names']
    for field, column, level, bits in zip(fx['output_field'], fx['output_column'],
                                          fx['output_level'], fx['output_bits']):
        name = str(onames[field])
        d = fields[OUTPUTS[name]]
        outputs.append((name, int(column), int(level),
                        int(got[column - 1, d['offset'] + max(0, int(level) - 1)]), int(bits)))
    digests = {}
    for name, size, want in zip(fx['table_names'], fx['table_sizes'], fx['table_sha256']):
        name = str(name)
        if name not in table_words:  # init-only state (PA) and copies the column never reads
            continue
        v = table_words[name]
        digests[name] = (int(size), len(v), str(want),
                         hashlib.sha256(np.asarray(v, '<u4').tobytes()).hexdigest())
    return n, tables.maxl, outputs, digests


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
from test_gfdleta_256_levels import _oracle_run
n, maxl, outputs, digests = _oracle_run(sys.argv[1])
print('RESULT' + json.dumps({'n': n, 'maxl': maxl, 'outputs': outputs, 'digests': digests}))
"""


@gpu
@pytest.mark.parametrize("stem", ORACLES)
def test_a_deep_or_thin_column_is_stock_wrf_word_for_word_in_strict_numerics(stem):
    layers, tier = ORACLES[stem]
    path = FIX / f'oracle-{stem}.npz'
    with np.load(path) as z:
        glibc = str(z['referee_glibc'])
    env = dict(os.environ, GPUWM_WRF_EXACT='1', GPUWM_NUMERICS='strict', GPUWM_WRF_GLIBC=glibc)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    proc = subprocess.run([sys.executable, '-c', _CHILD, str(path), str(ROOT / 'tests')],
                          env=env, capture_output=True, text=True, timeout=3600)
    line = [x for x in proc.stdout.splitlines() if x.startswith('RESULT')]
    assert proc.returncode == 0 and line, proc.stderr[-4000:]
    result = json.loads(line[0][len('RESULT'):])
    assert (result['n'], result['maxl']) == (layers, tier)
    bad_tables = {k: v for k, v in result['digests'].items() if v[0] != v[1] or v[2] != v[3]}
    assert not bad_tables, sorted(bad_tables)
    assert {'CO251', 'CDT58', 'C2DM51', 'STEMP', 'XDUO3N', 'PRGFDL', 'TABLE1'} <= result['digests'].keys()
    misses = [x for x in result['outputs'] if x[3] != x[4]]
    assert not misses, (len(misses), [(a, c, l, f'{g:08X}', f'{w:08X}') for a, c, l, g, w in misses[:12]])
    assert len(result['outputs']) == NCOL * (4 * layers + 15)


@gpu
@pytest.mark.parametrize("stem", ORACLES)
def test_a_deep_or_thin_column_in_the_running_numerics_is_finite_and_near_wrf(stem):
    n, maxl, outputs, _ = _oracle_run(FIX / f'oracle-{stem}.npz')
    assert (n, maxl) == ORACLES[stem]
    got = np.array([x[3] for x in outputs], np.uint32).view(np.float32)
    want = np.array([x[4] for x in outputs], np.uint32).view(np.float32)
    assert np.isfinite(got).all()
    scale = {}
    for (name, *_), w in zip(outputs, want):
        scale[name] = max(scale.get(name, 0.0), abs(float(w)))
    for (name, column, level, *_), g, w in zip(outputs, got, want):
        assert abs(float(g) - float(w)) <= 1e-3 * max(scale[name], 1e-30), (name, column, level, g, w)


@gpu
@pytest.mark.parametrize("module", ["gfdleta_column_l256", "gfdleta_co2_init_l256",
                                    "gfdleta_column_l1024", "gfdleta_co2_init_l1024"])
def test_the_deep_tier_has_no_larger_local_frame_than_priced(module):
    """CUDA only: the frame the driver reserves per resident thread."""
    import re
    from woof import backend
    from woof.core import kernels
    from woof.core import preflight as pf
    if backend.active() != "cuda":
        pytest.skip("local frames are a CUDA driver attribute")
    names = sorted(set(re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)',
                                  kernels.module_source(module))))
    unit = kernels.load_module(module)
    widest = max(kernels.kernel_local_size_bytes(unit.get_function(n)) for n in names)
    assert widest <= pf.KERNEL_MAX_LOCAL_SIZE_BYTES[module]
