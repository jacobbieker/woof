"""Build components/hex/tests/fixtures/native_cloudiness_v842 (the resident cloudiness slot against native v8.4.2).

  capture  ARGS...           run `woof hex forecast ARGS` in this process (GPU: under the card's queue) and save
                             every hex-cuda cloudiness slot call, inputs and outputs, to $C6_CAPTURE/callNNN.npz
  bins     RUNS BINS         write each RUNS/<scheme>/capture/callNNN.npz as the native deck's INPUT.bin
  compare  RUNS NATIVE       count differing words between each captured call and the deck's OUTPUT.bin
  fixture  RUNS NATIVE OUT   columns of the second and last call of each scheme, with the native words

The native deck is components/hex/tools/build_native_cloudiness_deck.sh (run in the wrf-oracle container).
"""
import glob
import json
import os
import sys

import numpy as np

SCHEMES = ('cld_incidence', 'cld_fraction', 'cld_fraction_thompson')
PROFILES = ('qv', 'qc', 'qi', 'qs', 't', 'pres', 'pres_hyd', 'rho')


def capture(argv):
    import woof.hex.mpasphys.radshared_v842 as rad
    out_dir = os.environ['C6_CAPTURE']
    os.makedirs(out_dir, exist_ok=True)
    orig = rad.cloudiness_slot
    count = [0]

    def slot(call):
        pools = call.pools
        cp = rad._cp()
        nc = int(pools['nCellsSolve'])
        # The fixture covers the plain slot: no convective cloud, WRF-Solar EPS or MYNN cloud merge.
        assert not pools.get('convective_cloud') and pools.get('wrfsolar_eps_session') is None
        assert not rad.icloud_bl_enabled(call.options)
        rec = {f'in_{n}': cp.asnumpy(pools['prepared'][n][:, :nc]) for n in PROFILES}
        rec['in_meshDensity'] = cp.asnumpy(pools['mesh']['meshDensity'][:nc])
        rec['in_xland'] = cp.asnumpy(pools['sfc_input']['xland'][:nc])
        rec['len_disp'] = np.float32(pools['config_len_disp'])
        rec['f_qc'] = np.bool_(pools['f_qc'])
        rec['f_qi'] = np.bool_(pools['f_qi'])
        rec['scheme'] = np.str_(call.scheme)
        rec['itimestep'] = np.int64(getattr(call, 'itimestep', -1))
        result = orig(call)
        rec['out_cldfrac'] = cp.asnumpy(pools['diag_physics']['cldfrac'][:, :nc])
        prepared = pools.get('radiation_prepared')
        for n in ('qvrad', 'qcrad', 'qirad', 'qsrad', 'cldfrac'):
            rec[f'out_rad_{n}'] = cp.asnumpy(prepared[n][:, :nc])
        for n in ('dx', 'xland'):
            rec[f'out_rad_{n}'] = cp.asnumpy(prepared[n][:nc])
        np.savez(f'{out_dir}/call{count[0]:03d}.npz', **rec)
        count[0] += 1
        return result

    rad.cloudiness_slot = slot
    from woof.hex.cli import main
    rc = main(argv)
    print('CAPTURED', count[0], 'cloudiness calls')
    return rc


def _native(path, nz, nc):
    """The deck's OUTPUT.bin: MPAS (k,i) arrays (level fastest) as [level, cell], then dx and xland."""
    raw = np.fromfile(path, '<f4')
    a = nz * nc
    if raw.size != 6 * a + 2 * nc:
        raise ValueError(f'{path}: {raw.size} words, expected {6 * a + 2 * nc}')
    out = {'cldfrac': raw[:a].reshape(nc, nz).T}
    for i, n in enumerate(('qvrad', 'qcrad', 'qirad', 'qsrad', 'cldfrac_p')):
        out[n] = raw[a * (i + 1):a * (i + 2)].reshape(nc, nz).T
    out['dx'], out['xland'] = raw[6 * a:6 * a + nc], raw[6 * a + nc:]
    return out


def _calls(runs):
    for path in sorted(glob.glob(f'{runs}/*/capture/call*.npz')):
        yield path.split('/')[-3], os.path.basename(path)[:-4], path


def bins(runs, dst):
    os.makedirs(dst, exist_ok=True)
    for run, name, path in _calls(runs):
        z = np.load(path)
        nz, nc = z['in_qv'].shape
        head = np.array([nc, nz, SCHEMES.index(str(z['scheme'])), int(z['f_qc']), int(z['f_qi'])], '<i4')
        with open(f'{dst}/{run}.{name}.in.bin', 'wb') as f:
            f.write(head.tobytes())
            f.write(np.float32(z['len_disp']).astype('<f4').tobytes())
            for p in PROFILES:   # [level, cell] -> MPAS (k,i) order, level fastest
                f.write(np.ascontiguousarray(z['in_' + p].T, '<f4').tobytes())
            f.write(np.ascontiguousarray(z['in_meshDensity'], '<f4').tobytes())
            f.write(np.ascontiguousarray(z['in_xland'], '<f4').tobytes())


def compare(runs, native_dir):
    total = {}
    for run, name, path in _calls(runs):
        z = np.load(path)
        nz, nc = z['in_qv'].shape
        native = _native(f'{native_dir}/{run}.{name}.out.bin', nz, nc)
        pairs = [('out_cldfrac', 'cldfrac'), ('out_rad_cldfrac', 'cldfrac_p'), ('out_rad_dx', 'dx'),
                 ('out_rad_xland', 'xland')] + [(f'out_rad_{n}', n) for n in ('qvrad', 'qcrad', 'qirad', 'qsrad')]
        row = {mine: int((np.ascontiguousarray(z[mine], np.float32).view('u4')
                          != np.ascontiguousarray(native[ref]).view('u4')).sum()) for mine, ref in pairs}
        words = sum(native[ref].size for _, ref in pairs)
        print(run, name, 'itimestep', int(z['itimestep']), 'words', words, 'differing', sum(row.values()))
        t = total.setdefault(run, [0, 0, 0])
        t[0] += 1; t[1] += words; t[2] += sum(row.values())
    print(json.dumps(total))
    return int(any(t[2] for t in total.values()))


def fixture(runs, native_dir, dst):
    os.makedirs(dst, exist_ok=True)
    for run in SCHEMES:
        calls = sorted(glob.glob(f'{runs}/{run}/capture/call*.npz'))
        out = {}
        for path in (calls[1], calls[-1]):
            name = os.path.basename(path)[:-4]
            z = np.load(path)
            nz, nc = z['in_qv'].shape
            native = _native(f'{native_dir}/{run}.{name}.out.bin', nz, nc)
            # Columns with the most partial cloud, cloud and Thompson condensate adjustment, plus land and random ones.
            partial = ((native['cldfrac'] > 0) & (native['cldfrac'] < 1)).sum(0)
            full = (native['cldfrac'] == 1).sum(0)
            adjusted = sum((native[n + 'rad'] != z['in_' + n]).sum(0) for n in ('qc', 'qi', 'qs'))
            top = list(np.argsort(-(partial * 4 + full + adjusted * 8), kind='stable')[:40])
            land = [i for i in np.flatnonzero(z['in_xland'] < 1.5) if i not in top][:8]
            rng = np.random.default_rng(20261222)
            rest = [i for i in rng.permutation(nc) if i not in top and i not in land][:16]
            cols = np.array(sorted(set(top + land + rest)))
            for p in PROFILES:
                out[f'{name}/in_{p}'] = z['in_' + p][:, cols]
            out[f'{name}/in_meshDensity'] = z['in_meshDensity'][cols]
            out[f'{name}/in_xland'] = z['in_xland'][cols]
            for k in ('len_disp', 'f_qc', 'f_qi', 'itimestep'):
                out[f'{name}/{k}'] = z[k]
            out[f'{name}/columns'] = cols.astype(np.int32)
            for n in ('cldfrac', 'qvrad', 'qcrad', 'qirad', 'qsrad', 'cldfrac_p'):
                out[f'{name}/native_{n}'] = native[n][:, cols]
            out[f'{name}/native_dx'] = native['dx'][cols]
            out[f'{name}/native_xland'] = native['xland'][cols]
        np.savez_compressed(f'{dst}/{run}.npz', **out)


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    sys.exit({'capture': capture, 'bins': bins, 'compare': compare, 'fixture': fixture}[command](*(
        [args] if command == 'capture' else args)) or 0)
