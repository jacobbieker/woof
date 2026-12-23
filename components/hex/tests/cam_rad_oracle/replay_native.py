"""Replay a ported-framework CAM forecast's camrad calls through gfortran MPAS v8.4.2 and compare every word.

A forecast run with WOOF_HEX_CAM_CAPTURE=DIR (woof.hex.mpasphys.cam_rad_capture_v842) writes:
init-inputs.bin/init-outputs.bin (camradinit's pool words), cam-state.bin (the CUDA-initialized CAM
module words), cam-before.bin/cam-after.bin (every camrad argument around each CUDA call) and
cam-state-after.bin. This script:

1. builds the gfortran witness capture (capture.py: pinned MPAS v8.4.2 sources, unmodified) and,
   in the same build directory, cam_forecast_replay (generated here);
2. runs it: camradinit on the forecast's own mesh words (framework_stubs.F90 pools), then MPAS's
   camrad on each captured cam-before record in order, writing native cam-after.bin and module state;
3. compares, word for word: the module state after camradinit, camradinit's pool outputs, every
   camrad argument after every call, and the module state after the last call.

    replay_native.py --capture DIR --mpas-source MPAS-Model-v8.4.2 --tables TABLES --build-dir B --out RECEIPT

needs: gfortran (GFORTRAN), make, an MPAS-Model v8.4.2 tree and the five pinned CAM tables.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capture as native_capture  # noqa: E402
import translate as tr  # noqa: E402
from replay_cuda import read_value  # noqa: E402

FTYPE = {'int': 'integer', 'float': 'real', 'double': 'real(r8)', 'bool': 'logical'}


def _read_lines(name, v, allocatable, unit='u'):  # noqa: D401
    """Fortran reading the witness layout of one variable into ``name`` (rank, bounds, words)."""
    if not v.dims:
        return [f'read({unit}) {name}']
    rank = len(v.dims)
    out = [f'read({unit}) rank_', f'if(rank_/={rank}) error stop "rank {name}"',
           f'read({unit}) (lo(d),hi(d),d=1,{rank})']
    bounds = ','.join(f'lo({d}):hi({d})' for d in range(1, rank + 1))
    if allocatable:
        out += [f'if(allocated({name})) deallocate({name})', f'allocate({name}({bounds}))']
    else:
        out += [f'if(any(lo(1:{rank})/=lbound({name})) .or. any(hi(1:{rank})/=ubound({name}))) '
                f'error stop "bounds {name}"']
    out += [f'read({unit}) {name}']
    return out


def generate(build):
    """cam_forecast_replay.F90 for the pinned MPAS sources already copied into ``build``."""
    from woof.hex.mpasphys import cam_rad_v842 as cam
    _, _, mod, routines = tr.generate([build / 'module_ra_cam_support.F', build / 'module_ra_cam.F'])
    rad = routines['camrad']
    fields = [v for v in mod.values() if v.typ != 'char' and (not v.const or v.dims)]
    if [(v.name, v.typ, len(v.dims)) for v in fields] != [(n, k, r) for n, k, r in cam.STATE_FIELDS]:
        raise ValueError('cam_rad_v842.STATE_FIELDS differs from the pinned module declarations')
    if [(a, rad.variables[a].typ, len(rad.variables[a].dims)) for a in rad.args] != \
            [(n, k, r) for n, k, r in cam.ARGUMENT_FIELDS]:
        raise ValueError('cam_rad_v842.ARGUMENT_FIELDS differs from the pinned camrad interface')
    f = ['program cam_forecast_replay', '  use cam_capture', '  use mpas_kind_types', '  use mpas_pool_routines',
         '  use mpas_dmpar',
         '  use mpas_atmphys_camrad_init, only: camradinit', '  use module_ra_cam',
         '  use module_ra_cam_support', '  implicit none',
         '  type(mpas_pool_type) :: mesh, input, diag, phys, state', '  type(dm_info) :: info',
         '  integer, target :: nct, nvt, nat, not_, nmt, isul, isalt, idust, iocpho, ibcpho, iocphi, ibcphi, ibg, ivolc',
         '  integer :: nst, u, v, ios, rank_, d, lo(5), hi(5), records',
         '  real, allocatable, target :: lat(:), lon(:), pressure(:,:), pin(:), ozone(:,:,:), hybi(:,:), ps(:)',
         '  real, allocatable, target :: aerp(:,:,:), aern(:,:,:)']
    for a in rad.args:
        v = rad.variables[a]
        decl = FTYPE[v.typ]
        f.append(f'  {decl}' + (', allocatable' if v.dims else '') + f' :: a_{a}'
                 + ('(' + ','.join(':' * len(v.dims)) + ')' if v.dims else ''))
    f += ['  logical :: indirect_word',
          "  open(newunit=u,file='init-inputs.bin',form='unformatted',access='stream',status='old')",
          '  read(u) nct, nvt, nat, not_, nmt, nst, isul, isalt, idust, iocpho, ibcpho, iocphi, ibcphi, ibg, ivolc',
          '  allocate(lat(nct), lon(nct), pressure(nvt,nct), pin(not_), ozone(nmt,not_,nct), hybi(nat,nct), ps(nct))',
          '  allocate(aerp(nst,nat,nct), aern(nst,nat,nct))',
          '  read(u) lat, lon, pressure', '  close(u)',
          '  pin=0.; ozone=0.; hybi=0.; ps=0.; aerp=0.; aern=0.',
          '  mesh%nc=>nct; mesh%nv=>nvt; mesh%na=>nat; mesh%no=>not_; mesh%nm=>nmt',
          '  mesh%lat=>lat; mesh%lon=>lon; input%pin=>pin; input%ozone=>ozone',
          '  diag%pressure=>pressure; phys%hybi=>hybi; phys%ps=>ps',
          '  state%sul=>isul; state%salt=>isalt; state%dust=>idust; state%ocpho=>iocpho; state%bcpho=>ibcpho',
          '  state%ocphi=>iocphi; state%bcphi=>ibcphi; state%bg=>ibg; state%volc=>ivolc',
          '  state%aerp=>aerp; state%aern=>aern',
          '  call camradinit(info,mesh,input,diag,phys,state,1)',
          '  call capture_state()',
          "  open(newunit=v,file='init-outputs.bin',form='unformatted',access='stream',status='replace')",
          '  write(v) pin, ozone, hybi, ps, aerp, aern', '  close(v)',
          "  open(newunit=u,file='cam-before.bin',form='unformatted',access='stream',status='old')",
          '  records=0', '  do', '    read(u,iostat=ios) indirect_word', '    if(ios/=0) exit']
    for a in rad.args:
        f += ['    ' + line for line in _read_lines('a_' + a, rad.variables[a], True)]
    args = ','.join(f'{a}=a_{a}' for a in rad.args)
    f += ['    indirect=indirect_word', f'    call camrad({args})', f'    call capture_camrad(.false.,{args})', '    records=records+1', '  enddo',
          '  close(u)', '  call capture_state(.true.)', "  print '(a,i0)', 'CAM_REPLAY_RECORDS=', records",
          'end program cam_forecast_replay']
    (build / 'cam_forecast_replay.F90').write_text('\n'.join(f) + '\n')
    make = (build / 'Makefile').read_text().split('\ncam_forecast_replay:')[0].rstrip('\n') + '\n'
    link = next(line for line in make.splitlines() if line.startswith('cam_columns_capture: '))
    objects = [o for o in link.split(': ', 1)[1].split() if o != 'run_columns_capture.o']
    make += ('\ncam_forecast_replay: ' + ' '.join(objects) + ' cam_forecast_replay.o\n\t$(FC) $(FFLAGS) -o $@ $^\n'
             'cam_forecast_replay.o: cam_forecast_replay.F90 cam_capture.o\n\t$(FC) $(FFLAGS) -c $< -o $@\n')
    (build / 'Makefile').write_text(make)


def _records(path, fields, leading):
    """Every record of a witness stream: ``leading`` scalar fields, then ``fields``."""
    out = []
    size = Path(path).stat().st_size
    with Path(path).open('rb') as stream:
        while stream.tell() < size:
            out.append([read_value(stream, f) for f in leading + fields])
    return out


def _words(value, typ):
    if value is None:
        return np.zeros(0, np.uint32)
    if isinstance(value, tuple):
        value = value[0]
    a = np.atleast_1d(np.asarray(value, dtype={'float': np.float32, 'double': np.float64, 'int': np.int32,
                                               'bool': np.int32}[typ]))
    return a.view(np.uint64 if a.dtype.itemsize == 8 else np.uint32)


def compare(capture, replay):
    """Word comparison of the CUDA capture against the gfortran replay."""
    from woof.hex.mpasphys import cam_rad_v842 as cam
    state = [dict(name=n, typ=k, dims=[':'] * r) for n, k, r in cam.STATE_FIELDS]
    arguments = [dict(name=n, typ=k, dims=[':'] * r, optional=n in cam.OPTIONAL_ARGUMENTS)
                 for n, k, r in cam.ARGUMENT_FIELDS]
    leading = [dict(name='indirect', typ='bool', dims=[])]
    receipt = dict(groups={})

    def tally(group, pairs):
        words = differing = 0
        first = []
        for name, typ, ours, theirs in pairs:
            a, b = _words(ours, typ), _words(theirs, typ)
            if a.shape != b.shape:
                differing += max(a.size, b.size)
                first.append(dict(field=name, shape=[a.size, b.size]))
                continue
            words += a.size
            bad = np.flatnonzero(a != b)
            differing += bad.size
            if bad.size and len(first) < 20:
                first.append(dict(field=name, element=int(bad[0]), count=int(bad.size)))
        receipt['groups'][group] = dict(words=words, differing_words=differing, first=first)

    for name, ours, theirs in (('camradinit_state', 'cam-state.bin', 'cam-state.bin'),
                               ('state_after_last_call', 'cam-state-after.bin', 'cam-state-after.bin')):
        a = _records(Path(capture) / ours, state, [])[0]
        b = _records(Path(replay) / theirs, state, [])[0]
        tally(name, [(f['name'], f['typ'], x, y) for f, x, y in zip(state, a, b)])
    ours = np.fromfile(Path(capture) / 'init-outputs.bin', dtype='>f4')
    theirs = np.fromfile(Path(replay) / 'init-outputs.bin', dtype='>f4')
    tally('camradinit_pools', [('pin,ozmixm,m_hybi,m_ps,aerosols(1:2)', 'float', ours.astype(np.float32),
                                theirs.astype(np.float32))])
    a = _records(Path(capture) / 'cam-after.bin', arguments, leading)
    b = _records(Path(replay) / 'cam-after.bin', arguments, leading)
    receipt['calls'] = [len(a), len(b)]
    pairs, unwritten = [], []
    dosw = [i for i, f in enumerate(leading + arguments) if f['name'] == 'dosw'][0]
    for index, (x, y) in enumerate(zip(a, b)):
        for f, p, q in zip(leading + arguments, x, y):
            # MPAS camrad copies taucldc/taucldi from tauxcl/tauxci, which only its shortwave branch assigns
            # (module_ra_cam.F camrad): in a longwave call they are the words an uninitialized native allocation
            # held, which no pool receives (radiation_lw_to_MPAS). Counted on their own, never excluded silently.
            target = unwritten if f['name'] in ('taucldc', 'taucldi') and not x[dosw] else pairs
            target.append((f'{index}:{f["name"]}', f['typ'], p, q))
    tally('camrad_after_every_call', pairs)
    tally('native_unwritten_lw_taucld', unwritten)
    unwritten_group = receipt['groups'].pop('native_unwritten_lw_taucld')
    receipt['native_unwritten_lw_taucld'] = unwritten_group
    receipt['differing_words'] = sum(g['differing_words'] for g in receipt['groups'].values())
    receipt['words'] = sum(g['words'] for g in receipt['groups'].values())
    receipt['result'] = 'BITWISE' if receipt['differing_words'] == 0 and len(a) == len(b) and a else 'DIFFERS'
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--mpas-source', type=Path, required=True)
    p.add_argument('--tables', type=Path, required=True)
    p.add_argument('--build-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gfortran', default=os.environ.get('GFORTRAN', 'gfortran'))
    a = p.parse_args()
    build = a.build_dir.resolve()
    if not (build / 'cam_capture.F90').exists():
        native_capture.build(a.mpas_source, a.tables, build, gfortran=a.gfortran)
    generate(build)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    subprocess.run(['make', '-s', 'cam_forecast_replay'], cwd=build, check=True, env=env)
    run = build / 'replay'
    run.mkdir(exist_ok=True)
    for name in ('cam-after.bin', 'cam-state.bin', 'cam-state-after.bin', 'init-outputs.bin'):
        (run / name).unlink(missing_ok=True)
    for name in ('init-inputs.bin', 'cam-before.bin'):
        link = run / name
        link.unlink(missing_ok=True)
        link.symlink_to((a.capture / name).resolve())
    for mpas, _ in native_capture.TABLES:
        link = run / mpas
        link.unlink(missing_ok=True)
        link.symlink_to((build / mpas).resolve())
    done = subprocess.run([str(build / 'cam_forecast_replay')], cwd=run, check=True, env=env,
                          capture_output=True, text=True)
    receipt = compare(a.capture, run)
    receipt.update(scope='every camrad call of a ported-framework CUDA CAM forecast, replayed through gfortran '
                         'MPAS v8.4.2 module_ra_cam.F on the same words; camradinit on the same mesh words',
                   replay_stdout=done.stdout.strip().splitlines()[-1:],
                   capture_files={n: hashlib.sha256((a.capture / n).read_bytes()).hexdigest()
                                  for n in sorted(os.listdir(a.capture)) if n.endswith('.bin')},
                   compiler=subprocess.run([a.gfortran, '--version'], capture_output=True,
                                           text=True).stdout.splitlines()[0],
                   fflags=native_capture.FFLAGS)
    a.out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(f"CAM forecast replay: {receipt['result']} calls={receipt['calls']} words={receipt['words']} "
          f"differing={receipt['differing_words']}")
    return 0 if receipt['result'] == 'BITWISE' else 1


if __name__ == '__main__':
    raise SystemExit(main())
