"""Capture every camrad call of a ported-framework CAM forecast for the gfortran replay (test tooling).

Selected by WOOF_HEX_CAM_CAPTURE=DIR (cam_rad_resident_v842.CAPTURE); unset, nothing here runs.
The files use the gfortran witness capture's big-endian layout (cam_rad_oracle/witness.py), so
cam_rad_oracle/replay_native.py can run MPAS v8.4.2 module_ra_cam.F's camrad on the same words:

- cam-state.bin: the CAM module words before the first call (STATE_FIELDS order);
- cam-before.bin / cam-after.bin: per call, ``indirect`` then every camrad argument
  (ARGUMENT_FIELDS order), before and after the CUDA call;
- cam-state-after.bin: the module words after the latest call;
- calls.jsonl: per call, the slot, model time and the words the driver derived them from.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np

from . import cam_rad_v842 as cam

_BIG = {'float': '>f4', 'double': '>f8', 'int': '>i4', 'bool': '>i4'}


def _scalar_word(word, kind):
    word = np.asarray(word, dtype=np.uint64).reshape(1)
    if kind == 'double':
        return word.view(np.float64)[0]
    if kind == 'float':
        return word.astype(np.uint32).view(np.float32)[0]
    value = word.astype(np.uint32).view(np.int32)[0]
    return bool(value) if kind == 'bool' else int(value)


def _value(value, kind):
    if isinstance(value, cam.DeviceScalar):
        return _scalar_word(value.storage[value.offset:value.offset + 1].get(), kind)
    return value


def _write(stream, kind, rank, value):
    if rank:
        if value is None:   # an absent optional descriptor (witness.py write_optional_fortran)
            stream.write(struct.pack('>i', rank) + struct.pack('>ii', 1, 0) * rank)
            return
        stream.write(struct.pack('>i', rank))
        for lo, n in zip(value.lower, value.extent):
            stream.write(struct.pack('>ii', lo, lo + n - 1))
        flat = value.storage.get().reshape(-1)
        count = int(np.prod(value.extent))
        index = np.zeros(count, dtype=np.int64)
        # Fortran element order through the descriptor's own strides.
        step = 1
        for n, s in zip(value.extent, value.stride):
            index += (np.arange(count, dtype=np.int64) // step % n) * s
            step *= n
        words = flat[index]
        stream.write(np.asarray(words, dtype=_BIG[kind]).tobytes())
        return
    stream.write(np.asarray([int(value) if kind in ('int', 'bool') else value], dtype=_BIG[kind]).tobytes())


def write_state(path, state):
    metadata = state.metadata.get()
    with Path(path).open('wb') as stream:
        for name, kind, rank in cam.STATE_FIELDS:
            if rank:
                _write(stream, kind, rank, state.values[name])
            else:
                _write(stream, kind, 0, _scalar_word(metadata[cam.STATE_SCALARS[name][0]], kind))


def _record(path, state, arguments):
    indirect = _scalar_word(state.metadata[cam.STATE_SCALARS['indirect'][0]:][:1].get(), 'bool')
    with Path(path).open('ab') as stream:
        _write(stream, 'bool', 0, indirect)
        for name, kind, rank in cam.ARGUMENT_FIELDS:
            _write(stream, kind, rank, _value(arguments[name], kind))


def run_captured(call, frame, directory):
    """cam_rad_v842.run_driver with the camrad boundary captured on both sides."""
    import cupy as cp
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    longwave = call.slot == 'radiation_lw'
    suffix = 'lw' if longwave else 'sw'
    device = frame.state.device
    if not (directory / 'cam-state.bin').exists():
        write_state(directory / 'cam-state.bin', frame.state)
    stages = [cam.launch_stage('radiation_' + suffix + '_from_mpas', frame.from_mpas, device=device)]
    solar = cam.launch_stage('radconst', frame.solar, device=device)
    stages.append(solar)
    clock = cam.launch_stage('driver_clock', frame.clock, device=device)
    stages.append(clock)
    for result in stages:
        error = int(result.error.get()[0])
        if error:
            raise RuntimeError(f'MPAS CAM driver fatal source line {error}')
    arguments = dict(frame.camrad)
    arguments.update(dolw=longwave, dosw=not longwave, doabsems=bool(call.flags.cam_abs), n_cldadv=3,
                     declin=cam.stage_scalar(solar, 'radconst', 'declin'),
                     solcon=cam.stage_scalar(solar, 'radconst', 'solcon'),
                     xtime=cam.stage_scalar(clock, 'driver_clock', 'xtime_m'),
                     radt=cam.stage_scalar(clock, 'driver_clock', 'radt'))
    cp.cuda.get_current_stream().synchronize()
    _record(directory / 'cam-before.bin', frame.state, arguments)
    boundary = cam.launch_boundary(arguments, frame.state, utility_state=frame.utility_state,
                                   chunk=frame.chunk)
    error = int(boundary.error.get()[0])
    if error:
        raise RuntimeError(f'MPAS CAM fatal source line {error}')
    after = dict(arguments, doabsems=bool(int(boundary.metadata[boundary.doabsems_offset].get())))
    _record(directory / 'cam-after.bin', frame.state, after)
    write_state(directory / 'cam-state-after.bin', frame.state)
    copied = cam.launch_stage('radiation_' + suffix + '_to_mpas', frame.to_mpas, device=device)
    with (directory / 'calls.jsonl').open('a') as log:
        log.write(json.dumps(dict(slot=call.slot, itimestep=call.itimestep, time_seconds=call.time_seconds,
                                  cam_abs=bool(call.flags.cam_abs),
                                  dt_radt=float(_value(frame.clock['dt_radt'], 'float')),
                                  julian=float(_value(frame.solar['julian'], 'float')),
                                  xtime=float(_value(arguments['xtime'], 'float')),
                                  radt=float(_value(arguments['radt'], 'float')),
                                  declin=float(_value(arguments['declin'], 'float')),
                                  solcon=float(_value(arguments['solcon'], 'float')))) + '\n')
    return boundary, tuple(stages), copied, frame


def write_init(directory, sizes, inputs, outputs):
    """camradinit's pool inputs and outputs (init-inputs.bin, init-outputs.bin), Fortran order, big-endian.

    sizes: nc, nv, na, no, nm, ns and the nine aerosol indices (int32); inputs: lat, lon, pressure_base and
    the two initial aerosols time levels;
    outputs: pin, ozmixm, m_hybi, m_ps, aerosols level 1 and level 2 (float32), as camradinit leaves them.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        # Records append call by call: a reused directory would pair one run's state with another's calls.
        raise ValueError(f'CAM capture directory {directory} is not empty')
    with (directory / 'init-inputs.bin').open('wb') as stream:
        stream.write(np.asarray(sizes, dtype='>i4').tobytes())
        for value in inputs:
            stream.write(np.asarray(value, dtype=np.float32).ravel(order='F').astype('>f4').tobytes())
    with (directory / 'init-outputs.bin').open('wb') as stream:
        for value in outputs:
            stream.write(np.asarray(value, dtype=np.float32).ravel(order='F').astype('>f4').tobytes())
