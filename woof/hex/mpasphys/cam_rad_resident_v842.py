"""CAM radiation (cam_lw / cam_sw) on the ported MPAS v8.4.2 framework, on CUDA.

The CAM numerics are cam_rad_v842's transcription of MPAS-A v8.4.2 module_ra_cam.F,
module_ra_cam_support.F and the CAM branches of mpas_atmphys_driver_radiation_lw/sw.F.
This module only binds them to the ported framework, which has no native MPAS library:

- ``initialize``: camradinit (mpas_atmphys_camrad_init.F:70-153) once, from physics_init,
  with the rw-mpas CAM table decoder's raw tables (cam_tables_v842). It writes the pools
  camradinit writes (atm_input pin/ozmixm, diag_physics m_hybi/m_ps, both state time levels
  of aerosols) and keeps the initialized CAM module words on the card for the whole run.
- ``bind_pools`` / ``radiation_slot``: the slot callback (mpas-physics-suites.v1.json
  cuda_entries). On the ported framework it builds the driver frame from the device pools;
  with a native MPAS library it hands over to cam_rad_v842's native-pool binding unchanged.

The CAM absorptivity/emissivity carriers (abstot_p, absnxt_p, emstot_p) live for the whole
run in MPAS (allocated once at xtime_s = 0, never deallocated: driver_radiation_lw.F:194-201),
so they are held here, not in the prepared work arrays the resident route gives back between
physics calls.  MPAS v8.4.2 never calls radiation_camlw_to_MPAS, so nothing writes them to the
restart pools, and a CAM run restarted from a checkpoint is refused (``RESTART_REFUSAL``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

import numpy as np

from . import cam_rad_v842 as cam

CAM_SCHEMES = {'radiation_lw': 'cam_lw', 'radiation_sw': 'cam_sw'}

#: Columns per camrad launch. Each column's call stack takes about 1.7 MB of arena at 55 levels
#: (cam_rad_v842.workspace_bytes), so 256 columns hold it near 440 MB beside the resident forecast;
#: the columns are independent, so the words do not depend on it.
CHUNK = 256

#: Persistent driver arrays (driver_radiation_lw.F:194-201; vars.F:770-803) and the rank-1
#: prepared globals the device pool views do not lay out (pin_p, m_hybi_p).
_OWNED = ('abstot_p', 'absnxt_p', 'emstot_p', 'pin_p', 'm_hybi_p')


def selected(config) -> bool:
    """Whether this run's active radiation slots select CAM."""
    return any(config.active(slot) and config.selectors.get(slot) == scheme
               for slot, scheme in CAM_SCHEMES.items())


#: Why a restarted CAM run is refused (ResidentCAM.initialize).
RESTART_REFUSAL = ('CAM radiation (cam_lw/cam_sw) on the GPU cannot restart: MPAS v8.4.2 keeps its absorptivities '
                   'and emissivities (abstot, absnxt, emstot) only in driver arrays and never writes them to the '
                   'restart pools (radiation_camlw_to_MPAS is not called), so a restarted run would have none; start '
                   'the run from its initial time')


def c_descriptor(array, lower=None):
    """A C-contiguous device array whose numpy shape is the Fortran shape (pool fields)."""
    if not array.flags.c_contiguous:
        raise ValueError('CAM pool binding requires a contiguous device array')
    shape = tuple(int(n) for n in array.shape)
    stride = tuple(math.prod(shape[d + 1:]) for d in range(len(shape)))
    return cam.DeviceArray(array, tuple(lower or (1,) * len(shape)), shape, stride)


def f_descriptor(array, lower=None):
    """A Fortran-contiguous device array (the arrays this module owns)."""
    if not array.flags.f_contiguous:
        raise ValueError('CAM owned arrays are Fortran ordered')
    shape = tuple(int(n) for n in array.shape)
    stride = tuple(math.prod(shape[:d]) for d in range(len(shape)))
    flat = array.reshape(-1, order='F') if array.ndim else array
    if array.ndim and hasattr(array.data, 'ptr') and flat.data.ptr != array.data.ptr:
        raise ValueError('CAM owned arrays must be bound in place')
    return cam.DeviceArray(flat, tuple(lower or (1,) * len(shape)), shape, stride)


def prepared_descriptor(provider, name):
    """A prepared i[,k],j[,n] global as the device pool views lay it out (k,i or n,k,i in C order)."""
    host, lower = provider.native.variable_storage(name)
    packed = provider.prepared(name)
    if not packed.flags.c_contiguous:
        raise ValueError(f'CAM prepared {name} is not contiguous')
    count = int(provider.session.layout.dimensions['nCellsSolve'])
    if host.shape[0] != count:
        raise ValueError(f'CAM prepared {name} spans {host.shape[0]} columns, not nCellsSolve={count}')
    if host.ndim == 2:     # (i, j)
        stride = (1, count)
    elif host.ndim == 3:   # (i, k, j)
        stride = (1, count, count * host.shape[1])
    else:                  # (i, k, j, n)
        stride = (1, count, count * host.shape[1], count * host.shape[1])
    return cam.DeviceArray(packed.reshape(-1), tuple(lower), tuple(host.shape), stride)


class ResidentCAM:
    """The CAM module state and persistent driver arrays of one ported-framework session."""

    def __init__(self, provider):
        self.provider, self.cp = provider, provider.cp
        self.state = None
        self.owned = {}
        self.message = None

    # mpas_atmphys_camrad_init.F:70-153 (camradinit), called from physics_init.F:425-450.
    def initialize(self, init):
        cp, native, d = self.cp, init.native, init.dimensions
        if init.configs['config_do_restart']:
            raise ValueError(RESTART_REFUSAL)
        nc, ns = int(d['nCells']), int(d['nCellsSolve'])
        if nc != ns:
            raise ValueError('CAM radiation on the GPU runs on one card without halo cells (nCells == nCellsSolve)')
        from .cam_tables_v842 import open_tables
        device = int(cp.cuda.Device().id)
        f32 = np.float32

        def device_array(values, dtype=np.float32):
            values = np.asfortranarray(np.asarray(values, dtype=dtype))
            return f_descriptor(cp.asarray(values, order='F'))

        constant = native.get_constant
        constants = dict(cp=constant('cp'), r_d=constant('R_d'), r_v=constant('R_v'), gravity=constant('gravity'),
                         ep_2=constant('ep_2'), stbolt=constant('stbolt'))
        index = {name: int(native._dimension_values['state', 'index_' + name])
                 for name in ('sul', 'sslt', 'dust1', 'ocpho', 'bcpho', 'ocphi', 'bcphi', 'bg', 'volc')}
        initial_aerosols = (native.get_field('state', 'aerosols', level=1),
                            native.get_field('state', 'aerosols', level=2))
        aerosol_levels = initial_aerosols[0].shape[1]
        aerosols = dict(naerlevels=aerosol_levels, ncells=nc, ncellssolve=ns, nvertlevels=int(d['nVertLevels']),
                        m_hybi=device_array(init.field('diag_physics', 'm_hybi')),
                        m_psp=device_array(init.field('diag_physics', 'm_ps')),
                        pressure_b=device_array(init.field('diag', 'pressure_base')),
                        aerosolcp=device_array(native.get_field('state', 'aerosols', level=1)),
                        aerosolcn=device_array(native.get_field('state', 'aerosols', level=2)),
                        idxsul_l=index['sul'], idxsslt_l=index['sslt'], idxdustfirst_l=index['dust1'],
                        idxocpho_l=index['ocpho'], idxcarbonfirst_l=index['ocpho'], idxbcpho_l=index['bcpho'],
                        idxocphi_l=index['ocphi'], idxbcphi_l=index['bcphi'], idxbg_l=index['bg'],
                        idxvolc_l=index['volc'], max_mxaerl=0)
        ozmixm = init.field('atm_input', 'ozmixm')
        ozone = dict(ncells=nc, num_months=int(ozmixm.shape[0]), levsiz=int(ozmixm.shape[1]),
                     latcell=device_array(init.field('mesh', 'latCell')[:nc]),
                     loncell=device_array(init.field('mesh', 'lonCell')[:nc]),
                     pin=device_array(init.field('atm_input', 'pin')),
                     ozmixm=device_array(ozmixm), degrad=constant('degrad'))
        state = cam.allocate_state(device)
        with open_tables(ozone_levels=ozone['levsiz'], months=ozone['num_months']) as owner:
            tables = owner.upload(device)
            # mpas_dmpar_max_int over one rank's solve columns (aerosol_init, camrad_init.F:541-543).
            cam.initialize(state, tables, constants=constants, aerosols=aerosols, ozone=ozone,
                           reduce_max=lambda value: value)
        # camradinit's pool writes (oznini: atm_input; aerosol_init: diag_physics and state).
        def host(descriptor, shape):
            return descriptor.storage.get().reshape(shape, order='F')
        init.write('atm_input', 'pin', host(ozone['pin'], ozone['pin'].extent))
        init.write('atm_input', 'ozmixm', host(ozone['ozmixm'], ozmixm.shape))
        init.write('diag_physics', 'm_hybi', host(aerosols['m_hybi'], aerosols['m_hybi'].extent))
        init.write('diag_physics', 'm_ps', host(aerosols['m_psp'], aerosols['m_psp'].extent))
        for level, key in ((1, 'aerosolcp'), (2, 'aerosolcn')):
            value = host(aerosols[key], aerosols[key].extent)
            native.put_field('state', 'aerosols', np.asfortranarray(value, dtype=f32), level=level,
                             nlevels=native._fields['state', 'aerosols'][2])
        self.state = state
        self.message = cp.zeros(512, dtype=cp.uint8)
        capture = os.environ.get(CAPTURE)
        if capture:
            from .cam_rad_capture_v842 import write_init
            levels = native.get_field('state', 'aerosols', level=1)
            write_init(capture, (nc, int(d['nVertLevels']), aerosol_levels, ozone['levsiz'], ozone['num_months'],
                                 int(levels.shape[0]), index['sul'], index['sslt'], index['dust1'], index['ocpho'],
                                 index['bcpho'], index['ocphi'], index['bcphi'], index['bg'], index['volc']),
                       (init.field('mesh', 'latCell')[:nc], init.field('mesh', 'lonCell')[:nc],
                        init.field('diag', 'pressure_base')[..., :nc], initial_aerosols[0][..., :nc],
                        initial_aerosols[1][..., :nc]),
                       # The pools' cell dimension is nCells+1 (MPAS's garbage cell); camradinit writes 1..nCells.
                       (init.field('atm_input', 'pin'), init.field('atm_input', 'ozmixm')[..., :nc],
                        init.field('diag_physics', 'm_hybi')[..., :nc], init.field('diag_physics', 'm_ps')[..., :nc],
                        levels[..., :nc], native.get_field('state', 'aerosols', level=2)[..., :nc]))

    def _owned(self, name):
        """Persistent device copy of a driver array, zero like its first native allocation."""
        array = self.owned.get(name)
        if array is None:
            host, lower = self.provider.native.variable_storage(name)
            array = self.cp.zeros(host.shape, dtype=host.dtype, order='F')
            self.owned[name] = (array, tuple(lower))
        array, lower = self.owned[name]
        return f_descriptor(array, lower)

    def argument(self, name, call):
        """One driver word, as cam_rad_v842._NativeCAMTransfer.argument resolves it natively."""
        p, native = self.provider, self.provider.native
        if name == 'its':
            return 1
        if name == 'ite':
            return int(p.session.layout.dimensions['nCellsSolve'])
        if name == 'xtime_s':
            return call.time_seconds
        if name in _OWNED:
            return self._owned(name)
        if name in cam.NATIVE_POOL_BINDINGS:
            pool, field = cam.NATIVE_POOL_BINDINGS[name]
            # The bindings carry the Fortran source's spelling (latcell); the Registry's is latCell.
            field = next((row['pool_name'] for row in p.session.layout.fields
                          if row['pool'] == pool and field.casefold() in
                          (row['name'].casefold(), row['pool_name'].casefold())), field)
            return c_descriptor(p.field(pool, field))
        if name in ('curr_julday', 'gmt', 'julday', 'year'):
            return native.get_table('mpas_atmphys_manager.' + name)[0][()]
        if name in ('degrad', 'dpd', 'solcon_0'):
            return native.get_constant(name)
        if name == 'aer_opt':
            return 0     # a driver-local word the stage itself sets (driver_radiation_sw.F:471)
        row = native.abi['variables'][name]
        if row['rank'] == 0:
            value = native.variable_storage(name)
            if value is None:
                raise RuntimeError(f'CAM driver scalar {name} is not set on the ported framework')
            return value[0][()]
        return prepared_descriptor(p, name)

    def frame(self, call):
        """The whole driver interface; mpas_atmphys_driver_radiation_lw.F:804-960, _sw.F:834-1006."""
        if self.state is None:
            raise RuntimeError('CAM radiation was not initialized on the ported framework (physics_init)')
        suffix = 'lw' if call.slot == 'radiation_lw' else 'sw'

        def stage(name):
            return {field: self.argument(field, call) for field, _, _ in cam.STAGE_FIELDS[name]}
        dynamic = {'dolw', 'dosw', 'doabsems', 'n_cldadv', 'declin', 'solcon', 'xtime', 'radt'}
        arguments = {field: self.argument(cam.NATIVE_ARGUMENT_BINDINGS[field], call)
                     for field, _, _ in cam.ARGUMENT_FIELDS if field not in dynamic}
        arguments.update(dolw=False, dosw=False, doabsems=False, n_cldadv=3,
                         declin=0., solcon=0., xtime=0., radt=0.)
        solar = {field: self.argument('curr_julday' if field == 'julian' else field, call)
                 for field, _, _ in cam.STAGE_FIELDS['radconst']}
        clock = {'xtime_s': call.time_seconds, 'dt_radt': self.argument('dt_radt' + suffix, call),
                 'xtime_m': 0., 'radt': 0.}
        return cam.DriverFrame(self.state, stage('radiation_' + suffix + '_from_mpas'), arguments,
                               stage('radiation_' + suffix + '_to_mpas'), solar, clock,
                               {'mpas_err_message': self.message}, chunk=CHUNK)

    def commit(self, result):
        """Module words the driver leaves behind: declin, solcon (radconst) and doabsems (camrad)."""
        boundary, stages, copied, _ = result
        error = int(copied.error.get()[0])
        if error:
            raise RuntimeError(f'MPAS CAM output conversion fatal source line {error}')
        native = self.provider.native
        for scalar in ('declin', 'solcon'):
            value = cam.stage_scalar(stages[1], 'radconst', scalar)
            word = value.storage[value.offset:value.offset + 1].get().astype(np.uint32).view(np.float32)[0]
            native.put_variable(scalar, np.asarray(word))
        native.put_variable('doabsems',
                            np.asarray(int(boundary.metadata[boundary.doabsems_offset].get()), dtype=np.int32))


@dataclass(frozen=True)
class ResidentCAMFrame:
    frame: cam.DriverFrame
    owner: ResidentCAM


def _ported(provider) -> bool:
    return getattr(provider.native, 'lib', None) is None


def session_cam(provider) -> ResidentCAM:
    owner = getattr(provider, 'cam_rad_resident_v842', None)
    if owner is None:
        owner = provider.cam_rad_resident_v842 = ResidentCAM(provider)
    return owner


def bind_pools(provider, call):
    """Slot binding: the device pools on the ported framework, the native pools with an MPAS library."""
    if not _ported(provider):
        return cam.bind_native_pools(provider, call)
    owner = session_cam(provider)
    return ResidentCAMFrame(owner.frame(call), owner)


#: WOOF_HEX_CAM_CAPTURE=DIR: every camrad call's complete inputs and outputs, for the gfortran replay
#: (components/hex/tests/cam_rad_oracle/replay_native.py).  Test tooling; unset changes nothing.
CAPTURE = 'WOOF_HEX_CAM_CAPTURE'


def radiation_slot(call):
    """cam_lw / cam_sw slot; mpas_atmphys_driver_radiation_lw.F:804-960, _sw.F:834-1006."""
    binding = call.pools
    if isinstance(binding, cam.NativeCAMFrame):
        return cam.run_slot(call)
    if not isinstance(binding, ResidentCAMFrame):
        raise TypeError('CAM slot requires its bound driver frame')
    capture = os.environ.get(CAPTURE)
    if capture:
        from .cam_rad_capture_v842 import run_captured
        result = run_captured(call, binding.frame, capture)
    else:
        result = cam.run_driver(call, binding.frame)
    binding.owner.commit(result)
    return result
