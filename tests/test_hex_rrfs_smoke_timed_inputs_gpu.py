"""The hourly fire input stream's words reach the resident device pools a physics slot reads (CUDA, Metal).

timed_inputs_v842 writes through the session's own ``field``/``put`` (session_v842.NativePhysicsSession), which on
a resident run go to the authoritative device allocation (device_pools_v842.NativeDevicePoolViews.write_field).
This drives those real methods on the card with the RRFS 44c0849 Registry's smoke_retro_input fields and checks
that each hour's file is what the device view holds from the step its alarm rings, word for word.
"""
from __future__ import annotations

from fractions import Fraction
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytest.importorskip('netCDF4')
import test_hex_rrfs_smoke_timed_inputs as host  # noqa: E402


class _Native:
    """Native ABI storage: every field carries the garbage cell (nCells + 1), one time level."""

    def __init__(self, layout):
        self._fields, self.storage = {}, {}
        for row in layout.fields:
            if row['name'] in ('e_bb_in', 'frp_in', 'fre_in'):
                shape = tuple(layout.dimensions[d] for d in row['dimensions'])
                shape = (*shape[:-1], shape[-1] + 1)
                self._fields[row['pool'], row['pool_name']] = (np.dtype(np.float32), shape, 1)
                self.storage[row['pool'], row['pool_name']] = np.full(shape, -1, np.float32, order='F')

    def get_field(self, pool, name, level=1):
        return self.storage[pool, name].copy(order='F')

    def put_field(self, pool, name, value, level=1, nlevels=1):
        self.storage[pool, name][...] = value


@requires_gpu
@pytest.mark.gpu
def test_each_hour_file_is_in_the_resident_device_pool_from_its_step(tmp_path):
    import cupy as cp
    from woof.hex.mpasphys.device_pools_v842 import NativeDevicePoolViews
    from woof.hex.mpasphys.session_v842 import NativePhysicsSession
    from woof.hex.mpasphys.timed_inputs_v842 import TimedInputs

    layout, streams = host._case(tmp_path)
    for hour, power in ((18, 1.5), (19, 2.25), (20, 3.0)):
        host._fire(tmp_path / f'smoke.init.retro.2026-12-21_{hour}.00.00.nc', [hour], frp=[power])
    session = SimpleNamespace(native=_Native(layout), layout=layout)
    session.put = MethodType(NativePhysicsSession.put, session)
    session.field = MethodType(NativePhysicsSession.field, session)
    views = NativeDevicePoolViews(session, cp)
    views.resident = True
    session.device_pools = views
    frp_row = next(r for r in layout.fields if r['name'] == 'frp_in')
    ebb_row = next(r for r in layout.fields if r['name'] == 'e_bb_in')
    timed = TimedInputs(streams, layout, start=host.START, roots=[tmp_path])
    ramp = np.arange(host.NCELLS, dtype=np.float32)
    seen = {}
    for step in range(1, 126):
        timed.before_step(session, step, (step - 1) * Fraction(72))
        # What a slot binds on its next call: the resident device view.
        frp = views.field(frp_row['pool'], frp_row['pool_name'])
        ebb = views.field(ebb_row['pool'], ebb_row['pool_name'])
        assert isinstance(frp, cp.ndarray)
        seen[step] = (cp.asnumpy(frp), cp.asnumpy(ebb))
    for step, power in ((1, 1.5), (50, 1.5), (51, 2.25), (100, 2.25), (101, 3.0), (125, 3.0)):
        frp, ebb = seen[step]
        assert frp.tobytes() == (ramp * np.float32(power)).tobytes(), step
        assert ebb.shape == (1, 1, host.NCELLS)
        assert ebb[0, 0].tobytes() == (ramp * np.float32(power / 10)).tobytes(), step
    assert [r.step for r in timed.reads] == [1, 51, 101]
