"""CAM radiation on the ported framework: descriptors, routing and the capture layout, without a card."""
from pathlib import Path
from types import SimpleNamespace
import io
import struct
import sys

import numpy as np
import pytest

from woof.hex.mpasphys import cam_rad_v842 as cam
from woof.hex.mpasphys import cam_rad_resident_v842 as resident
from woof.hex.mpasphys import cam_rad_capture_v842 as capture
from woof.hex.physics_suites import load_table


def _address(descriptor, index):
    """Element offset of a 1-based Fortran index through a descriptor's bounds and strides."""
    return sum((i - lo) * s for i, lo, s in zip(index, descriptor.lower, descriptor.stride))


def test_pool_field_descriptor_addresses_the_fortran_element():
    # Pool fields arrive on the card in C order with the Fortran shape: aerosols(n, k, iCell).
    host = np.asfortranarray(np.arange(4 * 3 * 5, dtype=np.float32).reshape(4, 3, 5))
    packed = np.ascontiguousarray(host)
    descriptor = resident.c_descriptor(packed)
    flat = packed.reshape(-1)
    for index in np.ndindex(*host.shape):
        assert flat[_address(descriptor, [i + 1 for i in index])] == host[index]


@pytest.mark.parametrize('shape', [(5, 1), (5, 4, 1), (5, 4, 1, 3)])
def test_prepared_descriptor_addresses_the_fortran_element(shape):
    # device_pools_v842.prepared lays i,k,j[,n] globals out as k,i (or n,k,i) in C order.
    host = np.asfortranarray(np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape))
    count = shape[0]
    packed = (host[:count, :, 0, :].transpose(2, 1, 0) if host.ndim == 4 else
              host[:count, :, 0].T if host.ndim == 3 else host[:count, 0])
    packed = np.ascontiguousarray(packed)
    provider = SimpleNamespace(
        native=SimpleNamespace(variable_storage=lambda name: (host, (1,) * host.ndim)),
        prepared=lambda name: packed,
        session=SimpleNamespace(layout=SimpleNamespace(dimensions={'nCellsSolve': count})))
    descriptor = resident.prepared_descriptor(provider, 'x_p')
    assert descriptor.extent == shape
    flat = descriptor.storage
    for index in np.ndindex(*shape):
        assert flat[_address(descriptor, [i + 1 for i in index])] == host[index]


def test_owned_descriptor_is_fortran_ordered():
    array = np.asfortranarray(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    descriptor = resident.f_descriptor(array, (1, 0, 1))
    for index in np.ndindex(*array.shape):
        fortran = [index[0] + 1, index[1], index[2] + 1]
        assert descriptor.storage[_address(descriptor, fortran)] == array[index]
    with pytest.raises(ValueError, match='Fortran ordered'):
        resident.f_descriptor(np.ascontiguousarray(array))


def test_table_publishes_both_cam_selectors_on_the_resident_slot():
    rows = load_table()['mpasphys_v842']['slots']
    for slot, scheme in resident.CAM_SCHEMES.items():
        descriptor = rows[slot]['cuda_entries'][scheme]
        assert descriptor == dict(module='cam_rad_resident_v842', call='radiation_slot', bind='bind_pools')
        assert 'resources' not in descriptor


def test_bind_hands_a_native_library_to_the_native_pool_binding(monkeypatch):
    seen = []
    monkeypatch.setattr(cam, 'bind_native_pools', lambda provider, call: seen.append(call) or 'native-frame')
    provider = SimpleNamespace(native=SimpleNamespace(lib=object()))
    assert resident.bind_pools(provider, 'call') == 'native-frame' and seen == ['call']


def test_ported_slot_requires_initialization():
    provider = SimpleNamespace(native=SimpleNamespace(), cp=None)
    with pytest.raises(RuntimeError, match='not initialized'):
        resident.bind_pools(provider, SimpleNamespace(slot='radiation_lw'))
    with pytest.raises(TypeError, match='bound driver frame'):
        resident.radiation_slot(SimpleNamespace(pools=object()))


class _Storage(np.ndarray):
    def get(self):
        return np.asarray(self)


def test_capture_writes_fortran_order_through_descriptor_strides():
    host = np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3))
    packed = np.ascontiguousarray(host)            # C order, as the pool views hold it
    descriptor = resident.c_descriptor(packed.view(_Storage), (1, 0))
    stream = io.BytesIO()
    capture._write(stream, 'float', 2, descriptor)
    raw = stream.getvalue()
    assert struct.unpack('>i4i', raw[:20]) == (2, 1, 2, 0, 2)
    assert np.frombuffer(raw[20:], '>f4').tolist() == host.ravel(order='F').tolist()
    stream = io.BytesIO()
    capture._write(stream, 'float', 2, None)
    assert struct.unpack('>5i', stream.getvalue()) == (2, 1, 0, 1, 0)


def test_replay_generator_matches_the_pinned_interface(tmp_path):
    """The gfortran replay reads exactly cam_rad_v842's state and camrad argument lists (pinned sources)."""
    import os
    source = os.environ.get('WOOF_MPAS_V842_SOURCE')
    if not source:
        pytest.skip('needs WOOF_MPAS_V842_SOURCE (an MPAS-Model v8.4.2 tree)')
    oracle = Path(__file__).parent / 'cam_rad_oracle'
    sys.path.insert(0, str(oracle))
    import replay_native
    root = Path(source) / 'src/core_atmosphere/physics/physics_wrf'
    for name in ('module_ra_cam_support.F', 'module_ra_cam.F'):
        (tmp_path / name).write_bytes((root / name).read_bytes())
    (tmp_path / 'Makefile').write_text('cam_columns_capture: a.o run_columns_capture.o\n')
    replay_native.generate(tmp_path)
    text = (tmp_path / 'cam_forecast_replay.F90').read_text()
    assert 'call camradinit(info,mesh,input,diag,phys,state,1)' in text
    assert text.count('call camrad(') == 1
    assert (tmp_path / 'Makefile').read_text().count('cam_forecast_replay:') == 1
    replay_native.generate(tmp_path)
    assert (tmp_path / 'Makefile').read_text().count('cam_forecast_replay:') == 1


def test_metal_refuses_cam_by_name(monkeypatch):
    from woof.hex.mpasphys import resolve_namelist, resident_v842
    slots = ('microphysics', 'convection', 'pbl', 'gwdo', 'radiation_lw', 'radiation_sw', 'cloudiness',
             'surface_layer', 'land_surface', 'seaice')
    config = resolve_namelist('&physics\nconfig_physics_suite="mesoscale_reference"\n'
                              'config_radt_lw_scheme="cam_lw"\nconfig_radt_sw_scheme="cam_sw"\n/',
                              backends=dict.fromkeys(slots, 'hex-cuda'), physics_mode='correct')
    monkeypatch.setattr(resident_v842, '_metal', lambda: False)
    assert resident_v842._resident_gaps(config) == []
    monkeypatch.setattr(resident_v842, '_metal', lambda: True)
    gaps = resident_v842._resident_gaps(config)
    assert len(gaps) == 2 and all('not ported to the Metal backend' in gap for gap in gaps)
    assert 'cam_lw' in resident_v842.ported_route_refusal(config)
