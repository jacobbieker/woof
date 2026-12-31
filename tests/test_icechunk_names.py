"""The Icechunk history store's ERA5-style names (woof/data/icechunk_names.json).

What it pins: the table names every WRF history field once and never onto a
dimension; ERA5's names land where ERA5 has them; the writer applies the table
to a new store and keeps a store's own names on resume (an old store of native
names stays native, a mixed request is refused); and a reader gets one set of
names from either kind of store (``era5_view``/``native_view``).
"""
import collections
import json
from pathlib import Path
import subprocess

import pytest

from woof import output_formats as formats
from woof.io import icechunk_names as names

WRF_FIXTURE = Path(__file__).parent/'fixtures/icechunk/native-history.nc'
HEX_FIXTURE = Path(__file__).parents[1]/'components/hex/tests/fixtures/icechunk/native-history.nc'


def test_table_schema_and_request():
    table = names.table()
    assert table['schema'] == names.SCHEMA == 'woof.icechunk-names/v1'
    assert table['source_name_attribute'] == 'source_name'
    row, = formats.selected('icechunk')
    request = formats.writer_request(row, 'append', '/store', [Path('/h.nc')])
    assert request['names']['schema'] == names.SCHEMA
    assert set(request['names']['routes']) == {'wrf', 'hex'}
    assert names.SCHEMA.encode() in formats.ABI_MARKER.encode()


def test_era5_names_where_era5_has_them():
    wrf = names.table()['routes']['wrf']
    expected = {
        'T2': '2m_temperature', 'U10': '10m_u_component_of_wind',
        'V10': '10m_v_component_of_wind', 'PSFC': 'surface_pressure',
        'TSK': 'skin_temperature', 'U': 'u_component_of_wind', 'V': 'v_component_of_wind',
        'AFWA_MSLP': 'mean_sea_level_pressure', 'AFWA_TOTPRECIP': 'total_precipitation',
        'HGT': 'geopotential_at_surface', 'XLAT': 'latitude', 'XLONG': 'longitude',
        # Not air temperature: WRF's T is theta - 300 K.
        'T': 'perturbation_potential_temperature',
    }
    assert {k: wrf['variables'][k] for k in expected} == expected
    assert wrf['dimensions'] == {
        'west_east': 'x', 'south_north': 'y', 'west_east_stag': 'x_staggered',
        'south_north_stag': 'y_staggered', 'bottom_top': 'model_level',
        'bottom_top_stag': 'model_half_level', 'soil_layers_stag': 'soil_level'}
    assert wrf['conversions']['HGT'] == {'scale_factor': 9.80665, 'add_offset': 0.0,
                                         'units': 'm**2 s**-2', 'from_units': 'm'}
    assert wrf['conversions']['AFWA_TOTPRECIP']['scale_factor'] == 0.001
    hex_ = names.table()['routes']['hex']['variables']
    assert hex_['t2'] == hex_['t2m'] == '2m_temperature'
    assert hex_['theta'] == 'potential_temperature'
    assert hex_['qv'] == wrf['variables']['QVAPOR'] == 'water_vapor_mixing_ratio'
    assert names.table()['routes']['hex']['dimensions'] == {}


def test_table_covers_the_wrf_history_schema_once():
    from woof.io.wrf_output_schema import HISTORY_FIELDS_BY_NETCDF_NAME, REGISTRY_VAR_META
    route = names.table()['routes']['wrf']
    fields = set(HISTORY_FIELDS_BY_NETCDF_NAME) | set(REGISTRY_VAR_META)
    unnamed = sorted(fields - set(route['variables']) - set(route['kept']))
    assert not unnamed, f'name these in tools/icechunk_names.py: {unnamed[:20]}'
    stored = {f: route['variables'].get(f, f) for f in fields}
    clash = [n for n, c in collections.Counter(stored.values()).items() if c > 1]
    assert not clash
    reserved = {'time', 'crs', *route['dimensions'].values(), *route['dimensions']}
    assert not reserved & set(route['variables'].values())


def test_hex_frame_names_are_named():
    from woof.hex.history_selection import FRAME_NAMES, HISTORY_PRESETS
    route = names.table()['routes']['hex']['variables']
    frame = set(FRAME_NAMES) | set(HISTORY_PRESETS['energy']) - {'xtime'}
    assert sorted(frame - set(route)) == []
    named = [route[n] for n in frame]
    assert len(named) == len(set(named))


def _write(tmp_path, source, *, names_on=True, store=None, mode='run', unnamed=()):
    row, = formats.selected('icechunk')
    binary = formats.find_binary(row)
    if binary is None:
        pytest.skip('build rw_icechunk or install a platform wheel')
    store = store or tmp_path/'store'
    request = formats.writer_request(row, mode, str(store), [source])
    if not names_on:
        del request['names']
    for native in unnamed:
        for route in request['names']['routes'].values():
            route['variables'].pop(native, None)
    path = tmp_path/'request.json'
    path.write_text(json.dumps(request))
    return store, subprocess.run([str(binary), '--request', str(path)],
                                 capture_output=True, text=True)


@pytest.mark.parametrize('fixture', [WRF_FIXTURE, HEX_FIXTURE], ids=['wrf', 'hex'])
def test_old_store_reads_with_the_new_names(tmp_path, fixture):
    np = pytest.importorskip('numpy')
    xr = pytest.importorskip('xarray')
    pytest.importorskip('icechunk')
    old, result = _write(tmp_path, fixture, names_on=False, store=tmp_path/'old')
    assert result.returncode == 0, result.stderr
    new, result = _write(tmp_path, fixture, store=tmp_path/'new')
    assert result.returncode == 0, result.stderr
    for decode in (True, False):
        kwargs = dict(decode_times=False, mask_and_scale=decode)
        with names.open_history(old, **kwargs) as aliased, \
                names.open_history(new, **kwargs) as named:
            assert names.store_naming(aliased.attrs) == names.SCHEMA
            assert set(aliased.variables) == set(named.variables)
            assert dict(aliased.sizes) == dict(named.sizes)
            for name in named.variables:
                assert aliased[name].dims == named[name].dims, name
                # One float32 rounding apart where a conversion decodes (HGT x 9.80665).
                np.testing.assert_allclose(aliased[name].values, named[name].values, rtol=1e-6)
                assert aliased[name].dtype == named[name].dtype, name
                for key in ('source_name', 'units', 'standard_name', 'scale_factor'):
                    assert aliased[name].attrs.get(key) == named[name].attrs.get(key), (name, key)
        # And the other way: a new store read with the native names is the old store.
        with names.open_history(new, names='native', **kwargs) as native, \
                names.open_history(old, names='native', **kwargs) as plain:
            assert set(native.variables) == set(plain.variables)
            assert names.store_naming(native.attrs) is None
            for name in plain.variables:
                assert native[name].dims == plain[name].dims, name
                np.testing.assert_allclose(native[name].values, plain[name].values, rtol=1e-6)
                assert native[name].attrs.get('units') == plain[name].attrs.get('units'), name
                assert 'source_name' not in native[name].attrs


def test_resumed_old_store_keeps_native_names_and_mixing_is_refused(tmp_path):
    pytest.importorskip('icechunk')
    nc = pytest.importorskip('netCDF4')
    np = pytest.importorskip('numpy')
    import shutil
    first = tmp_path/'first.nc'
    shutil.copy(WRF_FIXTURE, first)
    later = tmp_path/'later.nc'
    shutil.copy(WRF_FIXTURE, later)
    with nc.Dataset(later, 'a') as f:
        times = f['Times']
        times.set_auto_chartostring(False)
        text = b''.join(times[0]).decode()
        hour = int(text[11:13]) + 1
        times[0] = np.array(list(f'{text[:11]}{hour:02d}{text[13:]}'), dtype='S1')
    store, result = _write(tmp_path, first, names_on=False, mode='append')
    assert result.returncode == 0, result.stderr
    store, result = _write(tmp_path, later, store=store, mode='append')
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['names'] == 'native'
    with names.open_history(store, names='native', decode_times=False) as ds:
        assert 'T2' in ds and '2m_temperature' not in ds and ds.sizes['time'] == 2
    named, result = _write(tmp_path, first, store=tmp_path/'named', mode='append')
    assert result.returncode == 0, result.stderr
    named, result = _write(tmp_path, later, names_on=False, store=named, mode='append')
    assert result.returncode != 0 and 'refusing to mix names' in result.stderr


def test_a_store_begun_before_a_field_had_a_name_keeps_that_field_in_one_series(tmp_path):
    """The table grows under one schema.  A run resumed into an older store wrote the field under its new name beside
    the old one, and a frame offered twice was refused as different."""
    icechunk = pytest.importorskip('icechunk')
    zarr = pytest.importorskip('zarr')
    nc = pytest.importorskip('netCDF4')
    np = pytest.importorskip('numpy')
    import shutil
    later = tmp_path/'later.nc'
    shutil.copy(WRF_FIXTURE, later)
    with nc.Dataset(later, 'a') as f:
        times = f['Times']
        times.set_auto_chartostring(False)
        text = b''.join(times[0]).decode()
        times[0] = np.array(list(f'{text[:11]}{int(text[11:13]) + 1:02d}{text[13:]}'), dtype='S1')
    store, result = _write(tmp_path, WRF_FIXTURE, mode='append', unnamed=('UST',))
    assert result.returncode == 0, result.stderr
    for source in (WRF_FIXTURE, later):
        _, result = _write(tmp_path, source, store=store, mode='append')
        assert result.returncode == 0, result.stderr
    group = zarr.open_group(icechunk.Repository.open(
        icechunk.local_filesystem_storage(str(store))).readonly_session('main').store, mode='r')
    assert 'friction_velocity' not in group and group['UST'].shape[0] == 2
    assert np.isfinite(group['UST'][...]).all()
    assert '2m_temperature' in group and 'T2' not in group


def test_chem_pm_dust_and_smoke_diagnostics_are_named_without_cams_units():
    """The 3-D ug m-3 PM fields are not given CAMS' single-level kg m-3 names
    and carry no unit conversion (docs/dev/URBAN-AEROSOL-PLAN.md P1b)."""
    wrf = names.table()['routes']['wrf']
    expected = {'PM2_5_DRY': 'dry_particulate_matter_2.5um_concentration',
                'PM10': 'dry_particulate_matter_10um_concentration',
                'DUST_SFC': 'near_surface_dust_concentration',
                'SMOKE_SFC': 'near_surface_smoke_concentration',
                'SMOKE_COLUMN': 'total_column_smoke'}
    assert {k: wrf['variables'][k] for k in expected} == expected
    assert not set(expected) & set(wrf['conversions'])
    assert 'particulate_matter_2.5um' not in wrf['variables'].values()
