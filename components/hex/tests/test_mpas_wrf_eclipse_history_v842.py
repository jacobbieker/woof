"""WRF's eclipse fields on the MPAS suite route's history frames (woof/hex/mpasphys/wrf_radiation_v842.py).

* the rows are WRF v4.8.1's package ``eclipsescheme`` (Registry.EM_COMMON:1004-1007): ECMASK, ECOBSC, ELON_TRACK,
  ELAT_TRACK, with WRF's types, units and description text;
* nothing is built without ``--physics ra_sw_eclipse=1``: the writer's extra history is untouched;
* before the first shortwave call they are WRF's Registry initial words (zeros); a checkpoint carries the last call's
  words and a resume holds them until its first call; same-host ranks do not write them, by name in the receipt;
* the writer keeps ECMASK int32, the tracks scalars on Time, and the attributes; the LTS gather keeps both;
* on the device, at the 2024-04-08 eclipse: the written ECOBSC is, word for word, the obscuration the shortwave slot
  was handed, and ECOBSC, ECMASK and the track are the WRF route's (woof.eclipse_windows.EclipseRadiation) at the
  same columns and radiation hour.
"""
from __future__ import annotations

import os
import threading
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import wrf_radiation_v842 as wrfrad


def _session(stamp="2024-04-08_18:00:00", **config):
    wrf = wrfrad.WrfRadiationInputs(**config) if config else None
    return SimpleNamespace(arguments=SimpleNamespace(calendar={"current_date": stamp}),
                           config=SimpleNamespace(wrf_radiation=wrf))


def _output():
    previous = {"other": (np.zeros(3, np.float32), ("nCells",), "m")}
    return SimpleNamespace(extra_history=lambda: dict(previous)), previous


# ---------------------------------------------------------------------------
# the rows, and nothing without the key
# ---------------------------------------------------------------------------
def test_the_rows_are_wrf_481s_eclipsescheme_package():
    # Registry.EM_COMMON (v4.8.1):1004-1007; netCDF names upper-cased (tools/gen_wrf_io.c make_upper_case).
    assert wrfrad.HISTORY == {
        "ECMASK": ("integer", ("nCells",), "dimensionless", "ECLIPSE MASK"),
        "ECOBSC": ("real", ("nCells",), "dimensionless", "ECLIPSE OBSCURITY"),
        "ELON_TRACK": ("real", (), "degrees", "ECLIPSE LON"),
        "ELAT_TRACK": ("real", (), "degrees", "ECLIPSE LAT"),
    }


@pytest.mark.parametrize("config", [{}, {"ghg": True}, {"eclipse": False}])
def test_nothing_is_built_without_the_key(config):
    session, (output, previous) = _session(**config), _output()
    before = output.extra_history
    assert wrfrad.attach_history(session, output, ncells=3) is None
    assert output.extra_history is before and output.extra_history() == previous
    assert not hasattr(session, "_wrf_eclipse_history")


def test_before_the_first_call_the_rows_are_wrfs_initial_zeros():
    session, (output, previous) = _session(eclipse=True), _output()
    row = wrfrad.attach_history(session, output, ncells=3)
    assert row == {"fields": ["ECMASK", "ECOBSC", "ELON_TRACK", "ELAT_TRACK"], "written": True,
                   "source": "WRF v4.8.1 Registry.EM_COMMON:1004-1007"}
    fields = output.extra_history()
    assert fields["other"] is not None and set(fields) == {"other", *wrfrad.HISTORY}
    mask, dims, units, attrs = fields["ECMASK"]
    assert mask.dtype == np.int32 and mask.shape == (3,) and not mask.any()
    assert dims == ("nCells",) and units == "dimensionless"
    assert attrs == {"long_name": "ECLIPSE MASK", "description": "ECLIPSE MASK"}
    assert fields["ECOBSC"][0].dtype == np.float32 and not fields["ECOBSC"][0].any()
    lat, dims, units, attrs = fields["ELAT_TRACK"]
    assert lat.shape == () and lat.dtype == np.float32 and lat == 0 and dims == () and units == "degrees"


def test_same_host_ranks_do_not_write_them_and_say_so():
    session, (output, previous) = _session(eclipse=True), _output()
    before = output.extra_history
    row = wrfrad.attach_history(session, output, ncells=3, halo=object())
    assert row["written"] is False and "same-host ranks" in row["reason"]
    assert output.extra_history is before


def test_a_checkpoint_carries_the_words_and_a_resume_holds_them():
    words = {"ncells": 3, "ECMASK": np.array([0, 1, 2], np.int32), "ECOBSC": np.array([0, .5, 1], np.float32),
             "ELON_TRACK": np.float32(-100.25), "ELAT_TRACK": np.float32(25.5)}
    session, (output, _) = _session(eclipse=True), _output()
    row = wrfrad.attach_history(session, output, ncells=3, resumed=True, carrier={wrfrad.CARRIER_KEY: words})
    assert row["resume"] == "restored from the checkpoint until the first shortwave call"
    fields = output.extra_history()
    for name in wrfrad.HISTORY:
        np.testing.assert_array_equal(fields[name][0], words[name])
        assert fields[name][0].dtype == (np.int32 if name == "ECMASK" else np.float32)
    # The resumed run's checkpoint carries the same words on.
    state = session._wrf_eclipse_history.restart_state()
    assert state["ncells"] == 3 and all(np.array_equal(state[n], words[n]) for n in wrfrad.HISTORY)
    # A checkpoint without them (or of another mesh): zeros until the first call, by name in the receipt.
    for carrier, match in (({}, "carries no eclipse fields"), ({wrfrad.CARRIER_KEY: dict(words, ncells=4)},
                                                              "cover 4 cells, this mesh 3")):
        other, (out2, _) = _session(eclipse=True), _output()
        assert match in wrfrad.attach_history(other, out2, ncells=3, resumed=True, carrier=carrier)["resume"]
        assert not out2.extra_history()["ECOBSC"][0].any()


def test_the_lts_gather_keeps_the_integer_mask_and_the_scalar_track():
    from woof.hex.mpasphys import lts_v842
    cells = 5
    partitions = [SimpleNamespace(n_owned_cells=3, cell_l2g=np.array([0, 2, 4, 1])),
                  SimpleNamespace(n_owned_cells=2, cell_l2g=np.array([1, 3, 0]))]
    board = lts_v842._Board(2)
    attrs = {"long_name": "ECLIPSE MASK", "description": "ECLIPSE MASK"}
    local = {0: np.array([1, 3, 5, -1], np.int32), 1: np.array([2, 4, -1], np.int32)}
    results = {}

    def one(index):
        extras = {"ECMASK": (local[index], ("nCells",), "dimensionless", attrs),
                  "ELAT_TRACK": (np.float32(30 + index), (), "degrees", {"long_name": "ECLIPSE LAT"})}
        results[index] = lts_v842.gather_extra_history(
            SimpleNamespace(board=board, index=index, partitions=partitions,
                            global_layout=SimpleNamespace(dimensions={"nCells": cells})),
            ("2024-04-08_18:00:00", "extra-history"), extras)

    other = threading.Thread(target=one, args=(1,))
    other.start()
    one(0)
    other.join()
    assert results[1] == {}
    mask, dims, units, got = results[0]["ECMASK"]
    assert mask.dtype == np.int32 and dims == ("nCells",) and got == attrs
    np.testing.assert_array_equal(mask, [1, 2, 3, 4, 5])
    lat, dims, units, _ = results[0]["ELAT_TRACK"]
    assert dims == () and lat == np.float32(30)


@pytest.mark.skipif(not os.environ.get("WOOF_HEX_RW_MPAS_STREAM"),
                    reason="requires rw_mpas_stream (WOOF_HEX_RW_MPAS_STREAM)")
def test_the_writer_keeps_wrfs_types_axes_and_attributes(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.output import HistoryField
    from woof.hex.restart_v842 import write_stream
    from woof.hex.streams_v842 import Stream
    start = datetime(2024, 4, 8, 18)
    stream = Stream("output", dict(type="output", output_interval="1:00:00", filename_interval="output_interval",
                                   filename_template="history.$Y-$M-$D_$h.$m.$s.nc", io_type="netcdf4"),
                    tuple(("var", n, "") for n in ("xtime", "u10")))
    mesh = SimpleNamespace(dimensions={"nCells": 4, "StrLen": 64, "Time": 1}, arrays={}, variable_dimensions={},
                           attrs={"source": "fixture"})
    session, (output, _) = _session(eclipse=True), _output()
    wrfrad.attach_history(session, output, ncells=4, resumed=True, carrier={wrfrad.CARRIER_KEY: {
        "ncells": 4, "ECMASK": np.array([0, 1, 2, 3], np.int32),
        "ECOBSC": np.array([0, .25, 1, .9921875], np.float32),
        "ELON_TRACK": np.float32(-99.125), "ELAT_TRACK": np.float32(28.75)}})
    extras = {k: v for k, v in output.extra_history().items() if k in wrfrad.HISTORY}
    path = tmp_path / "history.nc"
    write_stream(path, stream, mesh, {"u10": HistoryField(np.arange(4, dtype=np.float32), ("nCells",), {})},
                 start + timedelta(hours=1), initial_time=start, global_attrs={"file_id": "x"}, extra_fields=extras)
    with netCDF4.Dataset(path) as data:
        for name, (kind, dims, units, text) in wrfrad.HISTORY.items():
            variable = data.variables[name]
            assert variable.dimensions == ("Time", *dims), name
            assert variable.dtype == (np.int32 if kind == "integer" else np.float32), name
            assert variable.units == units and variable.long_name == text and variable.description == text, name
            np.testing.assert_array_equal(np.asarray(variable[0]), extras[name][0])


# ---------------------------------------------------------------------------
# on the device: the slot's obscuration, and the WRF route's
# ---------------------------------------------------------------------------
LAT = np.array([25.0, 28.5, 32.0, 40.0, 45.0, -40.0], np.float32)
LON = np.array([-105.0, -101.0, -96.5, -85.0, -70.0, 60.0], np.float32)


#: The columns' degrees as the slot forms them from the mesh's radians (latCell / degrad, float32).
DEGRAD = np.float32(np.pi / 180.0)
LAT_SLOT, LON_SLOT = (LAT * DEGRAD) / DEGRAD, (LON * DEGRAD) / DEGRAD


@pytest.fixture(scope="module")
def engine():
    cp = pytest.importorskip("cupy")
    from woof.core.rrtmg_sw import load_sw_tables
    from woof.hex.mpasphys.rrtmg_sw_v842 import MPASShortwave
    return cp, MPASShortwave(tables=load_sw_tables())


def _bound(cp, sw, session, seconds):
    """rrtmg_sw_v842.bind_native_pools on a stand-in provider (as test_mpas_wrf_radiation_v842) at ``seconds``."""
    from woof.hex.mpasphys.rrtmg_sw_v842 import bind_native_pools
    n, nl = LAT.size, 3
    degrad = np.float32(np.pi / 180.0)

    class Provider(dict):
        pass

    p = Provider(prepared={k: cp.zeros((nl + 1, n), cp.float32) for k in (
                     "pres_hyd_p", "t_p", "dz_p", "pi_p", "qvrad_p", "qcrad_p", "qirad_p", "qsrad_p",
                     "pres2_hyd_p", "t2_p")},
                 diag_physics=dict(cldfrac=cp.zeros((nl, n), cp.float32)),
                 scalar_state=dict(dt_radtsw=np.float32(1800.0), has_reqc=0, has_reqi=0, has_reqs=0),
                 constants=dict(degrad=degrad, dpd=np.float32(360.0 / 365.0)),
                 mesh=dict(latCell=cp.asarray(LAT * degrad), lonCell=cp.asarray(LON * degrad)))
    session.arguments.calendar["current_date"] = (datetime(2024, 4, 8, 18) + timedelta(seconds=seconds)).strftime(
        "%Y-%m-%d_%H:%M:%S")
    session.layout = SimpleNamespace(dimensions=dict(nVertLevels=nl, nCellsSolve=n))
    tables = {"curr_julday": np.array(98.75, np.float32), "gmt": np.array(18.0, np.float32),
              "julday": np.array(99, np.int32), "year": np.array(2024, np.int32)}
    p.session, p.values = session, {}
    p.rrtmg_sw_v842_resources = sw
    p.native = SimpleNamespace(get_table=lambda name: (tables[name.rsplit(".", 1)[1]],))
    call = SimpleNamespace(time_seconds=float(seconds), options=dict(
        config_microp_re=False, config_microp_scheme="mp_thompson", config_radt_cld_overlap="maximum_random",
        config_radt_cld_dcorrlen="constant", config_o3climatology=False))
    return bind_native_pools(p, call).values["radiation_sw_input"]["controls"]


def _wrf_route(seconds):
    """The WRF route's eclipse (woof.eclipse_windows.EclipseRadiation.update) at the same columns and cadence."""
    from woof.eclipse_windows import EclipseRadiation
    radiation = SimpleNamespace(start_time=datetime(2024, 4, 8, 18), latitude_deg=LAT_SLOT.copy(),
                                longitude_deg=LON_SLOT.copy())
    cfg = SimpleNamespace(ra_sw_eclipse=1, radt=30.0, radt_minutes=30.0, run_seconds=7200.0,
                          solar_generation="wrf_480")
    route = EclipseRadiation(radiation)
    route.initialized = route.geometry.obscuration.copy()
    route.track_fields = {name: route.geometry.obscuration.copy() for name in ("elat_track", "elon_track")}
    route.update(SimpleNamespace(elapsed_seconds=float(seconds)), cfg, radiation)
    g = route.geometry
    return (g.obscuration.get(), g.mask.get(), np.float32(route.track_fields["elat_track"][0].get()),
            np.float32(route.track_fields["elon_track"][0].get()))


@pytest.mark.gpu  # the eclipse geometry kernel
@pytest.mark.parametrize("seconds", [0, 1800, 3600])
def test_written_ecobsc_is_the_slots_obscuration_and_the_wrf_routes(engine, seconds):
    cp, sw = engine
    session, (output, _) = _session(eclipse=True), _output()
    wrfrad.attach_history(session, output, ncells=LAT.size)
    controls = _bound(cp, sw, session, seconds)
    fields = output.extra_history()
    slot = controls["obscur"].get()
    # Word for word the obscuration the shortwave's scon = solcon * (1 - obscur) was formed from.
    np.testing.assert_array_equal(fields["ECOBSC"][0].view(np.uint32), slot.view(np.uint32))
    assert slot.max() > 0.5 and slot[-1] == 0.0
    obscur, mask, elat, elon = _wrf_route(seconds)
    np.testing.assert_array_equal(fields["ECOBSC"][0].view(np.uint32), obscur.view(np.uint32))
    np.testing.assert_array_equal(fields["ECMASK"][0], mask)
    assert fields["ELAT_TRACK"][0].view(np.uint32) == elat.view(np.uint32)
    assert fields["ELON_TRACK"][0].view(np.uint32) == elon.view(np.uint32)
    assert set(np.unique(mask)) <= {0, 1, 2, 3} and mask.max() >= 1
    assert abs(float(elat)) <= 90.0 and abs(float(elon)) <= 180.0


@pytest.mark.gpu  # the eclipse geometry kernel
def test_outside_a_window_the_rows_are_wrfs_no_eclipse_words(engine):
    cp, sw = engine
    session, (output, _) = _session(eclipse=True), _output()
    wrfrad.attach_history(session, output, ncells=LAT.size + 2)
    _bound(cp, sw, session, 6 * 3600)          # 2024-04-09 00:00 UTC: no shadow on Earth
    fields = output.extra_history()
    assert not fields["ECOBSC"][0].any() and not fields["ECMASK"][0].any()
    assert fields["ECOBSC"][0].shape == (LAT.size + 2,)
    # module_ra_eclipse.F MISSING
    assert fields["ELAT_TRACK"][0] == np.float32(1.e30) and fields["ELON_TRACK"][0] == np.float32(1.e30)
