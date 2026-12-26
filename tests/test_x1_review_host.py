"""X1 review fixes, fast host tests (small synthetic arrays; no GPU, no mesh file): the gate's fail-closed
branches, the copy mapper on a non-identity permutation, and the coupled ocean's refusals."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from woof.hex.coupled import hex_atmosphere as ha
from woof.hex.coupled import seq_diag_e3sm as sd
from woof.hex.coupled import x1_budgets as xb
from woof.hex.errors import ConfigurationRefusal


def _book(**over) -> dict:
    book = {"exchange_exact": True, "exchange_words_differ": {}, "forcing_mismatches": {},
            "exchange_fields": sorted(sd.EXCHANGE_FIELDS),
            "heat_rel": 1e-14, "heat_rel_content": 1e-20, "volume_rel": 1e-14, "volume_rel_content": 1e-20,
            "salt_rel_content": 1e-16}
    book.update(over)
    return book


def test_change_window_passes():
    assert xb.gate(_book()) == "change"
    book = _book()
    xb.check(book)
    assert book["gate"] == "change"


def test_content_window_passes():
    assert xb.gate(_book(heat_rel=1e-9, heat_rel_content=5e-16, volume_rel=1e-8, volume_rel_content=1e-16)) == "content"


@pytest.mark.parametrize("over, match", [
    ({"heat_rel": 1e-9, "heat_rel_content": 1e-14}, "heat"),
    ({"volume_rel": 1e-9, "volume_rel_content": 1e-14}, "volume"),
    ({"salt_rel_content": 2e-12}, "salt"),
    ({"exchange_exact": False, "exchange_words_differ": {"Foxx_lat": 3}}, "word for word"),
    ({"exchange_fields": []}, "compared"),
    ({"exchange_fields": sorted(sd.EXCHANGE_FIELDS)[:-1]}, "compared"),
    ({"salt_rel_content": math.inf}, "salt"),
    ({"heat_rel": 1e-9, "heat_rel_content": math.inf}, "heat"),
])
def test_gate_refuses(over, match):
    with pytest.raises(AssertionError, match=match):
        xb.gate(_book(**over))
    book = _book(**over)
    with pytest.raises(AssertionError):
        xb.check(book)
    assert "gate" not in book


def test_book_without_compared_fields_is_refused():
    book = _book()
    del book["exchange_fields"]
    with pytest.raises(AssertionError, match="compared"):
        xb.gate(book)


def test_empty_exchange_report_is_not_exact():
    report = sd.ExchangeReport()
    assert not report.exact
    assert report.missing() == tuple(sd.EXCHANGE_FIELDS)


def test_zero_content_with_an_error_is_inf():
    assert sd._rel_to_content(0.0, 0.0) == 0.0
    assert sd._rel_to_content(1e-3, 0.0) == math.inf
    assert sd._rel_to_content(-2.0, 4.0) == 0.5


def test_zero_content_ocean_window_fails_closed():
    n, nl = 3, 2
    zeros = np.zeros((n, nl))
    w = sd.OceanWindow(seconds=1.0, area=np.ones(n), max_level_cell=np.full(n, nl, dtype=np.int32),
                       thickness_start=zeros, thickness_end=zeros, temperature_start=zeros, temperature_end=zeros,
                       salinity_start=zeros, salinity_end=zeros, imported_heat=np.ones(n), imported_water=np.ones(n))
    report = sd.check_ocean_window(w)
    assert report.volume == 0.0 and report.salt_content == 0.0
    assert report.volume_rel_to_content == math.inf and report.heat_rel_to_content == math.inf
    assert report.salt_rel_error == 0.0   # salt: no change, no import
    book = _book(volume_rel=report.volume_rel_error, volume_rel_content=report.volume_rel_to_content,
                 heat_rel=report.heat_rel_error, heat_rel_content=report.heat_rel_to_content)
    with pytest.raises(AssertionError):
        xb.gate(book)


# ------------------------------------------------------------------------------------------- copy mapper

PERM = np.array([4, 0, 3, 1], dtype=np.int64)   # ocean cell k sits under atmosphere cell PERM[k]


def test_copy_mapper_round_trip_and_zero_based():
    import cupy as cp   # the mapper works on the backend's arrays (numpy-backed on host)
    m = ha.CopyMapper.from_cell_map(6, PERM)
    assert not m.identity and m.n_ocean == 4 and m.n_atmosphere == 6
    assert int(m.ocean_cells.min()) == 0 and m.ocean_cells.tolist() == PERM.tolist()
    atm = cp.asarray(np.arange(10.0, 16.0))
    assert m.to_ocean(atm).tolist() == [14.0, 10.0, 13.0, 11.0]
    out = cp.full(6, -1.0)
    m.to_atmosphere(cp.asarray([1.0, 2.0, 3.0, 4.0]), out)
    assert out.tolist() == [2.0, 4.0, -1.0, 3.0, 1.0, -1.0]
    back = m.to_ocean(out)
    assert back.tolist() == [1.0, 2.0, 3.0, 4.0]
    where = cp.asarray([True, False, True, False])
    out2 = cp.full(6, -1.0)
    m.to_atmosphere(cp.asarray([1.0, 2.0, 3.0, 4.0]), out2, where=where)
    assert out2.tolist() == [-1.0, -1.0, -1.0, 3.0, 1.0, -1.0]


def test_copy_mapper_refuses_bad_maps():
    with pytest.raises(ValueError):
        ha.CopyMapper.from_cell_map(6, [0, 6])
    with pytest.raises(ValueError):
        ha.CopyMapper.from_cell_map(6, [1, 1])


def test_check_areas_follows_the_permutation_and_catches_a_mismatch():
    m = ha.CopyMapper.from_cell_map(6, PERM)
    atm = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ocean = 7.0 * atm[PERM]     # real(8) m2 over a unit-sphere area: one scale
    assert m.check_areas(atm, ocean) <= 1e-12
    bad = ocean.copy()
    bad[2] *= 1.01
    with pytest.raises(ConfigurationRefusal):
        m.check_areas(atm, bad)
    with pytest.raises(ConfigurationRefusal):    # the unpermuted order is not the mapper's
        m.check_areas(atm, 7.0 * atm[:4])


# ---------------------------------------------------------------------------------------------- refusals


def _namelist(tmp_path, body: str):
    path = tmp_path / "namelist.ocean"
    path.write_text(f"&run_modes\n    config_ocean_run_mode = 'forward'\n/\n{body}")
    return path


def test_namelist_naming_a_coupled_key_is_refused_even_at_the_default(tmp_path):
    from woof.hex.mpas_ocean import stream_io_v842
    default = stream_io_v842.default_config()
    key = "config_use_bulk_wind_stress"
    assert default[key] is False
    group = next(o["record"] for o in stream_io_v842.registry()["options"] if o["name"] == key)
    path = _namelist(tmp_path, f"&{group}\n    {key} = .false.\n/\n")
    with pytest.raises(ha.MpasOceanRefusal) as err:
        ha.ocean_config(namelist=path)
    assert key in str(err.value)
    # naming the coupled value, or not naming the key at all, is accepted
    ok = _namelist(tmp_path, f"&{group}\n    {key} = .true.\n/\n")
    assert ha.ocean_config(namelist=ok)[key] is True
    assert ha.ocean_config()[key] is True


def test_ocean_start_must_be_the_atmospheres():
    ha._check_start("2022-09-24_00:00:00", "2022-09-24T00:00:00", "the ocean's config_start_time")
    with pytest.raises(ha.MpasOceanRefusal) as err:
        ha._check_start("0001-01-01_00:00:00", "2022-09-24_00:00:00", "the ocean's config_start_time")
    assert "config_start_time" in str(err.value) and "2022-09-24_00:00:00" in str(err.value)


def test_land_under_the_coupled_ocean_is_refused_by_name():
    import cupy as cp   # the import works on the backend's arrays (numpy-backed on host)
    lists = ha.LISTS
    n = 4
    o2x = cp.zeros((n, len(lists["o2x"])))
    o2x[:, lists["o2x"].index("So_t")] = 290.0
    atm = ha.HexAtmosphere(ha.CopyMapper(n))
    sfc = {"xland": cp.full(n, 2.0), "sst": cp.zeros(n), "skintemp": cp.zeros(n)}
    assert atm.import_o2x(o2x, lists, sfc) == 0
    assert sfc["sst"].tolist() == [290.0] * n
    sfc["xland"][1] = 1.0
    with pytest.raises(ha.MpasOceanRefusal) as err:
        atm.import_o2x(o2x, lists, sfc)
    assert "global_init_v842" in err.value.declaration and "landmask" in str(err.value)


def test_missing_atmosphere_areas_are_refused_by_name():
    run = ha.MpasOceanCoupled({"coupling_seconds": 1800}, mapper=ha.CopyMapper(3), ocean=_FakeOcean(3))
    with pytest.raises(ha.MpasOceanRefusal) as err:
        run._start({"mesh": {"nCellsSolve": 3}}, 3)
    assert "areaCell" in str(err.value)


class _FakeOcean:
    def __init__(self, n):
        self.n_cells_solve = n
        self.opts = type("O", (), {"frazil_ice_active": False, "ocn_cpl_dt": 1800})()
        self.pools = {"mesh": {"areaCell": np.ones(n)}}


def test_books_file_is_emptied_for_a_fresh_run_and_rewritten_at_a_restart(tmp_path):
    path = tmp_path / "books.jsonl"
    path.write_text('{"window": 99}\n')
    run = ha.MpasOceanCoupled({"books": str(path)})
    run._reset_books_file()
    assert path.read_text() == ""
    run.books = [{"window": 1}, {"window": 2}]
    run._reset_books_file()
    assert [json.loads(line)["window"] for line in path.read_text().splitlines()] == [1, 2]


def test_receipt_without_seq_diag_or_exchange_key():
    run = ha.MpasOceanCoupled({})
    run.books = [_book(), {"window": 2}]
    r = run.receipt()
    assert r["exchange_exact"] is False
