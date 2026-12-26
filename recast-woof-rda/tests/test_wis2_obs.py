"""WIS2 observations for the 4dvar engine (fork; reconciliation plan, full WIS2)."""
from __future__ import annotations

import datetime as dt
import json
import sys
import types
from collections import Counter
from unittest import mock

import numpy as np
import pytest
import yaml

from woof_rda import cli
from woof_rda.config import load_and_validate_config, validate_fourdvar_config
from woof_rda.configs import CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import RefusedInputError
from woof_rda.obs import wis2_obs as W

wis2 = pytest.importorskip("woof.obs.wis2")

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 12, 11, 6, 0, tzinfo=UTC)
NAN = float("nan")


def _t(minutes_before: float) -> np.datetime64:
    return np.datetime64((T0 - dt.timedelta(minutes=minutes_before)).replace(tzinfo=None), "s")


def _surface(family, station, mins, t=NAN, td=NAN, rh=NAN, spd=NAN, wdir=NAN, p=NAN, elev=10.0):
    return wis2.Report(family=family, fm=12, station=station, name="", lat=36.0, lon=31.0, elev=elev, time=_t(mins),
                       received=_t(mins), p=np.array([p]), z=np.array([NAN]), t=[t], td=[td], rh=[rh], spd=[spd],
                       wdir=[wdir])


def _levels(family, station, mins, p, z, t, td, spd, wdir):
    n = len(p)
    return wis2.Report(family=family, fm=35, station=station, name="", lat=36.0, lon=31.0, elev=10.0, time=_t(mins),
                       received=_t(mins), p=np.array(p, float), z=np.array(z, float), t=t, td=td, rh=[NAN] * n,
                       spd=spd, wdir=wdir, level_time=np.array([_t(mins - 2 * i) for i in range(n)]),
                       surface=False)


def _reports():
    return [
        _surface("land", "17300", 20, t=290.0, td=280.0, spd=5.0, wdir=270.0, p=100500.0),
        _surface("land", "17302", 90, t=290.0),                      # before the surface window
        _surface("land", "17304", -10, t=290.0),                     # after t0
        _surface("ocean", "SHIP1", 30, t=288.0, rh=80.0, spd=3.0, wdir=0.0),
        _surface("scat", "metop", 40, spd=7.0, wdir=90.0),
        _levels("sonde", "17240", 60, [85000.0, 50000.0, NAN], [1500.0, NAN, 3000.0], [280.0, 255.0, 270.0],
                [275.0, 240.0, NAN], [10.0, 20.0, 15.0], [180.0, 270.0, 225.0]),
        _levels("aircraft", "AC1", 30, [30000.0], [NAN], [230.0], [NAN], [40.0], [270.0]),
        _levels("amv", "MSG", 15, [40000.0], [NAN], [NAN], [NAN], [25.0], [250.0]),
        _ro("GRAS", 10, [2000.0, 8000.0], [250.0, 110.0]),
        _ro("GRAS2", 200, [2000.0], [250.0]),                       # before the RO window (180 min)
    ]


def _ro(station, mins, z, n_val):
    rep = _levels("ro", station, mins, [NAN] * len(z), z, [NAN] * len(z), [NAN] * len(z), [NAN] * len(z),
                  [NAN] * len(z))
    rep.extras = {"refractivity": np.array(n_val, float)}
    rep.level_lat, rep.level_lon = np.array([36.0, 36.5])[:len(z)], np.array([31.0, 31.2])[:len(z)]
    return rep


def test_humidity_and_pressure_helpers():
    q = W.qv_from([290.0], [280.0], [NAN], [100000.0])[0]
    assert 0.0060 < q < 0.0064                      # Td 280 K at 1000 hPa
    assert W.qv_from([290.0], [NAN], [100.0], [100000.0])[0] == pytest.approx(
        W.qv_from([290.0], [290.0], [NAN], [100000.0])[0])
    assert W.dewpoint_from_rh(np.array([290.0]), np.array([100.0]))[0] == pytest.approx(290.0, abs=1e-6)
    assert W.station_pressure([NAN], [0.0])[0] == pytest.approx(101325.0)
    assert W.station_pressure([95000.0], [0.0])[0] == 95000.0


def test_surface_rows():
    rows = W.surface_rows(_reports(), (T0 - dt.timedelta(minutes=60)).timestamp(), T0.timestamp())
    assert list(rows["family"]) == ["land", "ocean", "scat"]
    assert rows["T2m_k"][0] == 290.0 and np.isnan(rows["T2m_k"][2]) and np.isnan(rows["qv2m"][2])
    assert rows["u10"][0] == pytest.approx(5.0) and rows["v10"][0] == pytest.approx(0.0, abs=1e-9)   # from the west
    assert rows["u10"][2] == pytest.approx(-7.0)                                                      # from the east
    assert rows["epoch"].max() <= T0.timestamp() and set(rows["split_withheld"]) <= {0, 1}
    assert list(rows["station"]) == ["land:17300", "ocean:SHIP1", "scat:metop"]


def test_level_rows_fill_height_and_pressure():
    rows = W.level_rows(_reports(), W.SOUNDING_FAMILIES, (T0 - dt.timedelta(hours=3)).timestamp(), T0.timestamp())
    assert len(rows["lat"]) == 3
    assert rows["pressure_pa"][0] == 85000.0 and rows["z_msl"][0] == 1500.0
    assert 5000.0 < rows["z_msl"][1] < 6000.0                     # ISA height of 500 hPa
    assert 65000.0 < rows["pressure_pa"][2] < 75000.0            # ISA pressure of 3000 m
    ac = W.level_rows(_reports(), W.AIRCRAFT_FAMILIES, (T0 - dt.timedelta(hours=3)).timestamp(), T0.timestamp())
    assert list(ac["family"]) == ["aircraft", "amv"] and np.isnan(ac["T_k"][1])


def test_build_wis2_writes_the_engines_files(tmp_path):
    def read(root, start, end, box, families):
        return [r for r in _reports() if r.family in families], Counter({"land_reports": 3})

    with mock.patch.object(wis2, "read_reports", side_effect=read) as rr:
        rec = W.build_wis2(T0, (25.0, 35.0, 30.0, 40.0), tmp_path, thin_km=0.0, root=object())
    first, second = rr.call_args_list
    assert first.args[3] == (30.0, 40.0, 25.0, 35.0)              # (south, north, west, east)
    assert set(first.args[4]) == set(W.ALL_FAMILIES) - {"ro"}
    assert first.args[1] == T0 - dt.timedelta(minutes=90)         # the other families' read is as before A4
    tag = "20261211T0600Z"
    sfc = np.load(tmp_path / f"surface_dense_wis2_{tag}.npz", allow_pickle=True)
    for k in ("split_withheld", "epoch", "lat", "lon", "T2m_k", "qv2m", "u10", "v10", "station", "in_da_window"):
        assert k in sfc
    raob = np.load(tmp_path / f"raob_wis2_{tag}.npz", allow_pickle=True)
    held = np.load(tmp_path / "verif" / f"raob_wis2_{tag}.npz", allow_pickle=True)
    assert len(raob["lat"]) + len(held["lat"]) == 3
    for k in ("pressure_pa", "z_msl", "u", "v", "T_k", "Td_k"):
        assert k in raob
    ac = np.load(tmp_path / f"acars_wis2_{tag}.npz", allow_pickle=True)
    assert "z_m" in ac and "in_da_window" in ac
    ro = np.load(tmp_path / f"ro_wis2_{tag}.npz", allow_pickle=True)          # "RDA anywhere" A4
    assert list(ro["z_msl"]) == [2000.0, 8000.0] and list(ro["refractivity_n"]) == [250.0, 110.0]
    assert list(ro["lat"]) == [36.0, 36.5] and len(set(ro["profile"])) == 1 and set(ro["family"]) == {"ro"}
    assert ro["split_withheld"][0] == ro["split_withheld"][1] == W.is_holdout(ro["profile"][0])
    assert rec["written"]["ro"]["profiles"] == 1 and rec["ro_window_min"] == 180
    assert second.args[1] == T0 - dt.timedelta(minutes=180) and second.args[4] == ("ro",)  # RO, its own window
    assert json.loads((tmp_path / f"wis2_{tag}.json").read_text())["holdout_pct"] == 20
    # the engine reads the train files, never verif/
    assert R._find_first(tmp_path, ("surface_dense_*.npz",)).name == f"surface_dense_wis2_{tag}.npz"


def test_holdout_is_the_asos_rule():
    from woof_rda.obs.build_cycle_obs import HOLDOUT_SALT
    import hashlib

    ids = [f"land:{i:05d}" for i in range(2000)]
    frac = np.mean([W.is_holdout(s) for s in ids])
    assert 0.17 < frac < 0.23
    h = hashlib.sha256(f"{HOLDOUT_SALT}land:00001".encode()).hexdigest()
    assert W.is_holdout("land:00001") == ((int(h[:8], 16) % 10000) < 2000)


def test_build_wis2_refuses_unknown_families(tmp_path):
    with pytest.raises(RefusedInputError, match="families"):
        W.build_wis2(T0, (25.0, 35.0, 30.0, 40.0), tmp_path, families=("land", "radar"), root=object())


def test_upstream_recipes_still_refuse_raob():
    cfg, _, _ = load_and_validate_config("4dvar", background="rrfs", verify_lock=True)
    cfg = dict(cfg, observations=dict(cfg["observations"], include_raob=True))
    with pytest.raises(RefusedInputError, match="POLICY REFUSAL: include_raob"):
        validate_fourdvar_config(cfg)


@pytest.mark.parametrize("region", ["europe", "southern_africa"])
def test_the_fork_recipes_read_wis2(region):
    path = CONFIGS_DIR / FORK_RECIPES[("4dvar", region)]
    cfg, _, _ = load_and_validate_config("4dvar", background="ifs", config_arg=path, verify_lock=True)
    o = cfg["observations"]
    assert o["include_raob"] is True and o["include_acars"] is True
    assert cfg["stage1_synoptic"]["weights"]["w_upper_tq"] > 0 and cfg["stage2_storm"]["weights"]["w_upper_tq"] > 0
    assert yaml.safe_load(path.read_text())["observations"]["include_mrms"] is False


def test_upper_air_merge():
    from test_fourdvar import _make_numpy_cupy_shim

    fake_cp, wrap = _make_numpy_cupy_shim()
    fake_all7 = types.ModuleType("woof_rda.engines.fourdvar.all7_obs_operators_gpu")
    fake_all7.UpperAir3DObs = lambda **kw: types.SimpleNamespace(**kw)

    def _concat(interps, nv):
        return types.SimpleNamespace(nObs=sum(i.nObs for i in interps), nVert=nv)

    fake_all7._concat_interp3d = _concat

    def _obs(n, tag, counts):
        return types.SimpleNamespace(interp=types.SimpleNamespace(nObs=n, nVert=59),
                                     **{k: wrap(np.full(n, tag, np.float32)) for k in (
                                         "u_obs", "v_obs", "t_obs", "qv_obs", "inv_sig_uv", "inv_sig_t", "inv_sig_qv",
                                         "w_uv", "w_t", "w_qv")}, counts=counts)

    vad, w2 = _obs(2, 1.0, {"vad": 2}), _obs(3, 2.0, {"raob": 2, "acars": 1})
    geom = types.SimpleNamespace(nVert=59)
    # the fork's WIS2 upper air merges through upstream's _merge_upper_air (1.2.8)
    assert (R._merge_upper_air(vad, None, geom) is vad and R._merge_upper_air(None, w2, geom) is w2
            and R._merge_upper_air(None, None, geom) is None)
    with mock.patch.dict(sys.modules, {"cupy": fake_cp, "woof_rda.engines.fourdvar.all7_obs_operators_gpu": fake_all7}):
        both = R._merge_upper_air(vad, w2, geom)
    assert both.interp.nObs == 5 and list(both.u_obs) == [1, 1, 2, 2, 2]
    assert both.counts == {"vad": 2, "raob": 2, "acars": 1}


def test_wis2_upper_air_is_off_without_the_keys(tmp_path):
    assert R._load_wis2_upper_air(tmp_path, None, None, 0.0, T0, {}, tmp_path / "bg.nc") is None
    assert R._load_wis2_upper_air(None, None, None, 0.0, T0, {"include_raob": True}, tmp_path / "bg.nc") is None


def test_the_multi_card_driver_refuses_wis2_upper_air(tmp_path, monkeypatch):
    D = pytest.importorskip("woof_rda.engines.fourdvar.distributed_4dvar")
    # The Metal refusal of the whole driver fires first; this test is about the observation refusal.
    monkeypatch.setattr(D, "refuse_on_metal", lambda *a, **k: None)
    with pytest.raises(RefusedInputError, match="run on one card"):
        D.run_distributed_phase_da(routing={}, obs_win_dir=tmp_path, aux_obs_root=None, gpu_ids=[0, 1],
                                   cfg={"observations": {"include_raob": True}}, run_dir=tmp_path / "r")


def test_the_cli_door(capsys):
    assert cli.main(["--help"]) == 0
    assert "build-wis2" in capsys.readouterr().out
    assert cli.main(["build-wis2", "--t0", "2026-12-11T06:00Z", "--bounds", "35,25,30,40", "--out-dir", "x"]) == 3
