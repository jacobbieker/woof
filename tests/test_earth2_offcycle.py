"""Off-cycle Earth-2 analyses: the background plan and blend, the SST days, the observation bins, the
receipt flags and AIDA's planned background in the runner.

No optional runtime, model, download or device is used: Earth2Studio and torch are stand-ins; numpy and
xarray are real.
"""
from datetime import datetime, timedelta
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from woof import earth2_background as bg, earth2_run, earth2_runner

IFS = {"step": 3, "max": 144, "step_beyond": 6, "max_beyond": 360}
T = datetime(2026, 11, 5, 7, 40)


# --------------------------------------------------------------------------- background plan
def test_a_six_hour_cycle_is_the_exact_analysis():
    plan = bg.background_plan(datetime(2026, 11, 5, 0), cycle_hours=6, grid=IFS)
    assert (plan["mode"], plan["init"], plan["leads_hours"], plan["weights"]) == (
        "exact", "2026-11-05T00:00:00", [0], [1.0])


def test_a_lead_landing_on_the_time_is_taken_alone():
    plan = bg.background_plan(datetime(2026, 11, 5, 3), cycle_hours=6, grid=IFS)
    assert (plan["mode"], plan["init"], plan["leads_hours"]) == ("lead", "2026-11-05T00:00:00", [3])


def test_a_minute_time_blends_the_bracketing_leads_of_the_latest_init():
    plan = bg.background_plan(T - timedelta(hours=6), cycle_hours=6, grid=IFS)
    assert (plan["mode"], plan["init"], plan["leads_hours"]) == ("interpolated", "2026-11-05T00:00:00", [0, 3])
    assert plan["weights"] == [pytest.approx(4 / 9, abs=1e-6), pytest.approx(5 / 9, abs=1e-6)]


def test_past_the_three_hourly_leads_the_six_hourly_ones_bracket():
    init = datetime(2026, 11, 1)
    plan = bg.background_plan(init + timedelta(hours=148), cycle_hours=6, grid=IFS, init=init)
    assert plan["leads_hours"] == [144, 150] and plan["weights"][1] == pytest.approx(4 / 6, abs=1e-6)


def test_named_leads_interpolate_across_an_exact_lead():
    init = datetime(2026, 11, 4, 18)
    plan = bg.background_plan(datetime(2026, 11, 5), cycle_hours=6, grid=IFS, init=init, leads=(3, 9))
    assert plan["mode"] == "interpolated" and plan["weights"] == [0.5, 0.5]


@pytest.mark.parametrize("kwargs,match", [
    ({"init": datetime(2026, 11, 5, 3)}, "not on the 6 h cycle clock"),
    ({"init": datetime(2026, 11, 5, 6)}, "after the valid time"),
    ({"leads": (1, 2)}, "not a published lead"),
    ({"leads": (6, 9)}, "do not bracket")])
def test_a_plan_that_cannot_give_the_time_is_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        bg.background_plan(datetime(2026, 11, 5, 1, 40), cycle_hours=6, grid=IFS, **kwargs)


# --------------------------------------------------------------------------- blend
def test_instantaneous_fields_blend_linearly_and_totals_as_rates():
    low = np.array([[0.0, 10.0], [3.0, 3.0]])
    high = np.array([[10.0, 20.0], [12.0, 12.0]])
    out, kinds = bg.blend(low, high, 0.25, ["t2m", "tp"], periods=(3, 6), target_period=3)
    np.testing.assert_allclose(out[0], [2.5, 12.5])
    # 3 mm over 3 h is 1 mm/h; 12 mm over 6 h is 2 mm/h; a quarter of the way: 1.25 mm/h over 3 h
    np.testing.assert_allclose(out[1], [3.75, 3.75])
    assert kinds["t2m"].startswith("instantaneous") and kinds["tp"].startswith("accumulated")


def test_a_total_with_its_own_period_keeps_it():
    out, _ = bg.blend(np.array([[6.0]]), np.array([[12.0]]), 0.5, ["tp06"])
    np.testing.assert_allclose(out, [[9.0]])


def test_a_blend_of_mismatched_shapes_is_refused():
    with pytest.raises(ValueError, match="shapes"):
        bg.blend(np.zeros((2, 3)), np.zeros((2, 4)), 0.5, ["t2m", "u10m"])


# --------------------------------------------------------------------------- sst
def test_sst_days_bracket_at_noon_and_hold_when_the_later_is_missing():
    assert bg.sst_plan(datetime(2026, 11, 4, 12)) == {"mode": "exact", "days": ["2026-11-04"], "weights": [1.0]}
    plan = bg.sst_plan(datetime(2026, 11, 4, 1, 40))
    assert plan["days"] == ["2026-11-03", "2026-11-04"]
    assert plan["weights"][1] == pytest.approx((13 + 40 / 60) / 24, abs=1e-6)
    held = bg.sst_plan(datetime(2026, 11, 4, 18), published=lambda day: day.day != 5)
    assert held == {"mode": "held", "days": ["2026-11-04"], "weights": [1.0], "missing": "2026-11-05"}


# --------------------------------------------------------------------------- observation bins
def _hours(first, count):
    return [(first + timedelta(hours=index), index) for index in range(count)]


def test_at_a_whole_hour_the_bins_are_earth2studios_own():
    for valid in (datetime(2026, 11, 5, 6), datetime(2026, 11, 5, 3)):
        hours = _hours(valid - timedelta(hours=4), 9)
        expected = [(hour, value) for hour, value in hours
                    if valid - timedelta(hours=2) < hour <= valid + timedelta(hours=2)]
        assert bg.aida_bins(hours, valid) == expected


def test_at_0740_the_file_with_the_0900_reports_is_kept_and_the_0600_file_dropped():
    hours = _hours(datetime(2026, 11, 5, 4), 8)
    kept = [hour.hour for hour, _ in bg.aida_bins(hours, T)]
    assert kept == [7, 8, 9, 10]
    # At 07:30 the window ends at 09:00 exactly: the 10 file (09:00 onwards) lies outside it.
    assert [hour.hour for hour, _ in bg.aida_bins(hours, datetime(2026, 11, 5, 7, 30))] == [7, 8, 9]


def test_healda_off_the_clock_runs_at_the_nearest_clock_time():
    assert bg.nearest_on_clock(T, 3) == datetime(2026, 11, 5, 9)            # 07:40 -> 09:00 (80 min away)
    assert bg.nearest_on_clock(datetime(2026, 11, 5, 7, 20), 3) == datetime(2026, 11, 5, 6)
    assert bg.nearest_on_clock(datetime(2026, 11, 5, 7, 30), 3) == datetime(2026, 11, 5, 6)  # a tie: earlier
    assert bg.nearest_on_clock(datetime(2026, 11, 5, 22, 30), 3) == datetime(2026, 11, 5, 21)
    assert bg.nearest_on_clock(datetime(2026, 11, 5, 23, 0), 3) == datetime(2026, 11, 6, 0)


def test_the_archive_cycle_is_healdas_file_rule():
    times = np.array(["2026-11-05T02:59", "2026-11-05T03:00", "2026-11-05T08:59", "NaT"], dtype="datetime64[ns]")
    cycles = bg.archive_cycle(times)
    assert cycles[:3].tolist() == np.array(["2026-11-05T00:00", "2026-11-05T06:00", "2026-11-05T06:00"],
                                           dtype="datetime64[ns]").tolist()
    assert np.isnat(cycles[3])


def test_a_shifted_frame_keeps_each_reports_offset_and_refiles_it():
    import pandas as pd
    frame = pd.DataFrame({"time": pd.to_datetime(["2026-11-05T07:40", "2026-11-05T10:39", "2026-11-05T04:41"]),
                          "cycle_time": pd.to_datetime(["2026-11-05T06:00", "2026-11-05T12:00", "2026-11-05T06:00"]),
                          "report_time": pd.to_datetime(["2026-11-05T07:30", "2026-11-05T10:30", "2026-11-05T04:30"]),
                          "lat": [1.0, 2.0, 3.0]})
    frame.attrs["request_time"] = np.array([np.datetime64(T, "ns")])
    anchor = bg.nearest_on_clock(T, 3)
    moved = bg.shift_frame(frame, anchor - T, anchor)
    assert (moved["time"] - frame["time"]).eq(pd.Timedelta(minutes=80)).all()
    assert (moved["report_time"] - frame["report_time"]).eq(pd.Timedelta(minutes=80)).all()
    assert moved["time"].iloc[0] == pd.Timestamp("2026-11-05T09:00")
    # 09:00 opens the 12 UTC file (HealDA's rule: [cycle - 3 h, cycle + 3 h)); 06:01 stays in the 06 UTC one.
    assert moved["cycle_time"].tolist() == [pd.Timestamp("2026-11-05T12:00"), pd.Timestamp("2026-11-05T12:00"),
                                            pd.Timestamp("2026-11-05T06:00")]
    assert moved["lat"].tolist() == [1.0, 2.0, 3.0] and frame["time"].iloc[0] == pd.Timestamp(T)
    assert moved["cycle_time"].dtype == frame["cycle_time"].dtype
    micro = frame.astype({"cycle_time": "datetime64[us]"})
    assert bg.shift_frame(micro, anchor - T, anchor)["cycle_time"].dtype == np.dtype("datetime64[us]")
    assert moved.attrs["request_time"].tolist() == np.array([np.datetime64(anchor, "ns")]).tolist()


def test_the_runner_runs_healda_off_the_clock_at_the_nearest_clock_time():
    import pandas as pd
    frame = pd.DataFrame({"time": pd.to_datetime(["2026-11-05T07:40"]),
                          "cycle_time": pd.to_datetime(["2026-11-05T06:00"])})
    frames, record, model_time = earth2_runner._healda_clock({"init": T.isoformat()}, [frame, None])
    assert model_time == datetime(2026, 11, 5, 9) and frames[1] is None
    assert frames[0]["time"].iloc[0] == pd.Timestamp("2026-11-05T09:00")
    assert record["shift_minutes"] == 80 and "nearest three-hour time" in record["binning"]
    same, record, model_time = earth2_runner._healda_clock({"init": "2026-11-05T06:00:00"}, [frame])
    assert same[0] is frame and model_time is None and "archive files" in record["binning"]


def test_the_training_times_of_day():
    assert not bg.time_of_day_out_of_training("HealDAv2", datetime(2026, 11, 5, 6))
    assert bg.time_of_day_out_of_training("HealDAv2", datetime(2026, 11, 5, 9))
    assert bg.time_of_day_out_of_training("HealDAv2", T)
    assert not bg.time_of_day_out_of_training("AIDA", datetime(2026, 11, 5, 9))
    assert bg.time_of_day_out_of_training("AIDA", T)


# --------------------------------------------------------------------------- the observation block
def test_an_aida_analysis_at_0740_plans_two_updates_from_the_00z_ifs_ens_leads():
    model_id, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations(model_id, row, T)
    assert (obs["assimilation_steps"], obs["background_lead_hours"], obs["window_hours"]) == (2, -6, [-5, 2])
    plan = obs["background_plan"]
    assert (plan["source"], plan["init"], plan["leads_hours"], plan["mode"]) == (
        "ifs-ens", "2026-11-05T00:00:00", [0, 3], "interpolated")
    assert obs["time_of_day_out_of_training"] is True


def test_an_on_cycle_aida_analysis_keeps_its_exact_background():
    model_id, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations(model_id, row, datetime(2026, 11, 5, 9))
    assert obs["assimilation_steps"] == 3 and obs["background_plan"]["mode"] == "exact"
    assert obs["background_plan"]["init"] == "2026-11-05T00:00:00"
    assert obs["time_of_day_out_of_training"] is False


def test_a_gfs_background_is_opt_in_and_an_unknown_one_refused():
    model_id, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations(model_id, row, T, background="gfs")
    assert obs["background_plan"]["leads_hours"] == [1, 2] and obs["background_plan"]["source"] == "gfs"
    assert "OUT OF AIDA'S TRAINING DISTRIBUTION" in obs["background_choices"]["gfs"]["note"]
    with pytest.raises(ValueError, match="known: gfs, ifs-ens, woof:"):
        earth2_run.analysis_observations(model_id, row, T, background="era5")


def test_the_half_width_may_narrow_but_not_widen():
    model_id, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations(model_id, row, T, half_width=1.0)
    assert (obs["half_width_hours"], obs["trained_half_width_hours"]) == (1.0, 1.5)
    with pytest.raises(ValueError, match="at most"):
        earth2_run.analysis_observations(model_id, row, T, half_width=2)
    model_id, row = earth2_run.resolve_model("healda-v2")
    with pytest.raises(ValueError, match="fixed"):
        earth2_run.analysis_observations(model_id, row, T, half_width=2)


def test_healda_off_cycle_is_flagged_and_takes_no_background():
    model_id, row = earth2_run.resolve_model("healda-v2")
    obs = earth2_run.analysis_observations(model_id, row, T)
    assert obs["time_of_day_out_of_training"] is True and "background_plan" not in obs
    with pytest.raises(ValueError, match="takes no background"):
        earth2_run.analysis_observations(model_id, row, T, background="gfs")


def test_a_woof_forecast_background_plans_on_its_own_leads(tmp_path):
    receipt = {"cycle": "2026-11-05T00:00:00",
               "runner": {"files": [{"member": 0, "lead_hours": hours, "path": f"f{hours}.nc"}
                                    for hours in (0, 6, 12)]}}
    (tmp_path / earth2_run.RECEIPT).write_text(json.dumps(receipt))
    model_id, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations(model_id, row, T, background=f"woof:{tmp_path}")
    plan = obs["background_plan"]
    assert (plan["init"], plan["leads_hours"], plan["mode"]) == ("2026-11-05T00:00:00", [0, 6], "interpolated")
    assert plan["weights"][1] == pytest.approx((1 + 40 / 60) / 6, abs=1e-6)
    with pytest.raises(ValueError, match="differs from the woof forecast's own init"):
        earth2_run.analysis_observations(model_id, row, T, background=f"woof:{tmp_path}",
                                         background_init="2026-11-04T18")
    with pytest.raises(ValueError, match="name the forecast"):
        earth2_run.analysis_observations(model_id, row, T, background="woof")


# --------------------------------------------------------------------------- runner: AIDA's planned background
@pytest.fixture
def stand_ins(monkeypatch):
    calls = {}
    modules = {name: ModuleType(name) for name in
               ("earth2studio", "earth2studio.data", "earth2studio.lexicon", "earth2studio.models",
                "earth2studio.models.da", "earth2studio.models.da.aida", "torch")}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    modules["earth2studio.models.da"].aida = modules["earth2studio.models.da.aida"]
    modules["earth2studio.models.da.aida"]._prepare_packed = "installed"
    modules["earth2studio.lexicon"].IFSLexicon = SimpleNamespace(VOCAB={"t2m": "2t", "z500": "z::500"})
    modules["earth2studio.lexicon"].GFSLexicon = SimpleNamespace(VOCAB={"t2m": "TMP::2 m above ground"})

    class Source:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
    modules["earth2studio.data"].IFS_ENS_FX = Source
    modules["earth2studio.data"].GFS_FX = Source
    modules["earth2studio.data"].OISST = Source
    lat, lon = [10.0, 0.0], [0.0, 90.0]

    def fetch_data(source, time, variable, lead_time, target_grid):
        calls.setdefault("fetched", []).append((source.kwargs, list(variable), lead_time.tolist(), time.tolist()))
        leads = np.asarray(lead_time)
        base = np.arange(len(leads), dtype=float)[None, :, None, None, None] * 10.0
        values = np.broadcast_to(base, (1, len(leads), len(variable), 2, 2)).copy()
        if "lag_days" in source.kwargs:  # an SST day: its day of month
            values[:] = np.asarray(time).astype("datetime64[D]").astype(object)[0].day
        return xr.DataArray(values, dims=("time", "lead_time", "variable", "lat", "lon"),
                            coords={"time": time, "lead_time": leads, "variable": list(variable),
                                    "lat": lat, "lon": lon})
    calls["fetch_data"] = fetch_data
    return calls


def _signatures():
    lead = np.array([np.timedelta64(-6, "h")])
    sig = lambda names: xr.DataArray(np.zeros((1, len(names))), dims=("lead_time", "variable"),
                                     coords={"lead_time": lead, "variable": names})
    return [sig(["z500", "t2m"]), sig(["sst"])], lead.astype("timedelta64[ns]")


def test_the_runner_blends_the_ifs_leads_and_relabels_them_to_the_analysis(stand_ins):
    model_id, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations(model_id, row, T)
    signatures, lead = _signatures()
    init = np.array([np.datetime64(T)], dtype="datetime64[ns]")
    background, sst, record = earth2_runner._planned_aida_background(
        obs["background_plan"], obs, signatures, init, lead, stand_ins["fetch_data"], lambda sig: "grid")
    assert background.dims == ("time", "lead_time", "variable", "lat", "lon") and background.shape == (1, 1, 2, 2, 2)
    np.testing.assert_allclose(background.values, 10.0 * 5 / 9, atol=1e-4)  # lead 0 is 0, lead 3 is 10
    assert background.time.values[0] == np.datetime64(T) and background.lead_time.values[0] == lead[0]
    kwargs, variables, leads, times = stand_ins["fetched"][0]
    assert kwargs == {"source": "google", "member": 1} and leads == [0, 3 * 3600 * 10**9]
    # SST: background valid 01:40, lagged a day: 2026-11-04 01:40, between the 3rd and 4th at noon
    assert record["sst"]["days"] == ["2026-11-03", "2026-11-04"] and record["sst"]["lag_days"] == 1
    w = record["sst"]["weights"][1]
    np.testing.assert_allclose(sst.values, 3 * (1 - w) + 4 * w, atol=1e-4)
    assert record["plan"]["mode"] == "interpolated" and record["kinds"] == ["instantaneous: linear"]


def test_a_gfs_background_missing_a_field_is_refused_before_fetching(stand_ins):
    model_id, row = earth2_run.resolve_model("aida")
    obs = earth2_run.analysis_observations(model_id, row, T, background="gfs")
    signatures, lead = _signatures()
    init = np.array([np.datetime64(T)], dtype="datetime64[ns]")
    with pytest.raises(ValueError, match=r"no \['z500'\]"):
        earth2_runner._planned_aida_background(obs["background_plan"], obs, signatures, init, lead,
                                               stand_ins["fetch_data"], lambda sig: "grid")
    assert "fetched" not in stand_ins


def test_off_the_hour_the_update_files_are_chosen_relative_to_the_update(stand_ins):
    import contextlib
    wrapper = sys.modules["earth2studio.models.da.aida"]
    request = {"init": T.isoformat()}
    seen = {}

    class Runtime:
        device = "cpu"

        def prepare_observations(self, source, hours, valid_time, max_observations=None):
            seen[valid_time] = [hour.hour for hour, _ in hours]
            return "prepared"
    with contextlib.ExitStack() as stack:
        record = earth2_runner._aida_windows(SimpleNamespace(), {"half_width_hours": 1.5}, request, stack)
        assert wrapper._prepare_packed is not "installed"
        wrapper._prepare_packed(Runtime(), "adpsfc", _hours(datetime(2026, 11, 5, 4), 8), T, None)
    assert wrapper._prepare_packed == "installed" and seen[T] == [7, 8, 9, 10]
    assert record["half_width_hours"] == 1.5 and "relative to the update" in record["observation_binning"]
    with contextlib.ExitStack() as stack:
        record = earth2_runner._aida_windows(SimpleNamespace(), {}, {"init": "2026-11-05T06:00:00"}, stack)
        assert wrapper._prepare_packed == "installed" and "Earth2Studio" in record["observation_binning"]


def test_a_woof_forecast_background_is_read_from_its_run_receipt(tmp_path):
    lat, lon = np.array([1.0, 0.0]), np.array([0.0, 1.0, 2.0])
    files = []
    for hours in (0, 6):
        path = tmp_path / f"f{hours}.nc"
        xr.Dataset({"t2m": (("lat", "lon"), np.full((2, 3), 280.0 + hours))},
                   coords={"lat": lat, "lon": lon}).to_netcdf(path)
        files.append({"member": 0, "lead_hours": hours, "path": str(path)})
    (tmp_path / earth2_run.RECEIPT).write_text(json.dumps({"cycle": "2026-11-05T00:00:00",
                                                           "runner": {"files": files}}))
    plan = {"source": f"woof:{tmp_path}", "init": "2026-11-05T00:00:00", "leads_hours": [0, 6]}
    signature = SimpleNamespace(coords={"lat": SimpleNamespace(values=lat), "lon": SimpleNamespace(values=lon)})
    fields = earth2_runner._woof_background(plan, ["t2m"], signature)
    assert fields.shape == (1, 2, 1, 2, 3) and float(fields[0, 1, 0, 0, 0]) == 286.0
    with pytest.raises(ValueError, match=r"lacks the background's \['skt'\]"):
        earth2_runner._woof_background(plan, ["t2m", "skt"], signature)
