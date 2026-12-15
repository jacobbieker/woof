"""``woof fire-whatif``: scenario contract, per-scenario configs, budget and the comparison (host only)."""
import json
import tomllib

import numpy as np
import pytest

from woof import fire_whatif as W

CASE = """\
[grid]
nx = 4
ny = 3

[fire]
ifire = 2
sr_x = 2
sr_y = 2
fire_static = "fire-static.npz"
fire_suppression = "old.toml"
"""


def _case(tmp_path, scenarios):
    (tmp_path / "case.toml").write_text(CASE)
    (tmp_path / "fire-static.npz").write_bytes(b"")
    (tmp_path / "road.toml").write_text('[[line]]\nkind = "road"\npoints = [[0, 0], [0, 100]]\n')
    path = tmp_path / "whatif.toml"
    path.write_text(scenarios)
    return path


SCENARIOS = """\
schema = "woof-fire-whatif-v1"
config = "case.toml"
route = "go"

[budget]
dozer_type1 = 2
retardant_gallons = 3000.0

[[scenario]]
name = "road"
plan = "road.toml"

[[scenario]]
name = "dozers"
[[scenario.resource]]
type = "dozer_type1"
count = 2
points = [[0, 0], [0, 500]]
[[scenario.drop]]
agent = "retardant"
gallons = 2500.0
time = 60.0
points = [[10, 0], [10, 200]]
width_m = 20.0
"""


def test_prepare_writes_a_config_and_plan_per_scenario(tmp_path):
    doc = W.load_scenarios(_case(tmp_path, SCENARIOS))
    runs = W.prepare(doc, tmp_path / "out")
    assert [r["name"] for r in runs] == ["baseline", "road", "dozers"]
    configs = {r["name"]: tomllib.loads((tmp_path / "out" / r["name"] / "config.toml").read_text()) for r in runs}
    # Relative inputs are anchored beside the case; the baseline carries no plan.
    assert configs["baseline"]["fire"]["fire_static"] == str((tmp_path / "fire-static.npz").resolve())
    assert "fire_suppression" not in configs["baseline"]["fire"]
    assert configs["road"]["fire"]["fire_suppression"] == str((tmp_path / "road.toml").resolve())
    inline = tomllib.loads((tmp_path / "out" / "dozers" / "plan.toml").read_text())
    assert inline["resource"][0]["count"] == 2 and inline["schema"] == "woof-fire-suppression-v1"
    use = runs[2]["budget_use"]
    assert use["dozer_type1"] == 2 and use["retardant_gallons"] == 2500.0
    assert configs["baseline"]["grid"] == {"nx": 4, "ny": 3}


def test_a_scenario_over_budget_is_refused_before_anything_runs(tmp_path):
    doc = W.load_scenarios(_case(tmp_path, SCENARIOS.replace("count = 2", "count = 3")))
    with pytest.raises(ValueError, match="3 dozer_type1, over the budget's 2"):
        W.prepare(doc, tmp_path / "out")
    assert not (tmp_path / "out" / "baseline").exists()


@pytest.mark.parametrize("text, message", [
    ('config = "case.toml"\n[[scenario]]\nname = "baseline"\nplan = "road.toml"\n', "taken"),
    ('config = "case.toml"\n[[scenario]]\nname = "a/b"\nplan = "road.toml"\n', "plain"),
    ('config = "case.toml"\n[[scenario]]\nname = "a"\n', "either plan"),
    ('config = "case.toml"\nroute = "run"\n[[scenario]]\nname = "a"\nplan = "road.toml"\n', "route"),
    ('[[scenario]]\nname = "a"\nplan = "road.toml"\n', "config"),
    ('config = "case.toml"\n', "at least one"),
    ('config = "case.toml"\nmembers = 3\n[[scenario]]\nname = "a"\nplan = "road.toml"\n', "unknown keys"),
    ('config = "case.toml"\n[budget]\nretardant = 3\n[[scenario]]\nname = "a"\nplan = "road.toml"\n',
     "budget.*unknown keys"),
    ('config = "case.toml"\n[budget]\ncrew_type1 = -1\n[[scenario]]\nname = "a"\nplan = "road.toml"\n',
     "at least 0"),
])
def test_scenario_file_refusals_name_the_problem(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        W.load_scenarios(_case(tmp_path, text))


def test_fire_ideal_command_reads_inputs_beside_the_case(tmp_path):
    doc = W.load_scenarios(_case(tmp_path, 'config = "case.toml"\nsounding = "snd"\n'
                                           '[[scenario]]\nname = "a"\nplan = "road.toml"\n'))
    command = W._command(doc, tmp_path / "out" / "a" / "config.toml", tmp_path / "out" / "a")
    assert command[2:4] == ["woof", "fire-ideal"]
    assert command[command.index("--input-directory") + 1] == str(tmp_path.resolve())
    assert command[command.index("--sounding") + 1] == str((tmp_path / "snd").resolve())


def _history(path, area, tign, mask=None, breach=None, *, minute):
    import netCDF4
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.DX = 100.0
        ds.DY = 100.0
        ds.createDimension("Time", None)
        ds.createDimension("DateStrLen", 19)
        ds.createDimension("west_east", 2)
        ds.createDimension("south_north", 2)
        ds.createDimension("west_east_subgrid", 4)
        ds.createDimension("south_north_subgrid", 4)
        times = ds.createVariable("Times", "S1", ("Time", "DateStrLen"))
        times[0] = np.array(list(f"2024-07-20_20:{minute:02d}:00"), dtype="S1")
        fields = dict(FIRE_AREA=area, TIGN_G=tign, FGRNHFX=area * 1000.0, FGRNQFX=area * 10.0)
        if mask is not None:
            fields.update(FIRE_SUPP_MASK=mask, FIRE_SUPP_BREACH_T=breach)
        for name, value in fields.items():
            ds.createVariable(name, "f4", ("Time", "south_north_subgrid", "west_east_subgrid"))[0] = value


def test_compare_reports_saved_area_delay_heat_and_line_state(tmp_path):
    base_area = np.zeros((4, 4))
    base_area[:, :3] = 1.0
    supp_area = np.zeros((4, 4))
    supp_area[:, :2] = 1.0
    tign = np.full((4, 4), 600.0)
    late = np.full((4, 4), 660.0)
    mask = np.zeros((4, 4))
    mask[:, 2] = 1.0
    breach = np.full((4, 4), -1.0)
    for name, area, t in (("baseline", base_area, tign), ("road", supp_area, late)):
        for minute in (0, 10):
            m = None if name == "baseline" else mask
            b = None if name == "baseline" else breach
            _history(tmp_path / name / "run" / f"wrfout_d01_2024-07-20_20_{minute:02d}_00",
                     area if minute else 0 * area, t, m, b, minute=minute)
    runs = [dict(name="baseline", directory=str(tmp_path / "baseline")),
            dict(name="road", directory=str(tmp_path / "road"), plan="road.toml")]
    report, maps = W.compare(runs)
    cell = 50.0 * 50.0                           # 100 m atmosphere cells over a 2x fire refinement
    road = report["scenarios"]["road"]["final"]
    assert road["burnt_area_m2"] == 8 * cell and road["area_saved_m2"] == 4 * cell
    assert road["burnt_fraction_of_baseline"] == pytest.approx(8 / 12)
    assert road["arrival_delay_mean_s"] == 60.0
    assert road["line_nodes"] == 4 and road["breached_nodes"] == 0 and road["held"] is True
    assert road["sensible_heat_j"] == pytest.approx(0.5 * 8 * cell * 1000.0 * 600.0)
    W.write_maps(tmp_path / "whatif.nc", maps)
    import netCDF4
    with netCDF4.Dataset(tmp_path / "whatif.nc") as ds:
        assert list(ds["scenario"][:]) == ["baseline", "road"]
        assert int(ds["burnt"][1].sum()) == 8 and int(ds["supp_mask"][1].sum()) == 4
    json.dumps(report, allow_nan=False)
    assert "road" in "\n".join(W.summary_lines(report))


def test_go_command_keeps_products_none_ahead_of_extra_args(tmp_path):
    doc = W.load_scenarios(_case(tmp_path, 'config = "case.toml"\nroute = "go"\nextra_args = ["--products", "all"]\n'
                                           '[[scenario]]\nname = "a"\nplan = "road.toml"\n'))
    command = W._command(doc, tmp_path / "c.toml", tmp_path)
    assert command[-4:] == ["--products", "none", "--products", "all"]


def test_a_finished_run_is_reused_only_while_its_inputs_are_unchanged(tmp_path):
    doc = W.load_scenarios(_case(tmp_path, SCENARIOS))
    runs = W.prepare(doc, tmp_path / "out")
    road = runs[1]
    marker = tmp_path / "out" / "road" / "whatif-run.json"
    marker.write_text(json.dumps(dict(returncode=0, inputs_sha256=W.inputs_sha256(doc, road))))
    assert W.finished(doc, road)["returncode"] == 0
    (tmp_path / "road.toml").write_text('[[line]]\nkind = "road"\npoints = [[0, 0], [0, 200]]\n')
    assert W.finished(doc, road) is None


def test_a_line_the_fire_never_reached_is_untested_and_nan_is_null(tmp_path):
    area = np.zeros((4, 4))
    area[0, 0] = 1.0
    mask = np.zeros((4, 4))
    mask[:, 3] = 1.0
    breach = np.full((4, 4), -1.0)
    tign = np.full((4, 4), np.nan)
    for name in ("baseline", "far"):
        for minute in (0, 10):
            _history(tmp_path / name / "run" / f"wrfout_d01_2024-07-20_20_{minute:02d}_00", area, tign,
                     None if name == "baseline" else mask, None if name == "baseline" else breach, minute=minute)
    runs = [dict(name="baseline", directory=str(tmp_path / "baseline")),
            dict(name="far", directory=str(tmp_path / "far"), plan="far.toml")]
    report, _ = W.compare(runs)
    far = report["scenarios"]["far"]["final"]
    assert far["held"] is None and far["line_reached"] is False
    assert "untested" in "\n".join(W.summary_lines(report))
    json.dumps(W._finite(report), allow_nan=False)
