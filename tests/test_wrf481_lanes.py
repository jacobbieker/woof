"""The lane ledger: which F1 (dycore), F2 (microphysics), F3 (cumulus),
F4 (PBL), F5 (land), F6 (radiation, solar), F7 (fire, diagnostics), F8
(chem) and DA lanes carry to WRF v4.8.1 unchanged.

Breakage prevented: a lane re-pinned to 4.8.1 that cites a file the 4.8.1
pin does not hold, a re-pinned lane whose cited files differ from its pin in
a way the ledger did not weigh, a held lane that loses its reason, and a
ledger that no longer lists a lane directory the repository has.
"""
from __future__ import annotations

import json

from tools.wrf481_source import lanes, manifest

LEDGER = lanes.load()["lanes"]
PINNED = json.loads(manifest.MANIFEST.read_text(encoding="utf-8"))["files"]


def test_every_ledger_lane_present_in_the_repository_is_in_the_ledger():
    present = {lane for lane in lanes.LANES if (lanes.ROOT / lane).exists()}
    assert present == set(LEDGER)


def test_ledger_pins_match_the_lane_table():
    assert {lane: row["pin"] for lane, row in LEDGER.items()} == {
        lane: lanes.LANES[lane] for lane in LEDGER}
    assert {lane: row["family"] for lane, row in LEDGER.items()} == {
        lane: lanes.FAMILY[lane] for lane in LEDGER}


def test_a_held_lane_names_why():
    for lane, row in LEDGER.items():
        if row["verdict"] == "held":
            assert row["exercised_changed_routines"] or row["held_because"], lane
        elif row["verdict"] == "built 4.8.1":
            continue
        else:
            assert row["verdict"] == "re-pinned 4.8.1"
            assert not row["exercised_changed_routines"], lane
            assert not row.get("held_because"), lane
            assert row["files"], f"{lane} re-pinned with nothing compared"


def test_repinned_lane_files_agree_with_the_pin_manifest():
    for lane in lanes.repinned():
        for rel, row in LEDGER[lane]["files"].items():
            if row["sha256_v4.8.1"] is None or rel not in PINNED:
                continue
            assert row["sha256_v4.8.1"] == PINNED[rel]["sha256"], (lane, rel)


def test_a_differing_file_of_a_repinned_lane_carries_its_routine_delta():
    for lane in lanes.repinned():
        for rel, row in LEDGER[lane]["files"].items():
            if row["sha256_pin"] != row["sha256_v4.8.1"]:
                assert "delta" in row, (lane, rel)


def test_the_dycore_ports_stay_held():
    # R1-R4 reach these lanes.  Their fixtures stay the 4.6.1/4.7.1/4.8.0
    # referees of the selectable older generations; the 4.8.1 evidence for
    # R1 and R2 is wrf481_dycore_confirm's, and R3 has its own 4.8.1 record
    # in sms3dtke_wrf471_oracle (built, not held).
    for lane in ("tools/smallstep_wrf471_oracle",
                 "tools/diffopt1_wrf461_oracle", "tools/wrf_diffopt1_oracle",
                 "tools/wrf480_gate", "tools/wrf480_dycore_confirm"):
        assert LEDGER[lane]["verdict"] == "held", lane


def test_a_lane_built_at_481_says_against_what():
    built = {lane for lane, row in LEDGER.items() if row["verdict"] == "built 4.8.1"}
    assert built == set(lanes.BUILT_481)
    for lane in built:
        row = LEDGER[lane]
        assert row["pin"] == "4.8.1" and row["built_because"], lane
        assert not row["held_because"] and not row["exercised_changed_routines"], lane


def test_the_radiation_lanes_hold_only_for_the_older_sun_or_the_guards():
    # F6: every radiation scheme file is byte-identical 4.8.0 -> 4.8.1 but
    # module_ra_rrtmg_lwf.F (P14, which no lane runs).  A held F6 lane is
    # held for the 4.7.1 -> 4.8.0 equation of time (calc_coszen, S13: its
    # 4.8.1 referee is wrf480_solar_replay), the 4.6.1 -> 4.7.1 guard-only
    # edits (lw_kgb*, oznini), a surface routine, or for citing no file.
    for lane in lanes.F6_LANES:
        row = LEDGER[lane]
        assert row["family"] == "F6", lane
        for hit in row["exercised_changed_routines"]:
            assert not hit.startswith("phys/module_ra_rrtmg_lwf.F"), (lane, hit)
    assert LEDGER["tools/wrf480_solar_replay"]["verdict"] == "built 4.8.1"
    for lane in ("tools/swint_wrf461_oracle", "tools/rrtmg_k_column_oracle",
                 "tools/analytic_clear_sky_oracle"):
        assert "phys/module_radiation_driver.F:calc_coszen" in (
            LEDGER[lane]["exercised_changed_routines"]), lane
    for lane in ("tools/dudhia_sw_wrf461_oracle", "tools/rrtm_lw_wrf461_oracle",
                 "tools/gsfcsw_wrf461_oracle", "tools/flg_wrf461_oracle",
                 "tools/cam_wrf461_oracle"):
        assert LEDGER[lane]["verdict"] == "re-pinned 4.8.1", lane


def test_the_pbl_lanes_hold_the_schemes_481_changed():
    # F4: 4.8.1 changes BouLac and k-epsilon (P1, P2: their 4.8.1 records
    # make boulac_wrf461 and keps_wrf471 built), Shin-Hong (P3: its 4.8.1
    # record makes shinhong480_oracle built) and KIM GWD (P4: its 4.8.1
    # record makes gwdo_kim_wrf480_oracle built).  The older-generation
    # referees of those schemes stay held.
    for lane in lanes.F4_LANES:
        assert LEDGER[lane]["family"] == "F4", lane
    for lane in ("tools/boulac_wrf461_oracle", "tools/keps_wrf471_oracle",
                 "tools/shinhong480_oracle", "tools/gwdo_kim_wrf480_oracle"):
        assert LEDGER[lane]["verdict"] == "built 4.8.1", lane
    for lane, hit in (
            ("tools/boulac_wrf471_oracle", "phys/module_bl_boulac.F:dissip_bougeault"),
            ("tools/keps_wrf461_oracle", "phys/module_bl_keps.F:length_bougeault"),
            ("tools/shinhong_wrf461_oracle", "phys/module_bl_shinhong.F:mixlen")):
        assert LEDGER[lane]["verdict"] == "held", lane
        assert hit in LEDGER[lane]["exercised_changed_routines"], lane
    # w_damp reaches the file's module-level delta only through the word
    # ifndef (4.7.1's VPOW guard), declared inert.
    damp = LEDGER["tools/upper_damping_wrf461_oracle"]
    assert damp["verdict"] == "re-pinned 4.8.1"
    assert "dyn_em/module_big_step_utilities_em.F:w_damp" in damp["inert_changed_routines"]
    counts = {}
    for lane in lanes.F4_LANES:
        counts[LEDGER[lane]["verdict"]] = counts.get(LEDGER[lane]["verdict"], 0) + 1
    assert counts == {"re-pinned 4.8.1": 18, "built 4.8.1": 4, "held": 26}  # README
    # P5d: WRF 4.8.1 carries MYNN-SFC b66187f5 unchanged; the replay's one
    # 4.8.1 hit (mynn_seaice_wrapper's USTM, P13) is inert at ustm=.
    mynnsfc = LEDGER["tools/mynnsfc_wrf480_oracle"]
    assert mynnsfc["verdict"] == "re-pinned 4.8.1"
    assert ("phys/module_surface_driver.F:mynn_seaice_wrapper"
            in mynnsfc["inert_changed_routines"])


def test_the_fire_and_diagnostics_lanes_hold_what_481_changed():
    # F7: 4.8.1 changes one F7 routine, the SFIRE level-set tendency's
    # fire_upwind_split = 1 x upwind (tend_ls, P15).  The SFIRE lane builds
    # against 4.8.1 since P7; the Fitch lanes keep their 4.7.1 referee
    # (windfarm_fitch_version = wrf_471), as plevel keeps 4.7.1's pld.
    for lane in lanes.F7_LANES:
        assert LEDGER[lane]["family"] == "F7", lane
    assert LEDGER["tools/sfire_wrf471_oracle"]["verdict"] == "built 4.8.1"
    assert lanes.F7_LANES["tools/sfire_wrf471_oracle"] == "4.8.1"
    for lane, hit in (
            ("tools/windfarm_fitch_wrf471_oracle", "phys/module_wind_fitch.F:dragcof"),
            ("components/hex/tools/plevel_wrf471_oracle", "phys/module_diag_pld.F:pld")):
        assert LEDGER[lane]["verdict"] == "held", lane
        assert hit in LEDGER[lane]["exercised_changed_routines"], lane
    for lane in ("tools/fire_ros_wrf471_oracle", "tools/lightning_wrf461_oracle",
                 "components/hex/tools/afwa_wrf471_oracle"):
        assert LEDGER[lane]["verdict"] == "re-pinned 4.8.1", lane
    counts = {}
    for lane in lanes.F7_LANES:
        counts[LEDGER[lane]["verdict"]] = counts.get(LEDGER[lane]["verdict"], 0) + 1
    assert counts == {"re-pinned 4.8.1": 7, "built 4.8.1": 1, "held": 14}  # README


def test_an_inert_hit_is_declared_and_still_changed():
    for lane, row in LEDGER.items():
        declared = lanes.INERT_HITS.get(lane, {})
        assert set(row["inert_changed_routines"]) <= set(declared), lane
        for hit, spec in row["inert_changed_routines"].items():
            # The reason and the 4.8.1 code it was read from, as declared.
            assert spec == declared[hit], (lane, hit)
    # gdinit's change (P5) is restart-only; the GD lane starts cold.
    gd = LEDGER["tools/gd_wrf461_oracle"]
    assert gd["verdict"] == "re-pinned 4.8.1"
    assert "phys/module_cu_gd.F:gdinit" in gd["inert_changed_routines"]


def test_wrfda_3dvar_carries_to_481_and_4dvar_is_built():
    # P9: WRFDA 4.8.1's 3D-Var reproduces the 4.7.1 tutorial word for word.
    # 4D-Var's NL model (WRFPLUS solve_em) picks up R1, so its lanes are
    # rebuilt and rerun against WRFDA 4.8.1 + WRFPLUS 4.8.1: the DA lane is
    # built at 4.8.1.  WRFPLUS's TL/AD routines are byte-identical, so the
    # TL/AD lane re-pins.
    receipt = json.loads((lanes.ROOT / "tools/wrfda_oracle/wrf481-3dvar-identity.json")
                         .read_text(encoding="utf-8"))
    out = receipt["outputs_sha256"]
    assert out["4.7.1"] == out["4.8.1"] and len(out["4.8.1"]) == 7
    assert receipt["wrfvar_output_variable_count"] == 173
    da = LEDGER["tools/wrfda_oracle"]
    assert da["verdict"] == "built 4.8.1" and da["pin"] == "4.8.1"
    assert "4D-Var" in da["built_because"] and "wrf481-3dvar-identity.json" in da["built_because"]
    assert LEDGER["tools/wrfplus_oracle"]["verdict"] == "re-pinned 4.8.1"
    tladj = [rel for rel in LEDGER["tools/wrfplus_oracle"]["files"]
             if rel.startswith("wrftladj/")]
    assert len(tladj) >= 20


def test_noahmp_lanes_hold_and_radar_init_is_inert_only_for_unchanged_schemes():
    # F2/F5: the ledger never opens phys/noahmp, so a lane that runs Noah-MP
    # cannot re-pin; radar_init's 4.8.1 hail set-up is inert only for a lane
    # whose scheme file did not change (NSSL reads hail, WDM/WSM changed).
    for lane, row in LEDGER.items():
        if lanes.FORCED_HOLD.get(lane) == lanes._NOAHMP_HOLD:
            assert row["verdict"] == "held", lane
    assert "tools/noahmp_wrf461_oracle" in LEDGER
    assert LEDGER["tools/noahmp_wrf461_oracle"]["held_because"] == lanes._NOAHMP_HOLD
    for lane in lanes._RADAR_LANES:
        assert LEDGER[lane]["verdict"] == "re-pinned 4.8.1", lane
        assert set(LEDGER[lane]["inert_changed_routines"]) == {
            "phys/module_mp_radar.F:radar_init"}, lane
    assert "tools/nssl2_wrf461_oracle" not in lanes._RADAR_LANES
