"""The RRFS fork route applies the MPAS v8.4.2 suite route's FQ findings where the fork runs the same scheme text.

The fork (1d6e370e and 44c0849) carries MPAS v8.4.2's sf_mynn.F90 (MMM-physics a4baf7f3, v8.4.2's
20250616-MPASv8.3 tag) and v8.4.2's physics_wrf Noah, Thompson and RRTMG longwave files byte for byte, and its slots
run the shared v8.4.2 ports.  Correct mode applies the findings those texts carry; exact mode applies none.
"""
from __future__ import annotations

import hashlib

import pytest

from woof.hex.mpasphys.rrfs import fork_corrections as fc
from woof.hex.mpasphys.rrfs import radiation_rrfs as rad
from woof.hex.mpasphys.rrfs import sf_mynn_rrfs
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist

K1D = "mpasphys_rrfs"
K44 = "mpasphys_rrfs_44c0849"
#: (table, slot, scheme) -> the findings its hex-cuda entry declares.
DECLARED = {
    (K1D, "surface_layer", "sf_mynn"): ("FQ3", "FQ10"),
    (K1D, "microphysics", "mp_thompson"): ("OB1",),
    (K1D, "land_surface", "sf_noah"): ("FQ4", "FQ8", "FQ9"),
    (K1D, "radiation_lw", "rrtmg_lw"): ("FQ6",),
    (K44, "surface_layer", "sf_mynn"): ("FQ3", "FQ10"),
    (K44, "land_surface", "sf_noah"): ("FQ4", "FQ8", "FQ9"),
    (K44, "microphysics", "mp_thompson"): ("OB1",),
    (K44, "microphysics", "mp_thompson_aerosols"): ("OB1", "FQ7"),
    (K44, "convection", "cu_kain_fritsch"): ("OB2", "FQ11"),
    (K44, "radiation_lw", "rrtmg_lw"): ("FQ6",),
}
#: sha256 of the fork's file at both pins, equal to MPAS v8.4.2's (physics_mmm: MMM-physics a4baf7f3).
FORK_FILES = {
    "physics_mmm/sf_mynn.F90": "8ec19335b40cbf684f63c8dc3bb6843c2835ed5660ee0a17e088c78d4c0b23dd",
    "physics_wrf/module_sf_noahlsm.F": "801b87bddf8963ee92b31add961fbecbce87cc7950d13fc4f7a8e1165718bb18",
    "physics_wrf/module_sf_noahlsm_glacial_only.F": "1a8aa3d7d4440d01b0f2c2711b173921510c364c34286388a93f657d2e520703",
    "physics_wrf/module_mp_thompson.F": "1ba1f30d486bc8e2a2e6295f8495877f963f7995a047558f8a68ff80012a70e5",
    "physics_wrf/module_ra_rrtmg_lw.F": "b06b05f835700f209414a1faa02e808a28e5850644fae7122619d576780f0ca0",
}


def deck(suite):
    return f"&physics\nconfig_physics_suite='{suite}'\n/"


def test_rows_are_the_v842_findings_on_the_slots_that_run_their_ports():
    from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842
    assert set(fc.FORK_V842_FINDINGS) == {"FQ3", "FQ4", "FQ6", "FQ7", "FQ8", "FQ9", "FQ10", "FQ11", "OB1",
                                              "OB2"}
    for finding, row in fc.FORK_V842_FINDINGS.items():
        assert fc.FORK_CORRECTIONS[finding] is row and row["carried_by"] == ()
        # One id per finding on every route: the slot is the v8.4.2 row's, the scheme one of its schemes.
        assert set(row["schemes"]) <= set(CORRECTIONS_V842[finding]["slots"][row["slot"]])


def test_table_declarations_match_the_rows_and_the_module_texts():
    from woof.hex.physics_suites import load_table
    from woof.hex.mpasphys import kain_fritsch_v842, noah_v842, rrtmg_lw_v842, sf_mynn_v842, thompson_v842
    table = load_table()
    for (key, slot, scheme), ids in DECLARED.items():
        entry = table[key]["slots"][slot]["cuda_entries"][scheme]
        assert {f for f in entry["corrections"] if f in fc.FORK_V842_FINDINGS} == set(ids)
        assert all(fc.FORK_CORRECTIONS[f]["slot"] == slot and scheme in fc.FORK_CORRECTIONS[f]["schemes"] for f in ids)
    # Each declared id has text in the shared port the slot runs.
    assert set(sf_mynn_rrfs.CORRECTIONS) - {"RP11"} <= set(sf_mynn_v842.SCHEME_CORRECTIONS)
    assert set(rad.LW_CORRECTIONS) <= set(rrtmg_lw_v842.CORRECT_MODE_SOURCE)
    assert {"FQ4", "FQ8", "FQ9"} <= set(noah_v842.CORRECT_MODE_SOURCE)
    assert {"OB1", "FQ7"} <= set(thompson_v842.CORRECT_MODE_SOURCE)
    assert {"OB2", "FQ11"} <= set(kain_fritsch_v842.TEXT_CORRECTIONS)
    # No other RRFS entry declares a v8.4.2 finding (sf_mynnsfclay, TEMPO, MYNN-EDMF are other texts).
    for key in (K1D, K44):
        for slot, row in table[key]["slots"].items():
            for scheme, entry in row.get("cuda_entries", {}).items():
                declared = set(entry.get("corrections", ())) & set(fc.FORK_V842_FINDINGS)
                assert declared == set(DECLARED.get((key, slot, scheme), ())), (key, slot, scheme)


@pytest.mark.parametrize("key,suite,applied", [
    (K1D, "rrfs_mesoscale_reference", {"FQ4", "FQ6", "FQ8", "FQ9"}),
    (K1D, "rrfs_convection_permitting", {"FQ3", "FQ4", "FQ6", "FQ8", "FQ9", "FQ10", "OB1"}),
    (K1D, "hrrrv5", {"FQ6"}),
    (K44, "hrrrv5", {"FQ6"}),
    (K44, "rrfs_convection_permitting", {"FQ3", "FQ4", "FQ6", "FQ8", "FQ9", "FQ10", "OB1"}),
])
def test_correct_mode_applies_the_findings_of_the_running_ports_and_exact_mode_none(key, suite, applied):
    correct = route_namelist(deck(suite), physics_mode="correct", table_key=key)
    assert correct.corrections & set(fc.FORK_V842_FINDINGS) == applied
    assert not route_namelist(deck(suite), physics_mode="exact", table_key=key).corrections
    skipped = route_namelist(deck(suite), physics_mode="correct", table_key=key, correct_skip=("FQ6",))
    assert skipped.corrections & set(fc.FORK_V842_FINDINGS) == applied - {"FQ6"}


def test_slot_filters_hand_the_shared_ports_only_their_findings():
    from types import SimpleNamespace
    call = SimpleNamespace(corrections=frozenset({"FQ3", "FQ6", "FQ10", "RC1", "TP4"}))
    assert rad.lw_corrections(call) == ("FQ6",)
    assert rad.lw_corrections(SimpleNamespace(corrections=frozenset())) == ()
    assert rad.lw_corrections(SimpleNamespace()) == ()
    # RP3 is a kernel of its own on this route (rrfs.part_ice_skin), so the scheme text is never handed it.
    assert "RP3" not in sf_mynn_rrfs.CORRECTIONS


def test_fork_files_are_mpas_v842s():
    from site_support import rrfs_source
    root = rrfs_source("RRFS_REFERENCE_SOURCE", "RRFS_MPAS_REF") / "src/core_atmosphere/physics"
    for path, digest in FORK_FILES.items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest, path
