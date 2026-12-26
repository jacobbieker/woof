"""--aerosol-inputs gefs-aerosols: the RRFS producer's smoke and dust from GEFS-Aerosols fields (opt-in).

Breakage these prevent: (1) a default init or boundary job gaining smoke, dust or an aerosol source it never had
(every default job must stay byte for byte what it was); (2) the opt-in reaching only one of case 7 and case 9, so an
init and its boundaries disagree on whether the smoke and dust exist. The arithmetic itself is graded word for word
against ufs-community/MPAS-Model 85a3243e's own lines by tools/rustwx/crates/rw-mpas/tests/gefs_aerosol_oracle.rs.
"""
import argparse
from pathlib import Path

import pytest

from woof.hex.mpasphys.rrfs import cold_start_rrfs as cs

P = Path("/nonexistent")


def jobs(row):
    case7 = cs.case7_jobs(row, static=P, met=P, start_time="2026-12-22_00:00:00", nfglevels=40, nfgsoillevels=9,
                          artifact=P, out=P, levels_file=P, aerosols=P, regional=True)[1]["config"]
    case9 = cs.case9_jobs(row, init=P, start_time="2026-12-22_00:00:00",
                          intervals=[("2026-12-22_00:00:00", P), ("2026-12-22_01:00:00", P)], nfglevels=40,
                          out_dir=P, carrier=P, aerosols=P)[1]["config"]
    return case7, case9


@pytest.mark.parametrize("producer", sorted(cs.load_producers()["producers"]))
def test_default_and_rrfs_a_leave_every_job_unchanged(producer):
    row = cs.load_producers()["producers"][producer]
    before = jobs(row)
    for choice in (None, "rrfs-a"):
        chosen, record = cs.aerosol_inputs(row, choice)
        assert chosen is row and record["name"] == (choice or "default")
        assert jobs(chosen) == before
    for config in before:
        assert "aerosol_inputs" not in config
        assert config["smoke"] is False and config["dust"] is False


@pytest.mark.parametrize("producer", sorted(cs.load_producers()["producers"]))
def test_gefs_aerosols_reaches_both_cases(producer):
    row = cs.load_producers()["producers"][producer]
    chosen, record = cs.aerosol_inputs(row, "gefs-aerosols")
    assert record["name"] == "gefs-aerosols" and "85a3243e" in record["source"]
    for config in jobs(chosen):
        assert config["aerosol_inputs"] == "gefs-aerosols"
        assert config["smoke"] is True and config["dust"] is True
    assert row["case7"]["smoke"] is False, "the table row itself is not changed"


def test_flag_is_only_on_the_doors_that_pass_it_to_the_producer():
    parser = argparse.ArgumentParser()
    cs.add_aerosol_inputs_argument(parser)
    assert parser.parse_args([]).aerosol_inputs is None
    assert parser.parse_args(["--aerosol-inputs", "gefs-aerosols"]).aerosol_inputs == "gefs-aerosols"
    with pytest.raises(SystemExit):
        parser.parse_args(["--aerosol-inputs", "cams"])
    with pytest.raises(cs.RrfsInitError):
        cs.aerosol_inputs(cs.load_producers()["producers"]["rrfs-mpas-44c0849"], "cams")
    # woof hex regional/country take it and hand it to their init and boundary children (test_gefs_aerosols.py).
    other = argparse.ArgumentParser()
    cs.add_boundary_recipe_argument(other)
    assert not hasattr(other.parse_args([]), "aerosol_inputs")
