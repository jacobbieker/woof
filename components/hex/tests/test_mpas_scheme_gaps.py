# SPDX-License-Identifier: Apache-2.0
"""The compatibility page lists the MPAS schemes no MPAS suite runs, and the refusal names what runs instead."""
from pathlib import Path

import pytest

from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal

PAGE = Path(__file__).resolve().parents[1] / "docs" / "mpas-compatibility.md"
GAPS = {"config_lsm_scheme": "sf_noahmp", "config_radt_lw_scheme": "cam_lw", "config_radt_sw_scheme": "cam_sw"}


@pytest.fixture(autouse=True)
def _no_site_built_library(monkeypatch):
    """A named native library runs what the wheel's own routes do not, so these refusals are of a run that names none."""
    monkeypatch.delenv("MPAS_NATIVE_LIBRARY", raising=False)


@pytest.mark.parametrize("suite,option", [("hrrrv5", "config_radt_lw_scheme"), ("hrrrv5", "config_radt_sw_scheme")])
def test_a_scheme_no_mpas_suite_runs_is_refused_and_on_the_page(suite, option):
    said = forecast_args_slot_refusal([f"--physics-suite={suite}", f"--physics={option}={GAPS[option]}"],
                                      nominal_dx_m=3000.0)
    assert said and GAPS[option] in said and f"--physics {option}=" in said
    if PAGE.is_file():
        assert f"`{option}={GAPS[option]}`" in PAGE.read_text(encoding="utf-8")


@pytest.mark.parametrize("suite", ["convection_permitting", "mesoscale_reference", "hrrrv5"])
def test_the_refusal_of_noah_mp_names_what_runs_instead(suite):
    """The fork's licence refusal comes first: it names the opt-in, the WRF-lineage Noah-MP and Noah."""
    said = forecast_args_slot_refusal([f"--physics-suite={suite}", "--physics=config_lsm_scheme=sf_noahmp"],
                                      nominal_dx_m=3000.0)
    assert "LICENCE: refused" in said and "--licence-opt-in ucar-noahmp" in said and "sf_noah" in said.split("permissive alternative")[1]
    if PAGE.is_file():
        assert "`config_lsm_scheme=sf_noahmp`" in PAGE.read_text(encoding="utf-8")


@pytest.mark.parametrize("option", ["config_radt_lw_scheme", "config_radt_sw_scheme"])
def test_cam_radiation_runs_on_the_reference_suites(option):
    assert forecast_args_slot_refusal(["--physics-suite=mesoscale_reference", f"--physics={option}={GAPS[option]}"],
                                      nominal_dx_m=3000.0) is None
