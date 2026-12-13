"""Every Kain-Fritsch family kernel floors the downdraft-capped rain flux.

When the downdraft cap sets DDINC = TRPPT/TDER, the float64 answer for
TRPPT - TDER is 0, but binary32 TDER*DDINC can round above TRPPT and the
bare difference is minus a few ulp.  PRATEC is then negative and RAINC
accumulates below zero.  kf.cu has carried the floor since d547dc8c3; MSKF
(cu_physics = 11) and KF-CuP (cu_physics = 10) carried the bare line
(jacobbieker/woof pull request 375 fixed MSKF; KF-CuP is the same line).
This fails if any of the three loses the floor under the define, or WRF's
bare line (exact mode) without it.
"""

import re
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels"


@pytest.mark.parametrize("unit, flux", [("kf.cu", "pptflx"), ("mskf.cu", "PPTFLX"),
                                        ("kfcup.cu", "PPTFLX")])
def test_the_capped_rain_flux_is_floored_at_zero(unit, flux):
    text = (KERNELS / unit).read_text(encoding="utf-8")
    trppt, tder = ("trppt", "tder") if flux.islower() else ("TRPPT", "TDER")
    # WRF's bare line exists only with the define off (FQ11, correct-mode
    # kf_capped_downdraft_rain_floor): kf.cu keeps it before the floor block,
    # kfcup.cu and mskf.cu in the #else arm (upstream 1.2.0, 3d956b8dd).
    off = re.sub(r"^#ifdef KF_CAPPED_DOWNDRAFT_RAIN_FLOOR\n.*?^(?:#else\n|#endif\n)", "",
                 text, flags=re.S | re.M)
    block = text[text.index("#ifdef KF_CAPPED_DOWNDRAFT_RAIN_FLOOR"):]
    block = block[:block.index("#endif")]
    floored = re.findall(
        rf"^\s*{flux}\s*=\s*fmaxf\(\s*{trppt}\s*-\s*{tder}\s*,\s*0\.0f\s*\)\s*;", text, re.M)
    floored += re.findall(rf"^\s*{flux}\s*=\s*fmaxf\(\s*{flux}\s*,\s*0\.0f\s*\)\s*;", block, re.M)
    assert len(floored) == 1, f"{unit}: the floored rain flux is missing"
    assert floored[0].strip() in block, f"{unit}: the floor is outside the define"
    bare = re.findall(rf"^\s*{flux}\s*=\s*{trppt}\s*-\s*{tder}\s*;", off, re.M)
    assert len(bare) == 1, f"{unit}: WRF's bare line must remain for exact mode"
