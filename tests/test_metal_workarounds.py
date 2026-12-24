"""woof/backend/metal/workarounds.py: the Metal-only source rewrites apply to the units they name.

Host only (no Metal device).  The Metal gate of the Noah rewrite is tests/test_noah_wrf_hydro_parity.py
under WOOF_BACKEND=mlx (0 ULP against WRF -DWRF_HYDRO on every graded column).
"""

from __future__ import annotations

import pytest

from woof.backend.metal import workarounds
from woof.core import kernels as K


def test_noah_unit_takes_the_sstep_rewrite():
    source = K.module_source("noah")
    rewritten = workarounds.apply(source)
    assert rewritten != source
    assert "    for (int k = 0; k < NSOIL; ++k) smc[k] = sm[k];\n" in rewritten
    # the rewrite touches noah_sstep only: every other line of the unit is kept
    assert len(rewritten.splitlines()) == len(source.splitlines()) + 2


def test_units_without_the_marker_are_unchanged():
    source = K.module_source("wsm6")
    assert workarounds.apply(source) == source


def test_a_drifted_unit_is_refused_by_name():
    source = K.module_source("noah").replace("        smc[k] = fmaxf(fminf(stot, smcmax), 0.02f);\n",
                                             "        smc[k] = fmaxf(fminf(stot, smcmax), 0.02f); // edited\n")
    with pytest.raises(workarounds.WorkaroundDrift, match="noah_sstep local SMC"):
        workarounds.apply(source)


def test_translate_unit_applies_the_rewrites():
    from woof.backend.metal import loader
    unit = loader.translate_unit("noah", K.module_source("noah"), options=K.module_options("noah"))
    assert "smc[k] = sm[k];" in unit.msl
