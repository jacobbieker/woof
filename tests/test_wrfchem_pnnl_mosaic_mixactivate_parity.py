"""``mosaic_mixactivate`` (the PNNL opt-in), bitwise against WRF v4.8.1.

The wrapper (chem/module_mixactivate_wrappers.F) hands ``mixactivate`` MOSAIC's aerosol description from
init_data_mosaic_asect and the bulk hygroscopicity of each section.  oracle/mosaic_mixactivate runs WRF's own set-up
for chem_opt = 9 (CBMZ_MOSAIC_4BIN_AQ) and the wrapper on 14 columns of 20 levels, with a stand-in mixactivate that
writes its arguments; ``woof_wrfchem_pnnl.mosaic_mixactivate`` must give every one word for word from
``mosaic.Setup``.  mixactivate itself is graded by test_wrfchem_pnnl_activate_parity (oracle/activate).
Every test skips, naming the rule, unless ``WOOF_ENABLE_WRFCHEM_PNNL=1`` (the Battelle/PNNL terms).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from conftest import requires_gpu
from woof import optin

REASON = optin.unavailable_reason("wrfchem_pnnl")
pytestmark = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")

FIX = optin.optional_root() / "wrfchem_pnnl" / "oracle" / "fixtures" / "mosaic_mixactivate"


def _stack(name):
    for line in (FIX / "m" / "MANIFEST.txt").read_text().splitlines():
        parts = line.split()
        if parts[0] == name:
            dims = tuple(int(x) for x in parts[3:])
            dtype = np.float32 if parts[1] == "f4" else np.int32
            raw = np.fromfile(FIX / "m" / f"{name}.bin", dtype=np.dtype(dtype).newbyteorder("<"))
            return raw.reshape(dims, order="F")
    raise KeyError(name)


def test_fixtures_are_the_ones_the_build_hashed():
    for line in (FIX / "oracle-sha256sums.txt").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


def _same(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    assert a.tobytes() == b.astype(a.dtype).tobytes(), what


@requires_gpu
def test_what_the_wrapper_hands_mixactivate_is_wrfs():
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import mosaic as mo
    from woof_wrfchem_pnnl import mosaic_mixactivate as mm
    runtime, chem = _stack("runtime"), _stack("chem_in")
    ncase = runtime.shape[-1]
    setups = {}
    for c in range(ncase):
        key = runtime[:, c].tobytes()
        if key not in setups:
            setups[key] = mo.Setup(runtime[:, c])
        desc = mm.descriptor(setups[key])
        assert tuple(_stack("maxd")[:, c]) == mm.mosaic_dims(setups[key])
        _same(np.array([desc[k] for k in ("msectional", "ntype_aer", "nphase_aer", "ai_phase", "cw_phase")]
                       + [chem.shape[1]], np.int32), _stack("scalars")[:, c], "scalars")
        nc = int(max(desc["ncomp_aer"][:desc["ntype_aer"]]))
        for name in ("ncomp_aer", "nsize_aer", "numptr_aer", "waterptr_aer", "dlo_sect", "dhi_sect", "sigmag_aer",
                     "dpvolmean_aer"):
            _same(desc[name], _stack(name)[..., c], name)
        _same(desc["massptr_aer"][:nc].reshape((nc, -1, desc["massptr_aer"].shape[3]), order="F"),
              _stack("massptr_aer")[..., c], "massptr_aer")
        for name in ("dens_aer", "mw_aer"):
            _same(desc[name][:nc], _stack(name)[..., c], name)
        # chem_in is (k, species) over chem indices 1..num_chem
        _same(mm.hygro(desc, chem[:, :, c]), _stack("hygro")[..., c], "hygro")
    assert len(setups) >= 1 and desc["cw_phase"] > 0


def test_the_cases_carry_aerosol():
    hyg = _stack("hygro")
    assert np.isfinite(hyg[:, :4]).sum() > 0.8 * hyg[:, :4].size


@requires_gpu
def test_the_wrapper_runs_mixactivate_on_a_mosaic_column():
    """The whole wrapper on one fixture column in a cloud: MOSAIC's description fits the kernel, droplets form."""
    optin.load("wrfchem_pnnl")
    from woof_wrfchem_pnnl import activate, mosaic as mo
    from woof_wrfchem_pnnl import mosaic_mixactivate as mm
    if activate.byo_reason():
        pytest.skip(activate.byo_reason())
    setup = mo.Setup(_stack("runtime")[:, 0])
    nk = _stack("chem_in").shape[0]
    chem = np.zeros((1, nk + 1, 1, _stack("chem_in").shape[1]), np.float32)
    chem[0, :nk, 0] = _stack("chem_in")[:, :, 0]
    z = np.arange(nk + 1, dtype=np.float32)[None, :, None] * 250.0
    base = lambda v: np.full((1, nk + 1, 1), v, np.float32)
    fields = {"qv": base(0.012), "qc": base(0.0), "qi": base(0.0), "qndrop3d": base(0.0), "temp": base(285.0),
              "w": base(1.0), "rho": base(1.1), "zm": z + 125.0, "dz8w": base(250.0), "p_at_w": base(9.0e4),
              "t_at_w": base(285.0), "kvh": base(5.0), "cldfra": base(0.0), "cldfra_old": base(0.0)}
    fields["qc"][0, 4:8, 0] = 3.0e-4
    fields["cldfra"][0, 4:8, 0] = 1.0
    dims = (1, 2, 1, 2, 1, nk + 1, 1, 1, 1, 1, 1, nk + 1, 1, 1, 1, 1, 1, nk)
    ddvel = np.zeros((1, 1, chem.shape[-1]), np.float32)
    out = mm.mosaic_mixactivate(setup, dims, fields, chem=chem, ddvel=ddvel, dtstep=60.0)
    assert np.isfinite(out["chem"]).all() and (out["qndrop3d"][0, 4:8, 0] > 0).all()
