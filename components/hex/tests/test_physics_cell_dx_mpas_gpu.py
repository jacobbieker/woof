"""``physics_cell_dx`` against MPAS's own per-cell drag, on graded columns.

WRF v4.7.1 and MPAS v8.4.2 share physics_mmm/bl_gwdo.F90 byte for byte; MPAS
hands it ``dx_p = config_len_disp / meshDensity**0.25``
(mpas_atmphys_driver_gwdo.F:533,765).  ``ysu_gwdo_v842`` reproduces the
pristine Fortran's words (test_ysu_gwdo_v842), so the engine's drag given the
same spacings, gravity and ``atan2f``, must give those words too.
"""
from __future__ import annotations

import numpy as np
import pytest

from test_ysu_gwdo_v842 import synthetic_columns
from woof.hex.mpasphys import ysu_gwdo_v842 as port


@pytest.mark.gpu
@pytest.mark.parametrize("nlev,dt,length", [(8, 600, 3000), (40, 20, 12000), (55, 120, 3000)])
def test_the_engine_drag_gives_mpas_words_on_a_graded_mesh(nlev, dt, length, monkeypatch, request):
    cp = pytest.importorskip("cupy")
    from woof.core import terrain_drag

    arrays = synthetic_columns(nlev)
    dx = np.float32(length) / arrays["meshDensity"] ** np.float32(0.25)
    assert dx.max() / dx.min() > 2
    a = {name: cp.asarray(value) for name, value in arrays.items()}
    # The port's strict source takes the wind-sector angle from glibc 2.43's atan2f, the engine from
    # glibc 2.39's (its WRF reference): one ULP, which picks another sector for a wind on a boundary.
    source = port.kernel_source
    monkeypatch.setattr(port, "kernel_source",
                        lambda *args: source(*args).replace("cm_atan2f(ubar, vbar)", port._SECTOR_ATAN2))
    port._module.cache_clear()
    request.addfinalizer(port._module.cache_clear)
    # The engine runs WRF's constants; only gravity differs from MPAS's.
    constants = dict(gravity=terrain_drag._G, cp=terrain_drag._CP, rd=terrain_drag._R_D,
                     fv=terrain_drag._EP_1, pi=terrain_drag._PI)
    want = port.run_bl_ysu_gwdo_cuda_v842(dt_seconds=dt, dx_p=cp.asarray(dx), constants=constants, **a)

    row = {name: value[..., None, :] for name, value in a.items()}
    du, dv = row["rublten"].copy(), row["rvblten"].copy()
    shape = (1, dx.size)
    diagnostics = {}
    terrain_drag.launch_gwdo(
        dict(u=row["u_p"], v=row["v_p"], temperature=row["t_p"], qv=row["qv_p"], pressure=row["pres_hydd_p"],
             p_interface=row["pres2_hydd_p"], exner=row["pi_p"], z=row["zmid_p"],
             dz=cp.ones_like(row["zmid_p"])),
        du, dv, var=row["var2d"], con=row["con"], oa=[row[f"oa{k}"] for k in range(1, 5)],
        ol=[row[f"ol{k}"] for k in range(1, 5)], sina=cp.zeros(shape, cp.float32), cosa=cp.ones(shape, cp.float32),
        dx=cp.asarray(dx).reshape(shape), dt=float(dt), diagnostics=diagnostics)
    got = dict(rublten=du, rvblten=dv, dtaux3d=diagnostics["DTAUX3D"], dtauy3d=diagnostics["DTAUY3D"],
               dusfcg=diagnostics["DUSFCG"], dvsfcg=diagnostics["DVSFCG"])
    assert float(cp.abs(got["dusfcg"]).max()) > 0
    differing = {name: int((cp.asnumpy(value).ravel().view(np.uint32)
                            != cp.asnumpy(want[name]).ravel().view(np.uint32)).sum())
                 for name, value in got.items()}
    assert not any(differing.values()), differing
