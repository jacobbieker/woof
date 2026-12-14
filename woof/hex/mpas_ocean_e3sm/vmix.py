"""E3SM v3.2.0 MPAS-Ocean: the implicit vertical mixing (``ocn_vmix_implicit``).

* ``ocn_vmix_coefs`` zeroes levels 1..nVertLevels of ``vertViscTopOfEdge``
  (edges 1..nEdgesHalo(1)) and ``vertDiffTopOfCell`` (cells 1..nCellsHalo(1)):
  the bottom interface's row keeps what the pool held (v8.4.2 zeroes it;
  so does correction ``woof_e3sm_vmix_bottom_interface = 'zero'``).
  E3SM has no constant, tanh or Richardson mixing; CVMix, GOTM and Redi
  build the rest, and the lane refuses them (:data:`NOT_CARRIED`).
* the velocity solve (``ocn_vel_vmix_tend_implicit``, the 'constant'
  implicit bottom drag) runs on ``layerThickEdgeMean`` with the bottom drag
  on ``layerThickEdgeDrag`` (``split_step.cu``); v8.4.2's forms its own
  centred edge thickness and writes it into the diagnostic.
* the tracer solve (``ocn_tracer_vmix_tend_implicit``) is v8.4.2's
  arithmetic word for word, so v8.4.2's kernel runs it.
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_ocean import vmix_v842

#: correction key: the coefficients' bottom interface (level nVertLevels+1)
BOTTOM_INTERFACE_KEY = "woof_e3sm_vmix_bottom_interface"

#: vertical-mixing options the E3SM lane does not carry yet, with the value it carries
NOT_CARRIED = {
    "config_use_GM": False,
    "config_use_Redi": False,
    "config_implicit_bottom_drag_type": "constant",
    "config_use_implicit_top_drag": False,
}


def bottom_interface(configs: dict) -> str:
    """``woof_e3sm_vmix_bottom_interface``: 'keep' leaves level
    nVertLevels+1 of both coefficient arrays at what the pool held, as E3SM's
    ``ocn_vmix_coefs`` (its zeroing loops stop at nVertLevels); 'zero'
    (correct mode) zeroes it with the rest, as v8.4.2 does. The solves never
    read it; the field written out does."""
    value = str(quirk_corrections.option(configs, BOTTOM_INTERFACE_KEY)).strip()
    if value not in ("keep", "zero"):
        raise ConfigurationRefusal(knob=BOTTOM_INTERFACE_KEY, value=value, reason="not an option",
                                   declaration=f"{BOTTOM_INTERFACE_KEY} = 'keep' | 'zero'")
    return value


def check_config(configs: dict) -> None:
    bottom_interface(configs)
    for knob, carried in NOT_CARRIED.items():
        value = configs.get(knob, carried)
        if isinstance(carried, str):
            value = str(value).strip()
        if value != carried:
            raise ConfigurationRefusal(knob=knob, value=value,
                                       reason="the E3SM lane's vertical mixing does not carry this option yet",
                                       declaration=f"{knob} = {carried!r}")


def vmix_implicit(*, dt: float, mesh: dict, state: dict, tracers: dict, diagnostics: dict, configs: dict,
                  launch) -> None:
    """``ocn_vmix_implicit`` in place on ``state["normalVelocity"]``, the
    tracers and the two coefficient arrays; ``launch`` is the split step's
    kernel launcher."""
    import cupy as cp
    check_config(configs)
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    nl = int(m["nVertLevels"])
    cells = [int(x) for x in m["nCellsArray"]]
    edges = [int(x) for x in m["nEdgesArray"]]
    h, u = state["layerThickness"], state["normalVelocity"]
    visc, diff = d["vertViscTopOfEdge"], d["vertDiffTopOfCell"]
    top = nl + 1 if bottom_interface(configs) == "zero" else nl
    visc[: edges[1], :top] = 0
    diff[: cells[1], :top] = 0
    rdt = real(dt)
    vel_on = not (configs.get("config_disable_vel_vmix", False) or configs.get("config_disable_vel_all_tend", False))
    tr_on = not (configs.get("config_disable_tr_vmix", False) or configs.get("config_disable_tr_all_tend", False))
    if vel_on and edges[0]:
        work = cp.zeros((edges[0], 3 * nl), dtype=real)
        launch("ocn_vmix_vel_implicit_e3sm", edges[0], (
            u, work, d["layerThicknessEdgeMean"], d["layerThicknessEdgeDrag"], visc, d["kineticEnergyCell"],
            m["cellsOnEdge"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(edges[0]), i32(nl), rdt,
            real(configs["config_implicit_constant_bottom_drag_coeff"])))
    if tr_on and cells[0]:
        group = tracers["activeTracers"]
        nt = int(group.shape[2])
        work = cp.zeros((cells[0], (4 + 2 * nt) * nl), dtype=real)
        vmix_v842._launch("r8", "ocn_vmix_tracer_implicit_v842", cells[0], (
            group, work, h, diff, m["maxLevelCell"], i32(cells[0]), i32(nl), i32(nt), rdt, group, i32(0), group,
            i32(0)))
