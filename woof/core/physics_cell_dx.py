"""``physics_cell_dx``: each column's own grid spacing for the column physics that reads one ``cfg.dx``.

A graded hex mesh hands the engine its finest spacing as ``dx``, so every
coarser cell is treated as a fine one.  With the switch on, the schemes in
:data:`SERVED` read the per-column spacing the cumulus schemes already have
(the driver's ``gf_dx_column``, metres).  Their kernels then compile with
:data:`CELL_DX_DEFINE`; without it each unit is the program it was.

This is what MPAS does: v8.4.2 hands both drags ``dx_p = len_disp /
meshDensity**0.25`` per cell (mpas_atmphys_driver_gwdo.F:533,765,788), so
exact mode takes the switch.  WRF hands ``gwdo`` an array, ``dx2d``, but
fills it with the one DX (module_physics_init.F:5870-5892 at v4.8.1), and
``gwdo_gsl`` the scalar, which is right on its own uniform grid.  Cumulus has its own switch,
``cumulus_cell_dx`` (:mod:`woof.core.cumulus_cell_dx`).
"""
from __future__ import annotations

#: The compiler option the per-column units add.
CELL_DX_DEFINE = "-DPHYSICS_CELL_DX=1"

#: ``(config key, value): what reads the spacing there``.
SERVED = {
    ("gwd_opt", 1): "the KIM/YSU orographic drag",
    ("gwd_opt", 3): "the GSL orographic drag",
    ("bl_pbl_physics", 5): "the MYNN boundary layer and its mass flux",
    ("sf_sfclay_physics", 1): "the revised MM5 surface layer's subgrid gust",
    ("sf_sfclay_physics", 5): "the MYNN surface layer's subgrid gust",
    ("sf_sfclay_physics", 7): "the Pleim-Xiu surface layer's subgrid gust",
    ("sf_sfclay_physics", 91): "the MM5 surface layer's subgrid gust",
}


def cell_dx_refusal(cfg) -> str | None:
    """Why ``cfg`` cannot run with ``physics_cell_dx`` on, or None."""
    if type(cfg.physics_cell_dx) is not bool:
        return "physics_cell_dx must be true or false"
    if not cfg.physics_cell_dx:
        return None
    if not any(int(getattr(cfg, key, 0) or 0) == value for key, value in SERVED):
        served = ", ".join(f"{key} = {value} ({what})"
                           for (key, value), what in SERVED.items())
        return ("physics_cell_dx = true, but no selected scheme reads it, so "
                f"the switch would change nothing. It serves {served}")
    return None


def physics_dx(cfg, driver, shape):
    """``cfg.dx``, or with the switch on the driver's ``[ny, nx]`` column spacing."""
    if not getattr(cfg, "physics_cell_dx", False):
        return cfg.dx
    from woof.core.cumulus_cell_dx import driver_column
    return driver_column(driver, shape, "physics_cell_dx")


def is_column(dx) -> bool:
    """Whether a launcher's ``dx`` is one spacing per column, not a number."""
    return getattr(dx, "ndim", 0) > 0


def cell_dx_argument(dx, columns: int):
    """``(kernel argument, integer defines)`` for a surface launcher's ``dx``."""
    import numpy as np

    if not is_column(dx):
        return np.float32(dx), ()
    if (dx.size != columns or dx.dtype != np.float32
            or not dx.flags.c_contiguous):
        raise ValueError(f"a per-column dx must be {columns} contiguous "
                         f"float32 values, got {dx.dtype} {dx.shape}")
    return dx, (("PHYSICS_CELL_DX", 1),)
