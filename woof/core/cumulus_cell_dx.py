"""``cumulus_cell_dx``: each column's own grid spacing for the cumulus schemes that read one ``cfg.dx``.

On a graded hex mesh the run's ``dx`` is one nominal value, wrong for most
cells.  Grell-Freitas and New Tiedtke already read the driver's
``gf_dx_column`` (one spacing per column, metres).  With the switch on, the
schemes in :data:`CELL_DX_CU_SCHEMES` read the same vector.  Their kernels
then compile with :data:`CELL_DX_DEFINES`, which turns the scalar ``dx``
parameter into ``dx_column``, so everything the scheme derives from the
spacing inside the column (closure time scale, trigger scaling, cell area)
is that column's own.  Off, each unit is the program it was.

WRF's cumulus driver hands these schemes one DX.  MPAS v8.4.2 has only
Kain-Fritsch (1) of them and gives it each cell's spacing and area
(mpas_atmphys_driver_convection.F:527); here the area is the spacing squared,
WRF's DXSQ, so the words are not MPAS's either and exact mode refuses it.
"""
from __future__ import annotations

#: The one integer define the per-column units add.
CELL_DX_DEFINES = (("CUMULUS_CELL_DX", 1),)

#: Exact mode's refusal.  The hex suite raises it from the run's own mode: its
#: exact runs set no correction key, so the configuration alone reads "correct".
EXACT_REFUSAL = (
    "cumulus_cell_dx = true gives neither WRF's words (its cumulus driver "
    "hands the scheme one DX) nor MPAS's (its Kain-Fritsch also reads each "
    "cell's area) and is refused in exact mode (physics.mode = 'exact' or "
    "GPUWM_WRF_EXACT=1)")

#: ``cu_physics`` values that read ``cfg.dx`` and take the column's spacing.
CELL_DX_CU_SCHEMES = {
    1: "Kain-Fritsch (KF-eta)", 5: "Grell-3D", 7: "CAM Zhang-McFarlane",
    10: "KF-CuP", 11: "multi-scale Kain-Fritsch", 14: "KIAPS SAS",
    96: "New SAS", 99: "the previous Kain-Fritsch",
}

#: Schemes that read the spacing only under another key:
#: ``cu_physics: (key, value, what reads it)``.
DX_READ_ONLY_WITH = {
    5: ("ishallow", 1, "its shallow closure"),
    96: ("nsas_dx_factor", 1, "the 250/dx scaling of its trigger velocities"),
}

#: Schemes that already read the column spacing without the switch.
ALREADY_PER_CELL = {3: "Grell-Freitas", 16: "New Tiedtke"}

#: ``shcu_physics`` values that read one ``cfg.dx`` and are not served.
UNSERVED_SHALLOW = {5: "Deng shallow convection"}


def cell_dx_refusal(cfg) -> str | None:
    """Why ``cfg`` cannot run with ``cumulus_cell_dx`` on, or None."""
    if type(cfg.cumulus_cell_dx) is not bool:
        return "cumulus_cell_dx must be true or false"
    if not cfg.cumulus_cell_dx:
        return None
    cu = int(cfg.cu_physics)
    served = ", ".join(f"{k} ({v})" for k, v in CELL_DX_CU_SCHEMES.items())
    if cu in ALREADY_PER_CELL:
        return (f"cumulus_cell_dx = true with cu_physics = {cu}: "
                f"{ALREADY_PER_CELL[cu]} reads each cell's spacing without "
                "the switch; leave it false")
    if cu not in CELL_DX_CU_SCHEMES:
        what = "no cumulus scheme runs" if cu == 0 else (
            "the scheme reads no grid spacing, or has no per-cell form")
        return (f"cumulus_cell_dx = true with cu_physics = {cu}: {what}, so "
                f"the switch would change nothing. It serves {served}")
    if cu in DX_READ_ONLY_WITH:
        key, value, where = DX_READ_ONLY_WITH[cu]
        if int(getattr(cfg, key)) != value:
            return (f"cumulus_cell_dx = true with cu_physics = {cu} needs "
                    f"{key} = {value}: {CELL_DX_CU_SCHEMES[cu]} reads the "
                    f"spacing only in {where}, so the switch would change "
                    "nothing")
    shallow = int(getattr(cfg, "shcu_physics", 0) or 0)
    if shallow in UNSERVED_SHALLOW:
        return (f"cumulus_cell_dx = true with shcu_physics = {shallow}: "
                f"{UNSERVED_SHALLOW[shallow]} still reads the one nominal dx, "
                "so half the convection would keep it")
    from woof import correct_mode
    if (correct_mode.STRICT or correct_mode.resolution_of(cfg).mode
            == correct_mode.PHYSICS_MODE_EXACT):
        return EXACT_REFUSAL
    return None


def scheme_dx(cfg, driver, shape):
    """``cfg.dx``, or with the switch on the driver's ``[ny, nx]`` column spacing."""
    if not getattr(cfg, "cumulus_cell_dx", False):
        return cfg.dx
    return driver_column(driver, shape, "cumulus_cell_dx")


def driver_column(driver, shape, switch: str):
    """The driver's ``[ny, nx]`` column spacing for ``switch``, or ValueError."""
    import cupy as cp

    column = None if driver is None else getattr(driver, "gf_dx_column", None)
    if column is None:
        raise ValueError(
            f"{switch} = true needs one spacing per column "
            "(gf_dx_column), which only the hex column route carries")
    if tuple(column.shape) != tuple(shape):
        raise ValueError(f"driver gf_dx_column must be [ny, nx]={tuple(shape)}, "
                         f"got {tuple(column.shape)}")
    return cp.ascontiguousarray(column, dtype=cp.float32)


def is_column(dx) -> bool:
    """Whether a launcher's ``dx`` is the per-column array, not a number."""
    return getattr(dx, "ndim", 0) > 0


def dx_argument(dx, columns: int, define: str = "CUMULUS_CELL_DX"):
    """``(kernel argument, defines)`` for a launcher's ``dx``.

    ``define`` names the integer define that compiles the unit with one ``dx``
    per column; Shin-Hong's is SHINHONG_CELL_DX.  A number adds no define, so
    the unit is the program it always was.
    """
    import numpy as np

    if not is_column(dx):
        return np.float32(dx), ()
    if (dx.size != columns or dx.dtype != np.float32
            or not dx.flags.c_contiguous):
        raise ValueError(f"a per-column dx must be {columns} contiguous "
                         f"float32 values, got {dx.dtype} {dx.shape}")
    return dx, ((define, 1),)
