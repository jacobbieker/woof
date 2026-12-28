"""``physics_cell_dx``: each column's own grid spacing for the column physics that reads one ``cfg.dx``.

A graded hex mesh hands the engine its finest spacing as ``dx``, so every
coarser cell is treated as a fine one.  The schemes in :data:`SERVED` can
read the per-column spacing the cumulus schemes already have instead (the
driver's ``gf_dx_column``, metres).  Their kernels then compile with
their own define (``TD_DX_COLUMN``, ``MYNN_SFCLAY_DX2D``, ...); without it
each unit is the program it was.

* unset (the default): the orographic drag reads each cell's spacing wherever
  the columns differ from ``dx``, in correct and exact mode; so do the MM5,
  revised MM5, MYNN and Pleim-Xiu surface layers and the MYNN PBL, except that
  the hex route keeps the one ``dx`` for them in exact mode and beside
  ``pbl3d_opt = 1``;
* ``false``: one spacing for every cell, the rule before 2026-12-23;
* ``true``: every selected scheme it serves.  Refused where there is none.

Only the hex column route has ``gf_dx_column``, so nothing changes on a
lat-lon grid; on a uniform mesh the drag keeps the one ``dx`` and its unit.

This is what MPAS does: v8.4.2 hands both drags ``dx_p = len_disp /
meshDensity**0.25`` per cell (mpas_atmphys_driver_gwdo.F:533,765,788).  WRF
hands ``gwdo`` an array, ``dx2d``, but fills it with the one DX
(module_physics_init.F:5870-5892 at v4.8.1), and ``gwdo_gsl`` the scalar,
which is right on its own uniform grid.  MPAS also hands its MM5, revised
MM5 and MYNN surface layers and its MYNN PBL each cell's spacing.  Pleim-Xiu is not in MPAS:
there ``true`` leaves WRF's words in exact mode too.  Cumulus has its own
switch, ``cumulus_cell_dx`` (:mod:`woof.core.cumulus_cell_dx`).
"""
from __future__ import annotations

import functools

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

#: The ``gwd_opt`` values whose drag reads each cell's spacing when the key is unset.
DRAG_DEFAULT = (1, 3)


def _own_physics(cfg) -> bool:
    """GFS v17's physics group runs in place of the driver's, with its own drag on each cell's spacing."""
    return getattr(cfg, "physics_order", "wrf") == "gfs_v17_group"


def cell_dx_refusal(cfg) -> str | None:
    """Why ``cfg`` cannot run with its ``physics_cell_dx``, or None."""
    value = cfg.physics_cell_dx
    if value is not None and type(value) is not bool:
        return "physics_cell_dx must be true or false (or left unset)"
    if not value:
        return None
    if _own_physics(cfg):
        return ("physics_cell_dx = true with the gfs_v17 suite: it runs its own physics, which reads each cell's "
                "spacing already, so the switch would change nothing")
    if not any(int(getattr(cfg, key, 0) or 0) == number for key, number in SERVED):
        served = ", ".join(f"{key} = {number} ({what})"
                           for (key, number), what in SERVED.items())
        return ("physics_cell_dx = true, but no selected scheme reads it, so "
                f"the switch would change nothing. It serves {served}")
    if int(getattr(cfg, "pbl3d_opt", 0) or 0):
        return ("physics_cell_dx = true with pbl3d_opt = 1: its TKE step still "
                "reads the one nominal dx, so MYNN would mix the two")
    return None


def columns_differ(column, dx) -> bool:
    """Whether any of a host's column spacings is not its nominal ``dx``."""
    import numpy as np
    return column is not None and bool((np.asarray(column, np.float32) != np.float32(dx)).any())


def drag_spacing(cfg) -> str | None:
    """``"per cell"`` or ``"one"``: the rule this run's orographic drag follows; None without a drag.

    The rule and not its effect, so every rank and time-step class of a run names the same one."""
    option = int(getattr(cfg, "gwd_opt", 0) or 0)
    if ("gwd_opt", option) not in SERVED or _own_physics(cfg):
        return None
    value = getattr(cfg, "physics_cell_dx", None)
    wanted = option in DRAG_DEFAULT if value is None else value
    return "per cell" if wanted else "one"


#: The identity entry of a checkpoint that says which rule its drag followed.
DRAG_KEY = "orographic_drag_spacing"

_WORDS = {"one": "the mesh's finest grid spacing in every cell", "per cell": "each cell's own grid spacing"}


@functools.cache
def _say_kept() -> None:
    print("resume: this checkpoint's orographic drag read the mesh's finest grid spacing in every cell, and this "
          "run goes on with it (physics_cell_dx = true on a new run reads each cell's own)", flush=True)


@functools.cache
def say_schemes_kept() -> None:
    print("note: this checkpoint's surface gust and MYNN read the mesh's finest grid spacing in every cell, and "
          "the forecast goes on with it; a new forecast reads each cell's own (physics_cell_dx)", flush=True)


def resume_drag(seam, identity) -> None:
    """Give the resuming ``seam`` the drag spacing rule its checkpoint was made with.

    An identity without :data:`DRAG_KEY` ran one spacing. With ``physics_cell_dx`` unset the run goes on with that
    rule and says so; a set value that asks for the other rule is refused by name. Where every column has the
    nominal spacing both rules give the same words, so only the name is carried."""
    then, now = identity.get(DRAG_KEY, "one"), seam.drag_spacing
    if now is None or then == now:
        return
    if seam._driver.column_dx_differs:
        setting = getattr(seam, "drag_setting", None)
        if setting is not None:
            raise ValueError(
                f"this checkpoint's orographic drag read {_WORDS[then]}, and physics_cell_dx = "
                f"{str(setting).lower()} asks for {_WORDS[now]}, so the drag would change in the middle of the "
                "forecast. Leave physics_cell_dx unset to go on with the checkpoint's, or give the value it was "
                "written with.")
        _say_kept()
    seam.drag_spacing = then
    seam._driver.drag_keeps_one_spacing = then == "one"
    getattr(seam, "_identity", {}).pop(DRAG_KEY, None)


def scheme_spacing(cfg, correct: bool) -> str | None:
    """:func:`drag_spacing` for the surface layer's gust and MYNN on the hex route; None where neither runs.

    Unset, it is per cell in correct mode (``correct``), and one spacing in
    exact mode and beside ``pbl3d_opt = 1``, whose TKE step reads one ``dx``."""
    if _own_physics(cfg) or not any(
            key != "gwd_opt" and int(getattr(cfg, key, 0) or 0) == number for key, number in SERVED):
        return None
    value = getattr(cfg, "physics_cell_dx", None)
    if value is None:
        value = bool(correct) and not int(getattr(cfg, "pbl3d_opt", 0) or 0)
    return "per cell" if value else "one"


#: The identity entry of a checkpoint that says which rule its gust and MYNN followed.
SCHEME_KEY = "gust_and_mynn_spacing"


def scheme_spacing_of(identity, cfg, now: str | None, differ: bool) -> str | None:
    """The rule a run that goes on from a checkpoint with ``identity`` follows: the checkpoint's.

    ``now`` is this run's own.  A named ``physics_cell_dx`` that says otherwise
    is refused, and so is a per-cell checkpoint in a run without that rule.  An
    identity without :data:`SCHEME_KEY` ran one spacing unless the key was true."""
    if now is None:
        return None
    value = getattr(cfg, "physics_cell_dx", None)
    then = identity.get(SCHEME_KEY, "per cell" if value else "one")
    if value is None and then == "one":
        return then
    if not differ or then == now:
        return now
    raise ValueError(
        f"this checkpoint's surface gust and MYNN read {_WORDS[then]}, and this run's would read {_WORDS[now]}, so "
        "they would change in the middle of the forecast. Go on with the physics_cell_dx and the physics mode the "
        "checkpoint was written with.")


def physics_dx(cfg, driver, shape):
    """The gust's and MYNN's ``dx``: ``cfg.dx``, or the driver's ``[ny, nx]`` column spacing.

    ``driver.scheme_column_dx`` (the hex backend's :func:`scheme_spacing`) decides; None leaves it to the key."""
    per_cell = getattr(driver, "scheme_column_dx", None)
    if per_cell is None:
        per_cell = getattr(cfg, "physics_cell_dx", None)
    return _column_dx(driver, shape) if per_cell else cfg.dx


def _column_dx(driver, shape):
    from woof.core.cumulus_cell_dx import driver_column
    return driver_column(driver, shape, "physics_cell_dx")


def cell_dx(cfg, driver, shape):
    """The spacing a surface layer or MYNN reads (PhysicsDriver.cell_spacing).

    The hex backend's rule (:func:`scheme_spacing`) or a named ``physics_cell_dx`` decides, as in
    :func:`physics_dx`.  With neither, a host whose cells differ gives each column its own, as MPAS does."""
    if (getattr(driver, "scheme_column_dx", None) is None and getattr(cfg, "physics_cell_dx", None) is None
            and getattr(driver, "column_dx_differs", False)
            and not getattr(driver, "drag_keeps_one_spacing", False)):
        return _column_dx(driver, shape)
    return physics_dx(cfg, driver, shape)


def drag_dx(cfg, driver, shape):
    """The orographic drag's ``dx``: the column spacing with the key true, and by default where it varies."""
    if getattr(cfg, "physics_cell_dx", None):
        return _column_dx(driver, shape)
    if (drag_spacing(cfg) == "per cell" and getattr(driver, "column_dx_differs", False)
            and not getattr(driver, "drag_keeps_one_spacing", False)):
        return _column_dx(driver, shape)
    return cfg.dx
