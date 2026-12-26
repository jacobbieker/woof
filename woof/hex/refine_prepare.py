"""Mesh epochs of a ``[hex_amr]`` run on the host: grid, static and the epoch's identity (hex AMR C4).

An *epoch* is an immutable mesh.  Epoch 0 is an ordinary generated mesh restamped so that ``nominalMinDc`` and the
``meshDensity`` normalisation are the run's ``dx_min`` (:func:`base_epoch`); every later one comes from the one it
replaces through ``rw_mpas_patch --generate`` (:func:`patch_epoch`), and its static through
``rw_mpas_static --patch-from`` (:func:`epoch_static`), which reads geography only where a polygon changed.

THE BREAKAGE THE RESTAMP PREVENTS (:func:`woof.hex.refine_amr.check_epoch`): the generator stamps a mesh with its own
finest spacing, so a 120 km base carries ``nominalMinDc = 120 km`` and density 1.  A 60 km patch's cells are written
with density relative to 60 km, so without the restamp the carried and the new cells of one epoch would mean
different lengths by the same number, and every scale-aware column dx would be wrong on one side of the seam.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .moving_members import _run_logged, _sha256, _tool
from .refine_amr import AmrRefusal

#: the shortest cell-centre distance of an admitted mesh, as a share of the spacing it was asked for (the published
#: 25 km variable mesh: 17.9 km)
SHORTEST_EDGE_SHARE = 0.7


class PatchRefused(AmrRefusal):
    """The generator refused a patch: ``code`` is its stable name, the message its reason."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[hex_amr] patch refused ({code}): {message}")
        self.code = code


def tool(name: str) -> Path:
    return _tool(name)


def _cells(grid: Path) -> int:
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(grid) as ds:
        return int(ds.dimensions["nCells"].size)


def _epoch(folder: Path, record: dict[str, Any] | None) -> dict[str, Any]:
    grid = folder / "grid.nc"
    return dict(folder=folder, grid=grid, record=record, n_cells=_cells(grid), grid_sha256=_sha256(grid))


def base_epoch(spec: Mapping[str, Any], folder: Path, *, dx_min_km: float, grid: Path | None = None,
               env: dict[str, str] | None = None) -> dict[str, Any]:
    """Epoch 0: the mesh of ``spec`` (or an existing generated ``grid``), stamped with the run's ``dx_min``."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "spec.json").write_text(json.dumps(dict(spec), indent=2) + "\n")
    if grid is None:
        grid = folder / "generated.nc"
        _run_logged([tool("MESH"), "--spec", folder / "spec.json", "--out", grid, "--receipt", folder / "mesh.json",
                     "--clobber"], folder / "logs" / "mesh.log", env=env)
    _run_logged([tool("PATCH"), "--rebase", grid, "--dx-min-km", repr(float(dx_min_km)), "--out", folder / "grid.nc",
                 "--clobber"], folder / "logs" / "rebase.log", env=env)
    named = [line.split()[1] for line in (folder / "logs" / "rebase.log").read_text().splitlines()
             if line.startswith("epoch ")]
    return dict(_epoch(folder, None), epoch_hash=named[-1] if named else None)


def patch_request(*, base: Mapping[str, Any], live: Sequence[Mapping[str, Any]], change: Mapping[str, Any],
                  dx_min_km: float, dx_max_km: float | None = None, transition_cells: int = 32,
                  **extra: Any) -> dict[str, Any]:
    """The generator's request (``refine_patch::PatchRequest``)."""

    out = dict(base=dict(base), live=[dict(p) for p in live], change=dict(change), dx_min_km=float(dx_min_km),
               transition_cells=int(transition_cells), **extra)
    if dx_max_km is not None:
        out["dx_max_km"] = float(dx_max_km)
    return out


def patch_epoch(old: Mapping[str, Any], folder: Path, *, before: Mapping[str, Any] | None = None,
                env: dict[str, str] | None = None, **request: Any) -> dict[str, Any]:
    """The epoch that replaces ``old`` (:func:`patch_request` words); :class:`PatchRefused` if the generator refuses.

    ``before``: the epoch ``old`` replaced.  Dropping the patch that made ``old`` then returns it word for word.
    """

    from .moving_case import MovingCaseError

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    words = folder / "request.json"
    words.write_text(json.dumps(patch_request(**request), indent=2) + "\n")
    argv = [tool("PATCH"), "--generate", words, "--old", old["grid"], "--out", folder, "--clobber"]
    if before is not None and old.get("record") is not None:
        argv += ["--pop-lineage", Path(old["folder"]) / "lineage.json", "--pop-epoch", before["grid"]]
    try:
        _run_logged(argv, folder / "logs" / "patch.log", env=env)
    except MovingCaseError:
        refusal = folder / "refusal.json"
        if refusal.is_file():
            why = json.loads(refusal.read_text())
            raise PatchRefused(why["code"], why["message"]) from None
        raise
    return _epoch(folder, json.loads((folder / "lineage.json").read_text()))


def static_supersample(dx_min_km: float) -> int:
    """The 30-arc-second sampling factor of every epoch of a run: the one its finest patch needs.

    THE BREAKAGE THIS PREVENTS: :func:`woof.hex.mesh_point.thirty_second_supersample` sizes the factor from one
    grid's shortest edge, so a sub-kilometre patch would change it between epochs, and the carried cells' rows (built
    at the old factor) would not be a full build's.
    """

    from .mesh_point import THIRTY_SECOND_PIXEL_M

    ratio = THIRTY_SECOND_PIXEL_M * math.sqrt(2.0) / (SHORTEST_EDGE_SHARE * 1000.0 * float(dx_min_km))
    return 1 if ratio < 1.0 else int(math.floor(ratio)) + 1


def epoch_static(epoch: Mapping[str, Any], out: Path, *, dx_min_km: float, old: Mapping[str, Any] | None = None,
                 receipt: Path | None = None, geog: Path | None = None, extra: Sequence[str] = (),
                 env: dict[str, str] | None = None) -> float:
    """The epoch's static file; from ``old`` (an epoch with a ``static``) only changed cells read geography."""

    from .engines import static_geog_argv

    argv = [tool("STATIC"), "--grid", epoch["grid"], "--out", out, "--clobber", *extra, *static_geog_argv(geog)]
    factor = static_supersample(dx_min_km)
    if factor > 1:
        argv += ["--supersample-30s", str(factor)]
    if receipt is not None:
        argv += ["--receipt", receipt]
    if old is not None:
        argv += ["--patch-from", old["static"], "--patch-maps", epoch["folder"]]
    return _run_logged(argv, Path(epoch["folder"]) / "logs" / "static.log", env=env)


def epoch_operator(old: Mapping[str, Any], new: Mapping[str, Any], out: Path, *, velocity: str = "cell") -> dict[str, Any]:
    """The overlap operator of an epoch change with its exact carry (:class:`woof.hex.refine_transfer.EpochCarry`).

    With both epochs' ``init`` a column whose terrain smoothing changed is remapped, not carried.
    """

    from .moving_members import STAGE_CALL, build_carry_operator
    from .moving_zone import ZoneMap
    from .refine_transfer import EpochCarry

    out = Path(out)
    if STAGE_CALL.get() is not None:   # in a process of its own, so that a run that ends can stop it
        ends = [{k: str(e[k]) for k in ("grid", "init") if e.get(k)} for e in (old, new)]
        receipt = out.with_name(f"{out.stem}.json")
        _run_logged([sys.executable, "-c", "import json, sys; from woof.hex.refine_prepare import epoch_operator as f; "
                     "old, new, out, velocity, receipt = json.loads(sys.argv[1]); "
                     "open(receipt, 'w').write(json.dumps(f(old, new, out, velocity=velocity)))",
                     json.dumps([*ends, str(out), velocity, str(receipt)])], out.parent / "logs" / f"{out.stem}.log")
        return json.loads(receipt.read_text())
    partial = out.with_name(f"{out.stem}.building.npz")
    receipt = dict(build_carry_operator(old["grid"], new["grid"], partial), out=str(out))
    zone = ZoneMap.build(old["grid"], new["grid"], source_init=old.get("init"), target_init=new.get("init"))
    EpochCarry.of(zone, velocity).append(partial)
    partial.replace(out)   # a reader never finds an operator without its carry
    keep = ("carried_cells", "column_cells", "zone_target_cells", "zone_source_cells", "carried_faces",
            "zone_area_fraction", "column_zgrid_shift_abs_max_m")
    return dict(receipt, carry={key: zone.receipt[key] for key in keep}, velocity=velocity)
