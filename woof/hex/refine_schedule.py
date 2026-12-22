"""``woof.hex.amr_schedule/1``: the adapt and look rows of ``amr-schedule.jsonl`` (hex_amr C2).

Every row carries every key of its table in the canonical order below; keys a later phase fills are null until
then (C5: state hashes; C6: decisions, crossings, look contents).  Not imported by any default path.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "woof.hex.amr_schedule/1"
KINDS = ("refine", "release", "coarsen_below_base", "return_to_base", "follow_move", "split_merge")
SEEDINGS = ("midpoint", "mis_delete")
OPERATOR_KEYS = ("W", "Wt", "dual", "trisk")
LINEAGE_KEYS = ("fresh", "popped", "seeding", "doublings", "lloyd_iters", "frozen_ring")
FOOTPRINT_KEYS = ("centre_lat", "centre_lon", "size_km", "margin_km", "dx_km", "dx_from_km", "transition_cells",
                  "ramp_km", "band_cells", "area_cells")
DENSITY_KEYS = ("kind", "params", "band_values")
NUMERICS_KEYS = ("determinism", "physics_mode", "woof_commit", "config_hash")

#: Adapt-row keys in canonical order, each with the phase that fills it.
ADAPT_KEYS: dict[str, str] = {
    "schema": "C2", "row": "C2", "adapt_index": "C2", "patch_id": "C2", "parent_patch_id": "C2", "kind": "C2",
    "t_adapt_s": "C2", "macro_index": "C2", "macro_step_s": "C2", "look_cadence_s": "C2", "look_phase_s": "C2",
    "epoch_before": "C2", "epoch_after": "C2", "base_epoch": "C2", "patch_artefact": "C2",
    "operator_hashes": "C2", "lineage": "C2", "footprint": "C2", "density": "C2", "source_look": "C2",
    "state_hash_pre": "C5", "state_hash_post": "C5", "decision": "C6", "crossing": "C6", "binding": "C6",
    "indicator_detail": "C6", "surrogate": "C6", "numerics": "C2",
}
#: Look-row keys in canonical order with their filling phase.
LOOK_KEYS: dict[str, str] = {
    "schema": "C2", "row": "C2", "look_index": "C6", "t_s": "C6", "macro_index": "C6", "candidates": "C6",
    "near_miss": "C6", "near_miss_margin": "C2", "state_hash": "C5", "policy": "C6",
}


class ScheduleError(ValueError):
    """A row that breaks the schema, by key name."""


def config_hash(table: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON (sorted keys, no NaN) of the resolved ``[hex_amr]`` table."""

    text = json.dumps(table, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_plain)
    return hashlib.sha256(text.encode()).hexdigest()


def _plain(value: Any) -> Any:
    if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (set, frozenset, tuple)):
        return sorted(value) if isinstance(value, (set, frozenset)) else list(value)
    raise TypeError(f"{type(value).__name__} is not JSON-serialisable")


def _sub(name: str, value: Any, keys: Sequence[str]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ScheduleError(f"{name} must be a mapping with keys {list(keys)}")
    missing = [k for k in keys if k not in value]
    extra = sorted(set(value) - set(keys))
    if missing or extra:
        raise ScheduleError(f"{name} missing key(s) {missing}, unknown key(s) {extra}")
    return {k: value[k] for k in keys}


def adapt_row(*, adapt_index: int, patch_id: str, parent_patch_id: str | None, kind: str, t_adapt_s: float,
              macro_index: int, macro_step_s: float, look_cadence_s: float, look_phase_s: float, epoch_before: str,
              epoch_after: str, base_epoch: str, patch_artefact: str | None, operator_hashes: Mapping[str, Any],
              lineage: Mapping[str, Any], footprint: Mapping[str, Any], density: Mapping[str, Any],
              source_look: int | None, numerics: Mapping[str, Any]) -> dict[str, Any]:
    """One adapt row: every key present, C5/C6 keys null."""

    if kind not in KINDS:
        raise ScheduleError(f"kind must be one of {list(KINDS)}, got {kind!r}")
    row: dict[str, Any] = dict.fromkeys(ADAPT_KEYS)
    row.update(schema=SCHEMA, row="adapt", adapt_index=adapt_index, patch_id=patch_id,
               parent_patch_id=parent_patch_id, kind=kind, t_adapt_s=t_adapt_s, macro_index=macro_index,
               macro_step_s=macro_step_s, look_cadence_s=look_cadence_s, look_phase_s=look_phase_s,
               epoch_before=epoch_before, epoch_after=epoch_after, base_epoch=base_epoch,
               patch_artefact=patch_artefact, source_look=source_look)
    row["operator_hashes"] = _sub("operator_hashes", operator_hashes, OPERATOR_KEYS)
    row["lineage"] = _sub("lineage", lineage, LINEAGE_KEYS)
    if row["lineage"]["seeding"] not in SEEDINGS:
        raise ScheduleError(f"lineage.seeding must be one of {list(SEEDINGS)}, got {row['lineage']['seeding']!r}")
    foot = _sub("footprint", footprint, FOOTPRINT_KEYS)
    for key in ("band_cells", "area_cells"):
        foot[key] = _sub(f"footprint.{key}", foot[key], ("hash", "count"))
    row["footprint"] = foot
    row["density"] = _sub("density", density, DENSITY_KEYS)
    row["numerics"] = _sub("numerics", numerics, NUMERICS_KEYS)
    return validate(row)


PATCH_SCHEMA = "woof.hex.amr_patch/1"


def adapt_row_from_patch(record: Mapping[str, Any], *, adapt_index: int, t_adapt_s: float, macro_index: int,
                         macro_step_s: float, look_cadence_s: float, look_phase_s: float, determinism: str,
                         physics_mode: str, woof_commit: str, config_hash: str,
                         base_epoch: str | None = None, state_hash_pre: str | None = None,
                         state_hash_post: str | None = None) -> dict[str, Any]:
    """Adapt row from a generator ``lineage.json`` (``woof.hex.amr_patch/1``, rw_mpas_patch --generate).

    Args: record, the parsed lineage.json; the run's macro/look timing and numerics.
    Returns: the validated row. The generator's extra lineage keys and ``quality`` stay in lineage.json.
    """

    if record.get("schema") != PATCH_SCHEMA:
        raise ScheduleError(f"patch record schema must be {PATCH_SCHEMA!r}, got {record.get('schema')!r}")
    base_epoch = record.get("base_epoch") if base_epoch is None else base_epoch
    if base_epoch is None:
        raise ScheduleError("base_epoch is required: pass the run's base epoch hash (the generator records it only when "
                            "the request names it or the patch is the first on the base)")
    lineage = {k: record["lineage"][k] for k in LINEAGE_KEYS if k in record["lineage"]}
    row = adapt_row(adapt_index=adapt_index, patch_id=record["patch_id"], parent_patch_id=record["parent_patch_id"],
                     kind=record["kind"], t_adapt_s=t_adapt_s, macro_index=macro_index, macro_step_s=macro_step_s,
                     look_cadence_s=look_cadence_s, look_phase_s=look_phase_s, epoch_before=record["epoch_before"],
                     epoch_after=record["epoch_after"], base_epoch=base_epoch,
                     patch_artefact=record["patch_artefact"], operator_hashes=record["operator_hashes"],
                     lineage=lineage, footprint=record["footprint"], density=record["density"],
                     source_look=record["source_look"],
                     numerics={"determinism": determinism, "physics_mode": physics_mode, "woof_commit": woof_commit,
                               "config_hash": config_hash})
    row.update(state_hash_pre=state_hash_pre, state_hash_post=state_hash_post)
    return validate(row)


def look_row(*, look_index: int | None = None, t_s: float | None = None, macro_index: int | None = None,
             candidates: Sequence[Any] = (), near_miss: Sequence[Any] = (), near_miss_margin: float,
             state_hash: str | None = None, policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One look row: every key present; in C2 the C6 parts may be empty lists or null."""

    row = {"schema": SCHEMA, "row": "look", "look_index": look_index, "t_s": t_s, "macro_index": macro_index,
           "candidates": list(candidates), "near_miss": list(near_miss), "near_miss_margin": near_miss_margin,
           "state_hash": state_hash, "policy": None if policy is None else dict(policy)}
    return validate(row)


def validate(row: Mapping[str, Any]) -> dict[str, Any]:
    """The row in canonical key order, or a :class:`ScheduleError` naming the missing/unknown key or bad kind."""

    kind = row.get("row")
    if kind not in ("adapt", "look"):
        raise ScheduleError(f"row must be 'adapt' or 'look', got {kind!r}")
    keys = ADAPT_KEYS if kind == "adapt" else LOOK_KEYS
    missing = [k for k in keys if k not in row]
    extra = sorted(set(row) - set(keys))
    if missing or extra:
        raise ScheduleError(f"{kind} row missing key(s) {missing}, unknown key(s) {extra}")
    if row["schema"] != SCHEMA:
        raise ScheduleError(f"schema must be {SCHEMA!r}, got {row['schema']!r}")
    if kind == "adapt" and row["kind"] not in KINDS:
        raise ScheduleError(f"kind must be one of {list(KINDS)}, got {row['kind']!r}")
    return {k: row[k] for k in keys}


def dumps(row: Mapping[str, Any]) -> str:
    """One deterministic JSON line (canonical key order; sub-tables keep their given order; no NaN/inf)."""

    try:
        return json.dumps(validate(row), sort_keys=False, separators=(",", ":"), allow_nan=False, default=_plain)
    except ValueError as err:
        if isinstance(err, ScheduleError):
            raise
        raise ScheduleError(f"row has a non-finite number: {err}") from err


def append(path: str | Path, row: Mapping[str, Any]) -> None:
    """Append ``row`` as one line of ``amr-schedule.jsonl``."""

    line = dumps(row)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")


def read(path: str | Path) -> list[dict[str, Any]]:
    """Every row of a schedule file, validated."""

    rows = []
    for text in Path(path).read_text(encoding="utf-8").splitlines():
        if text.strip():
            rows.append(validate(json.loads(text)))
    return rows
