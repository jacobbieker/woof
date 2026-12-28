"""Rank-local checkpoints at a drained, committed shared step boundary."""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np

from woof.hex import restart_resplit
from woof.hex.checkpoint_io import checkpoint_time
from woof.hex import wind_max
from woof.hex.uh_layers import checkpoint_words

SCHEMA = "gpuwm-hex.samehost-checkpoint/v1"
RANK_COUNT = "rank_count"


#: Constructor receipt fields that name where a run's files are, not what they hold. THE BREAKAGE THIS PREVENTS
#: (1 Dec 2026): a multi-rank resume into a new work dir was refused on 'init_path' alone (the work dir's
#: forecast.physics-init.nc), so a checkpoint could be resumed only in the folder that wrote it.
_PATH_FIELDS = ("init_path",)


def _configuration(config):
    """``asdict(config)`` without a later option left at its default, so earlier checkpoints still resume."""
    values = asdict(config)
    if values.get("config_rayleigh_damp_eddy_reference") == "zonal_mean":
        del values["config_rayleigh_damp_eddy_reference"]
    return values


def _without_mavail(receipt):
    """The constructor receipt as the same run has it without LANDUSE.TBL's MAVAIL, so a checkpoint reaches the ranks'
    backends under either rule: they go on with its rule or refuse it by name (``_with_mavail``)."""
    audit = dict(receipt.get("sealed_host_contract_audit") or {})
    before = audit.pop("identity_sha256_without_mavail", None)
    if before is None:
        return receipt
    audit["identity_sha256"] = before
    audit["surface_inputs"] = [name for name in audit["surface_inputs"] if name != "mavail"]
    audit["host_array_bytes"] -= 4 * int(audit["n_columns"])      # its float32 array
    given = receipt["surface_inputs"]
    return {**receipt, "sealed_host_contract_audit": audit, "surface_inputs": {
        **given, "inputs": {name: item for name, item in given["inputs"].items() if name != "mavail"},
        "required": [item for item in given["required"] if item.get("keyword") != "mavail"]}}


def _of_this_build(receipt):
    """The constructor receipt without what older builds' digests would be, which is no setting of the run."""
    audit = receipt.get("sealed_host_contract_audit") or {}
    if "identities_before" not in audit:
        return receipt
    return {**receipt, "sealed_host_contract_audit": {
        name: value for name, value in audit.items() if name != "identities_before"}}


def older_receipts(receipt):
    """The constructor receipts the same run has on each build older than some of its corrections. A checkpoint of one
    reaches the ranks' backends, which go on without those corrections (``_with_newer_corrections``)."""
    audit = receipt.get("sealed_host_contract_audit") or {}
    for keys, digest, without_mavail in audit.get("identities_before", ()):
        own = _of_this_build(receipt)
        yield {**own, "sealed_host_contract_audit": {
            **own["sealed_host_contract_audit"], "identity_sha256": digest,
            **({} if without_mavail is None else {"identity_sha256_without_mavail": without_mavail}),
            "physics": {name: value for name, value in audit["physics"].items() if name not in keys}}}


def earlier_identities(*, host, **shas):
    """This run's identities as an earlier build's checkpoint may carry them: with the path fields, and without the
    corrections that build did not have."""
    hosts = [host, *({**host, "constructor_receipt": receipt}
                     for receipt in older_receipts(host.get("constructor_receipt", {})))]
    return [identity(host=each, with_paths=paths, **shas) for each in hosts for paths in (False, True)][1:]


def identity(*, host, grid_sha256, layouts_sha256, part_sha256, with_paths=False):
    """What a rank checkpoint must share with the run that resumes it. ``with_paths`` is the digest before the
    path fields were left out, which :func:`validate` still accepts from a checkpoint written then."""
    from woof.hex.stochastic import StochasticConfig
    stochastic = StochasticConfig.parse(host.get("stochastic"))
    receipt = _without_mavail(_of_this_build(dict(host.get("constructor_receipt", {}))))
    if not with_paths:
        for name in _PATH_FIELDS:
            receipt.pop(name, None)
    result = {
        "grid_sha256": grid_sha256, "layouts_sha256": layouts_sha256,
        "part_sha256": part_sha256,
        "configuration_sha256": hashlib.sha256(json.dumps(
            _configuration(host["config"]), sort_keys=True, default=str).encode()).hexdigest(),
        "scalar_names": list(host["scalar_names"]),
        "physics_backend": host.get("physics_backend"),
        "seam_options": dict(host.get("seam_options", {})),
        "constructor_sha256": hashlib.sha256(json.dumps(
            receipt, sort_keys=True, default=str).encode()).hexdigest(),
    }
    if stochastic.enabled:
        result["stochastic"] = stochastic.state_json()
    return result


def identity_detail(*, host):
    """The plain values behind :func:`identity`'s two digests (the configuration and the constructor receipt), as
    JSON text, kept in the checkpoint so a refused resume names the field that differs (:func:`identity_diff`)."""
    return {
        "configuration": json.loads(json.dumps(_configuration(host["config"]), sort_keys=True, default=str)),
        "constructor": json.loads(json.dumps(_of_this_build(host.get("constructor_receipt", {})), sort_keys=True,
                                             default=str)),
    }


def _leaves(prefix, value, out):
    if isinstance(value, dict):
        for key in sorted(value):
            _leaves(f"{prefix}/{key}" if prefix else str(key), value[key], out)
    elif isinstance(value, list) and value and any(isinstance(item, (dict, list)) for item in value):
        for index, item in enumerate(value):
            _leaves(f"{prefix}/{index}", item, out)
    else:
        out[prefix] = value


def identity_diff(written, expected, written_detail=None, expected_detail=None, limit=8):
    """The identity keys that differ and, where both details are at hand, the configuration or constructor fields
    behind a differing digest: '<key>: <checkpoint value> != <this run>' lines."""
    lines = []
    written = written if isinstance(written, dict) else {}
    for key in sorted(set(written) | set(expected)):
        if written.get(key) != expected.get(key):
            lines.append(key)
    sections = {"configuration_sha256": "configuration", "constructor_sha256": "constructor"}
    if isinstance(written_detail, dict) and isinstance(expected_detail, dict):
        for key in [k for k in lines if k in sections]:
            a, b = {}, {}
            _leaves("", written_detail.get(sections[key], {}), a)
            _leaves("", expected_detail.get(sections[key], {}), b)
            fields = [f for f in sorted(set(a) | set(b)) if a.get(f) != b.get(f)]
            lines.extend(f"{sections[key]}/{f}: {str(a.get(f))[:120]!s} != {str(b.get(f))[:120]!s}"
                         for f in fields[:limit])
            if len(fields) > limit:
                lines.append(f"{sections[key]}: {len(fields) - limit} more fields differ")
    return lines


def validate(checkpoint, *, expected, schedule, rank_count, detail=None, earlier=None):
    """``earlier``: this run's identities as an earlier build's checkpoint may carry them
    (:func:`earlier_identities`), or one of them; one with path fields resumes in its own work dir as it did."""
    if not isinstance(checkpoint, dict) or checkpoint.get("schema") != SCHEMA:
        raise ValueError("same-host restart needs a rank-local checkpoint; a single-card checkpoint lacks rank halo and physics state")
    if len(checkpoint.get("ranks", [])) != rank_count:   # first: another count is another partition, which says less
        from woof.hex.restart_ranks import count_words
        raise ValueError(count_words(len(checkpoint.get("ranks", [])), rank_count))
    known = [expected, *(() if earlier is None else [earlier] if isinstance(earlier, dict) else earlier)]
    if checkpoint.get("identity") not in known:
        differs = identity_diff(checkpoint.get("identity"), expected, checkpoint.get("identity_detail"), detail)
        raise ValueError("same-host checkpoint mesh, partition, configuration or species differ; its local arrays would "
                         "resume on different columns or physics. Differs: " + "; ".join(differs))
    step = int(checkpoint["step"])
    if not 0 <= step < int(schedule["steps"]):
        raise ValueError("checkpoint must be at a committed step before the end; --start-time/--hours name the ORIGINAL run")
    if checkpoint_time(schedule, step) != checkpoint["valid_time"]:
        raise ValueError("same-host checkpoint valid time differs from the requested original schedule")
    expected_seconds = step * float(checkpoint["dt_seconds"])
    for entry in checkpoint["ranks"]:
        if float(entry["state"]["time_seconds"]) != expected_seconds:
            raise ValueError("same-host checkpoint rank state does not share the committed clock")
        carrier = entry["forcing"]
        if carrier is not None and float(carrier["time_seconds"]) != expected_seconds:
            raise ValueError("same-host checkpoint forcing does not share the committed clock")
    return step


def download_rank(stack, layout, forcing):
    from .fullstep_lts_restart_v841 import download_class_state
    cp = stack["driver"].cp
    cp.cuda.get_current_stream().synchronize()
    carrier = None if forcing is None else {
        "rthdynten": np.ascontiguousarray(cp.asnumpy(forcing.rthdynten)),
        "rqvdynten": np.ascontiguousarray(cp.asnumpy(forcing.rqvdynten)),
        "time_seconds": float(forcing.time_seconds),
    }
    # The GFS-format stream's running averages, extremes and bucket starts on this rank's owned cells (None when
    # the stream is off), so a resumed run's gfs-sfcf files continue them as the one-card files do.
    from woof.hex import gfs_history
    return {"state": download_class_state(stack["driver"], layout),
            "backend_state": stack["backend"].restart_state(), "forcing": carrier,
            "stochastic": (stack["driver"].stochastic.process.snapshot()
                           if hasattr(stack["driver"], "stochastic") else None),
            "uh_layers": checkpoint_words(stack.get("uh_layers")),
            "wind_max": wind_max.checkpoint_words(stack.get("wind_max")),
            gfs_history.CHECKPOINT_KEY: gfs_history.rank_checkpoint(stack),
            restart_resplit.COLUMNS: restart_resplit.columns(layout)}


def constructor_kwargs(entry):
    from .fullstep_lts_restart_v841 import class_restart_state
    state, saved = class_restart_state(entry["state"])
    return {"state": state, "saved_diagnostics": saved,
            "backend_restart": entry["backend_state"],
            "stochastic_restart": entry.get("stochastic")}


def scatter_analysis(checkpoint, layouts, state, saved):
    """A DA-cycling restart on same-host ranks: the recoupled whole-mesh analysis (``state``, ``saved``, as
    ``woof.hex.jedi_contract.recouple_da_cycling`` returns them) in place of every rank's checkpointed dycore state
    and saved diagnostics, on all of the rank's local columns and edges, halos included, in local order.

    Every other field of a rank entry resumes from the checkpoint: the physics backend's restart state (its
    accumulators and land state), the pending GF dynamics tendencies, the stochastic pattern and the GFS-format
    stream. That is the one-card DA-cycling restart (``run_cuda_v841_forecast``: analysis state and saved
    diagnostics, ``backend_state`` and ``gf_dynamics_tendencies`` from the checkpoint) and the one-card LTS one
    (``fullstep_lts_restart_v841``), so a run on N ranks starts from the same words as the run on one card."""
    from .fullstep_lts_restart_v841 import _SAVED, slice_global_state
    ranks = checkpoint["ranks"]
    if len(ranks) != len(layouts):
        raise ValueError(f"the checkpoint holds {len(ranks)} ranks and the partition {len(layouts)}; the analysis "
                         "would be cut to columns no rank resumes")
    for entry, layout in zip(ranks, layouts):
        written = entry["state"]
        local_state, local_saved = slice_global_state(state, saved, layout)
        replaced = {"time_seconds": float(written["time_seconds"])}
        for name in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
            replaced[name] = np.ascontiguousarray(getattr(local_state, name), dtype=np.asarray(written[name]).dtype)
        replaced["saved"] = {name: np.ascontiguousarray(getattr(local_saved, name),
                                                        dtype=np.asarray(written["saved"][name]).dtype)
                             for name in _SAVED}
        for name in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
            if replaced[name].shape != np.asarray(written[name]).shape:
                raise ValueError(f"the analysis {name} on rank columns has shape {replaced[name].shape}, the "
                                 f"checkpoint's {np.asarray(written[name]).shape}: the rank would resume misaligned")
        entry["state"] = replaced
    return checkpoint


def restore_forcing(entry, stack):
    from woof.hex.cuda_driver import CudaV841GfDynamicsTendencies
    value = entry["forcing"]
    if value is None:
        return None
    cp = stack["driver"].cp
    carrier = CudaV841GfDynamicsTendencies(
        rthdynten=cp.asarray(value["rthdynten"]), rqvdynten=cp.asarray(value["rqvdynten"]),
        time_seconds=float(value["time_seconds"]))
    carrier.validate(cp=cp, n_vert_levels=int(stack["driver"].atmosphere.state.rho.shape[0]),
                     n_cells=int(stack["driver"].atmosphere.state.rho.shape[-1]))
    return carrier


def sealed(*, entries, expected, step, schedule, dt, extra=None, detail=None):
    """The checkpoint of every rank's state at ``step``."""
    # Every rank naming its columns, the checkpoint resumes on any count (woof.hex.restart_resplit).
    named = {restart_resplit.KEY: 1} if all(restart_resplit.COLUMNS in entry for entry in entries) else {}
    payload = {"schema": SCHEMA, RANK_COUNT: len(entries), **named, "identity": expected, "identity_detail": detail,
               "ranks": entries, "step": step, "valid_time": checkpoint_time(schedule, step), "dt_seconds": dt}
    # ``extra``: records a restart reads besides the rank state (the IAU window, woof.hex.iau_native).
    payload.update(extra or {})
    return payload


def write(path, **values):
    from woof.hex.checkpoint_io import write_checkpoint
    path = Path(path)
    write_checkpoint(path, sealed(**values))
    return {"path": str(path), "bytes": path.stat().st_size, "step": values["step"]}
