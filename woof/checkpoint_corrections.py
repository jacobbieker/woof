"""A resume keeps off each correction that is newer than its checkpoint (woof.quirk_corrections.RESUME_KEPT_KEYS).

Apart from woof.quirk_corrections, which the preparation package ships
without the checkpoint reader these functions need."""
from __future__ import annotations

from woof.quirk_corrections import RESUME_KEPT_KEYS, run_scheme_active


def _ran_with(key, stored, run):
    """Whether the run recorded in ``stored`` had correction ``key`` on.  A record without the key ran it off, except
    where the scheme carried the correction before the key existed (correct_mode.KEY_ABSENT_ON): there it ran on, and
    a resume has nothing to keep off.  ``run`` says the scheme where the record does not."""
    if key in stored:
        return bool(stored[key])
    from woof.correct_mode import KEY_ABSENT_ON, absent_value
    if key not in KEY_ABSENT_ON:
        return False
    selectors = {name: stored[name] if name in stored else getattr(run, name, None)
                 for name in ("ra_physics", "ra_sw_physics", "cu_physics")}
    return absent_value(key, selectors)


def _without_newer_corrections(run, stored, written, said, told=None):
    """``run`` with each correction its checkpoint's echo ``stored`` lacks off."""
    from dataclasses import replace

    from woof.config import ConfigurationRefused
    from woof.explain import warn
    for key in RESUME_KEPT_KEYS:
        if _ran_with(key, stored, run) or not getattr(run, key) or not run_scheme_active(key, run):
            continue
        if key in written:
            raise ConfigurationRefused(
                f"{said} was written without {key} and this configuration turns it on; set "
                f"{key} = false, leave the key out, or start a new forecast")
        line = f"{said} was written without {key} and the resumed run stays without it."
        if told is None or line not in told:
            warn(line)
        if told is not None:
            told.add(line)
        run = replace(run, **{key: False})
    return run


def keep_checkpoint_corrections(experiment, restart):
    """The experiment a resume runs: a correction in RESUME_KEPT_KEYS that is
    on by default, or by ``woof_quirk_corrections = "all"``, stays off where
    the checkpoint ran without it.  A configuration that names the key and
    turns it on is refused."""
    if restart is None or not any(
            getattr(dc.run, key) and run_scheme_active(key, dc.run)
            for dc in experiment.domains for key in RESUME_KEPT_KEYS):
        return experiment
    from pathlib import Path

    from woof.io.restart import read_restart_header, tree_restart_members
    try:
        header = read_restart_header(Path(restart))
        parts = header.get("experiment_fingerprint_components") or {}
        # A sealed-extension leg stores its experiment under another name.
        identity = parts.get("experiment_identity") or parts.get("experiment")
        if identity:
            stored = {int(d["grid_id"]): d["run"] for d in identity["domains"]}
        elif len(experiment.domains) == 1:
            stored = {experiment.domains[0].grid_id: header["config"]}
        else:  # a nested `woof run`: each domain's file holds its own
            stored = {gid: read_restart_header(member)["config"]
                      for gid, member in tree_restart_members(restart).items()}
            # A nest not born yet, or retired, has no file: for each key it does as the nearest ancestor, else any
            # domain, that has one and runs the scheme with the key on (any other says nothing of the key).
            by_id = {dc.grid_id: dc for dc in experiment.domains}
            held = dict(stored)
            for dc in experiment.domains:
                if dc.grid_id in held:
                    continue
                order, above = [], dc.parent_id
                while above in by_id and above not in order:
                    order.append(above)
                    above = by_id[above].parent_id
                runs = [(held[gid], by_id[gid].run) for gid in dict.fromkeys(order + list(by_id)) if gid in held]
                stored[dc.grid_id] = {key: next(
                    (_ran_with(key, config, run) for config, run in runs
                     if getattr(run, key) and run_scheme_active(key, run)), True)
                    for key in RESUME_KEPT_KEYS}
    except (OSError, ValueError, KeyError, TypeError):
        # The restart guard reads the same file and names what is wrong.
        return experiment
    return keep_recorded_corrections(experiment, stored, str(restart))


def keep_recorded_corrections(experiment, stored, said, told=None):
    """``experiment`` with each correction in RESUME_KEPT_KEYS off where the
    recorded run did not have it; the same object when nothing changes.
    ``stored``: {grid_id: recorded RunConfig document}; ``said`` names the
    record; ``told`` holds the lines already printed (an ensemble's members)."""
    from dataclasses import replace
    written = set(getattr(experiment, "set_corrections", ()))
    domains = tuple(
        dc if dc.grid_id not in stored else replace(dc, run=_without_newer_corrections(
            dc.run, stored[dc.grid_id], {key for grid, key in written if grid == dc.grid_id},
            f"domain grid_id = {dc.grid_id}: {said}", told))
        for dc in experiment.domains)
    if all(new.run is old.run for new, old in zip(domains, experiment.domains)):
        return experiment
    return replace(experiment, domains=domains)


def seam_identity_kept(identity, stored):
    """A hex column engine's restart ``identity`` without each correction in
    RESUME_KEPT_KEYS that its checkpoint's, ``stored``, lacks, and those keys.
    An identity names corrections by finding (``physics_correct``) or by key
    (``physics``).  A hex run can only skip a correction, never name one on,
    so nothing is refused here."""
    from woof.correct_mode import CORRECTIONS
    mine, off = dict(identity), []
    for finding, key in ((c.finding, k) for c in CORRECTIONS for k in c.keys if k in RESUME_KEPT_KEYS):
        ran, runs = stored.get("physics_correct"), mine.get("physics_correct")
        if ran and runs and finding in runs and finding not in ran:
            mine["physics_correct"] = [f for f in runs if f != finding]
        elif (mine.get("physics", {}).get(key) is True
              and isinstance(stored.get("physics"), dict) and key not in stored["physics"]):
            mine["physics"] = {k: v for k, v in mine["physics"].items() if k != key}
        else:
            continue
        off.append(key)
    return mine, tuple(off)


def seam_checkpoint_corrections(cfg, identity, stored):
    """:func:`keep_checkpoint_corrections` for a hex column engine: its
    ``cfg`` and ``identity`` with each correction its checkpoint lacks off,
    and those keys.  The arguments are not changed."""
    from dataclasses import replace
    mine, off = seam_identity_kept(identity, stored)
    return (replace(cfg, **dict.fromkeys(off, False)) if off else cfg), mine, off


def newer_correction_sets(physics):
    """The RESUME_KEPT_KEYS that ``physics`` turns on and an older build
    lacks, one tuple for each age of build: the newest, the newest two, ..."""
    on = tuple(key for key in RESUME_KEPT_KEYS if physics.get(key) is True)
    return [on[first:] for first in reversed(range(len(on)))]


def findings_of(keys):
    """The findings whose correct-mode keys are among ``keys``."""
    from woof.correct_mode import CORRECTIONS
    return {c.finding for c in CORRECTIONS if set(c.keys) & set(keys)}


def receipt_without(receipt, keys):
    """A correct-mode receipt, the engine's or the hex adapter's (which holds
    the engine's), without ``keys`` and their findings: a resume keeps them off."""
    if not keys or not receipt:
        return receipt
    off, block = findings_of(keys), dict(receipt)
    for name in ("applied", "applied_findings"):
        if name in block:
            block[name] = [f for f in block[name] if f not in off]
    if "keys" in block:
        block["keys"] = {k: v for k, v in block["keys"].items() if k not in keys}
    if "engine" in block:
        block["engine"] = receipt_without(block["engine"], keys)
    return block


def _keys_set(text):
    """Every key a TOML document sets, at any depth and in any spelling; of a
    Fortran namelist, the names it assigns, in lower case."""
    import re
    import tomllib
    try:
        tables = [tomllib.loads(text)]
    except tomllib.TOMLDecodeError:
        text = re.sub(r"""'[^'\n]*'|"[^"\n]*"|![^\n]*""", " ", text)
        return {name.lower() for name in re.findall(r"(\w+)[ \t]*=", text)}
    found = set()
    while tables:
        value = tables.pop()
        if isinstance(value, dict):
            found.update(value)
            tables.extend(value.values())
        elif isinstance(value, list):
            tables.extend(value)
    return found


def keep_run_checkpoint_corrections(cfg, restart, config_path):
    """:func:`keep_checkpoint_corrections` for the routes that run one
    RunConfig from a file (``woof downscale --restart``, ``fire-ideal``)."""
    if restart is None or not any(
            getattr(cfg, key) and run_scheme_active(key, cfg) for key in RESUME_KEPT_KEYS):
        return cfg
    from pathlib import Path

    from woof.io.restart import read_restart_header
    try:
        stored = read_restart_header(Path(restart))["config"]
        text = Path(config_path).read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError):
        # The restart guard reads the same file and names what is wrong.
        return cfg
    written = {key for key in RESUME_KEPT_KEYS if key in _keys_set(text)}
    return _without_newer_corrections(cfg, stored, written, str(restart))
