"""``--restart-other-build``: go on from a column-route checkpoint that another woof build wrote.

The column backends' restart identity holds digests of the engine's source files, so a checkpoint resumes on the
build that wrote it. This option relaxes those build-only entries and nothing else: the fields and their shapes,
the layout and unit contracts, the mesh and the physics options still have to match, and the numerics mode where
the checkpoint records it (older ones do not, and the run says so). Exact mode
promises word equality and refuses it. Off by default.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Callable, Mapping

OPTION = "--restart-other-build"
ENV = "WOOF_HEX_RESTART_OTHER_BUILD"  # the door sets it, so rank and member processes inherit the choice

#: Identity entries that only say which build wrote the checkpoint.
BUILD_ONLY = ("arwen_commit", "arwen_source_manifest", "engine_manifest", "engine_version",
              "glacier_composed_tu_sha256")
_MANIFESTS = ("arwen_source_manifest", "engine_manifest")

_history: list[dict] = []


class Allow(argparse.Action):
    """The door's and the driver's ``--restart-other-build``."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=False, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True)
        os.environ[ENV] = "1"


def history() -> list[dict]:
    """Every other-build resume this run's state has been through, oldest first."""
    return [dict(record) for record in _history]


def remember(records: object) -> None:
    for record in records or ():
        if record not in _history:
            _history.append(dict(record))


def select(wanted: bool) -> None:
    """The forecast door's choice for this run, over whatever the process or its shell carried."""
    _history.clear()
    if wanted:
        os.environ[ENV] = "1"
    else:
        os.environ.pop(ENV, None)


def check_numerics(then: str | None, now: str) -> None:
    """The numerics mode of the checkpoint, where it records one, must be this run's."""
    if then is None:
        print("resume: this checkpoint does not record its own numerics mode, so it cannot be checked; "
              f"this run uses {now} numerics. Compare with the run that wrote it.", flush=True)
    elif then != now:
        raise ValueError(f"this checkpoint ran {then} numerics and this run is {now}; {OPTION} does not cover that")


def other_backend(identity: object, *, run_is_suite: bool) -> str:
    """The refusal for a checkpoint the other column backend wrote: the run's --physics settings chose this one."""
    wrote, runs = ("column batch", "column suite") if run_is_suite else ("column suite", "column batch")
    one = (" Its orographic drag used one mesh spacing: if it was run with --physics physics_cell_dx=false, "
           "give that again.") if (not run_is_suite and isinstance(identity, Mapping)
                                   and identity.get("orographic_drag_spacing") == "one") else ""
    return (f"backend restart schema mismatch: this checkpoint was written on the {wrote} backend and this run "
            f"selects the {runs}. The --physics settings choose the backend (a generation selector such as "
            f"physics_cell_dx=false, or a scheme the batch does not carry, selects the suite): give the same "
            f"settings as the run that wrote it.{one}")


def changed_files(identity: Mapping, expected: Mapping) -> list[str]:
    names: set[str] = set()
    for key in _MANIFESTS:
        then, now = identity.get(key) or {}, expected.get(key) or {}
        names.update(name for name in set(then) | set(now) if then.get(name) != now.get(name))
    return sorted(names)


def other_settings(then: object, now: object) -> str:
    """The physics words of two column seams that differ, for a refusal; empty where they agree or name none."""
    if not isinstance(then, Mapping) or not isinstance(now, Mapping):
        return ""

    def words(identity: Mapping) -> dict:
        nested = identity.get("physics")
        return {**{key: value for key, value in identity.items() if key != "physics"},
                **(nested if isinstance(nested, Mapping) else {})}

    old, new = words(then), words(now)
    names = sorted(key for key in {*old, *new} if old.get(key) != new.get(key))
    if not names:
        return ""
    # One names its scheme slots and the other its physics words: the two lists have nothing in common to compare.
    same_form = isinstance(then.get("physics"), Mapping) == isinstance(now.get("physics"), Mapping)
    text = " Settings that differ: " + "; ".join(
        f"{key} was {old.get(key)!r} and is {new.get(key)!r}" for key in names) + "." if same_form else ""
    hint = (" This build's default convection scheme for the mesh may be another: name the one the run had, "
            "--physics config_convection_scheme=<scheme>, or off for none."
            if same_form and {"cumulus_scheme", "cu_physics"} & set(names) else "")
    if new.get("ruc_snow") is not None and old.get("ruc_snow") is None:
        hint += (" RUC's snow is the HRRR's by default since 1.2.13: WOOF_HEX_RUC_SNOW=ruclsm in the environment "
                 "goes on with the one that run had.")
    return text + hint


def same_settings_renamed(then: Mapping, now: Mapping) -> bool:
    """Whether two resolved profiles differ in name alone: the sealed constructors, which hold all the engine is given, agree.

    THE BREAKAGE THIS PREVENTS: a resolved profile's name is a digest that also covers the suite's description, so a
    reworded sentence refused every older gfs_v17 checkpoint."""
    kinds = [str(identity.get("profile")).partition("-")[0] for identity in (then, now)]
    digest = then.get("constructor_identity_sha256")
    return (kinds[0] == kinds[1] and kinds[0] in ("engine", "column")
            and digest is not None and digest == now.get("constructor_identity_sha256"))


def _build_of(identity: Mapping) -> dict:
    return {key: (dict(identity[key]) if key in _MANIFESTS else identity[key])
            for key in BUILD_ONLY if identity.get(key) is not None}


def _exact(physics_mode: str) -> bool:
    return physics_mode == "exact" or "1" in (os.environ.get("GPUWM_WRF_EXACT"), os.environ.get("WOOF_WRF_EXACT"))


def admit(identity: object, expected: Mapping[str, Any], *, physics_mode: str,
          contract: Callable[[Mapping], str] | None = None, settings: str = "") -> None:
    """Return when the run may go on from ``identity``, which differs from ``expected``; else raise by name.

    ``contract(identity)`` is the adapter contract digest this build's contract text gives with the checkpoint's
    engine digests in it: equal to the stored one, the contract differs in those digests only. ``settings``:
    :func:`other_settings`, for the refusal."""
    refused = "backend restart identity mismatch: "
    if not isinstance(identity, Mapping):
        raise ValueError(refused + "the checkpoint has no identity")
    differ = {key for key in set(identity) | set(expected) if identity.get(key) != expected.get(key)}
    build = differ & set(BUILD_ONLY)
    if (contract is not None and "adapter_contract_sha256" in differ
            and contract(identity) == identity.get("adapter_contract_sha256")):
        build.add("adapter_contract_sha256")
    if build and "profile" in differ and same_settings_renamed(identity, expected):
        build.add("profile")
    files = changed_files(identity, expected)
    named = (" Engine source files that differ: " + ", ".join(files) + ".") if files else ""
    if differ - build or not build:
        what = ", ".join(sorted(differ - build)) or "the adapter schema"
        if "profile" in differ:
            what += " (the --physics settings are not those of the run that wrote it: give the same ones)"
            if identity.get("orographic_drag_spacing") == "one":
                what += " (its drag used one mesh spacing: if it ran with --physics physics_cell_dx=false, give that)"
        raise ValueError(f"{refused}the checkpoint differs from this run in {what}; {OPTION} does not cover "
                         f"that.{settings}{named}")
    written = (f"{refused}a hex checkpoint resumes on the build that wrote it, and another woof build wrote this "
               f"one.{named}")
    if _exact(physics_mode):
        raise ValueError(f"{written} Exact mode promises word equality, so {OPTION} does not apply to it.")
    if os.environ.get(ENV) != "1":
        raise ValueError(f"{written} {OPTION} goes on from it; results may then differ from an uninterrupted run.")
    record = {"written_by": _build_of(identity), "resumed_by": _build_of(expected), "files": files}
    if record not in _history:
        print(f"resume: {OPTION}: another woof build wrote this checkpoint; files that differ: "
              f"{', '.join(files) or 'none'}. Results may differ from an uninterrupted run"
              + (": corrections that have no setting of their own are this build's (correct mode)."
                 if physics_mode == "correct" else "."), flush=True)
    remember([record])
