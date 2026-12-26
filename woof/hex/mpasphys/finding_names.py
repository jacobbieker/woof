"""The names of correct-mode findings that changed their meaning, and records that still use the old ones.

Five names of the fork now belong to upstream WOOF's findings; the fork's own took new ones (:data:`RENAMED`).  Three
findings of the fork are repaired by upstream's own since then and are gone from the hex routes (:data:`RETIRED`).

A run that names one of the five in its skip list is told once what the name now means.  A checkpoint of an older fork
build is read with the old meaning and its names are put into the new ones: such a record is known by the findings only
the fork had (``FQ`` and ``OB`` names), or by the fork's own words in its list of gaps.  A record that names one of the
five and shows neither origin is refused by name.
"""
from __future__ import annotations

import copy
import sys
from typing import Any, Iterable, Mapping

#: The fork's old name -> its name now.
RENAMED: Mapping[str, str] = {"IN7": "FQ34", "RP9": "FQ35", "RP10": "FQ36", "RP11": "FQ37", "RP12": "FQ38"}
#: What each of the five names means now (upstream's finding).
MEANS_NOW: Mapping[str, str] = {
    "IN7": "the driving model's cloud and rain at the region's edges",
    "RP9": "the sun's mean solar time",
    "RP10": "a city cell's ground in Noah",
    "RP11": "the limit on z/L in calm, cold air in the MYNN surface layer",
    "RP12": "the heat a snow surface holds in Noah",
}
#: The fork's finding -> the finding of the hex routes that makes the repair now.
RETIRED: Mapping[str, str] = {"FQ2": "PB1", "FQ5": "WB8", "FQ26": "WB8"}
#: The naming a checkpoint records beside its findings (absent before the five names moved).
NAMING = "finding-names/2"
#: Words of the fork's own finding text, as an older build wrote them in a gap's ``breakage``.
_FORK_WORDS: Mapping[str, str] = {
    "IN7": "the fork's RUC bucket",
    "RP9": "saturation mixing ratio has a pole",
    "RP10": "nudging reads the regime",
    "RP11": "Noah-MP's infiltration excess",
    "RP12": "negative gets a NaN infiltration capacity",
}
#: Findings that came with the five names' new meaning: no build of the fork from before has them.
_CAME_WITH = frozenset(
    ("AL1", "CF1", "CU2", "GL2", "KF1", "KF2", "KS1", "LB1", "LB2", "LW1", "LW2", "MY6", "MY7", "MY8", "MY9", "NS1", "NS2",
     "NS3", "PB1", "PB2", "PB3", "PB4", "PB5", "PB6", "PB7", "RC2", "RC3", "RC4", "RP13", "RP14", "RP15", "RP16", "RP17",
     "RP18", "SD1", "SD2", "SF2", "SW1", "SW2", "SW3", "SW4", "SW5", "TK1", "UG1", "WB6", "WB7", "WB8", "WB9", "WB10",
     "WB11", "WB12", "WB13", "WB14", "WB15", *RENAMED.values(),
     *(f"TP{n}" for n in range(10, 19))))
_told: set[str] = set()


class OldFindingRecord(ValueError):
    """A record whose finding names cannot be read with certainty."""


def meaning_line(name: str) -> str:
    """The one line a run prints when it names one of the five."""
    return f"{name} now means {MEANS_NOW[name]}; the fork's former {name} is {RENAMED[name]}"


def tell_renamed(names: Iterable[str]) -> None:
    """Print :func:`meaning_line` for each of the five in ``names``, once in a process."""
    for name in sorted(set(names) & set(RENAMED) - _told):
        _told.add(name)
        print(meaning_line(name), file=sys.stderr, flush=True)


def refuse_retired(names: Iterable[str], known: Iterable[str]) -> None:
    """Refuse a skip of a finding that another one replaced, by both names (``known``: what the run still has)."""
    gone = sorted(set(names) & set(RETIRED) - set(known))
    if gone:
        raise ValueError("; ".join(f"{name} is gone: {RETIRED[name]} makes its repair now, so name {RETIRED[name]} to leave "
                                   "it out" for name in gone))


def _gaps(config: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [row for row in (config.get("correct_mode") or {}).get("gaps") or () if isinstance(row, Mapping)]


def _names(config: Mapping[str, Any]) -> set[str]:
    block = config.get("correct_mode") or {}
    return {str(name) for value in (config.get("corrections"), config.get("correct_skip"), block.get("applied"),
                                    block.get("skipped")) for name in value or ()} | {
        str(row.get("finding")) for row in _gaps(config)}


def older_fork_record(config: Mapping[str, Any], naming: str | None = None) -> bool:
    """Whether a physics record uses the fork's old names; refused by name where it cannot be told."""
    names = _names(config)
    clash = sorted(names & set(RENAMED))
    if naming == NAMING or not clash or names & _CAME_WITH:
        return False
    if any(name.startswith(("FQ", "OB")) for name in names) or any(
            _FORK_WORDS.get(str(row.get("finding")), "\0") in str(row.get("breakage", "")) for row in _gaps(config)):
        return True
    raise OldFindingRecord(
        f"this record names the correction(s) {', '.join(clash)} and does not say which build wrote it: "
        + "; ".join(meaning_line(name) for name in clash) + ". Start the run again, or resume it on the build that wrote it")


def in_new_names(config: Mapping[str, Any] | None, naming: str | None = None) -> dict[str, Any] | None:
    """A copy of a physics record with an older fork build's names put into the new ones; any other record unchanged."""
    if not isinstance(config, Mapping):
        return config
    out = copy.deepcopy(dict(config))
    if not older_fork_record(config, naming):
        return out
    new = lambda names: sorted(RENAMED.get(name, name) for name in names)  # noqa: E731
    for key in ("corrections", "correct_skip"):
        if out.get(key):
            out[key] = new(out[key])
    block = out.get("correct_mode")
    if isinstance(block, dict):
        for key in ("applied", "skipped"):
            if block.get(key):
                block[key] = new(block[key])
        for row in _gaps(out):
            row["finding"] = RENAMED.get(row.get("finding"), row.get("finding"))
    return out


__all__ = ["MEANS_NOW", "NAMING", "OldFindingRecord", "RENAMED", "RETIRED", "in_new_names", "meaning_line",
           "older_fork_record", "refuse_retired", "tell_renamed"]
