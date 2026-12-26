"""The shared door for an MPAS component model (ocean, sea-ice, land-ice).

The three lanes share one door shape: report the port status and the oracle it
is pinned to, list the options the core's Registry declares (the "every option"
surface the port must support), and expose a verify gate that refuses by name
until the core is ported. A lane supplies its row -- its word, its registry
name, and the package that carries its options inventory -- and the door is the
same either way.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from .coupled import oracle, registry


def _load_options(row: dict, lane: str | None = None) -> dict:
    """The row's options inventory; ``lane`` picks another inventory of a row that carries
    ``lanes`` (a name -> file map, e.g. the MPAS-Ocean E3SM v3.2.0 lane)."""
    module = importlib.import_module(row["module"])
    attr = row["lanes"][lane] if lane else row["attr"]
    path = Path(module.__file__).resolve().parent / "data" / attr
    if not path.is_file():
        raise ValueError(
            f"the {row['word']} options inventory is missing ({path}); regenerate it with "
            "tools/mpas_coupled_options.py against the pinned oracle"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def status_counts(inventory: dict) -> dict[str, int] | None:
    """Options per status letter (G/U/P/M/E/W) of an inventory that carries the column, else None."""
    letters = [o.get("status") for o in inventory["options"]]
    if not all(letters):
        return None
    return {k: letters.count(k) for k in "GUPMEW" if k in letters}


def _status(row: dict):
    def handler(_: argparse.Namespace) -> int:
        info = registry.component(row["name"])
        inventory = _load_options(row)
        lanes = {name: _load_options(row, name) for name in row.get("lanes", {})}
        extra = {}
        if status_counts(inventory):
            extra["status_counts"] = status_counts(inventory)
        if lanes:
            extra["lanes"] = {name: {"pin": inv["pin"], "options": inv["option_count"],
                                     "registry_sha256": inv["registry"]["sha256"],
                                     "status_counts": status_counts(inv)} for name, inv in lanes.items()}
        print(
            json.dumps(
                {
                    **extra,
                    "model": row["word"],
                    "core": info.core_dir,
                    "status": info.status,
                    "branch": info.branch,
                    "oracle": {
                        "repo": oracle.ORACLE_REPO,
                        "tag": oracle.ORACLE_TAG,
                        "pin": oracle.ORACLE_PIN,
                    },
                    "strict_recipe": oracle.STRICT_RECIPE,
                    "options": inventory["option_count"],
                    "registry_sha256": inventory["registry"]["sha256"],
                },
                indent=2,
            )
        )
        return 0

    return handler


def _options(row: dict):
    def handler(args: argparse.Namespace) -> int:
        inventory = _load_options(row, getattr(args, "lane", None))
        options = inventory["options"]
        if args.match:
            options = [o for o in options if args.match in o["name"]]
        if args.status:
            options = [o for o in options if o.get("status") in args.status]
        if args.json:
            print(json.dumps(options, indent=2))
        else:
            for option in options:
                flag = f"[{option['status']}]  " if option.get("status") else ""
                note = f"  -- {option['note']}" if option.get("note") else ""
                print(f"{flag}{option['name']}  ({option['type']}, default {option['default']}){note}")
        return 0

    return handler


def _verify(row: dict):
    def handler(_: argparse.Namespace) -> int:
        target = row.get("verify")
        if target is None:
            registry.require_ported(row["name"])  # refuses a stub by name
            return 0
        # the ported pieces, each against its oracle; the core stays a stub
        # until every piece is ported
        module_name, _, attr = target.partition(":")
        report = getattr(importlib.import_module(module_name), attr)()
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    return handler


def add_model_parser(
    commands: argparse._SubParsersAction,
    *,
    word: str,
    help_text: str,
    row: dict,
) -> argparse._SubParsersAction:
    """Add the lane's door; returns its subcommands so a lane can add its own."""
    parser = commands.add_parser(word, help=help_text)
    sub = parser.add_subparsers(dest="model_command", required=True)

    status = sub.add_parser("status", help="report the port status and the pinned oracle")
    status.set_defaults(handler=_status(row))

    options = sub.add_parser("options", help="list the options the core's Registry declares")
    options.add_argument("--match", default=None, help="only options whose name contains this substring")
    options.add_argument("--json", action="store_true", help="emit the options as JSON")
    options.add_argument("--status", action="append", choices=list("GUPMEW"), default=None,
                         help="only options of this status (G ported and gated, U ungated, P partial, M missing, "
                              "E E3SM only, W woof-original); repeatable; for a lane that carries the column")
    if row.get("lanes"):
        options.add_argument("--lane", choices=sorted(row["lanes"]), default=None,
                             help="the inventory of this lane instead of the default one")
    options.set_defaults(handler=_options(row))

    verify = sub.add_parser(
        "verify",
        help="the oracle gate: grade each ported piece word for word (refused by name while none is ported)",
    )
    verify.set_defaults(handler=_verify(row))
    return sub
