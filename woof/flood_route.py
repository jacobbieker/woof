"""The forecast door to the opt-in flood and river routing on hex (``--flood-routing``).

A hex forecast asks for it with ``--flood-routing FLOOD.toml`` (``woof hex forecast``), where the TOML's
``[flood_routing]`` table names the scheme and the routing domain::

    [flood_routing]
    scheme = "crest"                 # crest | local_inertial | diffusive_wave
    domain = "routing_domain.nc"     # the routing grid and the scheme's inputs (relative to the TOML)
    mode = "correct"                 # optional: correct (the default) or exact
    hand = false                     # optional: HAND inundation depth from the routed discharge (crest or
                                     # diffusive_wave; woof.hex.flood_schemes.HandLayer)
    output_interval_minutes = 60     # optional: how often the routing grid's fields are written

``--flood-routing-output DIR`` says where the fields go (default ``flood_routing_output`` in the working
directory).  The schemes live in :mod:`woof.hex.flood`; the binding to the hex cells is
:mod:`woof.hex.flood_hex`.  The door sets ``WOOF_FLOOD_ROUTING`` (and ``WOOF_FLOOD_ROUTING_OUTPUT``) for the
launch; without them nothing runs, no driver attribute is set and the forecast is byte-identical to a run
without this module.

Refused by name: an ensemble of more than one member (the members would share one output directory), and
launch paths that never reach the attach (woof.hex.flood_hex.refuse_unwired).
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

TABLE = "flood_routing"
ENV_CONFIG = "WOOF_FLOOD_ROUTING"
ENV_OUTPUT = "WOOF_FLOOD_ROUTING_OUTPUT"
SCHEMES = ("crest", "local_inertial", "diffusive_wave")
MODES = ("correct", "exact")
TABLE_KEYS = frozenset({"scheme", "domain", "mode", "hand", "output_interval_minutes"})


def add_arguments(parser) -> None:
    parser.add_argument(
        "--flood-routing", default=None, metavar="FLOOD.toml",
        help="opt-in flood and river routing on the hex land surface's runoff (woof.hex.flood: CREST, "
             "local-inertial floodplain, diffusive-wave channels, HAND inundation), from this TOML's "
             "[flood_routing] table; off by default")
    parser.add_argument(
        "--flood-routing-output", default=None, metavar="DIR",
        help="where --flood-routing writes the routing grid's fields (default: flood_routing_output in the "
             "working directory)")


def read_config(path) -> dict:
    """The ``[flood_routing]`` table of ``path``, checked, with ``domain`` anchored at the TOML."""
    import tomllib

    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    table = raw.get(TABLE)
    if not isinstance(table, dict):
        raise ValueError(f"{path} carries no [{TABLE}] table")
    unknown = sorted(set(table) - TABLE_KEYS)
    if unknown:
        raise ValueError(f"unknown [{TABLE}] key(s) {unknown} in {path}; known: {sorted(TABLE_KEYS)}")
    scheme = table.get("scheme")
    if scheme not in SCHEMES:
        raise ValueError(f"[{TABLE}] scheme = {scheme!r} in {path}: use one of {list(SCHEMES)}")
    if not isinstance(table.get("domain"), str) or not table["domain"]:
        raise ValueError(f"[{TABLE}] in {path} needs domain = \"routing_domain.nc\"")
    mode = table.get("mode", "correct")
    if mode not in MODES:
        raise ValueError(f"[{TABLE}] mode = {mode!r} in {path}: use one of {list(MODES)}")
    hand = table.get("hand", False)
    if not isinstance(hand, bool):
        raise ValueError(f"[{TABLE}] hand in {path} must be true or false")
    if hand and scheme == "local_inertial":
        raise ValueError(f"[{TABLE}] hand = true with scheme = \"local_inertial\": the floodplain solver gives "
                         "depths itself; HAND maps a channel discharge (crest or diffusive_wave)")
    interval = table.get("output_interval_minutes", 60)
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not interval > 0:
        raise ValueError(f"[{TABLE}] output_interval_minutes in {path} must be a positive number")
    domain = Path(table["domain"])
    return {"scheme": scheme, "mode": mode, "hand": hand,
            "output_interval_minutes": float(interval),
            "domain": str(domain if domain.is_absolute() else (path.parent / domain).resolve())}


@contextmanager
def launch_scope(config=None, output=None, members=None):
    """Set the environment a launch with ``--flood-routing`` reads, for its duration."""
    if config is None:
        if output is not None:
            raise ValueError("--flood-routing-output without --flood-routing: there is no routing to write")
        yield
        return
    read_config(config)
    if members is not None and int(members) > 1:
        raise NotImplementedError(
            f"--flood-routing with {int(members)} ensemble members: the members would share one output "
            "directory; run the routed forecast as a single member")
    saved = {k: os.environ.get(k) for k in (ENV_CONFIG, ENV_OUTPUT)}
    os.environ[ENV_CONFIG] = str(Path(config).resolve())
    if output is not None:
        os.environ[ENV_OUTPUT] = str(Path(output).resolve())
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def configured() -> dict | None:
    """The checked ``[flood_routing]`` table this launch runs, or None (the default)."""
    path = os.environ.get(ENV_CONFIG)
    return read_config(path) if path else None


def output_dir() -> Path:
    return Path(os.environ.get(ENV_OUTPUT) or (Path.cwd() / "flood_routing_output"))
