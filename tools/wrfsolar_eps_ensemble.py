"""Launch an N-member WRF-Solar EPS ensemble from one TOML.

WRF-Solar EPS members are separate runs of one configuration that differ
only in ``nens``, the label WRF seeds every STOCHPERT.TBL pattern from
(module_stoch.F; woof.core.wrfsolar_eps.field_seed).  This tool writes one
member TOML per member with ``nens = base + m`` (m = 0 .. N-1; ``base`` is
the config's ``nens``, WRF's default 1), so member 0 is the config itself
word for word, and with ``--run`` runs each through ``woof run`` into its
own directory.  ``woof ensemble CONFIG --members N`` binds the same labels
inside one session (woof.ensemble.wrfsolar_eps_members).

Usage
-----
    python -m tools.wrfsolar_eps_ensemble CONFIG --members N --out DIR [--run] [-- WOOF_RUN_ARGS...]

The config must switch WRF-Solar EPS on (``multi_perturb = 1`` and at least
one ``pert_<scheme>``) in ``[shared]`` (an experiment TOML) or
``[physics]`` (a run config).  ``DIR/members.json`` records each member's
TOML, ``nens`` and output directory.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tomllib

_HEADER = re.compile(r"^\s*\[\s*([^\]\s]+)\s*\]\s*(#.*)?$")
_NENS = re.compile(r"^\s*nens\s*=")


def _section(doc):
    for name in ("shared", "physics"):
        if isinstance(doc.get(name), dict):
            return name
    raise SystemExit("WRF-Solar EPS keys live in [shared] (experiment TOML) or [physics] (run config); "
                     "this config has neither")


def _eps_on(doc):
    tables = [v for v in doc.values() if isinstance(v, dict)]
    tables += [d for v in doc.values() if isinstance(v, list) for d in v if isinstance(d, dict)]
    return any(int(t.get("multi_perturb", 0) or 0) == 1 for t in tables)


def _nested_nens(doc, section):
    """Tables other than ``section`` that set nens (WRF has one per run)."""
    out = []
    for key, value in doc.items():
        rows = value if isinstance(value, list) else [value]
        for row in rows:
            if key != section and isinstance(row, dict) and "nens" in row:
                out.append(key)
    return out


def member_text(text: str, section: str, nens: int) -> str:
    """``text`` with ``nens = <nens>`` as the only nens key of ``[section]``."""
    lines = text.splitlines(keepends=True)
    out, inside, placed = [], False, False
    for line in lines:
        m = _HEADER.match(line)
        if m:
            inside = m.group(1) == section
            out.append(line)
            if inside and not placed:
                out.append(f"nens = {int(nens)}\n")
                placed = True
            continue
        if inside and _NENS.match(line):
            continue
        out.append(line)
    if not placed:
        raise SystemExit(f"no [{section}] header line to place nens under")
    return "".join(out)


def write_members(config: pathlib.Path, members: int, out: pathlib.Path):
    text = config.read_text(encoding="utf-8")
    doc = tomllib.loads(text)
    section = _section(doc)
    if not _eps_on(doc):
        raise SystemExit("this config does not switch WRF-Solar EPS on (multi_perturb = 1); "
                         "its members would be copies of one forecast")
    others = _nested_nens(doc, section)
    if others:
        raise SystemExit(f"nens is one value per run in WRF (&stoch); set it in [{section}] only, "
                         f"not in {', '.join(sorted(set(others)))}")
    if members < 1:
        raise SystemExit("--members must be at least 1")
    base = int(doc[section].get("nens", 1))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in range(members):
        nens = base + m
        body = member_text(text, section, nens)
        parsed = tomllib.loads(body)
        if parsed[section].get("nens") != nens or {k: v for k, v in parsed[section].items() if k != "nens"} != \
                {k: v for k, v in doc[section].items() if k != "nens"}:
            raise SystemExit(f"member {m}: rewriting [{section}] nens changed another key")
        path = out / f"member_{m:03d}.toml"
        path.write_text(body, encoding="utf-8")
        rows.append({"member": m, "nens": nens, "config": str(path),
                     "outdir": str(out / f"member_{m:03d}")})
    (out / "members.json").write_text(json.dumps({"source": str(config), "section": section,
                                                  "members": rows}, indent=1) + "\n", encoding="utf-8")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=pathlib.Path)
    parser.add_argument("--members", type=int, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--run", action="store_true", help="run each member with woof run, one at a time")
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    rows = write_members(args.config, args.members, args.out)
    for row in rows:
        print(f"member {row['member']}: nens = {row['nens']} -> {row['config']}")
    if not args.run:
        return 0
    for row in rows:
        command = [sys.executable, "-m", "woof", "run", row["config"], "--outdir", row["outdir"], *extra]
        print(" ".join(command), flush=True)
        code = subprocess.call(command)
        if code:
            print(f"member {row['member']} exited {code}", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
