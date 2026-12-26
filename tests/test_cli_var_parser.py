"""`woof var` parses with its own parser (cli.build_parser(var_only=True)).

THE BREAKAGE THIS PREVENTS: the fast parser drifting from the full
surface's `var` subcommand, so `woof var` would accept or refuse different
flags, or print different help, depending on which parser built it.
"""
from __future__ import annotations

from woof import cli


def _var(parser):
    sub = next(a for a in parser._actions if a.dest == "command")
    return sub.choices["var"]


def test_var_only_parser_is_the_full_surfaces_var():
    full, fast = _var(cli.build_parser()), _var(cli.build_parser(var_only=True))
    assert fast.format_help() == full.format_help()
    assert [(a.option_strings, a.dest, a.default, a.choices, a.nargs) for a in fast._actions] == \
        [(a.option_strings, a.dest, a.default, a.choices, a.nargs) for a in full._actions]


def test_var_only_parser_skips_the_other_doors():
    sub = next(a for a in cli.build_parser(var_only=True)._actions if a.dest == "command")
    assert "var" in sub.choices
    assert not {"domain", "go", "run", "fetch"} & set(sub.choices)
