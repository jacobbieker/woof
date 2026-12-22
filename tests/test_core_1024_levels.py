"""The WRF route's core at 1,024 levels: ladders and prices (no device).

The words are graded on a device in tests/test_core_1024_levels_gpu.py.
"""
from __future__ import annotations

import pytest


def test_the_ieva_ladder_keeps_its_shallow_tiers_and_reaches_1024():
    from woof.core.ieva_constants import level_tier
    assert [level_tier(n) for n in (1, 64, 65, 128, 129, 256)] == [65, 65, 129, 129, 257, 257]
    assert [level_tier(n) for n in (257, 512, 513, 1024)] == [513, 513, 1025, 1025]
    with pytest.raises(ValueError, match="1024 half levels"):
        level_tier(1025)


def test_the_ieva_price_follows_the_tier():
    from woof.core.preflight import IEVA_TIER_FRAME
    assert [IEVA_TIER_FRAME.frame_bytes(t) for t in (65, 257, 1025)] == [1040, 4112, 16400]


def test_the_partial_nest_solve_takes_the_acoustic_ladder(monkeypatch):
    """At 128 levels or fewer no define is injected; deeper, only the tier."""
    from woof.core import kernels, partial_nest_dyn as pn
    seen = []
    monkeypatch.setattr(pn, "get_kernel", lambda *a: seen.append(("plain", a)))
    monkeypatch.setattr(kernels, "get_kernel_int_defines", lambda *a: seen.append(("tier", a)))
    for nz in (40, 128, 129, 1024):
        pn._w_phi_top_kernel("advance_w_phi_top", nz)
    base = ("nest_top", "advance_w_phi_top")
    assert seen == [("plain", base), ("plain", base),
                    ("tier", base + ((("WPHI_MAX_LEV", 193),),)),
                    ("tier", base + ((("WPHI_MAX_LEV", 1025),),))]


def test_only_the_deep_acoustic_tiers_leave_out_the_level_parallel_entry():
    from woof.core import acoustic as ac
    from woof.core.kernels import module_source

    disk = module_source("acoustic")
    for tier in ac.WPHI_LEVEL_TIERS[1:]:
        define = f"#define WPHI_MAX_LEV {tier}\n"
        source = ac.wphi_kernel_source(tier - 1)
        assert source.count(define) == 1
        same = source.replace(define, "", 1) == disk
        assert same == (tier <= 257), tier
        assert ("#if 0\n// ---- advance_w_phi_msf, level-parallel" in source) != same


def test_the_level_parallel_solve_is_refused_by_name_where_it_is_left_out(monkeypatch):
    from types import SimpleNamespace

    from woof.config import RunConfig
    from woof.core import acoustic as ac
    from woof.physics_compat import validate_resolved_physics_vertical_levels as check
    from woof.physics_vertical_contract import PhysicsVerticalPreflightError

    cfg = lambda nz: RunConfig(  # noqa: E731
        nx=8, ny=8, nz=nz, dx=1000.0, dy=1000.0, ztop=20000.0, dt=1.0,
        run_seconds=0.0)
    why = r"WOOF_ACOUSTIC_KPAR=1.*got nz=257.*shared memory"
    monkeypatch.delenv("WOOF_ACOUSTIC_KPAR", raising=False)
    check(cfg(257))
    monkeypatch.setenv("WOOF_ACOUSTIC_KPAR", "1")
    monkeypatch.setattr("woof.wrf_exact.ENABLED", False)
    check(cfg(256))
    with pytest.raises(PhysicsVerticalPreflightError, match=why):
        check(cfg(257))
    # The launcher says the same if the check was bypassed.
    monkeypatch.setattr(ac, "WRF_EXACT", False)
    monkeypatch.setattr(ac, "ACOUSTIC_KPAR_ENABLED", True)
    with pytest.raises(PhysicsVerticalPreflightError, match=why):
        ac._w_phi_launch(SimpleNamespace(has_msf=True), 257, 8, 8)
    # Exact mode never launches it, so it has nothing to refuse.
    monkeypatch.setattr("woof.wrf_exact.ENABLED", True)
    check(cfg(257))


def test_the_level_parallel_switch_says_where_the_column_kernel_runs(monkeypatch):
    from types import SimpleNamespace

    from woof.core import acoustic as ac
    from woof.physics_vertical_contract import acoustic_kpar_notice as notice

    monkeypatch.setattr("woof.wrf_exact.ENABLED", False)
    monkeypatch.delenv("WOOF_ACOUSTIC_KPAR", raising=False)
    assert notice({1: 200}) is None                # the switch is not set
    monkeypatch.setenv("WOOF_ACOUSTIC_KPAR", "1")
    assert notice({1: 192, 2: 60}) is None
    line = notice({1: 192, 2: 193, 3: 256})
    assert "WOOF_ACOUSTIC_KPAR=1" in line and "column kernel" in line
    assert "d02 (nz=193), d03 (nz=256)" in line and "d01" not in line
    # The line and the launcher agree on the depth.
    taken = []
    monkeypatch.setattr(ac, "WRF_EXACT", False)
    monkeypatch.setattr(ac, "ACOUSTIC_KPAR_ENABLED", True)
    monkeypatch.setattr(ac, "_w_phi_kernel", lambda name, *a: taken.append(name))
    for nz in (192, 193, 256):
        ac._w_phi_launch(SimpleNamespace(has_msf=True), nz, 8, 8)
    assert taken == ["advance_w_phi_msf_kpar"] + 2 * ["advance_w_phi_msf"]


def test_woof_check_prints_the_column_kernel_line(monkeypatch, capsys, tmp_path):
    from woof.cli import main
    from woof.core import preflight as pf

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    toml = tmp_path / "deep.toml"
    toml.write_text(
        "[grid]\nnx = 12\nny = 12\nnz = 200\ndx = 1000.0\ndy = 1000.0\n"
        "ztop = 20000.0\n[run]\ndt = 1.0\nrun_seconds = 60.0\n",
        encoding="utf-8")
    monkeypatch.setattr("woof.wrf_exact.ENABLED", False)
    monkeypatch.setenv("WOOF_ACOUSTIC_KPAR", "1")
    # Everything after the line is the memory estimate.
    monkeypatch.setattr("woof.output_disk.forecast_projection", stop)
    monkeypatch.setattr(pf, "estimate_experiment", stop)
    with pytest.raises(Stop):
        main(["check", str(toml), "--free-gib", "8"])
    line = capsys.readouterr().err
    assert line.count("woof check: note: WOOF_ACOUSTIC_KPAR=1") == 1
    assert "d01 (nz=200)" in line


@pytest.mark.parametrize("module, levels", [
    ("prepared_domain_tree_forecast",
     "{domain.grid_id: domain.run.nz for domain in exp.domains}"),
    ("prepared_single_domain_forecast", "{1: cfg.nz}")])
def test_the_prepared_runners_print_the_column_kernel_line(module, levels):
    """Read from the source: each runner needs a prepared case and a card."""
    import ast
    import importlib.util
    from pathlib import Path

    tree = ast.parse(Path(importlib.util.find_spec(f"woof.{module}").origin)
                     .read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "acoustic_kpar_notice"]
    assert [ast.unparse(c.args[0]) for c in calls] == [levels]
    assert any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print"
               and "{kpar_line}" in ast.unparse(n) for n in ast.walk(tree))


def test_nest_top_keeps_the_included_level_parallel_entry_shallow():
    """nest_top pulls in acoustic.cu whole.  Its tier is defined after that
    header, so the header's shared arrays stay at the file's own 129 levels."""
    from woof.core.kernels import module_source_int_defines

    source = module_source_int_defines("nest_top", (("WPHI_MAX_LEV", 1025),))
    entry = source.index("advance_w_phi_msf_kpar(")
    assert source.index("#define WPHI_MAX_LEV 129") < entry
    assert entry < source.index("#define WPHI_MAX_LEV 1025")


def test_the_paired_rrtmgp_solvers_are_priced_above_256_levels():
    from woof.core import preflight as pf

    price = pf.rrtmgp_rte_frame_bytes
    # At 256 levels or fewer the price is what it was.
    assert price(256, 100.0) == 7216 and price(49, 100.0) == 3600
    # Depot bytes of the paired solvers (see RRTMGP_RTE_SW_PAIR_BYTES_PER_LAYER).
    assert 53328 <= price(1024, 100.0) <= 53328 + 64
    assert 17428 <= price(1024, 100.0, shortwave=False) <= 17428 + 64
