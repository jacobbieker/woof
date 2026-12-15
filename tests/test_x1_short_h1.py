"""X1 short H1 (slow, opt-in): the Ian 2022 case, hex atmosphere on x1.40962 coupled to MPAS-Ocean
v8.4.2 culled to the atmosphere's ocean, for a few coupling windows; every window's books must close.

Needs (else skipped):

- ``WOOF_X1_H1_INPUTS``: a directory with the case's ``x1.40962.{grid,static,init}.nc`` and
  ``mesh-rows.json`` (``components/hex/examples/coupled-ocean-ian-2022.json`` names them);
- ``WOOF_X1_H1_OCEAN_INIT``: the ocean init culled from that atmosphere (``python -m
  woof.hex.mpas_ocean.global_init_v842 --atm-grid ... --atm-init ...``), its cell map inside;
- optionally ``WOOF_X1_H1_NAMELIST`` (an ocean namelist; default the door's) and ``WOOF_X1_H1_HOURS``
  (default 3: three one-hour windows).

Runs on whatever device the backend selects (CUDA, or Metal under ``WOOF_BACKEND=mlx``; on the Mac run
it under ``metal_lock.sh``). Corrected mode (default) runs without ``WOOF_GLIBC239_LIBM64``; exact mode needs it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "components" / "hex" / "examples" / "coupled-ocean-ian-2022.json"


def _need(name: str) -> Path:
    raw = os.environ.get(name)
    if not raw or not Path(raw).exists():
        pytest.skip(f"{name} names nothing")
    return Path(raw)


def test_short_h1_windows_close(tmp_path):
    from woof.hex.coupled import x1_budgets
    inputs = _need("WOOF_X1_H1_INPUTS")
    ocean_init = _need("WOOF_X1_H1_OCEAN_INIT")
    namelist = os.environ.get("WOOF_X1_H1_NAMELIST")
    hours = float(os.environ.get("WOOF_X1_H1_HOURS", "3"))
    cfg = json.loads(CASE.read_text())
    window = float(cfg["mpas_ocean_options"]["coupling_seconds"])
    books = tmp_path / "books.jsonl"
    command = [sys.executable, "-m", "woof.hex.cli", "forecast", "--mesh", cfg["mesh"],
               "--grid", str(inputs / cfg["grid_file"]), "--static", str(inputs / cfg["static_file"]),
               "--init", str(inputs / cfg["init_file"]), "--start-time", cfg["start_time"],
               "--init-source", cfg["initialization"], "--hours", str(hours), "--dt", str(cfg["dt_seconds"]),
               "--history-every-minutes", str(int(hours * 60)), "--out", str(tmp_path / "run"),
               "--scratch", str(tmp_path / "scratch"), "--case-label", cfg["case"], "--no-products", "--no-store",
               "--ocean-mode", "mpas-ocean", "--mpas-ocean-init", str(ocean_init),
               "--coupled-ocean-books", str(books), "--coupled-ocean-seconds", str(window),
               "--ice-owner", cfg["ice_owner"]]
    if namelist:
        command += ["--mpas-ocean-namelist", namelist]
    env = dict(os.environ, WOOF_HEX_MESH_ROWS=str(inputs / "mesh-rows.json"),
               WOOF_HEX_CACHE_ROOT=str(tmp_path / "cache"))
    log = tmp_path / "forecast.log"
    with log.open("w") as out:
        rc = subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    assert rc == 0, log.read_text()[-4000:]
    rows = [json.loads(line) for line in books.read_text().splitlines() if line.strip()]
    assert len(rows) == int(round(hours * 3600 / window))
    for book in rows:
        # the X1 gate (user decision 2026-12-15): the exchange exact; heat and volume within 1e-12 of the
        # change or 1e-15 of the content; salt within 1e-12 of the content; both numbers in every book
        assert x1_budgets.gate(book) == book["gate"], book
        for key in ("heat_rel", "heat_rel_content", "volume_rel", "volume_rel_content", "salt_rel_content"):
            assert key in book
        assert "NET HEAT BUDGET" in book["seq_diag"]
