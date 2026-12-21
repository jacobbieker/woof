"""[hex_nests] with no [hex_amr]: the look, state and firing logs are byte-identical to main before AMR C2.

C2 appended the field minimum to the device look record (for ``indicator_value``); nothing written may change.
Pins: the same runs on main at bee9d0115, with the wall-clock ``written_unix`` stripped.
"""

import hashlib
import re

import numpy as np
import pytest

from woof.hex import nest_triggers as nt

import test_nest_triggers as base

PINS = {
    "cover": {"nest-trigger-looks.jsonl": "daf6f19aba510cbd795a3ea44c0b82740ca4807af849e21c398f645b1c49daaf",
              "nest-trigger-state.json": "80a67fbb7d2b886c51bec4e45ae723b52a14a475617cdc442057c8f306983bdb",
              "nest-triggers.jsonl": "540512d6ef76e188b4373e8f9fe94e7e15b2959b36b71226f9acda45f29880ba"},
    "object": {"nest-trigger-looks.jsonl": "9325e45e64df122b9c14c515eca490e93212a840e1949a631a25238aeeac13a3",
               "nest-trigger-state.json": "3dabf644e81d95f86ecd56c269dde40c757a268af827b1338d4b01ada16c834f",
               "nest-triggers.jsonl": "540512d6ef76e188b4373e8f9fe94e7e15b2959b36b71226f9acda45f29880ba"},
    "below": {"nest-trigger-looks.jsonl": "1689c622002d6c64d6423b3a012ce19f85387478e85362dc7eb074c8d0ee4bab",
              "nest-trigger-state.json": "22c7b50abc50585aba9b0f78b683f832be8cd9e20c06c29532134644dd576a9f",
              "nest-triggers.jsonl": "0d1afea3302dab29276cd6b9f77ec2eb14c63b7b3e8b5f0e862831d45ec9987d"},
}
WHEN = {"cover": {},
        "object": {"when": [{"all": [{"field": "refl", "op": ">=", "value": 45, "object_km2": 300}]}]},
        "below": {"when": [{"all": [{"field": "refl", "op": "<", "value": 5}]}]}}


def run_logs(run_dir, over, xp=np):
    """The firing scenario of test_nest_triggers; returns {file: bytes without written_unix}."""
    la, lo, coc, ne, area = base._grid()
    table = base._table(**over)
    geo = nt.area_geometry(table["area"], lat_rad=np.radians(la), lon_rad=np.radians(lo),
                           area_cell=area, cells_on_cell=coc, n_edges_on_cell=ne)
    trig = nt.LoopTrigger(table, run_dir=run_dir, run_start="2025-05-19_12:00:00", dt_s=60.0,
                          geometry=geo, xp=xp, available_sources=["refl10cm"])
    refl = np.zeros((3, la.size), np.float32)
    storm = (np.abs(la - 35.5) < 0.15) & (np.abs(lo + 97.5) < 0.15)
    for step in range(15, 300, 15):
        if step >= 90:
            refl[1, storm] = 50.0
        trig.look(step, {"refl10cm": xp.asarray(refl)})
        trig.poll()
    return {str(p.relative_to(run_dir)): re.sub(rb', "written_unix": [0-9.]+', b"", p.read_bytes())
            for p in sorted(run_dir.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("name", sorted(PINS))
def test_logs_match_main(tmp_path, name):
    got = {k: hashlib.sha256(v).hexdigest() for k, v in run_logs(tmp_path, WHEN[name]).items()}
    assert got == PINS[name]
