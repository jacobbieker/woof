"""tools/battery/record_gpu_shard.py writes shard rows where the list's readers expect them."""
import types

import pytest

from tools.battery import record_gpu_shard as recorder

MARKER = "SHARD-2-BEGIN"
LIST = f"# head\ntests/test_b.py\n\n# {MARKER}\ntests/test_gf_x.py\n"


def test_rows_go_before_the_weekly_shard_and_stay_sorted():
    once = recorder.with_rows(LIST, ["tests/test_z.py", "tests/test_c.py"], MARKER)
    assert once == (f"# head\ntests/test_b.py\n\n{recorder.BLOCK}\ntests/test_c.py\ntests/test_z.py\n\n"
                    f"# {MARKER}\ntests/test_gf_x.py\n")
    twice = recorder.with_rows(once, ["tests/test_d.py", "tests/test_c.py"], MARKER)
    assert twice == once.replace("tests/test_c.py\n", "tests/test_c.py\ntests/test_d.py\n")


def test_a_reason_written_in_the_block_stays_above_its_row():
    once = recorder.with_rows(LIST, ["tests/test_c.py", "tests/test_e.py"], MARKER)
    noted = once.replace("tests/test_e.py\n", "# needs a card\ntests/test_e.py\n")
    assert recorder.with_rows(noted, ["tests/test_d.py"], MARKER) == noted.replace(
        "tests/test_c.py\n", "tests/test_c.py\ntests/test_d.py\n")


def test_the_off_list_loses_only_the_rows_that_moved():
    text = "# why\ntests/test_c.py  # needs a card\ntests/test_cc.py  # needs data\n"
    assert recorder.without_rows(text, ["tests/test_c.py"]) == "# why\ntests/test_cc.py  # needs data\n"


SKIP = 'pytest.mark.skipif(importlib.util.find_spec("mlx") is None'


@pytest.mark.parametrize("body, expected", [
    (f"pytestmark = {SKIP}, reason='mlx')\ndef test_a(): pass\n", True),
    (f"pytestmark = {SKIP} or sys.platform != 'darwin', reason='mlx')\ndef test_a(): pass\n", True),
    ("mx = pytest.importorskip('mlx.core')\ndef test_a(): pass\n", True),
    (f"_mlx = {SKIP}, reason='mlx')\n@_mlx\ndef test_a(): pass\n", True),
    (f"_mlx = {SKIP}, reason='mlx')\n@_mlx\ndef test_a(): pass\ndef test_b(): pass\n", False),
    (f"@pytest.mark.parametrize('b', [pytest.param('mlx', marks={SKIP}, reason='mlx')), 'cuda'])\n"
     "def test_a(b): pass\n", False),
    ("import cupy\ndef test_a(): pass\n", False),
])
def test_a_metal_only_file_is_told_from_a_device_file(tmp_path, body, expected):
    path = tmp_path / "test_m.py"
    path.write_text(body, encoding="utf-8")
    assert recorder.metal_only(path) is expected


@pytest.mark.parametrize("rules, declared, missing", [
    (["cupy"], False, True),
    (["cupy"], True, False),
    (["cupy", "requires_gpu"], True, True),
])
def test_a_manual_gate_row_does_not_stand_in_for_requires_gpu(tmp_path, monkeypatch, rules, declared, missing):
    battery = tmp_path / "tools" / "battery"
    battery.mkdir(parents=True)
    (battery / "must_run_gates.txt").write_text("tests/test_a.py  needs data\n" if declared else "", encoding="utf-8")
    monkeypatch.setattr(recorder, "REPO_ROOT", tmp_path)
    guard = types.SimpleNamespace(SLOW_DEVICE_FILES=frozenset(), LIVE_INPUT_FILES=frozenset(), _entries=list,
                                  _unsharded_device_files=lambda root, listed: {"tests/test_a.py": rules})
    assert recorder.missing_files(guard) == (["tests/test_a.py"] if missing else [])
