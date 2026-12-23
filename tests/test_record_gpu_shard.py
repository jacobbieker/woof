"""tools/battery/record_gpu_shard.py writes shard rows where the list's readers expect them."""
from tools.battery import record_gpu_shard as recorder

MARKER = "SHARD-2-BEGIN"
LIST = f"# head\ntests/test_b.py\n\n# {MARKER}\ntests/test_gf_x.py\n"


def test_rows_go_before_the_weekly_shard_and_stay_sorted():
    once = recorder.with_rows(LIST, ["tests/test_z.py", "tests/test_c.py"], MARKER)
    assert once == (f"# head\ntests/test_b.py\n\n{recorder.BLOCK}\ntests/test_c.py\ntests/test_z.py\n\n"
                    f"# {MARKER}\ntests/test_gf_x.py\n")
    twice = recorder.with_rows(once, ["tests/test_d.py", "tests/test_c.py"], MARKER)
    assert twice == once.replace("tests/test_c.py\n", "tests/test_c.py\ntests/test_d.py\n")


def test_the_off_list_loses_only_the_rows_that_moved():
    text = "# why\ntests/test_c.py  # needs a card\ntests/test_cc.py  # needs data\n"
    assert recorder.without_rows(text, ["tests/test_c.py"]) == "# why\ntests/test_cc.py  # needs data\n"


def test_a_metal_only_file_is_told_from_a_device_file(tmp_path):
    metal = tmp_path / "test_m.py"
    metal.write_text('import importlib.util\nimport pytest\n'
                     'pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="mlx")\n',
                     encoding="utf-8")
    device = tmp_path / "test_d.py"
    device.write_text("import cupy\ndef test_a(): pass\n", encoding="utf-8")
    assert recorder.metal_only(metal)
    assert not recorder.metal_only(device)
