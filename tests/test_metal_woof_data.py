"""metal-woof-data (tools/metal_woof_data.py) and its one reader (woof.shared_data)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tools import metal_woof_data as tool
from woof import shared_data

ROOT = Path(__file__).resolve().parents[1]


def _record(root: Path, sets: dict, version="1.0.0") -> None:
    (root / "metal-woof-data").mkdir(exist_ok=True)
    (root / "metal-woof-data" / "published.json").write_text(json.dumps({"version": version, "sets": sets}))


@pytest.fixture
def copy(tmp_path):
    for rows in tool.files().values():
        for relative in rows:
            target = tmp_path / "woof" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "woof" / relative, target)
    return tmp_path


def test_the_wheel_keeps_every_set_until_the_package_is_recorded(copy):
    _record(copy, {}, None)
    before = tool.files(copy)
    assert tool.take_out(copy) == ([], None) and tool.files(copy) == before


def test_a_set_that_changed_stays_in_the_wheel_whole(copy):
    sets = tool.files()
    _record(copy, sets)
    changed = copy / "woof/data/kf_lutab/PROVENANCE.md"
    changed.write_text("new")
    gone, requirement = tool.take_out(copy)
    assert requirement == "metal-woof-data==1.0.0" and set(gone) == set(sets) - {"kf_lutab"}
    left = {p.relative_to(copy / "woof").as_posix() for p in (copy / "woof").rglob("*") if p.is_file()}
    assert left == set(sets["kf_lutab"])


def test_what_the_tree_records_is_a_version_of_the_package():
    record = tool.published()
    if record["version"] is None:
        assert record["sets"] == {}
    else:
        assert re.fullmatch(r"\d+\.\d+\.\d+", record["version"]) and set(record["sets"]) <= set(tool.SETS)


def test_the_package_holds_the_sets_their_notice_and_nothing_held_out(tmp_path):
    manifest = tool.stage(tmp_path / "project")
    package = tmp_path / "project" / tool.PACKAGE
    names = {relative for rows in manifest["sets"].values() for relative in rows}
    there = {p.relative_to(package).as_posix().removesuffix(".xz") if p.suffix == ".xz" and "udm" in p.name
             else p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()}
    assert there == names | {"VERSION", "__init__.py", tool.MANIFEST}
    # Their sources state no terms this tree records (fast_sbm, the HRRR soil classes and the two MODIS sets).
    assert not [n for n in names if re.search(r"rcon|fast_sbm|ruc-soil|albedo-places|plant-cover|\.cubin|\.py$", n)]
    notice = (tmp_path / "project" / "NOTICE").read_text(encoding="utf-8")
    for name in names:
        assert any(name.startswith(entry) for entry in re.findall(r"(?:data|ad)/[\w./]+", notice)), name
    for licence in tool.LICENSES:
        assert licence in notice and (tmp_path / "project" / "licenses" / licence).is_file()


def test_a_missing_set_is_read_from_the_package(monkeypatch, tmp_path):
    woof, package = tmp_path / "woof", tmp_path / "metal_woof_data"
    for root in (woof, package):
        (root / "data").mkdir(parents=True)
    (package / "data/a.bin").write_bytes(b"package")
    monkeypatch.setattr(shared_data, "_WOOF", woof)
    monkeypatch.setattr(shared_data, "_package", lambda: package)
    assert shared_data.path("data/a.bin") == package / "data/a.bin"
    assert shared_data.path("data/none") == woof / "data/none"
    (woof / "data/a.bin").write_bytes(b"wheel")
    assert shared_data.path("data/a.bin") == woof / "data/a.bin"


def test_the_radiation_tables_are_found_in_the_package(monkeypatch, tmp_path):
    from woof.table_assets import physics_table_root
    shutil.copytree(ROOT / "woof/data/gfdleta", tmp_path / "metal_woof_data/data/gfdleta")
    monkeypatch.setattr(shared_data, "_WOOF", tmp_path / "woof")
    monkeypatch.setattr(shared_data, "_package", lambda: tmp_path / "metal_woof_data")
    monkeypatch.delenv("WOOF_TABLE_ROOT", raising=False)
    assert physics_table_root("gfdleta") == tmp_path / "metal_woof_data/data/gfdleta"


def test_every_reader_goes_through_shared_data():
    """A path built from a module's own place finds nothing once the set is in the package."""
    names = "tempo|udm|p3|snow_papers|gem15|gfdleta|soil|geog_tiles|kf_lutab|grims|deng|qnse|stations"
    joined = re.compile(rf"""(__file__|_HERE|_DATA|package_data_root)[^#\n]*["'/](?:{names})(?:["'/]|_index|_tables\.bin)""")
    source = subprocess.run(["git", "ls-files", "woof/*.py", "recast-woof-rda/*.py"], cwd=ROOT, capture_output=True, text=True)
    if source.returncode:
        pytest.skip("not a git checkout")
    found = [f"{name}: {line.strip()}" for name in source.stdout.split()
             for line in (ROOT / name).read_text(encoding="utf-8").splitlines() if joined.search(line) and "kernels" not in line]
    assert not found


@pytest.mark.parametrize("found, status", [("1.0.0", "verified"), ("0.9.0", "missing"), (None, "missing")])
def test_doctor_names_the_command_for_a_missing_data_package(monkeypatch, found, status):
    from woof import data_assets, doctor

    def version(name):
        if found is None:
            raise doctor.importlib.metadata.PackageNotFoundError(name)
        return found
    assert doctor._shared_data_check() == [] or data_assets._pinned_version("metal-woof-data")
    monkeypatch.setattr(data_assets, "_pinned_version", lambda name: "1.0.0")
    monkeypatch.setattr(doctor.importlib.metadata, "version", version)
    (check,) = doctor._shared_data_check()
    assert check.status == status
    assert (check.action or "").endswith("metal-woof-data==1.0.0") == (status == "missing")


def test_the_package_is_published_by_hand_from_main_only():
    flow = yaml.safe_load((ROOT / ".github/workflows/publish-metal-data.yml").read_text(encoding="utf-8"))
    assert list(flow[True]) == ["workflow_dispatch"] and flow[True]["workflow_dispatch"]["inputs"]["publish"]["default"] is False
    publish = flow["jobs"]["publish"]
    assert publish["if"] == "inputs.publish && github.ref == 'refs/heads/main'"
    assert publish["environment"]["name"] == "pypi-metal-data" and publish["permissions"]["id-token"] == "write"
