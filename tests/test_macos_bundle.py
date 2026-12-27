"""The macOS bundle: what it holds, who sees it, and how it reaches the GitHub release."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import bridge_assets, bridges

ROOT = Path(__file__).resolve().parents[1]
MAC = bridge_assets.METAL_PLATFORM
TAG = "metal-v1.2.3.4"


def _load(path: str):
    if not (ROOT / path).is_file():
        pytest.skip(f"needs the repository's {path}")
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pins(tmp_path, platform=MAC, release=TAG):
    record = {"bundle": {"filename": "b.zip", "bytes": 1000, "sha256": "a" * 64},
              "binaries": [{"artifact": "rw_hail", "filename": "rw_hail", "bytes": 1, "sha256": "b" * 64}], "assets": []}
    path = tmp_path / f"{platform}.json"
    path.write_text(json.dumps({"schema": bridge_assets.PINS_SCHEMA, "release": release, "platforms": {platform: record}}))
    return path


def _on_a_mac(monkeypatch, pins):
    monkeypatch.setattr(bridge_assets.sys, "platform", "darwin")
    monkeypatch.setattr(bridge_assets.platform_module, "machine", lambda: "arm64")
    monkeypatch.setattr(bridge_assets, "packaged_pins_path", lambda: pins)


def test_a_mac_has_a_bundle_only_where_the_install_pins_one(tmp_path, monkeypatch):
    _on_a_mac(monkeypatch, _pins(tmp_path))
    assert bridge_assets.host_platform() == MAC and bridge_assets.staging_available()
    for unpinned in (_pins(tmp_path, "linux-x86_64"), tmp_path / "absent.json", ROOT / "woof" / bridge_assets.PINS_RESOURCE):
        monkeypatch.setattr(bridge_assets, "packaged_pins_path", lambda unpinned=unpinned: unpinned)
        assert bridge_assets.host_platform() is None and bridge_assets.wheel_host_platform() == MAC


def test_the_mac_bundle_comes_from_the_release_it_was_attached_to(tmp_path, monkeypatch):
    monkeypatch.delenv(bridge_assets.ASSET_URL_BASE_ENV, raising=False)
    mac, linux = (bridge_assets.load_pins(_pins(tmp_path, *row)) for row in ((MAC, TAG), ("linux-x86_64", "v1.2.3")))
    assert bridge_assets.asset_url_base(mac) == f"{bridge_assets.METAL_RELEASES_URL}/{TAG}"
    assert bridge_assets.asset_url_base(linux) == f"{bridges.REPOSITORY_URL}/releases/download/v1.2.3"


@pytest.mark.parametrize("route", ["one program", "whole"])
def test_a_file_that_is_not_there_yet_says_to_try_again(tmp_path, monkeypatch, route):
    from urllib.error import HTTPError

    from woof.bridge_partial import fetch_partial
    monkeypatch.delenv(bridge_assets.ASSET_URL_BASE_ENV, raising=False)

    def fetch(code, pins):
        def opener(request):
            raise HTTPError(request.full_url, code, "no", {}, None)
        with pytest.raises(bridge_assets.BridgeAssetError) as refused:
            bundle, = pins.platforms.values()
            if route == "whole":
                bridge_assets.fetch_bundle(pins, bundle, tmp_path / "d", progress=lambda _: None, urlopen_fn=opener)
            else:
                fetch_partial(pins, bundle, tmp_path / "d", ["rw_hail"], progress=lambda _: None, urlopen_fn=opener)
        return "can take a few minutes" in str(refused.value)

    mac, linux = (bridge_assets.load_pins(_pins(tmp_path, *row)) for row in ((MAC, TAG), ("linux-x86_64", "v1.2.3")))
    assert (fetch(404, mac), fetch(500, mac), fetch(404, linux)) == (True, False, False)


def test_the_mac_bundle_leaves_out_the_nvidia_only_program():
    left = {a.name for a in bridge_assets.BUNDLED_ARTIFACTS} - {
        a.name for a in (*bridge_assets.metal_artifacts(), *bridge_assets.wheel_artifacts())}
    assert left == bridge_assets.NOT_FOR_METAL == {"rw_href"}


@pytest.mark.parametrize("command", [["href", "--cycle", "2026120812"], ["sref", "run", "--cycle", "2026120809"]])
def test_its_commands_say_so_on_a_mac_before_any_work(tmp_path, monkeypatch, command):
    from woof.cli import main
    from woof.ncep_suite import href
    monkeypatch.setattr(href, "sys", SimpleNamespace(platform="darwin"))
    with pytest.raises(SystemExit, match="NVIDIA card only"):
        main([*command, "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


@pytest.fixture
def parts(monkeypatch, tmp_path):
    """tools/metal_parts.py over made-up programs; ``build(change)`` packs them."""
    module = _load("tools/metal_parts.py")
    from tools import stage_wheel_bridges
    built = tmp_path / "built"
    built.mkdir()
    monkeypatch.setattr(stage_wheel_bridges, "source_path", lambda artifact, platform: built / artifact.name)
    monkeypatch.setattr(module, "published_versions", lambda: {"1.2.3.3"})
    monkeypatch.setattr(module, "held_files", lambda repository: {})
    monkeypatch.setattr(module, "download", lambda url, target: target.write_bytes(module.served[url]))
    head, module.served = module._git("rev-parse", "HEAD"), {}

    def build(folder, change=""):
        for row in bridge_assets.metal_artifacts():
            (built / row.name).write_bytes(b"\0".join((
                row.name.encode(), bridges.BRIDGE_ABI_MARKERS.get(row.name, b""),
                bridge_assets.SOURCE_REV_MARKER + head.encode(), b"new" if row.name == change else b"")))
        return {p.name.removeprefix(module.PREFIX).rsplit("-", 1)[0]: p for p in module.pack(tmp_path / folder)}
    module.build = build
    return module


def _pinned(module, folder, out, version="1.2.3.4", reuse=True):
    module.pin(version, folder, out, reuse)
    bundle = bridge_assets.load_pins(out).platforms[MAC]
    return bundle, {p.archive.filename.removeprefix(module.PREFIX).rsplit("-", 1)[0]: p.release for p in bundle.parts}


def _earlier(module, monkeypatch, files, tag="metal-v1.2.3.3", **changed):
    """The files as they are on an earlier release."""
    rows = {}
    for path in files:
        data = path.read_bytes()
        module.served[f"{bridge_assets.METAL_RELEASES_URL}/{tag}/{path.name}"] = data
        rows[path.name] = [(tag, _asset(path.name, data) | changed)]
    monkeypatch.setattr(module, "held_files", lambda repository: rows)


def test_the_parts_hold_every_program_the_maps_and_every_licence_text(parts, tmp_path):
    made = parts.build("one")
    bundle, releases = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    assert {p.artifact for p in bundle.binaries} == {a.name for a in bridge_assets.metal_artifacts()}
    assert set(releases) == set(made) >= {"maps", "licences", "rustwx"} and set(releases.values()) == {TAG}
    under = f"{bridge_assets.ASSET_ROOT}/{bridge_assets.LICENCE_ROOT}/"
    texts = {p.relative_to(ROOT).as_posix() for p in (ROOT / "licenses").rglob("*") if p.is_file()} | {"LICENSE", "NOTICE"}
    assert {p.path.removeprefix(under) for p in bundle.assets if p.path.startswith(under)} == texts
    assert not bundle.parts[0].archive.binaries and not bundle.parts[1].archive.binaries
    for path in made.values():
        with zipfile.ZipFile(path) as held:
            assert {"LICENSE", "LICENCES.txt"} <= set(held.namelist())
    made["rustwx"].unlink()
    with pytest.raises(SystemExit, match="every part once"):
        _pinned(parts, tmp_path / "one", tmp_path / "pins.json")


def test_only_the_changed_part_is_new(parts, tmp_path, monkeypatch):
    before = parts.build("one")
    _earlier(parts, monkeypatch, before.values())
    after = parts.build("two", change="rw_hail")
    assert {n for n in after if after[n].name != before[n].name} == {"rustwx"}
    _, releases = _pinned(parts, tmp_path / "two", tmp_path / "pins.json")
    assert {n for n, tag in releases.items() if tag == TAG} == {"rustwx"}
    listed = json.loads((tmp_path / "two/parts.json").read_text())
    assert [r["filename"] for r in listed if r["release"] == TAG] == [after["rustwx"].name]
    _, releases = _pinned(parts, tmp_path / "two", tmp_path / "pins.json", reuse=False)
    assert set(releases.values()) == {TAG}


@pytest.mark.parametrize("fault", ["size", "digest", "no digest", "gone", "other bytes", "other files", "cut off"])
def test_an_earlier_file_that_is_not_right_is_not_reused(parts, tmp_path, monkeypatch, fault):
    made = parts.build("one")
    changed = {"size": {"size": 3}, "digest": {"digest": "sha256:" + "0" * 64}, "no digest": {"digest": None}}
    _earlier(parts, monkeypatch, made.values(), **changed.get(fault, {}))
    url = f"{bridge_assets.METAL_RELEASES_URL}/metal-v1.2.3.3/{made['rustwx'].name}"
    data = parts.served[url]
    if fault == "gone":
        def download(url, target):
            raise OSError("HTTP Error 404")
        monkeypatch.setattr(parts, "download", download)
    elif fault == "other bytes":
        parts.served[url] = data[:-1] + b"x"
    elif fault in ("other files", "cut off"):
        # Right by GitHub's record, wrong by content.
        other = tmp_path / made["rustwx"].name
        other.write_bytes(made["tc-vitals"].read_bytes() if fault == "other files" else data[:-40])
        rows = {other.name: [("metal-v1.2.3.3", _asset(other.name, other.read_bytes()))]}
        parts.served[url] = other.read_bytes()
        monkeypatch.setattr(parts, "held_files", lambda repository: rows)
    own = made["rustwx"].read_bytes()
    _, releases = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    assert releases["rustwx"] == TAG and made["rustwx"].read_bytes() == own
    assert not list((tmp_path / "one").glob("*.earlier"))


def test_what_counts_as_an_earlier_release(monkeypatch):
    module = _load("tools/metal_parts.py")
    name = module.PREFIX + "maps-0.zip"

    def release(tag, draft=False, login=module.UPLOADER, state="uploaded", at="2026"):
        return {"tag_name": tag, "draft": draft,
                "assets": [{"name": name, "state": state, "uploader": {"login": login}, "created_at": at}]}
    rows = [release("metal-v1.2.3.2", at="2027"), release("metal-v1.2.3.1"), release("metal-v1.2.3.9"), release("v1.2.3.1"),
            release("metal-v1.2.3.1", draft=True), release("metal-v1.2.3.1", login="someone"),
            release("metal-v1.2.3.1", state="starter")]
    monkeypatch.setattr(module, "published_versions", lambda: {"1.2.3.1", "1.2.3.2"})
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps([rows[:3], rows[3:]])))
    assert [tag for tag, _ in module.held_files("o/r")[name]] == ["metal-v1.2.3.1", "metal-v1.2.3.2"]


def test_without_an_answer_from_github_nothing_is_reused(parts, tmp_path, monkeypatch):
    parts.build("one")

    def no_answer(repository):
        raise subprocess.CalledProcessError(1, "gh")
    monkeypatch.setattr(parts, "held_files", no_answer)
    assert set(_pinned(parts, tmp_path / "one", tmp_path / "pins.json")[1].values()) == {TAG}


def test_a_workspaces_stamp_is_the_last_commit_that_changed_its_sources(monkeypatch):
    module = _load("tools/metal_parts.py")
    head = module._git("rev-parse", "HEAD")
    stamp = module.input_commit("tools/tc_vitals")
    if stamp != head:
        assert bridge_assets.native_input_difference(ROOT, "tools/tc_vitals", stamp, head) is None
    assert module.input_commit("tools/unknown") == head
    module.input_commit.cache_clear()
    monkeypatch.setattr(bridge_assets, "native_input_difference", lambda *a: "something changed")
    assert module.input_commit("tools/tc_vitals") == head


def test_one_program_brings_the_licence_texts_and_a_whole_fetch_everything(parts, tmp_path, monkeypatch):
    from woof.bridge_partial import fetch_partial
    before = parts.build("one")
    _earlier(parts, monkeypatch, [before["licences"], before["maps"]])
    bundle, _ = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    pins = bridge_assets.load_pins(tmp_path / "pins.json")
    monkeypatch.setenv(bridge_assets.ASSET_URL_BASE_ENV, str(tmp_path / "one"))
    dest = tmp_path / "dest"
    quiet = {"progress": lambda _: None}
    fetch_partial(pins, bundle, dest, ["rw_hail"], **quiet)
    licences = dest / bridge_assets.ASSET_ROOT / bridge_assets.LICENCE_ROOT
    assert (dest / "rw_hail").is_file() and (licences / "NOTICE").read_bytes() == (ROOT / "NOTICE").read_bytes()
    assert not (dest / "rw_soundings").exists() and not list(dest.glob(".texts-*"))
    assert fetch_partial(pins, bundle, dest, ["rw_hail"], **quiet) == []
    bridge_assets.fetch_bundle(pins, bundle, dest, **quiet)
    assert bridge_assets._estate_complete(dest, bundle)
    by_hand = tmp_path / "by-hand"
    assert bridge_assets.stage_from_dir(tmp_path / "one", bundle, by_hand, **quiet)
    assert bridge_assets._estate_complete(by_hand, bundle)
    with pytest.raises(bridge_assets.BridgeAssetError, match="none of this version's files"):
        bridge_assets.stage_from_dir(tmp_path / "pins.json", bundle, by_hand, **quiet)


@pytest.mark.parametrize("whole", [True, False])
def test_a_missing_file_names_the_release_it_was_looked_for_on(parts, tmp_path, monkeypatch, whole):
    from urllib.error import HTTPError

    from woof.bridge_partial import fetch_partial
    monkeypatch.delenv(bridge_assets.ASSET_URL_BASE_ENV, raising=False)
    made = parts.build("one")
    _earlier(parts, monkeypatch, [made["licences"], made["maps"]])
    bundle, releases = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    pins = bridge_assets.load_pins(tmp_path / "pins.json")
    assert releases["licences"] == "metal-v1.2.3.3"

    def opener(request):
        raise HTTPError(request.full_url, 404, "no", {}, None)
    with pytest.raises(bridge_assets.BridgeAssetError, match="earlier release metal-v1.2.3.3.*part of metal-v1.2.3.4"):
        if whole:
            bridge_assets.fetch_bundle(pins, bundle, tmp_path / "d", progress=lambda _: None, urlopen_fn=opener)
        else:
            fetch_partial(pins, bundle, tmp_path / "d", ["rw_hail"], progress=lambda _: None, urlopen_fn=opener)


@pytest.mark.parametrize("change, said", [
    (lambda parts: parts.append(parts[0]), "same file"),
    (lambda parts: parts[0].update(release="v1.2.3"), "no metal-woof release"),
    (lambda parts: parts[0].update(release="metal-v1/../x"), "no metal-woof release"),
    (lambda parts: parts.clear(), "non-empty")])
def test_wrong_lists_of_parts_are_refused(parts, tmp_path, change, said):
    parts.build("one")
    _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    document = json.loads((tmp_path / "pins.json").read_text())
    change(document["platforms"][MAC]["parts"])
    with pytest.raises(bridge_assets.BridgeAssetError, match=said):
        bridge_assets.parse_pins(document, origin="t")


# --- .github/ci/attach_bundle.py -------------------------------------------

class GitHub:
    """A release, PyPI and the network, without either."""

    def __init__(self, module, monkeypatch, *, assets=(), pypi=0, uploads=()):
        self.assets, self.pypi, self.uploads, self.calls = list(assets), pypi, list(uploads), []
        monkeypatch.setattr(module, "gh", self.gh)
        monkeypatch.setattr(module, "on_pypi", self.on_pypi)
        monkeypatch.setattr(module, "readable", lambda url, size: self.calls.append(("read", url)))
        monkeypatch.setattr(module, "sleep", lambda attempt: None)

    def on_pypi(self, *_):
        self.pypi -= 1
        if self.pypi >= 0:
            raise OSError("not listed yet")

    def gh(self, *args):
        self.calls.append(args)
        if args[0] == "api":
            return json.dumps([self.assets]) if args[-1].endswith("per_page=100") else json.dumps({"id": 7})
        assert args[:2] == ("release", "upload") and "--clobber" not in " ".join(args)
        if self.uploads and (error := self.uploads.pop(0)):
            raise OSError(error)
        data = Path(args[3]).read_bytes()
        self.assets.append(_asset(Path(args[3]).name, data))
        return ""

    def sent(self):
        return sum(call[:2] == ("release", "upload") for call in self.calls)


def _asset(name, data, state="uploaded"):
    return {"name": name, "state": state, "size": len(data), "digest": "sha256:" + hashlib.sha256(data).hexdigest()}


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    path = tmp_path / "woof-macos-arm64-maps-0123.zip"
    path.write_bytes(b"the programs")
    rows = [{"filename": path.name, "bytes": 12, "sha256": hashlib.sha256(b"the programs").hexdigest(), "release": TAG},
            {"filename": "older.zip", "bytes": 5, "sha256": "e" * 64, "release": "metal-v1.2.3.3"}]
    (tmp_path / "parts.json").write_text(json.dumps(rows))
    sums = tmp_path / "SUMS"
    sums.write_text(f"{'d' * 64}  ./metal_woof-1.2.3.4-py3-none-macosx_14_0_arm64.whl\n")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    return path, ["1.2.3.4", str(tmp_path), str(sums)]


def test_attaching_tries_again_and_a_second_run_adds_nothing(monkeypatch, bundle, capsys):
    module = _load(".github/ci/attach_bundle.py")
    hub = GitHub(module, monkeypatch, pypi=2, uploads=["HTTP 502", None])
    assert module.main(bundle[1]) == 0 and hub.sent() == 2 and [a["name"] for a in hub.assets] == [bundle[0].name]
    assert ("read", f"https://github.com/o/r/releases/download/{TAG}/{bundle[0].name}") in hub.calls
    assert ("read", "https://github.com/o/r/releases/download/metal-v1.2.3.3/older.zip") in hub.calls
    assert module.main(bundle[1]) == 0 and hub.sent() == 2


@pytest.mark.parametrize("data, state", [(b"other bytes!", "uploaded"), (b"the programs", "starter")])
def test_another_file_of_that_name_is_left_alone(monkeypatch, bundle, capsys, data, state):
    module = _load(".github/ci/attach_bundle.py")
    hub = GitHub(module, monkeypatch, assets=[_asset(bundle[0].name, data, state)])
    before = list(hub.assets)
    assert module.main(bundle[1]) == 1 and hub.sent() == 0 and hub.assets == before
    assert "nothing is replaced or deleted" in capsys.readouterr().out


def test_a_missing_release_stops_at_once_and_another_fault_is_tried_again(monkeypatch, bundle, capsys):
    module = _load(".github/ci/attach_bundle.py")
    real = subprocess.run
    asked = []

    def run(command, **options):
        asked.append(command)
        said = "gh: Not Found (HTTP 404)" if fault == 404 else "repos/o/r/releases/tags/metal-v1.2.3.1404: HTTP 502"
        return real(["sh", "-c", f"echo '{said}' >&2; exit 1"], **options)

    for fault, tries in ((404, 1), (502, module.ATTEMPTS)):
        asked.clear()
        monkeypatch.setattr(module, "on_pypi", lambda *_: None)
        monkeypatch.setattr(module, "sleep", lambda attempt: None)
        monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=run))
        assert module.main(bundle[1]) == 1 and len(asked) == tries


def test_nothing_is_attached_without_pypi_or_with_changed_bytes_or_in_a_dry_run(monkeypatch, bundle, capsys):
    module = _load(".github/ci/attach_bundle.py")
    hub = GitHub(module, monkeypatch, pypi=99)
    assert module.main(bundle[1]) == 1 and hub.sent() == 0
    hub = GitHub(module, monkeypatch, pypi=99)
    assert module.main([*bundle[1], "--dry-run"]) == 0 and hub.sent() == 0
    said = capsys.readouterr().out
    assert "would get 1 files" in said and "on metal-v1.2.3.3" in said
    hub = GitHub(module, monkeypatch)
    bundle[0].write_bytes(b"changed")
    assert module.main(bundle[1]) == 1 and hub.sent() == 0


def test_only_the_attach_job_may_write_and_only_after_the_upload():
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github/workflows/publish-metal.yml"
    if not path.is_file():
        pytest.skip("needs the repository's workflows")
    text = path.read_text(encoding="utf-8")
    flow = yaml.safe_load(text)
    assert flow["permissions"] == {"contents": "read"}
    rights = {name: job.get("permissions", {}) for name, job in flow["jobs"].items()}
    assert [name for name, held in rights.items() if held.get("contents") == "write"] == ["attach-bundle"]
    assert rights["attach-bundle"] == {"contents": "write"}
    assert rights["publish"] == {"contents": "read", "id-token": "write"}
    jobs = flow["jobs"]
    assert jobs["attach-bundle"]["if"] == (
        """${{ !cancelled() && contains(fromJSON('["success", "failure"]'), needs.publish.outputs.upload) }}""")
    assert jobs["attach-rehearsal"]["if"] == "needs.resolve.outputs.publish != 'true'"
    assert jobs["publish"]["outputs"] == {"upload": "${{ steps.upload.outcome }}"}
    build, = [s for s in jobs["build"]["steps"] if "build_native.py build" in s.get("run", "")]
    assert "--input-stamps" in build["run"]
    assert any(s.get("with", {}).get("fetch-depth") == 0 for s in jobs["build"]["steps"])
    upload, = [s for s in jobs["publish"]["steps"] if s.get("id") == "upload"]
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish")
    assert "--clobber" not in text and "release create" not in text and "release delete" not in text
