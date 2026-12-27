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
    left = {a.name for a in bridge_assets.BUNDLED_ARTIFACTS} - {a.name for a in bridge_assets.bundled_artifacts(MAC)}
    assert left == bridge_assets.NOT_FOR_METAL == {"rw_href"}
    assert bridge_assets.bundled_artifacts("linux-x86_64") == bridge_assets.BUNDLED_ARTIFACTS
    assert not left & {a.name for a in bridge_assets.wheel_artifacts()}


@pytest.mark.parametrize("command", [["href", "--cycle", "2026120812"], ["sref", "run", "--cycle", "2026120809"]])
def test_its_commands_say_so_on_a_mac_before_any_work(tmp_path, monkeypatch, command):
    from woof.cli import main
    from woof.ncep_suite import href
    monkeypatch.setattr(href, "sys", SimpleNamespace(platform="darwin"))
    with pytest.raises(SystemExit, match="NVIDIA card only"):
        main([*command, "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


@pytest.fixture
def packed(tmp_path):
    build = _load("tools/build_bridge_bundle.py")
    revision, built = "c" * 40, tmp_path / "built"
    built.mkdir()
    for artifact in bridge_assets.BUNDLED_ARTIFACTS:
        marker = bridges.BRIDGE_ABI_MARKERS.get(artifact.name, b"")
        (built / bridge_assets.artifact_filename(artifact, MAC)).write_bytes(
            artifact.name.encode() + b"\0" + marker + b"\0" + bridge_assets.SOURCE_REV_MARKER + revision.encode() + b"\0")
    return build, build.pack(TAG, MAC, [built], tmp_path / "out"), revision


def test_the_mac_bundle_is_pinned_with_its_licences_and_nothing_undeclared(packed, tmp_path):
    build, archive, revision = packed
    out = build.pin(TAG, [archive], tmp_path / "pins.json", None, revision)
    bundle = bridge_assets.load_pins(out).platforms[MAC]
    assert "rw_href" not in {pin.artifact for pin in bundle.binaries} and bundle.assets
    with zipfile.ZipFile(archive) as held:
        names = set(held.namelist())
    texts = {p.relative_to(ROOT).as_posix() for p in (ROOT / "licenses").rglob("*") if p.is_file()}
    assert {"LICENSE", "NOTICE"} | texts <= names and "rw_href" not in names
    with zipfile.ZipFile(archive, "a") as held:
        held.writestr("rw_href", b"x")
    with pytest.raises(SystemExit, match="undeclared"):
        build.pin(TAG, [archive], tmp_path / "again.json", None, revision)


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
    path = tmp_path / f"gpuwm-bridges-{TAG}-{MAC}.zip"
    path.write_bytes(b"the programs")
    sums = tmp_path / "SUMS"
    sums.write_text(f"{'d' * 64}  ./metal_woof-1.2.3.4-py3-none-macosx_14_0_arm64.whl\n"
                    f"{hashlib.sha256(b'the programs').hexdigest()}  ./{path.name}\n")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    return path, ["1.2.3.4", str(path), str(sums)]


def test_attaching_tries_again_and_a_second_run_adds_nothing(monkeypatch, bundle, capsys):
    module = _load(".github/ci/attach_bundle.py")
    hub = GitHub(module, monkeypatch, pypi=2, uploads=["HTTP 502", None])
    assert module.main(bundle[1]) == 0 and hub.sent() == 2 and [a["name"] for a in hub.assets] == [bundle[0].name]
    assert ("read", f"https://github.com/o/r/releases/download/{TAG}/{bundle[0].name}") in hub.calls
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
    assert "does not have it" in capsys.readouterr().out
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
    upload, = [s for s in jobs["publish"]["steps"] if s.get("id") == "upload"]
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish")
    assert "--clobber" not in text and "release create" not in text and "release delete" not in text
