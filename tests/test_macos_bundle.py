"""The macOS bundle: what it holds, who sees it, and how it reaches the GitHub release."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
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


def test_a_dry_run_of_sref_works_on_a_mac(tmp_path, monkeypatch):
    from woof.cli import main
    from woof.ncep_suite import href, sref
    monkeypatch.setattr(href, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(sref, "run", lambda a: 0 if a.dry_run else pytest.fail("not a dry run"))
    assert main(["sref", "run", "--cycle", "2026120809", "--out", str(tmp_path), "--dry-run"]) == 0


def test_a_mac_without_the_checksums_is_not_told_that_no_wheel_has_programs(monkeypatch):
    monkeypatch.setattr(bridge_assets.sys, "platform", "darwin")
    monkeypatch.setattr(bridge_assets.platform_module, "machine", lambda: "arm64")
    text = bridge_assets._unsupported_platform_note(None)
    assert "pip install metal-woof" in text and "no released wheel" not in text
    monkeypatch.setattr(bridge_assets.platform_module, "machine", lambda: "x86_64")
    assert "no released wheel" in bridge_assets._unsupported_platform_note(None)


def test_doctor_does_not_call_a_changed_licence_text_a_missing_map(parts, tmp_path, monkeypatch):
    from woof import bridges, doctor
    parts.build("one")
    bundle, _ = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    pins = bridge_assets.load_pins(tmp_path / "pins.json")
    monkeypatch.setenv(bridge_assets.ASSET_URL_BASE_ENV, str(tmp_path / "one"))
    dest = tmp_path / "dest"
    bridge_assets.fetch_bundle(pins, bundle, dest, progress=lambda _: None)
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: dest)
    monkeypatch.setattr(bridge_assets, "host_platform", lambda: bundle.platform)
    monkeypatch.setattr(bridge_assets, "load_pins", lambda *_: pins)
    monkeypatch.setattr(doctor, "_map_assets_resolve_elsewhere", lambda _: False)
    (dest / "assets/licences/rustwx/NOTICE").write_text("changed")
    check = doctor._staged_estate_check()
    assert "coastlines" not in check.detail and "1 licence text(s) differ" in check.detail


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
    monkeypatch.setattr(module.archive_licences, "texts",
                        lambda crate, programs: {"LICENSE": b"l", "NOTICE": f"of {crate}".encode()})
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


def test_the_parts_hold_every_program_and_the_maps_each_with_its_licences(parts, tmp_path):
    made = parts.build("one")
    bundle, releases = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    assert {p.artifact for p in bundle.binaries} == {a.name for a in bridge_assets.metal_artifacts()}
    assert set(releases) == set(made) >= {"maps", "rustwx"} and set(releases.values()) == {TAG}
    for name in made:
        assert {p.path for p in bundle.assets} >= {f"assets/licences/{name}/LICENSE", f"assets/licences/{name}/NOTICE"}
    made["rustwx"].unlink()
    with pytest.raises(SystemExit, match="every part with its licences"):
        _pinned(parts, tmp_path / "one", tmp_path / "pins.json")


@pytest.mark.parametrize("platform", bridge_assets.SUPPORTED_PLATFORMS)
def test_the_linux_and_windows_bundles_carry_the_texts_of_what_they_link(platform, tmp_path):
    """THE BREAKAGE (found 27 Dec 2026): their only texts were the renderer's, beside the maps; PROJ's, c-blosc's,
    Icechunk's and some 90 more were missing."""
    _needs_cargo()
    module = _load("tools/build_bridge_bundle.py")
    held = {name: path.read_text() for name, path in module.collect_licences(platform, tmp_path)}
    folder = f"{bridge_assets.ASSET_ROOT}/{bridge_assets.LICENCE_ROOT}"
    assert set(held) == {f"{folder}/{name}" for name in ("LICENSE", "NOTICE", "THIRD-PARTY.txt")}
    assert "PROJ 9.7.1" in held[f"{folder}/NOTICE"] and "licenses/HYDRO-PROJ-BUNDLED.txt" in held[f"{folder}/NOTICE"]
    third = held[f"{folder}/THIRD-PARTY.txt"]
    for crate, sign in {"blosc-src": "Francesc Alted", "icechunk": "text|taken under", "aws-lc-sys": "OpenSSL",
                        **({"clipboard-win": "Boost Software License"} if platform.startswith("win") else {})}.items():
        assert re.search(rf"^{crate} [\d.]+: ", third, re.M) and re.search(sign, third), crate


def _needs_cargo():
    import shutil
    if shutil.which("cargo") is None:
        pytest.skip("needs cargo to read the lock files")


def test_an_archive_has_the_texts_of_what_it_links_and_no_others():
    _needs_cargo()
    module = _load("tools/archive_licences.py")
    held = {}
    for row in bridge_assets.metal_artifacts():
        held.setdefault(row.crate, []).append(row.name)
    texts = {crate: {name: data.decode() for name, data in module.texts(crate, programs).items()}
             for crate, programs in held.items()}        # a crate without a text would stop here
    rustwx, hydro, ice = (texts[f"tools/{name}"] for name in ("rustwx", "hydro_world", "rw_icechunk"))
    assert "Los Alamos" in rustwx["NOTICE"] and "SIL OPEN FONT LICENSE" in rustwx["NOTICE"].upper()
    assert "Los Alamos" not in hydro["NOTICE"] and "PROJ 9.7.1" in hydro["NOTICE"] and "licenses/HYDRO-PROJ" in hydro["NOTICE"]
    assert "aws-lc-sys" in ice["THIRD-PARTY.txt"] and "aws-lc-sys" not in hydro["THIRD-PARTY.txt"]
    assert "OBJC2" in rustwx["THIRD-PARTY.txt"].upper() and "windows-sys" not in rustwx["THIRD-PARTY.txt"]
    # Fonts, ported code and data in our own crates, and the code of others inside PROJ.
    assert "Inter Project" in rustwx["THIRD-PARTY.txt"] and "Lynker" in texts["tools/nextgen_output"]["THIRD-PARTY.txt"]
    for crate, held in texts.items():
        if "hydro-proj " in held["THIRD-PARTY.txt"]:
            assert all(who in held["NOTICE"] for who in ("Charles Karney", "Niels Lohmann", "MOHAPATRA")), crate
        if "grib-core " in held["THIRD-PARTY.txt"]:
            assert "ECMWF" in held["NOTICE"], crate
        if crate == "tools/hydro_world_init":
            assert "NOAA-OWP/cfe" in held["NOTICE"]
        assert held["LICENSE"] == (ROOT / "LICENSE").read_text(), crate
        assert "Rust executables and libraries (woof.bridge_assets" not in held["NOTICE"], crate
    # NOTICE entries of code it does not hold: they would make it new without need.
    assert "nextgen_reservoirs.cuh" not in rustwx["NOTICE"] and "RRFS (NOAA)" not in rustwx["NOTICE"]
    assert "Natural Earth" in module.map_texts()["NOTICE"].decode()


def test_a_notice_entry_that_does_not_apply_changes_no_archive():
    module = _load("tools/archive_licences.py")
    text = ("WOOF\n\nCopyright\n\nThe head.\n" + "-" * 74 + "\nOne\n\nAbout tools/a/x.\n" + "-" * 74
            + "\nTwo\n\nAbout tools/ab.\n")
    assert module.notice(text, {"tools/a"}) == module.notice(text.replace("About tools/ab.", "Other words."), {"tools/a"})
    assert "tools/a/x" in module.notice(text, {"tools/a"}) and "tools/ab" not in module.notice(text, {"tools/a"})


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


@pytest.mark.parametrize("fault", ["size", "digest", "no digest", "gone", "other bytes", "other files", "cut off", "broken answer"])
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
    elif fault == "broken answer":
        def download(url, target):
            raise parts.http.client.IncompleteRead(b"")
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
        if not module._git("status", "--porcelain", "--untracked-files=no"):
            assert stamp in module._git("log", "--format=%H").split()
    assert module.input_commit("tools/unknown") == head
    module.input_commit.cache_clear()
    monkeypatch.setattr(bridge_assets, "native_input_difference", lambda *a: "something changed")
    assert module.input_commit("tools/tc_vitals") == head


def test_shared_files_and_the_compiler_change_the_stamp_and_others_do_not(tmp_path, monkeypatch):
    module = _load("tools/metal_parts.py")
    monkeypatch.setattr(module, "ROOT", tmp_path)

    def commit(path):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        with (tmp_path / path).open("a") as out:
            out.write("x\n")
        module._git("add", "-A")
        module._git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", path)
        module.input_commit.cache_clear()
        return module._git("rev-parse", "HEAD")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for path in ("tools/nextgen_output/src/lib.rs", "tools/nextgen_output/Cargo.lock", "tools/nextgen_output/.cargo/config.toml",
                 "tools/rustwx/crates/netcdf-writer/src/lib.rs", "tools/rustwx/Cargo.lock",
                 "tools/rustwx/vendor/crates-io/zip/src/lib.rs", "woof/data/surface_analyses.json", "tools/metal_build.toml"):
        now = commit(path)
        assert module.input_commit("tools/nextgen_output") == now, path
    for path in ("NOTICE", "woof/cli.py", "tools/hydro_world/src/main.rs", "pixi.lock"):
        assert commit(path) != now and module.input_commit("tools/nextgen_output") == now, path
    (tmp_path / "NOTICE").write_text("edited")
    module.input_commit.cache_clear()
    assert module.input_commit("tools/nextgen_output") == module._git("rev-parse", "HEAD")


def test_no_build_script_stamps_head_where_the_build_names_a_revision():
    scripts = [ROOT / p for p in subprocess.run(["git", "-C", str(ROOT), "ls-files", "tools/**/build.rs"], capture_output=True,
                                                text=True).stdout.split() if "/vendor/" not in p and "/src/" not in p]
    if not scripts:
        pytest.skip("needs the repository")
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        for name in set(re.findall(r"cargo:rustc-env=(\w*REV)=", text)):
            assert 'env::var("GPUWM_BRIDGE_SOURCE_REV")' in text, f"{script}: {name}"
    # Its second stamp was HEAD whatever the build named, so the program differed in every version.
    text = (ROOT / "tools/hydro_world/build.rs").read_text(encoding="utf-8")
    assert "HYDRO_WORLD_REV={recorded}" in text and "let recorded = given" in text


def test_the_named_compiler_is_the_locked_one_and_another_is_refused(monkeypatch):
    import tomllib
    module = _load("tools/metal_parts.py")
    named = tomllib.loads((ROOT / module.BUILD).read_text())
    lock = (ROOT / "pixi.lock").read_text()
    lock = lock[lock.index("\n  mlx:"):] if "\n  mlx:" in lock else lock
    assert re.search(r"osx-arm64/rust-([\d.]+)-", lock)[1] == named["rust"], f"name pixi.lock's Rust in {module.BUILD}"
    flow = (ROOT / ".github/workflows/publish-metal.yml").read_text()
    assert f'MACOSX_DEPLOYMENT_TARGET: "{named["env"]["MACOSX_DEPLOYMENT_TARGET"]}"' in flow
    for version, refused in ((named["rust"], False), ("1.0.0", True)):
        monkeypatch.setattr(module, "subprocess", SimpleNamespace(
            run=lambda *a, version=version, **k: SimpleNamespace(stdout=f"rustc {version} (x)\n")))
        if refused:
            with pytest.raises(SystemExit, match="names"):
                module.build_settings()
        else:
            assert module.build_settings()["ZERO_AR_DATE"] == "1"


def test_every_way_of_fetching_brings_the_licence_texts(parts, tmp_path, monkeypatch):
    from woof.bridge_partial import fetch_partial
    made = parts.build("one")
    bundle, _ = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    pins = bridge_assets.load_pins(tmp_path / "pins.json")
    monkeypatch.setenv(bridge_assets.ASSET_URL_BASE_ENV, str(tmp_path / "one"))
    dest = tmp_path / "dest"
    quiet = {"progress": lambda _: None}
    fetch_partial(pins, bundle, dest, ["rw_hail"], **quiet)
    texts = dest / "assets/licences/rustwx"
    assert (dest / "rw_hail").is_file() and (texts / "NOTICE").read_bytes() == b"of tools/rustwx"
    assert not (dest / "rw_soundings").exists() and [p.name for p in texts.parent.iterdir()] == ["rustwx"]
    assert fetch_partial(pins, bundle, dest, ["rw_hail"], **quiet) == []
    with pytest.raises(bridge_assets.BridgeAssetError, match="the metal-woof wheel carries it"):
        fetch_partial(pins, bundle, dest, ["grib2_dump"], **quiet)
    (texts / "NOTICE").unlink()
    assert fetch_partial(pins, bundle, dest, ["rw_hail"], **quiet) == [texts / "NOTICE"]
    bridge_assets.fetch_bundle(pins, bundle, dest, **quiet)
    assert bridge_assets._estate_complete(dest, bundle)
    whole, one = tmp_path / "whole", tmp_path / "single"
    assert bridge_assets.stage_from_dir(tmp_path / "one", bundle, whole, **quiet)
    assert bridge_assets._estate_complete(whole, bundle)
    kinds = {name: bridge_assets._data_kind(part.archive) for part in bundle.parts
             for name in ("maps", "rustwx") if f"-{name}-" in part.archive.filename}
    assert kinds == {"maps": "map and licence", "rustwx": "licence"}
    assert bridge_assets.stage_from_dir(made["rustwx"], bundle, one, **quiet)
    assert (one / "rw_hail").is_file() and (one / "assets/licences/rustwx/NOTICE").is_file()
    (tmp_path / "empty").mkdir()
    for nothing in (tmp_path / "pins.json", tmp_path / "empty"):
        with pytest.raises(bridge_assets.BridgeAssetError, match="none of this version's files"):
            bridge_assets.stage_from_dir(nothing, bundle, one, **quiet)


def test_doctor_and_the_list_say_which_release_a_program_belongs_to(parts, tmp_path, monkeypatch, capsys):
    from woof import doctor
    made = parts.build("one")
    _earlier(parts, monkeypatch, [made["tc-vitals"]])
    bundle, _ = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    _on_a_mac(monkeypatch, tmp_path / "pins.json")
    monkeypatch.setenv("WOOF_BRIDGE_DIR", str(tmp_path / "one"))
    pins = bridge_assets.load_pins()
    bridge_assets._print_listing(pins, bundle, tmp_path / "none")
    said = capsys.readouterr().out
    head = parts._git("rev-parse", "HEAD")[:12]
    assert f"rw_hail ({(tmp_path / 'built/rw_hail').stat().st_size:,} B, from {TAG}, commit {head})" in said
    assert "rw_tc_vitals (" in said and f"from metal-v1.2.3.3, commit {head})" in said
    assert f"{len(bridge_assets.BUNDLED_ARTIFACTS) - len(bundle.binaries) - 1} more programs are in the wheel" in said
    belongs = f"all {len(bundle.binaries)} belong to {TAG}; unchanged since an earlier version"
    assert belongs in said and "2 from metal-v1.2.3.3" in said
    where = bridge_assets.where_from(pins, bundle)
    assert where in said
    fetched = tmp_path / "fetched"
    bridge_assets.stage_from_dir(tmp_path / "one", bundle, fetched, progress=lambda _: None)
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: fetched)
    assert where in doctor._staged_estate_check().detail


def test_on_a_mac_fetch_bridges_answers_for_the_programs_in_the_wheel_too(parts, tmp_path, monkeypatch, capsys):
    """Refusals name ``woof fetch-bridges`` for any program: here it must not end well while one of the wheel's is gone."""
    from woof import native_package
    from woof.hex import engines
    from woof.obs import nexrad
    parts.build("one")
    _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    _on_a_mac(monkeypatch, tmp_path / "pins.json")
    wheel, pip = tmp_path / "wheel", "pip install --force-reinstall --no-deps metal-woof==1.2.3.4"
    wheel.mkdir()
    for row in bridge_assets.wheel_artifacts():
        (wheel / bridge_assets.artifact_filename(row, MAC)).touch()
    package = native_package.NativePackage(wheel, "1.2.3.4", "1.2.3.4", None)
    for name, answer in {"installed": lambda: package, "carrier": lambda: "metal-woof", "mixed_install": lambda: None,
                         "_is_checkout": lambda root: False, "_pip_has_programs_for_this_system": lambda: True}.items():
        monkeypatch.setattr(native_package, name, answer)
    monkeypatch.setattr(bridges, "sources_present", lambda *_: False)
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: tmp_path / "fetched")
    monkeypatch.setattr(bridge_assets, "_stage_hex_helpers", lambda args: 0)

    def fetch():
        code = bridge_assets.fetch_bridges_main(SimpleNamespace(from_dir=str(tmp_path / "one")))
        return code, capsys.readouterr().out
    code, said = fetch()
    assert code == 0 and "programs that come in the wheel are in place" in said
    assert "NOTE: WOOF" not in said
    monkeypatch.setenv("WOOF_RW_NETCDF", "/elsewhere/rw_netcdf")
    assert "NOTE: WOOF_RW_NETCDF is set to /elsewhere/rw_netcdf" in fetch()[1]
    monkeypatch.delenv("WOOF_RW_NETCDF")
    (wheel / "grib2_dump").unlink()
    code, said = fetch()
    assert code == 1 and "1 program(s) that come in the wheel" in said and "grib2_dump" in said and pip in said
    # there or not, a program only the wheel holds is never offered as a download
    spec = next(row for row in engines.ENGINES if row.name == "rw_mpas_init")
    for text in (bridges.bridge_remedy("grib2_dump"), nexrad.nexrad_remedy(), engines.remedy(spec)):
        assert pip in text and "fetch-bridges" not in text and "no prebuilt programs" not in text
    assert "fetch-bridges" in next(engines.remedy(row) for row in engines.ENGINES if row.name == "rw_mpas_mesh")
    # a folder nobody here may write does not hide it either
    with monkeypatch.context() as patch:
        def owned(*a, **k):
            raise bridge_assets.BridgeFolderUnwritable(tmp_path, OSError("read-only"))
        patch.setattr(bridge_assets, "bridge_owner", owned)
        code, said = fetch()
        assert code == 1 and pip in said
    monkeypatch.setattr(native_package, "mixed_install", lambda: "mixed.\n  pip uninstall --yes both")
    code, said = fetch()
    assert code == 1 and "are missing" not in said
    for text in (said, bridges.bridge_remedy("grib2_dump"), engines.remedy(spec)):
        assert "pip uninstall --yes both" in text and pip not in text
    assert not bridge_assets.only_in_wheel("rw_hail") and not bridge_assets.only_in_wheel("rw_fetch")


@pytest.mark.parametrize("whole", [True, False])
def test_a_missing_file_names_the_release_it_was_looked_for_on(parts, tmp_path, monkeypatch, whole):
    from urllib.error import HTTPError

    from woof.bridge_partial import fetch_partial
    monkeypatch.delenv(bridge_assets.ASSET_URL_BASE_ENV, raising=False)
    made = parts.build("one")
    _earlier(parts, monkeypatch, [made["rustwx"], made["aerosol-grid"]])
    bundle, releases = _pinned(parts, tmp_path / "one", tmp_path / "pins.json")
    pins = bridge_assets.load_pins(tmp_path / "pins.json")
    assert releases["rustwx"] == "metal-v1.2.3.3"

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


class Published(GitHub):
    """PyPI with one wheel that names two archives, and the files earlier runs kept."""

    def __init__(self, module, monkeypatch, tmp_path, *, runs, assets=(), fetches=True):
        super().__init__(module.ab, monkeypatch, assets=assets)
        data = b"the programs"
        self.new = {"filename": "woof-macos-arm64-maps-0123.zip", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        parts = [{"release": TAG, "bundle": self.new},
                 {"release": "metal-v1.2.3.3", "bundle": {"filename": "older.zip", "bytes": 5, "sha256": "e" * 64}}]
        wheel = tmp_path / "served.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(module.PINS, json.dumps({"platforms": {"macos-arm64": {"parts": parts}} if fetches else {}}))
        name, digest = "metal_woof-1.2.3.4-py3-none-macosx_14_0_arm64.whl", hashlib.sha256(wheel.read_bytes()).hexdigest()
        row = {"filename": name, "yanked": False, "url": wheel.as_uri(), "digests": {"sha256": digest},
               "upload_time_iso_8601": "2026-12-29T06:00:00.5Z"}
        old = {**row, "filename": name.replace("3.4", "3.3"), "upload_time_iso_8601": "2026-12-28T06:00:00Z"}
        monkeypatch.setattr(module.pypi_publish_due, "fetch", lambda: {"releases": {"1.2.3.4": [row], "1.2.3.3": [old]}})
        monkeypatch.setattr(module, "subprocess", SimpleNamespace(run=self.run, PIPE=subprocess.PIPE))
        monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
        self.runs = []
        for number, (created, whose, expired) in enumerate(runs):
            path = tmp_path / f"run{number}.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("SHA256SUMS", f"{digest if whose == 'its' else 'd' * 64}  ./{name}\n")
                archive.writestr(f"bundle/{self.new['filename']}", data)
            self.runs.append({"id": number, "created_at": created, "expired": expired, "path": path})

    def gh(self, *args):
        if "/actions/artifacts?" in args[-1]:
            return json.dumps([{"artifacts": [{k: v for k, v in run.items() if k != "path"} for run in self.runs]}])
        return super().gh(*args)

    def run(self, command, stdout, stderr):
        number = int(command[-1].split("/")[-2])
        self.calls.append(("fetched", number))
        stdout.write(self.runs[number]["path"].read_bytes())
        return SimpleNamespace(returncode=0, stderr=b"")


BUILT = "2026-12-29T05:30:00Z"


def test_a_scheduled_run_attaches_what_an_earlier_one_left_out(monkeypatch, tmp_path, capsys):
    """THE BREAKAGE: PyPI had the version, so every later run skipped it, and its programs could never be fetched."""
    module = _load(".github/ci/attach_missing.py")
    hub = Published(module, monkeypatch, tmp_path, runs=[(BUILT, "its", False), ("2026-12-29T05:45:00Z", "another", False),
                                                         ("2026-12-29T07:00:00Z", "its", False)])
    assert module.main() == 0 and [a["name"] for a in hub.assets] == [hub.new["filename"]]
    assert [call[1] for call in hub.calls if call[0] == "fetched"] == [1, 0]     # never one from after the upload
    assert module.main() == 0 and hub.sent() == 1
    assert "all 2 files are on their releases" in capsys.readouterr().out
    assert ("read", "https://github.com/o/r/releases/download/metal-v1.2.3.3/older.zip") in hub.calls


@pytest.mark.parametrize("runs", [[], [(BUILT, "its", True)], [(BUILT, "another", False)]])
def test_it_fails_when_no_run_has_the_files_of_that_wheel(monkeypatch, tmp_path, capsys, runs):
    module = _load(".github/ci/attach_missing.py")
    hub = Published(module, monkeypatch, tmp_path, runs=runs)
    assert module.main() == 1 and hub.sent() == 0 and "::error::1 files are missing" in capsys.readouterr().out


def test_it_leaves_another_file_of_that_name_alone_and_passes_a_version_that_fetches_nothing(monkeypatch, tmp_path, capsys):
    module = _load(".github/ci/attach_missing.py")
    hub = Published(module, monkeypatch, tmp_path, runs=[(BUILT, "its", False)],
                    assets=[_asset("woof-macos-arm64-maps-0123.zip", b"other bytes!")])
    assert module.main() == 1 and hub.sent() == 0 and "nothing is replaced or deleted" in capsys.readouterr().out
    hub = Published(module, monkeypatch, tmp_path, runs=[], fetches=False)
    assert module.main() == 0 and hub.calls == []


def test_an_archive_gone_from_an_earlier_release_is_reported(monkeypatch, tmp_path, capsys):
    module = _load(".github/ci/attach_missing.py")
    hub = Published(module, monkeypatch, tmp_path, runs=[], assets=[_asset("woof-macos-arm64-maps-0123.zip", b"the programs")])

    def readable(url, size):
        if "older" in url:
            raise OSError(f"404 {url}")

    monkeypatch.setattr(module.ab, "readable", readable)
    assert module.main() == 1 and hub.sent() == 0 and "older.zip" in capsys.readouterr().out.splitlines()[-1]


def test_only_the_attach_jobs_may_write_and_only_after_the_upload():
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github/workflows/publish-metal.yml"
    if not path.is_file():
        pytest.skip("needs the repository's workflows")
    text = path.read_text(encoding="utf-8")
    flow = yaml.safe_load(text)
    assert flow["permissions"] == {"contents": "read"}
    rights = {name: job.get("permissions", {}) for name, job in flow["jobs"].items()}
    assert [name for name, held in rights.items() if held.get("contents") == "write"] == ["attach-bundle", "attach-missing"]
    assert rights["attach-missing"] == {"actions": "read", "contents": "write"}
    assert rights["attach-bundle"] == {"contents": "write"}
    assert rights["publish"] == {"contents": "read", "id-token": "write"}
    jobs = flow["jobs"]
    assert jobs["attach-bundle"]["if"] == (
        """${{ !cancelled() && (contains(fromJSON('["success", "failure"]'), needs.publish.outputs.upload) """
        """|| (github.run_attempt > 1 && needs.publish.outputs.upload == 'skipped')) }}""")
    assert jobs["attach-missing"]["if"] == "github.event_name == 'schedule'" and "needs" not in jobs["attach-missing"]
    assert jobs["attach-missing"]["concurrency"] == jobs["attach-bundle"]["concurrency"]
    assert jobs["attach-rehearsal"]["if"] == "needs.resolve.outputs.publish != 'true'"
    assert jobs["publish"]["outputs"] == {"upload": "${{ steps.upload.outcome }}"}
    build, = [s for s in jobs["build"]["steps"] if "build_native.py build" in s.get("run", "")]
    assert "--input-stamps" in build["run"]
    assert any(s.get("with", {}).get("fetch-depth") == 0 for s in jobs["build"]["steps"])
    upload, = [s for s in jobs["publish"]["steps"] if s.get("id") == "upload"]
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish")
    assert "--clobber" not in text and "release create" not in text and "release delete" not in text
