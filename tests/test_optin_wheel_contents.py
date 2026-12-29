"""Opt-in code (``optional/``, :mod:`woof.optin`) is in neither wheel, nor the sdist, nor a container.

The libm and powf opt-ins under ``tools/`` are held to the same: a scan reads the
licence each file states, so a new one is caught wherever it is put.

The fork allows code under licences the default distributions cannot carry
only as explicit opt-ins (the glibc 2.39 libm transcription, #145, set the
pattern): the source sits under ``optional/<name>`` outside every package,
with its licence beside it, and loads only through :func:`woof.optin.load`.
This file holds both published wheels to that: ``recast-woof`` from the
repository's pyproject.toml and ``metal-woof`` from the same file rewritten
by ``tools/metal_woof_project.py``, as .github/workflows/publish-metal.yml
does.  It asks setuptools which files each declaration selects (the
discipline of tests/test_package_data_coverage.py), so what it measures is
what ``python -m build`` would put in the wheel, and asserts that no selected
file is under ``optional/``, none carries an opt-in marker line
(``WOOF-OPTIN:``), and none carries an opt-in's licence text.

For NVIDIA's code the rule covers what is copied or transcribed from it
(user, 2026-12-27): WOOF's own kernels, compiled by NVIDIA's compiler to PTX
or to images, may be in wheels and containers.  What must be in neither is an
opt-in's source, copied into a shipped file or compiled into a shipped image:
``tools/optin_sources.py`` compares the code itself.
"""

from __future__ import annotations

import fnmatch
import glob
import os
import re
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"
OPTIONAL = REPO_ROOT / "optional"

#: A sentence of each opt-in's licence that no shipped file may carry.
LICENCE_SENTENCES = {
    "wrf_hydro": "revise and copy the WRF-Hydro® software, in both object and source code",
    "nemo": "The Licensee can include the Modified or unmodified Software in a code",
    "wrfchem_pnnl": "The MOSAIC source code is intended for research and educational",
    "gsi_lightning": "This version of the GNU Lesser General Public License incorporates the",
    "bump": "Integrated Contribution: means any or all modifications, corrections,",
    "gotm": "The licenses for most software are designed to take away your freedom to share and change it.",
    # UCAR's Noah-MP terms; clause 1's no-sale sentence is quoted by NOTICE and the licence gate's table, so the
    # sign is the grant sentence before it, which nothing shipped quotes
    "noahmp_v5": "revise and copy the Noah-MP software, in both object and source code",
}
#: the GPL's own text ships beside zarr's binary parts, so GOTM is known by its copyright holder
SIGNS = {**LICENCE_SENTENCES, "gotm": "GOTM-team"}
MARKER = "WOOF-OPTIN:"


def _require_source_tree():
    if not PYPROJECT.is_file() or not OPTIONAL.is_dir():
        pytest.skip("the opt-in wheel gate needs the source tree with optional/")


def _projects() -> dict[str, dict]:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        import metal_woof_project
    finally:
        sys.path.pop(0)
    text = PYPROJECT.read_text(encoding="utf-8")
    return {"recast-woof": tomllib.loads(text),
            "metal-woof": tomllib.loads(metal_woof_project.rewrite(
                text, "9.9.9", (REPO_ROOT / "recast-woof-rda" / "pyproject.toml").read_text(encoding="utf-8")))}


def _shipped(project: dict, monkeypatch) -> set[Path]:
    import setuptools
    from setuptools.command.build_py import build_py
    from setuptools.config import expand

    config = project["tool"]["setuptools"]
    find = config["packages"]["find"]
    packages = expand.find_packages(include=find.get("include", ["*"]),
                                    exclude=find.get("exclude", []),
                                    root_dir=str(REPO_ROOT))
    distribution = setuptools.dist.Distribution({
        "name": project["project"]["name"], "packages": packages,
        "package_data": config.get("package-data", {}),
        "exclude_package_data": config.get("exclude-package-data", {})})
    command = build_py(distribution)
    command.finalize_options()
    monkeypatch.chdir(REPO_ROOT)
    files: set[Path] = set()
    for _package, src_dir, _build, names in command.get_data_files_without_manifest():
        files.update((REPO_ROOT / src_dir / name).resolve() for name in names)
    for package in packages:
        files.update(p.resolve() for p in (REPO_ROOT / package.replace(".", "/")).glob("*.py"))
    for pattern in project["project"].get("license-files", []):
        files.update(Path(p).resolve() for p in glob.glob(str(REPO_ROOT / pattern)))
    return files


@pytest.mark.parametrize("wheel", ["recast-woof", "metal-woof"])
def test_no_opt_in_file_or_licence_reaches_the_wheel(wheel, monkeypatch):
    _require_source_tree()
    files = _shipped(_projects()[wheel], monkeypatch)
    assert files, "setuptools selected nothing; the measurement is broken"
    optional = OPTIONAL.resolve()
    under = sorted(str(f) for f in files if optional in f.parents)
    assert not under, f"{wheel} would ship opt-in files: {under[:5]}"
    carrying = []
    for f in files:
        if f.suffix in (".npz", ".bin", ".xz", ".gz", ".png", ".so", ".dylib", ".zip"):
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if any(line.lstrip("/#! ").startswith(MARKER) for line in text.splitlines()[:3]):
            carrying.append(str(f))
        elif any(s in text for s in SIGNS.values()):
            carrying.append(str(f))
    assert not carrying, f"{wheel} would ship opt-in code or licence text: {carrying[:5]}"


def test_no_opt_in_file_reaches_the_sdist(monkeypatch):
    _require_source_tree()
    from test_sdist_carries_no_tests import _sdist_files

    listed = _sdist_files(monkeypatch)
    assert "woof/optin.py" in listed  # the measurement reaches the package
    assert not sorted(name for name in listed if name.startswith("optional/"))


def _kept_out(path: str, patterns: list[str]) -> bool:
    """Docker's rule: patterns are anchored at the context's root, a match takes everything below it, and the
    last pattern that matches (``!`` keeps) decides."""
    out = False
    parts = path.split("/")
    for pattern in patterns:  # only the forms the rule below reads as Docker does
        assert not pattern.lstrip("!").startswith("./") and "**" not in pattern.lstrip("!").removeprefix("**/")
        assert not (pattern.lstrip("!").startswith("**/") and "/" in pattern.lstrip("!")[3:]), pattern
    for pattern in patterns:
        keep, pattern = pattern.startswith("!"), pattern.lstrip("!").strip("/")
        above = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
        if pattern.startswith("**/"):
            hit = any(fnmatch.fnmatchcase(part, pattern[3:]) for part in parts)
        else:
            hit = any(a.count("/") == pattern.count("/") and fnmatch.fnmatchcase(a, pattern) for a in above)
        if hit:
            out = not keep
    return out


def _ignored() -> list[str]:
    lines = (REPO_ROOT / "deploy" / "Dockerfile.dockerignore").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


#: how a file says that it is under terms no image may carry (read through comment marks and line breaks)
RESTRICTED = {
    "GPL, LGPL or CeCILL identifier": re.compile(
        r"SPDX-License-Identifier:(?![^\n]* OR )[^\n]*(?:GPL|CECILL)|THIRD-PARTY NOTICE: A?L?GPL", re.I),
    "GPL or LGPL grant": re.compile(
        r"(?:terms\W+of\W+(?:version\W+\S+\W+of\W+)?the\W+GNU\W+(?:\w+\W+)?General|"
        r"Copyright[^\n]*under\W+the\W+GNU(?:\W+General)?)\W+Public\W+Licen", re.I),
    "GPL, LGPL or CeCILL manifest": re.compile(r"^license\s*=\s*\"(?![^\n]* OR )[^\n]*(?:GPL|CECILL)", re.I | re.M),
    "transcription of NVIDIA's code": re.compile(
        r"(?:transcription\W+of\W+NVIDIA's\W+code|(?:transcribed|derived)\W+from\W+NVIDIA(?:'s)?\W+(?:libdevice|PTX))",
        re.I),
    "disassembly of glibc": re.compile(r"lib[cm]\.so\S*:\s+file\s+format"),
    "opt-in marker": re.compile(r"\A(?:[^\n]*\n){0,2}[/#! ]*WOOF-OPTIN:"),
}
#: one of these is in every text a sign matches (a plain search first: the tree has 50,000 files)
WORDS = (b"gpl", b"cecill", b"gnu", b"nvidia", b"file format", b"woof-optin")


def _restricted(patterns: list[str]) -> dict[str, str]:
    """The files of the build context that state such terms: path -> which."""
    found = {}
    for folder, below, names in os.walk(REPO_ROOT):
        at = Path(folder).relative_to(REPO_ROOT)
        below[:] = [d for d in below if not _kept_out((at / d).as_posix(), patterns) and d != "vendor"]
        for name in names:
            path = (at / name).as_posix()
            if _kept_out(path, patterns):
                continue
            with open(REPO_ROOT / path, "rb") as stream:
                head = stream.read(16384)
            lowered = head.lower()
            if b"\0" in head or not any(word in lowered for word in WORDS):
                continue
            text = head.decode("utf-8", errors="replace")
            for what, sign in RESTRICTED.items():
                if sign.search(text):
                    found[path] = what
                    break
    return found


def test_no_opt_in_file_reaches_a_container():
    """deploy/Dockerfile copies its whole context, so its ignore file is what keeps the opt-ins out."""
    _require_source_tree()
    from woof.optin import OPT_INS

    deploy = REPO_ROOT / "deploy"
    assert "\nCOPY . " in (deploy / "Dockerfile").read_text(encoding="utf-8")
    patterns = _ignored()
    folders = {p.name for p in OPTIONAL.iterdir() if p.is_dir()}
    assert set(OPT_INS) <= folders
    carried = sorted(str(f.relative_to(REPO_ROOT)) for f in OPTIONAL.rglob("*")
                     if f.is_file() and not _kept_out(f.relative_to(REPO_ROOT).as_posix(), patterns))
    assert not carried, f"an image would carry opt-in files: {carried[:5]}"
    assert not _kept_out("woof/optin.py", patterns) and not _kept_out("deploy/entrypoint.sh", patterns)


#: files that quote such terms without being under them
QUOTING = {
    "tools/rustwx/crates/glibc239-libm/Cargo.toml",  # WOOF's own manifest of the sources left out
    "tests/test_optin_wheel_contents.py", "tests/test_glibc239_gpu_trig.py",
    "tools/nextgen_forcing/ZSTD-NOTICES/r-efi-6.0.0-AUTHORS",  # three licences offered, MIT taken
    "tools/nextgen_hydrofabric/notices/netcdf-system-COPYRIGHT",  # a system library's own notice
}


def test_no_file_under_a_restricted_licence_reaches_a_container():
    """Whatever its name or place, a file that states LGPL, GPL or CeCILL terms, or that it transcribes NVIDIA's
    code, must be in the ignore file (vendored crates carry their own notices and are not read)."""
    _require_source_tree()
    found = {path: what for path, what in _restricted(_ignored()).items() if path not in QUOTING}
    assert not found, f"add these to deploy/Dockerfile.dockerignore: {dict(sorted(found.items())[:8])}"


@pytest.mark.parametrize("text", [
    "// SPDX-License-Identifier: LGPL-2.1-or-later\n",
    "! SPDX-License-Identifier: CECILL-2.1\n",
    "// under the terms of the GNU\n//   Lesser General Public License as published\n",
    "// PROVENANCE.  This is a transcription\n// of NVIDIA's code: the PTX\n",
    "\n/lib/libm.so.6:     file format elf64-x86-64\n",
    "! Copyright by the GOTM-team under the GNU Public License - www.gnu.org\n",
    "[package]\nlicense = \"GPL-3.0-only\"\n",
    "// derived from NVIDIA libdevice PTX\n",
    "# title\n# WOOF-OPTIN: new\n"])
def test_a_new_restricted_source_is_caught(text, tmp_path, monkeypatch):
    (tmp_path / "tools" / "new").mkdir(parents=True)
    (tmp_path / "tools" / "new" / "source.cuh").write_text(text)
    (tmp_path / "tools" / "new" / "ours.cuh").write_text("// SPDX-License-Identifier: MIT OR GPL-2.0\n// not LGPL\n")
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    assert list(_restricted(["optional"])) == ["tools/new/source.cuh"]
    assert not _restricted(["tools/new"])


def _optin_sources():
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from tools import optin_sources
    finally:
        sys.path.pop(0)
    return optin_sources


def test_the_code_of_every_opt_in_is_known_again_without_its_header():
    """Copied, renamed and set out differently, down to files of a few lines; and the list has the ignored folders."""
    _require_source_tree()
    known = _optin_sources()
    holders, sizes = known._known()
    assert len(sizes) > 60 and set(OPT_INS_WITH_KERNELS) <= {path.split("/")[1] for path in sizes if path.startswith("optional/")}
    for path, count in sizes.items():
        if count < known.LEAST:
            continue
        lines = [line for line in holders if path in holders[line]]
        assert known.held_in("\n".join(f"    {line[:9]} {line[9:]}  // ours" for line in lines)), path
    patterns = _ignored()
    assert not [folder for folder in known.FOLDERS if not _kept_out(folder, patterns)]
    folders = {re.search(r"^tools/[\w/-]*/", text, re.M).group().rstrip("/") for text in
               re.split(r"\n-{20,}\n", (REPO_ROOT / "NOTICE").read_text(encoding="utf-8"))
               if "opt-in, source checkout only" in " ".join(text.strip().split("\n\n")[0].split())}
    assert folders <= set(known.FOLDERS)


#: the opt-ins that have kernels, where their code could be compiled into an image
OPT_INS_WITH_KERNELS = ("gotm", "nemo", "wrf_hydro", "wrfchem_pnnl", "noahmp_v5")


def test_a_comment_hides_no_code_and_missing_opt_ins_are_no_pass(tmp_path, monkeypatch):
    known = _optin_sources()
    code = "float converted = first_value * second_value + third;"
    hidden = known.code_lines(f"// LOG/**(real)\n{code}\n/* {code}1 */ // */\n")
    assert hidden == {code.replace(" ", "")}
    known._known.cache_clear()
    monkeypatch.setattr(known, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="source checkout"):
        known.held_in(code)
    monkeypatch.undo()
    known._known.cache_clear()


def test_no_shipped_source_holds_code_of_an_opt_in():
    """A copy that lost its licence header, in any code file the build context has (the sources of the wheels'
    programs, kernels and PTX among them)."""
    _require_source_tree()
    known, patterns, found, read = _optin_sources(), _ignored(), {}, 0
    for folder, below, names in os.walk(REPO_ROOT):
        at = Path(folder).relative_to(REPO_ROOT)
        below[:] = [d for d in below if not _kept_out((at / d).as_posix(), patterns) and d != "vendor"]
        for name in names:
            path = (at / name).as_posix()
            if Path(name).suffix in known.CODE and not _kept_out(path, patterns):
                read += 1
                held = known.held_in(known.kernel_text(
                    name, (REPO_ROOT / path).read_text(encoding="utf-8", errors="replace")))
                if held:
                    found[path] = held
    assert read > 1000 and not found, dict(sorted(found.items())[:8])


def test_no_default_build_turns_on_the_glibc_crate():
    """Its feature is off by default, and only the task named for it asks for it."""
    _require_source_tree()
    for crate in ("tools/rustwx/crates/static-fields", "tools/grib1_bridge"):
        features = tomllib.loads((REPO_ROOT / crate / "Cargo.toml").read_text(encoding="utf-8"))["features"]
        assert features["glibc239"] and not any("glibc239" in name for name in features.get("default", []))
    tasks = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["pixi"]["feature"]["base"]["tasks"]
    asking = {name for name, task in tasks.items() if re.search(r"--(all-)?features\b", str(task)) and "glibc239" in str(task)
              or "--all-features" in str(task)}
    assert asking == {"build-native-glibc239"}
    for path in [*(REPO_ROOT / ".github").rglob("*.yml"), *(REPO_ROOT / ".github").rglob("*.py"),
                 REPO_ROOT / "deploy" / "Dockerfile", REPO_ROOT / "tools" / "stage_wheel_bridges.py"]:
        text = path.read_text(encoding="utf-8")
        assert "--all-features" not in text and "build-native-glibc239" not in text, path


def test_every_opt_in_of_the_notice_is_out_of_a_container():
    """NOTICE heads such a section "opt-in, source checkout only" and names the source first."""
    _require_source_tree()
    sections = re.split(r"\n-{20,}\n", (REPO_ROOT / "NOTICE").read_text(encoding="utf-8"))
    sources = [re.search(r"^tools/\S+", s, re.M).group() for s in sections
               if "opt-in, source checkout only" in " ".join(s.strip().split("\n\n")[0].split())]
    assert len(sources) >= 3, sources
    patterns = _ignored()
    assert not [path for path in sources if not _kept_out(path, patterns)]


def test_a_container_keeps_what_cargo_reads_of_the_glibc_crate():
    """cargo reads the manifest of an optional path dependency in every build; its sources only with the feature."""
    _require_source_tree()
    patterns, crate = _ignored(), "tools/rustwx/crates/glibc239-libm"
    assert not _kept_out(f"{crate}/Cargo.toml", patterns) and _kept_out(f"{crate}/src/lib.rs", patterns)
    manifest = tomllib.loads((REPO_ROOT / crate / "Cargo.toml").read_text(encoding="utf-8"))
    # without the path cargo refuses the manifest itself, and so every build, where src/ is missing
    assert manifest["lib"]["path"] == "src/lib.rs"
    tasks = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["pixi"]["feature"]["base"]["tasks"]
    assert tasks["build-native-glibc239"]["depends-on"] == ["glibc239-source"]
    assert f"{crate}/src/lib.rs" in tasks["glibc239-source"]


def test_a_tools_opt_in_without_its_source_is_refused_by_name(tmp_path, monkeypatch):
    from woof.backend.facade import _ops
    from woof.core import glibc239_gpu, metal_cuda_libm

    monkeypatch.setenv("WOOF_STRICT_POWF_CUDA_SOURCE", str(tmp_path / "none"))
    monkeypatch.setenv(metal_cuda_libm.SOURCE_VARIABLE, str(tmp_path / "none"))
    monkeypatch.setenv(glibc239_gpu.SOURCE_VARIABLE, str(tmp_path / "none"))
    for variable, ask in ((_ops.STRICT_POWF_VARIABLE, lambda: _ops._strict_powf_source("cuda")),
                          (metal_cuda_libm.VARIABLE, metal_cuda_libm.source_text),
                          (glibc239_gpu.VARIABLE, lambda: glibc239_gpu.header_text("glibc239")),
                          (glibc239_gpu.VARIABLE, lambda: glibc239_gpu.atan2_text("glibc239"))):
        with pytest.raises(RuntimeError, match=f"(?s){variable}.*no wheel or container image does"):
            ask()


def test_every_opt_in_is_marked_and_carries_its_licence():
    _require_source_tree()
    from woof.optin import OPT_INS

    for name in OPT_INS:
        root = OPTIONAL / name
        assert (root / "LICENSE").is_file() and (root / "NOTICE.md").is_file(), name
        licence = (root / "LICENSE").read_bytes().decode("utf-8", errors="replace")
        assert LICENCE_SENTENCES[name] in " ".join(licence.split()), name
        for code in [*root.rglob("*.cu"), *root.rglob("*.py")]:
            if "oracle" in code.parts:
                continue
            head = code.read_text(encoding="utf-8").splitlines()[:3]
            assert any(MARKER in line for line in head), code


def test_the_loader_refuses_by_name_without_the_switch(monkeypatch):
    from woof import optin

    for name, (variable, _package, _licence) in optin.OPT_INS.items():
        monkeypatch.delenv(variable, raising=False)
        with pytest.raises(optin.OptInUnavailable, match=variable):
            optin.load(name)
