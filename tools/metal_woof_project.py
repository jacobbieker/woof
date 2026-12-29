"""Rewrite pyproject.toml for the metal-woof distribution.

metal-woof is this source built for Apple silicon: the same ``woof``
package, a macOS arm64 platform wheel carrying the macOS bridges, and the
MLX backend's requirements in its base dependencies so that a plain
``pip install metal-woof`` runs on Metal.  Run by
.github/workflows/publish-metal.yml on a throwaway checkout before
``python -m build``; recast-woof's own pyproject is never committed changed.

recast-woof takes its native programs and WOOF-RDA from the distribution
recast-woof-rda, which has no macOS build and no Metal code.  metal-woof is one
wheel: ``recast_woof_native`` (the staged programs) and this source's own
``woof_rda`` go in beside ``woof``, with that distribution's requirements.

The two kernel companions (gpuwm-kernels, gpuwm-kernels-startup; 180 MB) hold
compiled NVIDIA kernels, which no Mac reads.  gpuwm-kernels also carries
reference captures of the parity checks, so ``metal-woof[verify]`` asks for it.

The data sets that PyPI has in ``metal-woof-data`` stay out of the wheel, which
asks for that package instead (tools/metal_woof_data.py).

Usage::

    python tools/metal_woof_project.py --version 1.1.3.1 [pyproject.toml]

The rewrite is textual, so comments and layout survive, and it is checked
with tomllib afterwards: a row that did not move fails the build here
rather than publishing a metal-woof that depends on recast-woof.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import metal_woof_data  # noqa: E402

SOURCE_NAME = "recast-woof"
METAL_NAME = "metal-woof"
DESCRIPTION = ("Recast WOOF for Apple silicon: GPU-native regional weather "
               "forecasting with WRF-class physics on Metal, its CUDA kernels "
               "translated to Metal (an unofficial build of recast-woof)")
METAL_EXTRA = "gpu-mlx"
RDA_DISTRIBUTION = "recast-woof-rda"
RDA_PACKAGES = ("woof_rda", "recast_woof_native")
#: Requirements of recast-woof that metal-woof does not install.
KERNEL_DISTRIBUTIONS = ("gpuwm-kernels", "gpuwm-kernels-startup")
#: The one of them with reference captures (woof.data_assets.VERIFY_ORACLE_TREES), and the extra that asks for it.
VERIFY_DISTRIBUTION = "gpuwm-kernels"
VERIFY_EXTRA = "verify"


def _name(requirement: str) -> str:
    return re.match(r"[A-Za-z0-9._-]+", requirement).group()  # type: ignore[union-attr]


def _is_rda(requirement: str) -> bool:
    return _name(requirement) == RDA_DISTRIBUTION


#: What the Mac wheel leaves out, as patterns under the tree's root: files
#: only an NVIDIA (or AMD) card or a developer tool reads, and the reference
#: data `woof verify` and the parity checks grade against (no forecast reads
#: it; woof.data_assets.require_verify_oracle says where it is).  PyPI refuses
#: a wheel above 104,857,600 bytes, and with all of it the 1.2.13 wheel came to
#: about 149 MB.  The tree and recast-woof's wheel keep them, so a source
#: checkout on a Mac has them too.
LEFT_OUT = (
    "woof/data/kernel-packs/*",         # compiled NVIDIA images (woof.kernel_aot, woof.hex.cuda_backend.aot)
    "woof/data/mynn471/images/*",       # compiled NVIDIA images (woof.core.mynn471_gpu)
    "woof/data/mynn480/images/*",       # compiled NVIDIA images (woof.core.mynn480_gpu)
    "woof/hex/data/compiler-recipes*.json",  # NVIDIA compiler requests (woof.hex.cuda_backend.aot_build)
    "woof/verify/ftz_claim_sites.json",      # read by tools/ftz_receipt and its test
    *(f"woof/data/{tree}/**/*" for tree in ("gbmpbl/oracle", "gfs_pbl/oracle", "keps/oracle", "keps/wrf471",
                                            "mrf/oracle", "mynn/oracle", "pxlsm/oracle")),
)


def rewrite(text: str, version: str, rda: str, data: str | None = None) -> str:
    """``text`` (pyproject.toml) as metal-woof's; ``rda`` is recast-woof-rda's own pyproject.toml, ``data`` the
    requirement on metal-woof-data, if any."""
    project = tomllib.loads(text)["project"]
    if project["name"] != SOURCE_NAME:
        raise SystemExit(f"expected [project].name = {SOURCE_NAME!r}, "
                         f"got {project['name']!r}")
    extra = project["optional-dependencies"][METAL_EXTRA]

    def once(pattern: str, replacement: str, source: str) -> str:
        result, count = re.subn(pattern, replacement, source, count=1,
                                flags=re.MULTILINE)
        if count != 1:
            raise SystemExit(f"pattern not found exactly once: {pattern}")
        return result

    text = once(r'^name = "recast-woof"$', f'name = "{METAL_NAME}"', text)
    text = once(r'^version = "[^"]+"$', f'version = "{version}"', text)
    text = once(r'^description = "[^"]*"$', f'description = "{DESCRIPTION}"', text)
    # The extras that name the distribution itself (all-mlx and friends).
    text = text.replace(f'"{SOURCE_NAME}[', f'"{METAL_NAME}[')
    # The MLX backend's requirements become base dependencies.
    rda_document = tomllib.loads(rda)
    own = [requirement for requirement in rda_document["project"]["dependencies"]
           if not requirement.startswith(f"{SOURCE_NAME}==")]
    named = {re.match(r"[A-Za-z0-9._-]+", requirement).group().lower()  # type: ignore[union-attr]
             for requirement in project["dependencies"]}
    extra = [*extra, *(requirement for requirement in own
                       if re.match(r"[A-Za-z0-9._-]+", requirement).group().lower() not in named)]  # type: ignore[union-attr]
    if data is not None:
        extra.append(data)
    text = once(rf'^ *"{RDA_DISTRIBUTION}==[^"]+",\n', "", text)
    if VERIFY_EXTRA in project["optional-dependencies"]:
        raise SystemExit(f"pyproject.toml has a [{VERIFY_EXTRA}] extra of its own now; bring this tool up to date")
    captures = [requirement for requirement in project["dependencies"] if _name(requirement) == VERIFY_DISTRIBUTION]
    for name in KERNEL_DISTRIBUTIONS:
        text = once(rf'"{name}==[^"]+",[ ]?', "", text)
    text = once(r'^\[project\.optional-dependencies\]\n',
                f"[project.optional-dependencies]\n{VERIFY_EXTRA} = {json.dumps(captures)}\n", text)
    text = once(rf'^rda = \["{RDA_DISTRIBUTION}==[^"]+"\]$', "rda = []", text)
    text = once(r'^include = \["woof", "woof\.\*", ', 'include = ["woof", "woof.*", "woof_rda", "woof_rda.*", '
                '"recast_woof_native", ', text)
    rows = "".join(f'"{package}" = {json.dumps(files)}\n' for package, files in
                   rda_document["tool"]["setuptools"]["package-data"].items())
    text = once(r'^\[tool\.setuptools\.package-data\]\n', "[tool.setuptools.package-data]\n" + rows, text)
    scripts = "".join(f'{name} = "{entry}"\n' for name, entry in rda_document["project"]["scripts"].items())
    text = once(r'^\[project\.scripts\]\n', "[project.scripts]\n" + scripts, text)
    added = ", ".join(f'"{requirement}"' for requirement in extra)
    text = once(r'^(dependencies = \[(?:[^\]]|\n)*?)\]',
                lambda m: f"{m.group(1)}, {added}]", text)  # type: ignore[arg-type]

    rewritten = tomllib.loads(text)["project"]
    assert rewritten["name"] == METAL_NAME
    assert rewritten["version"] == version
    for requirement in extra:
        assert requirement in rewritten["dependencies"], requirement
    for name, requirements in rewritten["optional-dependencies"].items():
        for requirement in requirements:
            assert not requirement.startswith(f"{SOURCE_NAME}["), (name, requirement)
            assert not _is_rda(requirement), (name, requirement)
    assert not {_name(requirement) for requirement in rewritten["dependencies"]} & {RDA_DISTRIBUTION, *KERNEL_DISTRIBUTIONS}
    assert len(captures) == 1 and rewritten["optional-dependencies"][VERIFY_EXTRA] == captures, captures
    return text


def add_rda_packages(root: Path, version: str) -> None:
    """Copy WOOF-RDA's packages to ``root``, each at metal-woof's version (woof reads programs of its own version only)."""
    for package in RDA_PACKAGES:
        shutil.copytree(root / RDA_DISTRIBUTION / package, root / package, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        (root / package / "VERSION").write_text(version + "\n", encoding="utf-8")


def leave_out(root: Path) -> list[str]:
    """Delete the :data:`LEFT_OUT` files of ``root``, an exported copy; the names deleted.

    Not an exclude list in pyproject.toml: MANIFEST.in and the namespace packages under woof/data bring the
    reference trees back into the wheel past any such list (measured on 1.2.13: 22.5 MB).
    """
    if (root / ".git").exists():
        raise SystemExit(f"{root} is a git checkout; run this on an exported copy (git archive), its files are deleted")
    gone = []
    for pattern in LEFT_OUT:
        found = [path for path in sorted(root.glob(pattern)) if path.is_file()]
        if not found:
            raise SystemExit(f"nothing in {root} matches {pattern}: bring LEFT_OUT up to date")
        for path in found:
            path.unlink()
            gone.append(path.relative_to(root).as_posix())
    return gone


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True,
                        help="the metal-woof release version, e.g. 1.1.3.1")
    parser.add_argument("pyproject", nargs="?", type=Path,
                        default=Path("pyproject.toml"))
    args = parser.parse_args(argv)
    if not re.fullmatch(r"\d+(\.\d+)+", args.version):
        raise SystemExit(f"version {args.version!r} is not a release number")
    root = args.pyproject.resolve().parent
    rda = (root / RDA_DISTRIBUTION / "pyproject.toml").read_text(encoding="utf-8")
    gone = leave_out(root)
    sets, data = metal_woof_data.take_out(root)
    args.pyproject.write_text(rewrite(args.pyproject.read_text(encoding="utf-8"),
                                      args.version, rda, data), encoding="utf-8")
    add_rda_packages(root, args.version)
    print(f"left out {len(gone)} files only an NVIDIA card, a developer tool or `woof verify` reads")
    print(f"{data}: {', '.join(sets)}" if data else "every data set is in the wheel")
    print(f"{args.pyproject}: {METAL_NAME} {args.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
