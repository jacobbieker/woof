"""Build JCSDA CRTM v2.4+ (CC0) and woof's C shim into one shared library (opt-in).

    python -m woof.rtm.crtm_build --install [--force]        # everything, into ~/.woof/crtm
    python -m woof.rtm.crtm_build --source CRTM_SRC --out DIR [--fc gfortran] [--jobs N]

``--install`` is the one command: it clones the pinned CC0 tag, builds the
library (under ``pixi exec`` when there is no netCDF-Fortran), copies the
runtime libraries beside it, and streams CRTM's own coefficient package once,
keeping only the files woof's imager sensors need.  ``--add-fci`` (opt-in)
adds MTG-I1 FCI from CRTM v3's package, converted to the 2.4.1 binary
layout (:mod:`woof.rtm.crtm_coeffs`); ``--add-cloudcoeff`` (opt-in) adds the
same 2.4.1 package's ``CloudCoeff.bin`` for the all-sky operator
(:mod:`woof.rtm.crtm_allsky`), sha256-pinned, rebuilding a library that
predates the all-sky shim.  A later ``--install --force`` keeps both.  The result lives in
``$WOOF_CRTM_HOME`` or ``~/.woof/crtm`` (``lib/`` and ``coeffs/``), where
woof finds it with no environment variables.

``CRTM_SRC`` is a checkout of https://github.com/JCSDA/crtm at a v2.4 or later tag
(the tree with ``LICENSE`` and ``src/CMakeLists.txt``).  Nothing is downloaded here
and nothing is vendored: the user supplies the source tree, and the library lands in
``DIR`` (``libwoof_crtm.so`` or ``.dylib`` plus ``build-receipt.json``).  The default
woof wheel carries neither CRTM nor this library (docs/dev/WRFDA-3DVAR-PLAN.md 4.11).

The build needs a Fortran compiler and netCDF-Fortran (``nf-config``): CRTM's
coefficient readers include netCDF variants.  Without a system netCDF-Fortran::

    pixi exec -s netcdf-fortran -s gfortran -- python -m woof.rtm.crtm_build ...

This builder reads CRTM's own source list from ``src/CMakeLists.txt`` (CRTM's CMake
build needs ecbuild), orders the files by their Fortran module dependencies and
compiles them, so the library holds exactly the sources CRTM's CMake would build.

Refusals: a tree whose ``LICENSE`` is not the CC0 dedication (the CRTM 2.3.0 copy
inside WRF carries GPL-2.0-or-later files, and woof never compiles it), and a
version below 2.4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from woof.rtm.crtm_coeffs import FCI_PACKAGE_URL, CoefficientError, carry_fci, fci_installed, fetch_fci

SHIM = Path(__file__).with_name("woof_crtm_shim.f90")
LIBRARY_STEM = "libwoof_crtm"
RECEIPT_SCHEMA = "woof.rtm.crtm-build/v1"
#: CRTM's compile-time layer limit (CRTM_Parameters.f90 MAX_N_LAYERS, 200 upstream).
#: It only sizes static work arrays and the layer-count check; woof's
#: storm-resolving columns carry 256 layers, so the build raises it.
MAX_N_LAYERS = 512
_LAYERS_RE = re.compile(r"(INTEGER\s*,\s*PUBLIC\s*,\s*PARAMETER\s*::\s*MAX_N_LAYERS\s*=\s*)(\d+)")
CRTM_REPO = "https://github.com/JCSDA/crtm"
CRTM_TAG = "v2.4.1-jedi.2"
# CRTM's own Get_CRTM_Binary_Files.sh fetches this package from SSEC.  It carries no
# licence file of its own, so woof never redistributes it: --install downloads it.
COEFFICIENT_URL = "https://bin.ssec.wisc.edu/pub/s4/CRTM/fix_REL-2.4.1_20221109.tgz"
COEFFICIENT_PREFIX = "fix_REL-2.4.1_20221109/fix/"
SENSORS = ("abi_g16", "abi_g17", "abi_g18", "ahi_himawari8", "ahi_himawari9",
           "seviri_m08", "seviri_m09", "seviri_m10", "seviri_m11")
_EMISSIVITY = (
    "EmisCoeff/IR_Land/SEcategory/Little_Endian/NPOESS.IRland.EmisCoeff.bin",
    "EmisCoeff/IR_Ice/SEcategory/Little_Endian/NPOESS.IRice.EmisCoeff.bin",
    "EmisCoeff/IR_Snow/SEcategory/Little_Endian/NPOESS.IRsnow.EmisCoeff.bin",
    "EmisCoeff/IR_Water/Little_Endian/Nalli.IRwater.EmisCoeff.bin",
    "EmisCoeff/VIS_Land/SEcategory/Little_Endian/NPOESS.VISland.EmisCoeff.bin",
    "EmisCoeff/VIS_Ice/SEcategory/Little_Endian/NPOESS.VISice.EmisCoeff.bin",
    "EmisCoeff/VIS_Snow/SEcategory/Little_Endian/NPOESS.VISsnow.EmisCoeff.bin",
    "EmisCoeff/VIS_Water/SEcategory/Little_Endian/NPOESS.VISwater.EmisCoeff.bin",
    "EmisCoeff/MW_Water/Little_Endian/FASTEM6.MWwater.EmisCoeff.bin",
    "EmisCoeff/MW_Water/Little_Endian/MWwaterLUT.bin",
)

#: CRTM v2.4.1's cloud optical tables (the IR/visible and microwave lookup tables), from the same
#: package; like it, never redistributed.  --add-cloudcoeff checks the member against this sha256.
CLOUDCOEFF_MEMBER = COEFFICIENT_PREFIX + "CloudCoeff/Little_Endian/CloudCoeff.bin"
CLOUDCOEFF_NAME = "CloudCoeff.bin"
CLOUDCOEFF_SHA256 = "bed7ef810368e3dc63a63ae82e1d329d2bf86a6ef60dfdcc1b9d81dac5a055cf"
CLOUDCOEFF_RECEIPT = "cloudcoeff.json"
CLOUDCOEFF_RECEIPT_SCHEMA = "woof.rtm.crtm-cloudcoeff/v1"

_MODULE = re.compile(r"^\s*module\s+(?!procedure\b)(\w+)", re.I | re.M)
_USE = re.compile(r"^\s*use\s*(?:,\s*\w+\s*)?(?:::)?\s*(\w+)", re.I | re.M)


class CrtmBuildError(RuntimeError):
    """The source tree or toolchain cannot give a CC0 CRTM v2.4+ library."""


def library_name() -> str:
    return LIBRARY_STEM + (".dylib" if sys.platform == "darwin" else ".so")


def check_tree(source: Path) -> dict:
    """The tree's licence and version, or a refusal."""

    licence = source / "LICENSE"
    cmake = source / "src" / "CMakeLists.txt"
    if not licence.is_file() or not cmake.is_file():
        raise CrtmBuildError(f"{source}: not a JCSDA CRTM tree (needs LICENSE and src/CMakeLists.txt)")
    text = licence.read_text(errors="replace")
    if "public domain" not in text.lower() or "creativecommons.org/publicdomain/zero" not in text:
        raise CrtmBuildError(f"{licence}: not the CC0 dedication of JCSDA CRTM v2.4+; woof links no other CRTM")
    for path in (source / "src").rglob("*.[fF]90"):
        head = path.read_text(errors="replace")[:4000]
        if "GNU General Public License" in head:
            raise CrtmBuildError(f"{path}: carries a GPL header; this is not a CC0 CRTM tree")
    match = re.search(r"v(\d+)\.(\d+)(?:\.(\d+))?", text)
    if not match:
        raise CrtmBuildError(f"{licence}: names no CRTM version")
    version = tuple(int(g or 0) for g in match.groups())
    if version < (2, 4, 0):
        raise CrtmBuildError(f"{licence}: CRTM v{'.'.join(map(str, version))} is below 2.4")
    return dict(licence_sha256=hashlib.sha256(text.encode()).hexdigest(),
                version=".".join(map(str, version)))


def source_list(source: Path) -> list[Path]:
    """CRTM's own library source list, as its CMake build declares it."""

    text = (source / "src" / "CMakeLists.txt").read_text()
    block = re.search(r"list\(\s*APPEND\s+crtm_src_files(.*?)\)", text, re.S)
    if block is None:
        raise CrtmBuildError("src/CMakeLists.txt: no crtm_src_files list")
    files = [source / "src" / name for name in block.group(1).split()]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise CrtmBuildError(f"listed sources missing: {missing[:3]}")
    return files


def dependency_order(files: list[Path]) -> list[list[Path]]:
    """Waves of files whose used modules are all provided by earlier waves."""

    provides, uses = {}, {}
    for path in files:
        text = path.read_text(errors="replace")
        for name in _MODULE.findall(text):
            provides[name.lower()] = path
        uses[path] = {u.lower() for u in _USE.findall(text)}
    waves, done = [], set()
    remaining = list(files)
    while remaining:
        ready = [p for p in remaining
                 if all(provides.get(u) in done or provides.get(u) in (None, p) for u in uses[p])]
        if not ready:
            raise CrtmBuildError(f"module dependency cycle among {[p.name for p in remaining][:5]}")
        waves.append(ready)
        done.update(ready)
        remaining = [p for p in remaining if p not in done]
    return waves


def _netcdf_flags() -> tuple[list[str], list[str]]:
    exe = shutil.which("nf-config")
    if exe is None:
        raise CrtmBuildError("nf-config not found: CRTM needs netCDF-Fortran "
                             "(e.g. `pixi exec -s netcdf-fortran -s gfortran -- python -m woof.rtm.crtm_build ...`)")
    flags = subprocess.run([exe, "--fflags"], capture_output=True, text=True, check=True).stdout.split()
    libs = subprocess.run([exe, "--flibs"], capture_output=True, text=True, check=True).stdout.split()
    return flags, libs


def build(source: Path, out: Path, *, fc: str | None = None, jobs: int = 4) -> dict:
    source, out = Path(source).resolve(), Path(out).resolve()
    tree = check_tree(source)
    files = source_list(source)
    # The list also names .inc files, which the compiled sources include.
    waves = dependency_order([f for f in files if f.suffix in (".f90", ".F90")])
    fc = fc or os.environ.get("FC") or shutil.which("gfortran")
    if not fc:
        raise CrtmBuildError("no Fortran compiler (set --fc or FC)")
    nc_flags, nc_libs = _netcdf_flags()
    objdir = out / "obj"
    objdir.mkdir(parents=True, exist_ok=True)
    patched = {}
    for f in files:
        if f.name == "CRTM_Parameters.f90":
            text, n = _LAYERS_RE.subn(lambda m: m.group(1) + str(MAX_N_LAYERS), f.read_text())
            if n != 1:
                raise CrtmBuildError(f"{f}: MAX_N_LAYERS parameter not found once (found {n})")
            (objdir / "patched").mkdir(exist_ok=True)
            patched[f] = objdir / "patched" / f.name
            patched[f].write_text(text)
    include = sorted({str(f.parent) for f in files} | {str(source / "src")})
    flags = ["-O2", "-fPIC", "-fopenmp", "-ffree-line-length-none", "-fno-range-check", f"-J{objdir}",
             *(f"-I{d}" for d in include), *nc_flags]

    def compile_one(path: Path) -> Path:
        obj = objdir / (path.stem + ".o")
        extra = ["-cpp"] if path.suffix == ".F90" or path.name == "CRTM_K_Matrix_Module.f90" else []
        run = subprocess.run([fc, *flags, *extra, "-c", str(patched.get(path, path)), "-o", str(obj)],
                             capture_output=True, text=True)
        if run.returncode:
            raise CrtmBuildError(f"{path.name}: compile failed\n{run.stderr[-2000:]}")
        return obj

    objects = []
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for wave in waves:
            objects.extend(pool.map(compile_one, wave))
    shim_obj = compile_one(SHIM)
    library = out / library_name()
    shared = (["-dynamiclib", f"-Wl,-install_name,@rpath/{library.name}"] if sys.platform == "darwin"
              else ["-shared", "-Wl,-rpath,$ORIGIN"])
    run = subprocess.run([fc, *shared, "-fopenmp", "-o", str(library), *map(str, objects), str(shim_obj), *nc_libs],
                         capture_output=True, text=True)
    if run.returncode:
        raise CrtmBuildError(f"link failed\n{run.stderr[-2000:]}")
    compiler = subprocess.run([fc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    receipt = dict(schema=RECEIPT_SCHEMA, crtm_version=tree["version"], licence="CC0-1.0",
                   licence_sha256=tree["licence_sha256"], source=str(source), files=len(files),
                   compiler=compiler, library=library.name, max_n_layers=MAX_N_LAYERS,
                   library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                   shim_sha256=hashlib.sha256(SHIM.read_bytes()).hexdigest())
    (out / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def default_root() -> Path:
    """Where ``--install`` puts CRTM: ``$WOOF_CRTM_HOME`` or ``~/.woof/crtm``."""

    return Path(os.environ.get("WOOF_CRTM_HOME") or Path.home() / ".woof" / "crtm").expanduser()


def wanted_coefficients() -> dict[str, str]:
    """Archive path (under ``fix/``) of each coefficient file woof's sensors need, by file name."""

    paths = [f"SpcCoeff/Little_Endian/{s}.SpcCoeff.bin" for s in SENSORS]
    paths += [f"TauCoeff/ODPS/Little_Endian/{s}.TauCoeff.bin" for s in SENSORS]
    paths += list(_EMISSIVITY)
    return {p.rsplit("/", 1)[1]: p for p in paths}


def fetch_coefficients(dest: Path, *, url: str = COEFFICIENT_URL) -> dict:
    """Stream CRTM's coefficient package once and keep only the wanted files (little-endian, ODPS)."""

    import tarfile
    import urllib.request

    dest.mkdir(parents=True, exist_ok=True)
    wanted = {COEFFICIENT_PREFIX + path: name for name, path in wanted_coefficients().items()}
    found = {}
    request = urllib.request.Request(url, headers={"User-Agent": "woof-crtm-install"})
    with urllib.request.urlopen(request, timeout=120) as response, \
            tarfile.open(fileobj=response, mode="r|gz") as archive:
        for member in archive:
            name = wanted.get(member.name)
            if name is None or not member.isfile():
                continue
            data = archive.extractfile(member).read()
            (dest / name).write_bytes(data)
            found[name] = hashlib.sha256(data).hexdigest()
            if len(found) == len(wanted):
                break
    missing = sorted(set(wanted.values()) - set(found))
    if missing:
        raise CrtmBuildError(f"{url} lacks {missing}")
    return found


def cloudcoeff_installed(coeffs: Path) -> bool:
    """True when ``coeffs`` holds the pinned ``CloudCoeff.bin`` and its receipt."""

    coeffs = Path(coeffs)
    try:
        receipt = json.loads((coeffs / CLOUDCOEFF_RECEIPT).read_text())
    except (OSError, ValueError):
        return False
    path = coeffs / CLOUDCOEFF_NAME
    return (receipt.get("schema") == CLOUDCOEFF_RECEIPT_SCHEMA and receipt.get("sha256") == CLOUDCOEFF_SHA256
            and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == CLOUDCOEFF_SHA256)


def write_cloudcoeff(data: bytes, coeffs: Path, *, url: str = COEFFICIENT_URL) -> dict:
    """Check ``data`` against the pinned sha256, then write it and its receipt into ``coeffs``."""

    digest = hashlib.sha256(data).hexdigest()
    if digest != CLOUDCOEFF_SHA256:
        raise CrtmBuildError(f"{CLOUDCOEFF_MEMBER}: sha256 {digest} is not the pinned {CLOUDCOEFF_SHA256}; "
                             "the package changed, so the table is not trusted")
    coeffs = Path(coeffs)
    coeffs.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": CLOUDCOEFF_RECEIPT_SCHEMA, "package_url": url, "member": CLOUDCOEFF_MEMBER,
               "sha256": digest}
    # the receipt goes first and returns last, so a table it does not vouch for is never "installed"
    (coeffs / CLOUDCOEFF_RECEIPT).unlink(missing_ok=True)
    tmp = coeffs / f".{CLOUDCOEFF_NAME}.tmp"
    tmp.write_bytes(data)
    tmp.replace(coeffs / CLOUDCOEFF_NAME)
    (coeffs / CLOUDCOEFF_RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def fetch_cloudcoeff(coeffs: Path, *, url: str = COEFFICIENT_URL) -> dict:
    """Stream CRTM's coefficient package until ``CloudCoeff.bin`` (one of its first members)."""

    import tarfile
    import urllib.request

    request = urllib.request.Request(url, headers={"User-Agent": "woof-crtm-install"})
    with urllib.request.urlopen(request, timeout=120) as response, \
            tarfile.open(fileobj=response, mode="r|gz") as archive:
        for member in archive:
            if member.name == CLOUDCOEFF_MEMBER and member.isfile():
                return write_cloudcoeff(archive.extractfile(member).read(), coeffs, url=url)
    raise CrtmBuildError(f"{url} lacks {CLOUDCOEFF_MEMBER}")


def carry_cloudcoeff(old: Path, new: Path) -> bool:
    """Copy a vouched-for CloudCoeff install from ``old`` to ``new`` (a reinstall keeps it); True if copied."""

    if not cloudcoeff_installed(old):
        return False
    Path(new).mkdir(parents=True, exist_ok=True)
    for name in (CLOUDCOEFF_NAME, CLOUDCOEFF_RECEIPT):
        shutil.copy2(Path(old) / name, Path(new) / name)
    return True


def has_allsky_shim(root: Path | None = None) -> bool:
    """True when the installed library exports the all-sky entry points (it must load)."""

    import ctypes

    root = Path(root) if root else default_root()
    try:
        lib = ctypes.CDLL(str(root / "lib" / library_name()))
    except OSError as error:
        raise CrtmBuildError(f"the installed library does not load ({error}); "
                             "rebuild it: python -m woof.rtm.crtm_build --install --force") from error
    return all(hasattr(lib, name) for name in ("woof_crtm_init_clouds", "woof_crtm_allsky"))


def _otool(flag: str, path: Path) -> list[str]:
    return subprocess.run(["otool", flag, str(path)], capture_output=True, text=True, check=True).stdout.splitlines()


def vendor_runtime(library: Path, prefix: Path | None) -> list[str]:
    """Copy the non-system shared libraries the library needs beside it, so it loads without the build env.

    The compiler runtime and netCDF-Fortran come from a ``pixi exec`` cache that can be cleared;
    after this the library resolves them from its own directory.  System-installed ones are left alone.
    """

    out = library.parent
    copied: list[str] = []
    if sys.platform == "darwin":
        lines = _otool("-l", library)
        rpaths = [lines[i + 2].split()[1] for i, line in enumerate(lines)
                  if line.strip() == "cmd LC_RPATH"]
        search = [Path(r) for r in rpaths if not r.startswith("@")]
        queue = [library]
        while queue:
            current = queue.pop()
            for line in _otool("-L", current)[1:]:
                dep = line.strip().split(" (")[0]
                if not dep.startswith("@rpath/"):
                    continue
                name = dep[len("@rpath/"):]
                if name == library.name or (out / name).exists():
                    continue
                source = next((d / name for d in [*search, current.parent] if (d / name).is_file()), None)
                if source is None:
                    raise CrtmBuildError(f"cannot find {name} to bundle (searched {[str(d) for d in search]})")
                shutil.copy2(source.resolve(), out / name)
                copied.append(name)
                queue.append(out / name)
        for rpath in rpaths:
            subprocess.run(["install_name_tool", "-delete_rpath", rpath, str(library)], capture_output=True, check=True)
        subprocess.run(["install_name_tool", "-add_rpath", "@loader_path", str(library)], capture_output=True, check=True)
        subprocess.run(["codesign", "--force", "--sign", "-", str(library)], capture_output=True, check=False)
    else:
        if prefix is None or str(prefix) in ("/", "/usr", "/usr/local"):
            return copied
        env = dict(os.environ, LD_LIBRARY_PATH=f"{prefix}/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
        listing = subprocess.run(["ldd", str(library)], capture_output=True, text=True, env=env, check=True).stdout
        for line in listing.splitlines():
            if "=>" not in line:
                continue
            path = Path(line.split("=>")[1].split("(")[0].strip())
            if path.is_file() and str(path.resolve()).startswith(str(prefix.resolve()) + "/") \
                    and not (out / path.name).exists():
                shutil.copy2(path.resolve(), out / path.name)
                copied.append(path.name)
    return copied


def _under_pixi(argv: list[str]) -> None:
    """Re-run this command with netCDF-Fortran and gfortran from ``pixi exec`` when they are absent."""

    if shutil.which("nf-config") or os.environ.get("WOOF_CRTM_IN_PIXI"):
        return
    pixi = shutil.which("pixi")
    if pixi is None:
        raise CrtmBuildError("netCDF-Fortran (nf-config) not found and no pixi to fetch it: install "
                             "netcdf-fortran and gfortran (conda, apt install libnetcdff-dev gfortran, brew)")
    package_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, WOOF_CRTM_IN_PIXI="1",
               PYTHONPATH=os.pathsep.join(p for p in (package_root, os.environ.get("PYTHONPATH")) if p))
    cmd = [pixi, "exec", "-s", "netcdf-fortran", "-s", "gfortran", "--", sys.executable, "-m",
           "woof.rtm.crtm_build", *argv]
    print("crtm_build: no netCDF-Fortran here; building under `pixi exec -s netcdf-fortran -s gfortran`")
    os.execve(pixi, cmd, env)


COMPLETE_MARKER = "install-complete.json"


def _files_present(root: Path) -> bool:
    return (root / "lib" / library_name()).is_file() and (root / "lib" / "build-receipt.json").is_file() \
        and all((root / "coeffs" / n).is_file() for n in wanted_coefficients())


def _layers(root: Path) -> int:
    """The layer limit the installed library was built with (200 before the receipt recorded it)."""
    try:
        return int(json.loads((root / "lib" / "build-receipt.json").read_text()).get("max_n_layers", 200))
    except (OSError, ValueError):
        return 0


def installed(root: Path | None = None) -> bool:
    """True once a current install passed its load check (the marker is written only after it)."""
    root = Path(root) if root else default_root()
    return (_files_present(root) and (root / COMPLETE_MARKER).is_file()
            and _layers(root) >= MAX_N_LAYERS)


def _validate(root: Path) -> None:
    """A library that does not load is an install failure, not a later surprise."""
    import ctypes

    try:
        ctypes.CDLL(str(root / "lib" / library_name()))
    except OSError as error:
        raise CrtmBuildError(f"the built library does not load: {error}") from error


def _reuse_coefficients(root: Path, dest: Path) -> dict | None:
    """The installed coefficients copied to ``dest`` when the receipt vouches for every wanted file
    (same package URL, same sha256); None when any is missing or differs."""
    try:
        old = json.loads((root / "lib" / "build-receipt.json").read_text())
    except (OSError, ValueError):
        return None
    sums = old.get("coefficients_sha256") or {}
    if old.get("coefficient_url") != COEFFICIENT_URL or set(sums) != set(wanted_coefficients()):
        return None
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in sums.items():
        src = root / "coeffs" / name
        if not src.is_file() or hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            return None
        shutil.copy2(src, dest / name)
    print(f"crtm_build: reusing the installed coefficients ({len(sums)} files, sha256 verified)")
    return dict(sums)


def _mark_complete(root: Path, receipt: dict) -> dict:
    (root / COMPLETE_MARKER).write_text(json.dumps({"library_sha256": receipt.get("library_sha256")}) + "\n")
    return receipt


def install(root: Path | None = None, *, force: bool = False, jobs: int = 4, fc: str | None = None) -> dict:
    """Clone the pinned CC0 tag, build the library, bundle its runtime, fetch the coefficients, write the receipt.

    The build happens in a staging directory beside the install and replaces
    ``lib/`` and ``coeffs/`` only after the library loads, so a failed
    ``--force`` rebuild leaves a working install in place.  Files from an
    earlier install that never reached the completion marker are checked
    again rather than trusted.
    """

    root = (Path(root) if root else default_root()).resolve()
    if not force and _files_present(root):
        receipt = json.loads((root / "lib" / "build-receipt.json").read_text())
        if installed(root):
            return receipt
        if _layers(root) < MAX_N_LAYERS:
            print(f"crtm_build: the installed library allows {_layers(root)} layers, "
                  f"this build {MAX_N_LAYERS}; rebuilding")
        else:
            try:
                _validate(root)
                return _mark_complete(root, receipt)
            except CrtmBuildError as error:
                print(f"crtm_build: the existing install is incomplete ({error}); rebuilding")
    if shutil.which("git") is None:
        raise CrtmBuildError("git not found (the install clones " + CRTM_REPO + ")")
    stage = root / "_staging"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        work = stage / "_build"
        work.mkdir()
        run = subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", CRTM_TAG, CRTM_REPO,
                              str(work / "src")], capture_output=True, text=True)
        if run.returncode:
            raise CrtmBuildError(f"git clone of {CRTM_REPO} {CRTM_TAG} failed\n{run.stderr[-1000:]}")
        lib_dir = stage / "lib"
        receipt = build(work / "src", lib_dir, fc=fc, jobs=jobs)
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(lib_dir / "obj", ignore_errors=True)
        nf = shutil.which("nf-config")
        prefix = Path(nf).resolve().parent.parent if nf else None
        library = lib_dir / library_name()
        bundled = vendor_runtime(library, prefix)
        coefficients = _reuse_coefficients(root, stage / "coeffs")
        if coefficients is None:
            print(f"crtm_build: fetching CRTM coefficients (one streaming read of {COEFFICIENT_URL}, about 4.5 GB)")
            coefficients = fetch_coefficients(stage / "coeffs")
        if carry_fci(root / "coeffs", stage / "coeffs"):
            print("crtm_build: keeping the installed FCI coefficients (--add-fci, sha256 verified)")
        if carry_cloudcoeff(root / "coeffs", stage / "coeffs"):
            print("crtm_build: keeping the installed CloudCoeff table (--add-cloudcoeff, sha256 verified)")
        receipt.update(source=f"{CRTM_REPO} {CRTM_TAG}",
                       library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                       bundled_runtime=sorted(bundled), coefficient_url=COEFFICIENT_URL,
                       coefficients_sha256=coefficients, sensors=list(SENSORS))
        (lib_dir / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        _validate(stage)
        # the library's rpath is relative (@loader_path / $ORIGIN), so the validated tree moves as is
        (root / COMPLETE_MARKER).unlink(missing_ok=True)
        for name in ("lib", "coeffs"):
            old = root / f"{name}.old"
            shutil.rmtree(old, ignore_errors=True)
            if (root / name).exists():
                (root / name).rename(old)
            (stage / name).rename(root / name)
            shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return _mark_complete(root, receipt)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m woof.rtm.crtm_build", description=__doc__.split("\n\n")[0])
    parser.add_argument("--install", action="store_true",
                        help=f"clone {CRTM_TAG}, build, fetch the sensors' coefficients into $WOOF_CRTM_HOME or ~/.woof/crtm")
    parser.add_argument("--force", action="store_true", help="with --install: rebuild even if installed")
    parser.add_argument("--add-fci", action="store_true",
                        help="opt-in: add MTG-I1 FCI (fci_mtg-i1) to the install from CRTM v3's coefficient "
                             "package (one streaming read, about 3.4 GB; woof.rtm.crtm_coeffs)")
    parser.add_argument("--add-cloudcoeff", action="store_true",
                        help="opt-in: add CRTM v2.4.1's CloudCoeff.bin (sha256-pinned) for all-sky radiances "
                             "(woof.rtm.crtm_allsky); rebuilds a library that predates the all-sky shim")
    parser.add_argument("--source", help="a JCSDA CRTM v2.4+ checkout (CC0)")
    parser.add_argument("--out", help="directory for the library and its receipt")
    parser.add_argument("--fc", default=None, help="Fortran compiler (default $FC or gfortran)")
    parser.add_argument("--jobs", type=int, default=4)
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw)
    try:
        if args.add_cloudcoeff:
            rebuild = args.install and args.force or (installed() and not has_allsky_shim())
            if rebuild or not installed():
                _under_pixi(raw)
                install(force=rebuild, jobs=args.jobs, fc=args.fc)
            args.install = False
            coeffs = default_root() / "coeffs"
            if cloudcoeff_installed(coeffs) and not args.force:
                print(f"crtm_build: CloudCoeff table already in {coeffs}")
            else:
                print(f"crtm_build: fetching {CLOUDCOEFF_NAME} (a streaming read of the start of {COEFFICIENT_URL})")
                print(json.dumps(fetch_cloudcoeff(coeffs), indent=2))
            if not args.add_fci:
                return 0
        if args.add_fci:
            if args.install:
                if args.force or not installed():
                    _under_pixi(raw)
                install(force=args.force, jobs=args.jobs, fc=args.fc)
            if not installed():
                parser.error(f"--add-fci adds to a complete install, and {default_root()} has none: "
                             "python -m woof.rtm.crtm_build --install first (or both flags together)")
            coeffs = default_root() / "coeffs"
            if fci_installed(coeffs) and not args.force:
                print(f"crtm_build: FCI coefficients already in {coeffs}")
                return 0
            print(f"crtm_build: fetching FCI coefficients (one streaming read of {FCI_PACKAGE_URL}, about 3.4 GB)")
            receipt = fetch_fci(coeffs)
            print(json.dumps(receipt["binary_sha256"], indent=2))
            return 0
        if args.install:
            if args.force or not installed():
                _under_pixi(raw)  # a complete install needs no toolchain to report itself
            receipt = install(force=args.force, jobs=args.jobs, fc=args.fc)
            print(f"crtm_build: installed in {default_root()}")
            print(json.dumps({k: receipt[k] for k in ("crtm_version", "library", "library_sha256")}, indent=2))
            return 0
        if not (args.source and args.out):
            parser.error("give --install, or --source and --out")
        receipt = build(Path(args.source), Path(args.out), fc=args.fc, jobs=args.jobs)
    except (CrtmBuildError, CoefficientError) as error:
        print(f"crtm_build: {error}", file=sys.stderr)
        return 2
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
