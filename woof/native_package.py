"""Where the prebuilt native programs of an installed ``woof`` are.

Through 3.0.19 the ``woof`` platform wheels carried them, in
``woof/libexec/bridges``.  From WOOF 1.2.12 they are the package
``recast_woof_native`` inside the distribution ``recast-woof-rda``, beside
WOOF-RDA (``woof_rda``).  ``woof`` pins it ``==`` and every ``pip install
recast-woof`` brings it; it asks for ``recast-woof`` of the same version in
turn, which pip and uv both resolve.

``recast-woof-rda`` has a wheel for each platform a build is published for and
one for every other system, which holds no program: that one keeps ``pip
install woof`` the same line everywhere, and the programs are then built
from source as before.

The directory is inside ``recast_woof_native`` and never inside ``woof``.  Two
distributions writing to one directory break on the first upgrade: pip
installs the new ``recast-woof-rda`` first and then removes the old ``woof``,
whose record names the same paths, and every program is gone.

metal-woof, the Apple-silicon build, is one wheel: it holds ``woof``, ``woof_rda``
and ``recast_woof_native`` itself, with the programs in one archive
(:mod:`woof.native_archive`).  pip cannot be told that it replaces
recast-woof and recast-woof-rda, and installs it over them, so an environment
that holds both families is refused (:func:`mixed_install`).

A package of another version is not read.  Its programs run and answer, and
the Python that calls them was written against other ones.
"""

from __future__ import annotations

import functools
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

#: Distribution and import name, spelled here for every reader in ``woof``.
NATIVE_DISTRIBUTION = "recast-woof-rda"
NATIVE_PACKAGE = "recast_woof_native"

#: The directory inside the package, and the record the staging tool writes.
NATIVE_SUBDIR = "bridges"
NATIVE_MANIFEST = "BUNDLE.json"

#: Where a source checkout stages the same directory before a wheel is built.
CHECKOUT_RELATIVE = (NATIVE_DISTRIBUTION, NATIVE_PACKAGE, NATIVE_SUBDIR)

_ROOT = Path(__file__).resolve().parent.parent

#: The packages that metal-woof and the recast-woof pair both install.
SHARED_PACKAGES = ("woof", "woof_rda", NATIVE_PACKAGE)


def own_install_lines(text: str | None) -> str | None:
    """``text`` with its ``pip install`` lines naming the distribution this woof came from.

    THE BREAKAGE: `woof doctor` told a Mac to `pip install --upgrade recast-woof`, which puts the NVIDIA build over
    metal-woof (:func:`mixed_install`).  The companions (recast-woof-data, recast-woof-rda) keep their names.
    """

    from woof import DISTRIBUTION_NAME, METAL_DISTRIBUTION_NAME

    if not text or DISTRIBUTION_NAME != METAL_DISTRIBUTION_NAME:
        return text
    return "\n".join(re.sub(r"(?<![\w/-])recast-woof(?![\w/-])", METAL_DISTRIBUTION_NAME, line)
                     if "pip install" in line and "pip uninstall" not in line
                     else re.sub(r"(?<![\w/-])recast-woof\[", METAL_DISTRIBUTION_NAME + "[", line)
                     for line in text.split("\n"))


def name_own_distribution_in_output() -> None:
    """Put what a command of a metal-woof install prints through :func:`own_install_lines`.

    Some sixty messages of upstream's modules name recast-woof.  Only ``write`` of the two text streams is replaced:
    bytes, ``isatty`` and the descriptors stay the stream's own.
    """

    from woof import DISTRIBUTION_NAME, METAL_DISTRIBUTION_NAME

    if DISTRIBUTION_NAME != METAL_DISTRIBUTION_NAME:
        return
    for stream in (sys.stdout, sys.stderr):
        plain = getattr(stream, "write", None)
        if plain is None or getattr(plain, "names_own", False):
            continue

        def write(text, plain=plain):
            if isinstance(text, str) and "recast-woof" in text:
                plain(own_install_lines(text))
                return len(text)
            return plain(text)

        write.names_own = True  # type: ignore[attr-defined]
        try:
            stream.write = write  # type: ignore[method-assign,union-attr]
        except AttributeError:
            pass


def carrier() -> str:
    """The distribution the programs of this ``woof`` come in: recast-woof-rda, or metal-woof itself."""

    from woof import DISTRIBUTION_NAME, METAL_DISTRIBUTION_NAME

    return (METAL_DISTRIBUTION_NAME if DISTRIBUTION_NAME == METAL_DISTRIBUTION_NAME
            else NATIVE_DISTRIBUTION)


def _claimants(root: Path) -> tuple[str, ...]:
    """The distributions whose own file lists put one of the shared packages in ``root``, when two claim the same one."""

    import importlib.metadata as metadata

    from woof import DISTRIBUTION_NAMES, installs_package

    names = (*DISTRIBUTION_NAMES[:2], NATIVE_DISTRIBUTION)
    installed_here = [(name, distribution) for name in names
                      for distribution in metadata.distributions(name=name)]
    mixed: set[str] = set()
    for package in SHARED_PACKAGES:
        entry = f"{package}/__init__.py"
        owners = {name for name, distribution in installed_here
                  if installs_package(distribution, (root / entry).resolve(), entry=entry)}
        if len(owners) > 1:
            mixed |= owners
    return tuple(name for name in names if name in mixed)


@functools.lru_cache(maxsize=1)
def mixed_install() -> str | None:
    """What is wrong when metal-woof and recast-woof(-rda) were installed over each other, and the lines that repair it.

    The files of both lie in the same directories, from whichever pip wrote
    last, and uninstalling one takes the other's away.
    """

    import platform

    owners = _claimants(_ROOT)
    if not owners:
        return None
    from woof import METAL_DISTRIBUTION_NAME

    keep = (METAL_DISTRIBUTION_NAME
            if sys.platform == "darwin" and platform.machine() == "arm64"
            else "recast-woof")
    return (f"{' and '.join(owners)} are installed over each other in {_ROOT}, and their files are mixed.\n"
            "# Remove both, then install one:\n"
            f"  pip uninstall --yes metal-woof recast-woof {NATIVE_DISTRIBUTION}\n"
            f"  pip install {keep}")


@dataclass(frozen=True)
class NativePackage:
    """The installed package as this ``woof`` sees it.

    ``directory`` is the directory its programs are read from.  With a
    ``problem`` it names a path that does not exist, so a ladder that lists
    what it searched says which version it wanted.
    """

    directory: Path
    required: str | None
    found: str | None
    problem: str | None
    #: The line that helps when it is not pip's (woof.native_archive: a folder that cannot be written).
    remedy: str | None = None


@functools.lru_cache(maxsize=None)
def _is_checkout(root: Path) -> bool:
    from woof.data_assets import _is_checkout_root

    return _is_checkout_root(root)


def checkout_bridge_dir(root: Path | None = None) -> Path:
    """The staging directory of a source checkout, whether it exists or not."""

    return (root or _ROOT).joinpath(*CHECKOUT_RELATIVE)


def _located() -> Path | None:
    """The installed package's directory, or None.

    A directory pip left behind with nothing but a ``__pycache__`` is found
    as a namespace, which has no origin, and is not the package.
    """

    import importlib.util

    try:
        spec = importlib.util.find_spec(NATIVE_PACKAGE)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).resolve().parent


@functools.lru_cache(maxsize=1)
def installed() -> NativePackage:
    """The installed ``recast-woof-rda``, held to the version ``woof`` pins.

    metal-woof's programs travel as one archive, unpacked here on first use (:mod:`woof.native_archive`).
    """

    from woof import native_archive
    from woof.data_assets import (_UNKNOWN_VERSION, _public_version,
                                   _required_version)

    name = carrier()
    required = _required_version(NATIVE_DISTRIBUTION)
    site = _ROOT
    absent = site / f"{NATIVE_PACKAGE}-{required}" / NATIVE_SUBDIR
    if required == _UNKNOWN_VERSION:
        return NativePackage(
            checkout_bridge_dir(), None, None,
            "this woof is a source tree nobody installed, so no "
            f"{NATIVE_DISTRIBUTION} version belongs to it")
    if mixed_install() is not None:
        return NativePackage(absent, required, None, mixed_install())
    package = _located()
    if package is None:
        return NativePackage(absent, required, None,
                             f"{name} is not installed" if name == NATIVE_DISTRIBUTION
                             else f"{NATIVE_PACKAGE} is missing from the installed {name}")
    try:
        found = (package / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        found = ""
    if not found:
        return NativePackage(absent, required, None,
                             f"{package} does not say which version it is")
    if _public_version(found) != required:
        return NativePackage(absent, required, found,
                             f"{name} {found} is installed" if name == NATIVE_DISTRIBUTION
                             else f"the programs in it are of version {found}")
    directory = package / NATIVE_SUBDIR
    archive = package / native_archive.ARCHIVE_NAME
    if archive.is_file():
        try:
            directory = native_archive.unpacked(archive)
        except native_archive.UnpackError as error:
            # this version again: --no-deps keeps the companions, which fit no other
            return NativePackage(absent, required, found, str(error),
                                 error.remedy or f"pip install --force-reinstall --no-deps {name}=={required}")
    if not (directory / NATIVE_MANIFEST).is_file():
        return NativePackage(
            directory, required, found,
            f"the installed {name} {found} is the one for "
            "systems without prebuilt programs")
    return NativePackage(directory, required, found, None)


def bridge_dir() -> Path:
    """The directory the prebuilt programs of this ``woof`` are read from.

    A checkout that staged its own build reads that; everything else reads
    the installed package.
    """

    staged = checkout_bridge_dir()
    if (staged / NATIVE_MANIFEST).is_file() and _is_checkout(_ROOT):
        return staged
    return installed().directory


def install_command(*, reinstall: bool = False) -> str:
    """The one line that puts the programs in place: pip's, unless the package is right and its folder is not."""

    if installed().remedy is not None:
        return installed().remedy  # type: ignore[return-value]
    name = carrier()
    required = installed().required
    pin = "" if required is None else f"=={required}"
    # metal-woof is the package that is running, so pip changes nothing unless it is told to install it again
    again = "--force-reinstall --no-deps " if reinstall or name != NATIVE_DISTRIBUTION else ""
    return f"pip install {again}{name}{pin}"


def put_back(subject: str) -> str:
    """The lines that bring back ``subject``, which only the wheel carries: a comment, then the command."""

    if mixed_install() is not None:
        return f"# {mixed_install()}"
    cause = installed().problem or f"{carrier()} itself carries {subject}; this installs it again"
    return f"# {cause}:\n  {install_command(reinstall=True)}"


def _pip_has_programs_for_this_system() -> bool:
    """Whether pip takes a wheel that holds programs here.

    The Linux one asks for glibc 2.28.  On an older one, or on musl, pip
    keeps taking the wheel without programs, and installing it again brings
    the reader back to the same refusal.
    """

    if sys.platform == "darwin":
        return carrier() != NATIVE_DISTRIBUTION
    if not sys.platform.startswith("linux"):
        return True
    try:
        name, version = (os.confstr("CS_GNU_LIBC_VERSION") or "").split()
        major, minor = (int(part) for part in version.split(".")[:2])
    except (AttributeError, OSError, ValueError):
        return False
    return name == "glibc" and (major, minor) >= (2, 28)


def _answer(filename: str | None,
            artifact: str | None) -> tuple[str, bool] | None:
    """What is wrong with the package and whether pip must reinstall it.

    None where the package is not the answer: in a source tree, on a system
    pip has no programs for, for a program the package leaves to the first
    run that asks for it, and for one that is in its place.
    """

    from woof import bridge_assets

    platform = (bridge_assets.host_platform() if carrier() == NATIVE_DISTRIBUTION
                else bridge_assets.wheel_host_platform())
    if platform is None:
        return None
    carried = {row.name: bridge_assets.artifact_filename(row, platform)
               for row in bridge_assets.wheel_artifacts()}
    if artifact is not None and artifact not in carried:
        return None
    if filename is None:
        filename = carried[artifact]
    elif filename not in carried.values():
        return None
    state = installed()
    if (state.required is None or _is_checkout(_ROOT)
            or not _pip_has_programs_for_this_system()):
        return None
    if state.problem is None:
        if (state.directory / filename).is_file():
            return None
        return (f"{carrier()} {state.found} is installed and "
                f"{filename} is missing from it"), True
    return state.problem, (state.found is not None
                           and state.directory.parent.is_dir())


def remedy(filename: str, artifact: str | None = None) -> str | None:
    """Why ``filename`` is missing and the line that brings it, or None."""

    from woof import __version__

    if mixed_install() is not None:
        return f"# {mixed_install()}"
    answer = _answer(filename, artifact)
    if answer is None:
        return None
    cause, reinstall = answer
    state = installed()
    if state.problem is None:
        head = f"# {cause}.  This puts it back:"
    else:
        outcome = ("This line installs the one for\n# this system"
                   if reinstall else "This line fixes it")
        head = (f"# woof {__version__} reads its native programs from "
                f"{carrier()} {state.required},\n"
                f"# and {cause}.  {outcome}:")
    return f"{head}\n  {install_command(reinstall=reinstall)}"


def stage_command(artifact: str) -> str:
    """The one command that brings ``artifact`` to this install.

    The pip line when the package is missing, of another version or short of
    the file, and ``woof fetch-bridges`` when the package is not the answer.
    Breakage it prevents: a refusal that says ``woof fetch-bridges`` to a
    reader whose ``recast-woof-rda`` is of another version, which repairs this
    run and leaves the install as it was.
    """

    answer = _answer(None, artifact)
    if answer is None:
        return "woof fetch-bridges"
    return install_command(reinstall=answer[1])


def stage_cause(artifact: str) -> str:
    """Why ``artifact`` is missing, as a sentence, or ``""``."""

    from woof import __version__

    answer = _answer(None, artifact)
    if answer is None:
        return ""
    return (f"woof {__version__} reads its native programs from "
            f"{carrier()} {installed().required}, and {answer[0]}.")


__all__ = ["SHARED_PACKAGES", "carrier", "mixed_install", "CHECKOUT_RELATIVE", "NATIVE_DISTRIBUTION", "NATIVE_MANIFEST",
           "NATIVE_PACKAGE", "NATIVE_SUBDIR", "NativePackage", "bridge_dir",
           "checkout_bridge_dir", "install_command", "installed", "put_back", "remedy",
           "stage_cause", "stage_command"]
