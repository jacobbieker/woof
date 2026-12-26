"""The run's full configuration, stored in the Icechunk store it wrote.

A store written by a run carries, in its root group attributes, everything
needed to run it again from the store alone:

``woof_run_config``
    The latest document (:data:`SCHEMA`): the user's own config text, the
    fully resolved configuration (every default filled in), the woof
    version and git commit, the backend, the numerics / physics mode, the
    active ``WOOF_*`` opt-ins (``WOOF_TEMPO_GLIBC_TABLES``,
    ``WOOF_MAC_NATIVE_LIBM``, the LGPL ones, ...), and for an ensemble
    member its seed and perturbation record.
``woof_run_config_schema`` / ``woof_run_config_digest``
    The document's schema and its SHA-256 (:func:`digest`); the history
    writer's commit message carries ``[woof_run_config sha256:<12 hex>]``.
``woof_run_config_history``
    The documents this store held before, oldest first.  A restart or an
    append under a *different* configuration never overwrites the stored
    one: the replaced document moves here.  An identical configuration
    (same digest) changes nothing, so a plain restart adds no history.

Nothing secret is written: keys that look like credentials (token, secret,
password, key, ...) and values that look like them (URL user-info, AWS key
ids, bearer tokens) are replaced by :data:`REDACTED` in the resolved
configuration, the config text, the command line and the environment
(:func:`redact`).  Paths and site names the user's config carries are kept:
the store is the user's own.

Only metadata is written: arrays, chunks and values are untouched.

Readers: :func:`read` (a store or an open group's attributes) and
``woof icechunk config <store>``.  :func:`reload` turns a stored document
back into the objects a run builds (the argument namespace, the RunConfig).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import platform
import re
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, MutableMapping

SCHEMA = "woof.run-config/v1"
ATTR = "woof_run_config"
ATTR_SCHEMA = "woof_run_config_schema"
ATTR_DIGEST = "woof_run_config_digest"
ATTR_HISTORY = "woof_run_config_history"
ATTRS = (ATTR, ATTR_SCHEMA, ATTR_DIGEST, ATTR_HISTORY)
REDACTED = "<redacted>"

#: Fields that differ between two writes of the same run and are not
#: configuration: left out of the digest.
_VOLATILE = ("digest", "written_utc", "process")

_SECRET_WORDS = (r"token|secret|passw(?:or)?d|passwd|credential|api[_-]?key|"
                 r"access[_-]?key|private[_-]?key|session[_-]?key|signing|"
                 r"signature|bearer|cookie|auth(?:orization|entication)?(?![a-z])")
#: A key naming a secret: a secret word anywhere, or ``key`` as a whole word
#: (``key``, ``aws_key``, ``key_id``) but not ``keys``/``keyword``/``monkey``.
SECRET_KEY = re.compile(rf"(?i)(?:{_SECRET_WORDS})|(?:^|[^a-z0-9])key(?:$|[^a-z0-9])")
#: Values that are secrets whatever their key.
_SECRET_VALUES = (
    # ``name=value`` / ``name: value`` with a secret-looking name, anywhere in a string: presigned
    # URL queries, inline tables, comments, option strings.
    (re.compile(rf"(?i)(\b[\w.\-]*(?:{_SECRET_WORDS})[\w.\-]*\s*[=:]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s&;,\"'}}\]]+)"),
     r"\1" + REDACTED),
    (re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^/\s:@]+(?::[^/\s@]*)?@"), r"\1" + REDACTED + "@"),
    (re.compile(r"\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b"), REDACTED),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{8,}"), "Bearer " + REDACTED),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*"), REDACTED),
    (re.compile(r"\b(?:ghp|gho|ghs|github_pat|xox[abprs]|sk)[-_][A-Za-z0-9_\-]{16,}"), REDACTED),
)
#: ``key = value`` (TOML) and ``key = 'value'`` (namelist) lines whose key is secret.
_SECRET_LINE = re.compile(r"^(?P<head>\s*(?P<key>[^=#\n]+?)\s*=\s*)(?P<value>.*?)(?P<tail>\s*(?:#.*)?)$")
_ENV_PREFIXES = ("WOOF_", "GPUWM_")


class RunConfigConflict(ValueError):
    """Two documents for one store disagree where the writer refuses."""


# --------------------------------------------------------------------------
# redaction


def redact_text(text: str) -> str:
    """``text`` with secret-looking values replaced.  Line based, so it
    serves TOML, namelists and command lines alike."""

    lines = []
    secret_table = False
    closing: str | None = None  # the end of a multi-line secret value being skipped
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        if closing is not None:
            if closing in body:
                closing = None
            lines.append(REDACTED + ending)
            continue
        header = re.match(r"^\s*\[+\s*([^\]]*?)\s*\]+\s*(?:#.*)?$", body)
        if header:
            # every key of a [credentials]-style table is secret
            secret_table = bool(SECRET_KEY.search(header.group(1)))
        else:
            match = _SECRET_LINE.match(body)
            if match and (secret_table or SECRET_KEY.search(match.group("key"))) \
                    and match.group("value").strip():
                value = match.group("value").strip()
                body = f'{match.group("head")}"{REDACTED}"{match.group("tail")}'
                for opener in ('"""', "'''"):
                    if value.startswith(opener) and value.count(opener) == 1:
                        closing = opener
                if value.startswith("[") and value.count("[") > value.count("]"):
                    closing = "]"
        for pattern, replacement in _SECRET_VALUES:
            body = pattern.sub(replacement, body)
        lines.append(body + ending)
    return "".join(lines)


def redact(value: Any, key: str | None = None) -> Any:
    """``value`` as JSON-serialisable data with every secret replaced.

    A mapping entry whose *key* names a secret loses its whole value (a
    nested table included); every string is also scrubbed for values that
    look like credentials."""

    if key is not None and SECRET_KEY.search(str(key)) and value not in (None, "", False):
        return REDACTED
    if isinstance(value, Mapping):
        return {str(k): redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return [redact(v) for v in items]
    if isinstance(value, str):
        for pattern, replacement in _SECRET_VALUES:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)  # JSON has no NaN/Infinity, and the Rust writer's parser refuses them
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, Path):
        return redact(str(value))
    if isinstance(value, datetime):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return redact(dataclasses.asdict(value))
    if hasattr(value, "item") and getattr(value, "shape", None) == ():
        return redact(value.item())
    if hasattr(value, "tolist"):
        return redact(value.tolist())
    if callable(value):
        return None
    return redact(str(value))


def redact_argv(argv) -> list[str]:
    """A command line without secret values: ``--api-key X`` and
    ``--api-key=X`` lose X."""

    out: list[str] = []
    hide = False
    for word in map(str, argv):
        if hide:
            out.append(REDACTED)
            hide = False
            continue
        if word.startswith("-") and "=" in word:
            flag, _, rest = word.partition("=")
            out.append(f"{flag}={REDACTED}" if SECRET_KEY.search(flag) and rest else redact_text(word))
            continue
        if word.startswith("-") and SECRET_KEY.search(word):
            out.append(word)
            hide = True
            continue
        out.append(redact_text(word))
    return out


# --------------------------------------------------------------------------
# the document


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=True, default=str)


def digest(document: Mapping[str, Any]) -> str:
    """SHA-256 of the document's canonical JSON without its volatile
    fields (:data:`_VOLATILE`): two writes of one configuration agree."""

    body = {k: v for k, v in document.items() if k not in _VOLATILE}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def pointer(document: Mapping[str, Any] | None) -> str:
    """The suffix the Icechunk commit message carries."""
    if not document or not document.get("digest"):
        return ""
    return f" [{ATTR} sha256:{document['digest'][:12]}]"


def opt_ins(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Every ``WOOF_*`` / ``GPUWM_*`` variable set in the environment (the
    opt-ins: ``WOOF_TEMPO_GLIBC_TABLES``, ``WOOF_MAC_NATIVE_LIBM``, the
    LGPL ones, ...), credentials redacted."""

    environ = os.environ if environ is None else environ
    return {name: redact(value, name) for name, value in sorted(environ.items())
            if name.startswith(_ENV_PREFIXES)}


def _identity() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        from woof.supervisor import git_commit, installed_identity
        out.update(installed_identity())
        out["git_commit"] = git_commit()
    except Exception as error:  # a receipt must not stop a run
        out["unavailable"] = f"{type(error).__name__}: {error}"
    return out


def _backend() -> dict[str, Any]:
    out: dict[str, Any] = {"platform": platform.system(), "machine": platform.machine(),
                           "python": platform.python_version()}
    try:
        from woof import backend
        out["requested"] = backend.requested()
        active = getattr(backend, "_active", None)
        if active:
            out["active"] = active
    except Exception as error:
        out["requested_error"] = f"{type(error).__name__}: {error}"
    return out


def _numerics(engine: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        from woof import correct_mode
        out["physics_mode"] = correct_mode.PHYSICS_MODE_DEFAULT
        out["strict_exact"] = bool(correct_mode.STRICT)
        out["note"] = ("corrections: exact is word-exact WRF/MPAS; correct (default) "
                       "applies the registered corrections")
    except Exception as error:
        out["physics_mode_error"] = f"{type(error).__name__}: {error}"
    if "hex" in engine:
        try:
            from woof.hex import numerics
            out["kernel"] = numerics.receipt_block()
        except Exception as error:
            out["kernel_error"] = f"{type(error).__name__}: {error}"
    return out


def _resolve_config(path: Path, payload: bytes, engine: str) -> dict[str, Any]:
    """The loaders' own resolution of a TOML: ``kind`` plus the fully
    resolved dataclass (every default filled in).  Best effort: a config
    no loader accepts keeps its parsed tables and says why."""

    out: dict[str, Any] = {}
    try:
        out["tables"] = redact(tomllib.loads(payload.decode("utf-8")))
    except Exception as error:
        out["tables_error"] = f"{type(error).__name__}: {error}"
        return out
    tables = tomllib.loads(payload.decode("utf-8"))
    loaders = []
    if "experiment" in tables:
        loaders.append(("experiment", "woof.experiment", "load_experiment"))
    if "grid" in tables or "dynamics" in tables:
        loaders.insert(0, ("run_config", "woof.config", "load_config"))
    for kind, module, name in loaders:
        try:
            import importlib
            loaded = getattr(importlib.import_module(module), name)(path)
            out["kind"] = kind
            out["resolved"] = redact(dataclasses.asdict(loaded))
            out.pop("resolve_error", None)
            break
        except Exception as error:
            out["resolve_error"] = f"{kind}: {type(error).__name__}: {error}"
    return out


def _config_path(arguments) -> Path | None:
    for name in ("output_config", "config", "experiment_config"):
        value = getattr(arguments, name, None)
        if value:
            return Path(value)
    return None


def _config_bytes(path: Path) -> bytes | None:
    try:
        from woof.output_formats import _config_payload
        return _config_payload(path)
    except Exception:
        return path.read_bytes() if path.is_file() else None


def collect(arguments, *, engine: str = "woof", command: str | None = None,
            argv=None, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The run's document: ``arguments`` is the parsed namespace (every
    argparse default already filled in)."""

    values = vars(arguments) if not isinstance(arguments, Mapping) else dict(arguments)
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "engine": engine,
        "command": command or values.get("command"),
        "woof": _identity(),
        "backend": _backend(),
        "numerics": _numerics(engine),
        "opt_ins": opt_ins(environ),
        "arguments": redact({k: v for k, v in values.items() if k != "func"}),
        "argv": redact_argv(sys.argv[1:] if argv is None else argv),
    }
    path = _config_path(arguments if not isinstance(arguments, Mapping) else _Bag(values))
    if path is not None:
        payload = _config_bytes(path)
        if payload is not None:
            text = payload.decode("utf-8", "replace")
            document["config"] = {
                "name": path.name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "text": redact_text(text),
                **_resolve_config(path, payload, engine),
            }
    document["written_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    document["process"] = {"pid": os.getpid()}
    document["digest"] = digest(document)
    return document


class _Bag:
    def __init__(self, values):
        self.__dict__.update(values)


def with_member(document: Mapping[str, Any], member: Mapping[str, Any] | None) -> dict[str, Any]:
    """``document`` for one ensemble member's store: its seed and
    perturbation record (the differences from the shared configuration)."""

    if not member:
        return dict(document)
    out = {k: v for k, v in document.items() if k != "digest"}
    out["member"] = redact(member)
    out["digest"] = digest(out)
    return out


def member_record(path: Path, root: Path) -> dict[str, Any] | None:
    """The ensemble manifest's record of the member whose history ``path``
    is (its seed, perturbation provenance and options), or ``None``."""

    try:
        from woof.ensemble.manifest import ENSEMBLE_MANIFEST_NAME
    except Exception:
        return None
    match = next((p for p in reversed(path.parts) if re.fullmatch(r"member_\d+", p)), None)
    if match is None:
        return None
    index = int(match.split("_")[1])
    folder = path.parent
    while True:
        candidate = folder / ENSEMBLE_MANIFEST_NAME
        if candidate.is_file():
            try:
                manifest = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            record = next((m for m in manifest.get("members", ()) if m.get("index") == index), None)
            if record is None:
                return None
            keep = {k: record[k] for k in ("index", "member_dir", "seed", "seed_hex", "perturbation")
                    if k in record}
            keep["ensemble"] = {k: manifest.get(k) for k in
                                ("n_members", "base_seed", "seed_derivation", "perturbation",
                                 "ensemble_config") if k in manifest}
            return keep
        if folder == root or folder == folder.parent:
            return None
        folder = folder.parent


# --------------------------------------------------------------------------
# merging into a store's attributes


def merged_attrs(existing: Mapping[str, Any], document: Mapping[str, Any]) -> dict[str, Any]:
    """The root attributes to set so the store records ``document``;
    empty when it already does (same digest).  A differing stored document
    is appended to :data:`ATTR_HISTORY`, never overwritten.  The Rust
    history writer (tools/rw_icechunk) applies the same rule.  The digest
    covers the command line too, so a restart with other flags is recorded;
    one with the identical command line and config adds nothing."""

    if existing.get(ATTR_DIGEST) == document["digest"]:
        return {}
    history = list(existing.get(ATTR_HISTORY) or [])
    if existing.get(ATTR) is not None:
        history.append(existing[ATTR])
    out: dict[str, Any] = {ATTR: dict(document), ATTR_SCHEMA: document["schema"],
                           ATTR_DIGEST: document["digest"]}
    if history:
        out[ATTR_HISTORY] = history
    return out


def stamp_attrs(attrs: MutableMapping[str, Any], document: Mapping[str, Any]) -> bool:
    """Record ``document`` in a zarr group's ``attrs``; whether it changed."""

    updates = merged_attrs(dict(attrs), document)
    if updates:
        attrs.update(updates)
    return bool(updates)


# --------------------------------------------------------------------------
# the active document of this process (the Python writers)

_active: dict[str, Any] | None = None
_factory = None


def activate(document: Mapping[str, Any] | None) -> None:
    """Make every Icechunk commit this process makes through
    :func:`woof.energy.icechunk_store.commit_with_retry` (and the other
    Python writers) record ``document``."""

    global _active, _factory
    _active = None if document is None else dict(document)
    if _active is not None and not _active.get("digest"):
        _active["digest"] = digest(_active)
        _active.setdefault("schema", SCHEMA)
    _factory = None


def activate_lazy(factory) -> None:
    """As :func:`activate`, building the document (a config load) only
    when a store is first written: ``factory()`` returns it."""

    global _active, _factory
    _active = None
    _factory = factory


def activate_for(arguments, *, engine: str, command: str | None = None) -> dict[str, Any]:
    document = collect(arguments, engine=engine, command=command)
    activate(document)
    return document


def active() -> dict[str, Any] | None:
    global _active, _factory
    if _active is None and _factory is not None:
        factory, _factory = _factory, None
        try:
            _active = factory()
        except Exception as error:  # a receipt must not stop a run
            print(f"[run-config] not recorded in the store: {type(error).__name__}: {error}",
                  file=sys.stderr, flush=True)
    return _active


def stamp_session(session, document: Mapping[str, Any] | None = None) -> bool:
    """Write ``document`` (default: the active one) into the root group of
    an Icechunk writable session.  A failure is reported, never raised: the
    data commit must not be lost to its metadata."""

    document = document or _active
    if not document:
        return False
    try:
        import zarr
        root = zarr.open_group(session.store, mode="a")
        return stamp_attrs(root.attrs, document)
    except Exception as error:
        print(f"[run-config] not recorded in the store: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return False


def for_scope(arguments, *, engine: str) -> dict[str, Any] | None:
    """The document the history writer of a command scope sends, or ``None``
    when it cannot be built: a run is never stopped by its receipt."""

    try:
        return active() or collect(arguments, engine=engine)
    except Exception as error:
        print(f"[run-config] not recorded in the store: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return None


# --------------------------------------------------------------------------
# reading


def read(source) -> dict[str, Any] | None:
    """The stored configuration of a store: its path / URL, a readable
    session or repository, or an attribute mapping.  ``None`` when the
    store carries none (written before this existed).  The result is
    ``{"config": document, "history": [...], "digest": ..., "schema": ...}``."""

    if isinstance(source, Mapping):
        attrs = source
    else:
        attrs = _root_attrs(source)
    document = attrs.get(ATTR)
    if document is None:
        return None
    return {"config": document, "history": list(attrs.get(ATTR_HISTORY) or []),
            "digest": attrs.get(ATTR_DIGEST), "schema": attrs.get(ATTR_SCHEMA)}


def _root_attrs(source) -> Mapping[str, Any]:
    import zarr
    if hasattr(source, "readonly_session"):
        session = source.readonly_session("main")
    elif hasattr(source, "store"):
        session = source
    else:
        from woof.energy.icechunk_store import open_repository
        session = open_repository(source, create=False).readonly_session("main")
    return dict(zarr.open_group(session.store, mode="r").attrs)


def reload(document: Mapping[str, Any]) -> dict[str, Any]:
    """What a stored document reloads into: ``arguments`` (an
    :class:`argparse.Namespace`), and ``run_config`` / ``experiment`` as
    the loaders' own objects when the document carries a resolved config
    (``RunConfig`` rebuilt from its fields; the experiment re-read from the
    stored config text)."""

    import argparse
    out: dict[str, Any] = {"arguments": argparse.Namespace(**document.get("arguments", {}))}
    config = document.get("config") or {}
    resolved = config.get("resolved")
    if resolved is not None and config.get("kind") == "run_config":
        from woof.config import RunConfig
        out["run_config"] = RunConfig(**{
            f.name: (tuple(resolved[f.name]) if isinstance(resolved[f.name], list)
                     and _tuple_default(f) else resolved[f.name])
            for f in dataclasses.fields(RunConfig) if f.name in resolved and f.init})
    elif resolved is not None and config.get("kind") == "experiment":
        import tempfile
        from woof.experiment import load_experiment
        with tempfile.TemporaryDirectory(prefix="woof-run-config-") as folder:
            path = Path(folder) / (config.get("name") or "experiment.toml")
            path.write_text(config["text"], encoding="utf-8")
            out["experiment"] = load_experiment(path)
    return out


def _tuple_default(field: dataclasses.Field) -> bool:
    return isinstance(field.default, tuple) or "tuple" in str(field.type)


# --------------------------------------------------------------------------
# CLI


def register_cli(sub) -> None:
    """``woof icechunk config STORE``: print the configuration a store carries."""
    top = sub.add_parser("icechunk", help="inspect Icechunk stores woof wrote")
    top.set_defaults(func=lambda args: top.print_help() or 0)
    commands = top.add_subparsers(dest="icechunk_command")
    parser = commands.add_parser(
        "config", help="print the full resolved run configuration stored in a store",
        description=("Print the woof_run_config the store's root attributes carry: the user's "
                     "config text, the resolved configuration, the woof version and commit, "
                     "the backend, numerics mode and opt-ins.  Secrets were redacted when it "
                     "was written.  Exit 1 for a store written before configs were stored."))
    add_arguments(parser)
    parser.set_defaults(func=main)


def add_arguments(parser) -> None:
    parser.add_argument("store", help="an Icechunk store (local path or s3://bucket/prefix)")
    parser.add_argument("--history", action="store_true",
                        help="print the replaced documents (restarts under a different config) too")
    parser.add_argument("--text", action="store_true",
                        help="print only the user's config text (redacted)")
    parser.add_argument("--digest", action="store_true", help="print only the digest")


def main(args) -> int:
    stored = read(args.store)
    if stored is None:
        print(f"{args.store}: no {ATTR} in the root attributes (written before run configs were stored)",
              file=sys.stderr)
        return 1
    if args.digest:
        print(stored["digest"])
    elif args.text:
        print((stored["config"].get("config") or {}).get("text", ""), end="")
    else:
        shown = dict(stored if args.history else {k: v for k, v in stored.items() if k != "history"})
        print(json.dumps(shown, indent=2, sort_keys=True, default=str))
    return 0
