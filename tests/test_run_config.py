"""The run's full configuration is stored in the Icechunk store (woof/io/run_config.py).

Every config here is synthetic: a generic grid, no site, flight or campaign data.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from woof.io import run_config as rc

GRID = """[grid]
nx = 8
ny = 8
nz = 10
dx = 1000.0
dy = 1000.0
ztop = 10000.0
[dynamics]
dt = 2.0
[run]
run_seconds = 10
"""

SECRETS = ("hunter2", "AKIAABCDEFGHIJKLMNOP", "s3cr3t-value", "tok-123456789",
           "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijk")


def _config(tmp_path, extra=""):
    path = tmp_path / "run.toml"
    path.write_text(GRID + extra)
    return path


# --------------------------------------------------------------------------
# redaction


def test_redact_by_key_pattern_at_any_depth():
    value = {"api_key": "x", "nested": {"password": "x", "ok": "fine", "list": [{"secret_token": "x"}]},
             "credentials": {"anything": "x"}, "keys": 3, "keyword": "kept", "author": "kept",
             "aws_key": "x", "access_key_id": "x", "authorization": "x", "empty_token": ""}
    out = rc.redact(value)
    assert out["api_key"] == out["aws_key"] == out["access_key_id"] == out["authorization"] == rc.REDACTED
    assert out["nested"]["password"] == rc.REDACTED
    assert out["nested"]["list"][0]["secret_token"] == rc.REDACTED
    assert out["credentials"] == rc.REDACTED
    assert out["nested"]["ok"] == "fine"
    assert (out["keys"], out["keyword"], out["author"]) == (3, "kept", "kept")
    assert out["empty_token"] == ""


def test_redact_by_value_pattern():
    text = (f"s3://user:{SECRETS[0]}@bucket/prefix {SECRETS[1]} Bearer {SECRETS[3]} {SECRETS[4]} "
            "ghp_abcdefghijklmnopqrstuvwxyz0123")
    out = rc.redact(text)
    for secret in (SECRETS[0], SECRETS[1], SECRETS[3], SECRETS[4], "ghp_abcdef"):
        assert secret not in out
    assert "bucket/prefix" in out and "s3://" in out


def test_redact_text_lines_tables_and_namelists():
    text = ("[output]\nicechunk_store = \"s3://user:hunter2@bucket/p\"\n"
            "api_key = \"s3cr3t-value\"  # comment\n"
            "[aws.credentials]\nplain = \"s3cr3t-value\"\n"
            "[after]\nname = 'kept'\n"
            "&physics\n  my_password = 'hunter2'\n  mp_physics = 8\n/\n")
    out = rc.redact_text(text)
    assert "hunter2" not in out and "s3cr3t-value" not in out
    assert 'name = \'kept\'' in out and "mp_physics = 8" in out
    assert "# comment" in out


def test_redact_urls_inline_tables_multiline_and_nonfinite():
    out = rc.redact({"u": "https://h/x?X-Amz-Signature=abcdef123456&X-Amz-Credential=zzz&keep=1",
                     "opts": "secret_access_key=s3cr3t-value,region=eu", "inf": float("inf"),
                     "nan": float("nan")})
    assert "abcdef123456" not in out["u"] and "keep=1" in out["u"]
    assert "s3cr3t-value" not in out["opts"] and "region=eu" in out["opts"]
    assert out["inf"] == "inf" and out["nan"] == "nan"
    json.dumps(out, allow_nan=False)
    text = ('creds = { password = "s3cr3t-value", user = "u" }\n# token = hunter2\n'
            'api_token = [\n  "s3cr3t-value",\n  "hunter2",\n]\nafter = 1\n'
            'password = """\ns3cr3t-value\nhunter2\n"""\nlast = 2\n')
    redacted = rc.redact_text(text)
    assert "s3cr3t-value" not in redacted and "hunter2" not in redacted
    assert "after = 1" in redacted and "last = 2" in redacted and 'user = "u"' in redacted


def test_a_failing_collection_never_stops_the_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "collect", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    rc.activate(None)
    assert rc.for_scope(Namespace(command="run"), engine="woof") is None


def test_activating_a_document_without_a_digest_completes_it():
    rc.activate({"schema": rc.SCHEMA, "x": 1})
    try:
        assert rc.active()["digest"] and rc.pointer(rc.active())
    finally:
        rc.activate(None)
    assert rc.pointer({"x": 1}) == ""


def test_redact_argv_and_env():
    argv = ["run", "--api-key", "s3cr3t-value", "--token=hunter2", "--output-format", "icechunk"]
    out = rc.redact_argv(argv)
    assert "s3cr3t-value" not in " ".join(out) and "hunter2" not in " ".join(out)
    assert out[0] == "run" and out[-2:] == ["--output-format", "icechunk"]
    env = rc.opt_ins({"WOOF_TEMPO_GLIBC_TABLES": "/tables", "WOOF_MAC_NATIVE_LIBM": "1",
                      "WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY": "s3cr3t-value",
                      "WOOF_ICECHUNK_AWS_SESSION_TOKEN": "tok-123456789",
                      "AWS_SECRET_ACCESS_KEY": "s3cr3t-value", "HOME": "/home/x"})
    assert env["WOOF_TEMPO_GLIBC_TABLES"] == "/tables" and env["WOOF_MAC_NATIVE_LIBM"] == "1"
    assert env["WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY"] == rc.REDACTED
    assert env["WOOF_ICECHUNK_AWS_SESSION_TOKEN"] == rc.REDACTED
    assert "AWS_SECRET_ACCESS_KEY" not in env and "HOME" not in env


# --------------------------------------------------------------------------
# the document


def test_document_is_complete_and_secret_free(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_TEMPO_GLIBC_TABLES", "/tables")
    monkeypatch.setenv("WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY", SECRETS[2])
    path = _config(tmp_path, f'[output]\nicechunk_store = "s3://u:{SECRETS[0]}@bucket/p"\n')
    args = Namespace(command="run", config=path, api_key=SECRETS[2], outdir=tmp_path / "o", steps=4)
    document = rc.collect(args, engine="woof", argv=["run", "--api-key", SECRETS[2]])
    assert document["schema"] == rc.SCHEMA
    for key in ("woof", "backend", "numerics", "opt_ins", "arguments", "argv", "config", "digest"):
        assert key in document, key
    assert document["woof"]["version"] and "git_commit" in document["woof"]
    assert "requested" in document["backend"]
    assert document["numerics"]["physics_mode"] in ("correct", "exact")
    assert document["opt_ins"]["WOOF_TEMPO_GLIBC_TABLES"] == "/tables"
    assert document["config"]["text"].startswith("[grid]")
    assert document["config"]["tables"]["grid"]["nx"] == 8
    assert document["arguments"]["steps"] == 4
    blob = json.dumps(document)
    for secret in SECRETS[:3]:
        assert secret not in blob
    json.loads(blob)  # JSON-serialisable


def test_digest_ignores_volatile_fields_and_sees_config_changes(tmp_path):
    args = Namespace(command="run", config=_config(tmp_path))
    first = rc.collect(args, argv=[])
    second = rc.collect(args, argv=[])
    second["written_utc"] = "1999-01-01T00:00:00Z"
    second["process"] = {"pid": 1}
    assert rc.digest(first) == rc.digest(second) == first["digest"]
    args.config = _config(tmp_path, "[fire]\n")
    assert rc.collect(args, argv=[])["digest"] != first["digest"]


def test_resolved_run_config_round_trips(tmp_path):
    from woof.config import load_config
    path = _config(tmp_path)
    document = rc.collect(Namespace(command="run", config=path, outdir=Path("out")), argv=[])
    assert document["config"]["kind"] == "run_config"
    stored = json.loads(json.dumps(document))  # as read back from the store
    reloaded = rc.reload(stored)
    assert reloaded["run_config"] == load_config(path)
    assert reloaded["arguments"].command == "run"
    assert Path(reloaded["arguments"].outdir) == Path("out")
    # the stored text is the user's config: it parses to the stored tables
    import tomllib
    assert tomllib.loads(stored["config"]["text"]) == stored["config"]["tables"]


def test_resolved_experiment_round_trips():
    from woof.experiment import load_experiment
    path = Path(__file__).resolve().parents[1] / "examples" / "simulated_radar_bands.toml"
    document = rc.collect(Namespace(command="go", config=path), argv=[])
    assert document["config"]["kind"] == "experiment"
    stored = json.loads(json.dumps(document))
    reloaded = rc.reload(stored)["experiment"]
    expected = rc.redact(dataclasses.asdict(load_experiment(path)))
    assert rc.redact(dataclasses.asdict(reloaded)) == expected
    assert expected == stored["config"]["resolved"]


def test_member_record_from_the_ensemble_manifest(tmp_path):
    from woof.ensemble.manifest import ENSEMBLE_MANIFEST_NAME, member_directory_name
    manifest = {"n_members": 2, "base_seed": 7, "perturbation": "synthetic",
                "ensemble_config": {"perturbation_options": {"amplitude": 0.5}},
                "members": [{"index": i, "member_dir": member_directory_name(i), "seed": 100 + i,
                             "seed_hex": f"{100 + i:016x}", "perturbation": {"applied": i}}
                            for i in range(2)]}
    (tmp_path / ENSEMBLE_MANIFEST_NAME).write_text(json.dumps(manifest))
    history = tmp_path / "member_001" / "wrfout" / "wrfout_d01_x"
    record = rc.member_record(history, tmp_path)
    assert record["index"] == 1 and record["seed"] == 101 and record["perturbation"] == {"applied": 1}
    assert record["ensemble"]["base_seed"] == 7
    base = rc.collect(Namespace(command="ensemble", config=_config(tmp_path)), argv=[])
    member = rc.with_member(base, record)
    assert member["member"]["seed"] == 101 and member["digest"] != base["digest"]
    other = rc.with_member(base, rc.member_record(tmp_path / "member_000" / "w", tmp_path))
    assert other["digest"] != member["digest"]
    assert rc.member_record(tmp_path / "plain" / "w", tmp_path) is None


def test_merged_attrs_records_history_never_overwrites():
    a = {"schema": rc.SCHEMA, "digest": "a" * 64, "x": 1}
    b = {"schema": rc.SCHEMA, "digest": "b" * 64, "x": 2}
    first = rc.merged_attrs({}, a)
    assert first[rc.ATTR] == a and rc.ATTR_HISTORY not in first
    assert rc.merged_attrs(first, a) == {}  # same configuration: nothing changes
    second = rc.merged_attrs(first, b)
    assert second[rc.ATTR] == b and second[rc.ATTR_HISTORY] == [a]
    third = rc.merged_attrs({**first, **second}, a)
    assert third[rc.ATTR_HISTORY] == [a, b] and third[rc.ATTR] == a
    assert rc.pointer(a) == f" [{rc.ATTR} sha256:{'a' * 12}]" and rc.pointer(None) == ""


# --------------------------------------------------------------------------
# the Python writers: metadata only, arrays word-identical


def _store_snapshot(url, group):
    from tests.test_icechunk_live_export import _open_group, _snapshot
    return _snapshot(_open_group(url, group))


def _gridded(tmp_path, name, document):
    pytest.importorskip("icechunk")
    pytest.importorskip("netCDF4")
    from woof.energy import icechunk_store as st
    from tests.test_icechunk_live_export import _file_url, publish
    run = tmp_path / f"run-{name}"
    files = [publish(run, 1, i) for i in range(3)]
    url = _file_url(tmp_path / name)
    rc.activate(document)
    try:
        st.write_gridded_segment(url, files[:2], group="d01", axis=st.TimeAxis(
            np.datetime64("2025-01-01T00:00"), np.datetime64("2025-01-01T00:30"), 900))
    finally:
        rc.activate(None)
    return url, files


def _root_attrs(url):
    import zarr
    from woof.energy import icechunk_store as st
    repo = st.open_repository(url, create=False)
    return dict(zarr.open_group(repo.readonly_session("main").store, mode="r").attrs), repo


def test_python_writer_stamps_root_attrs_and_message_without_touching_data(tmp_path):
    document = rc.collect(Namespace(command="run", config=_config(tmp_path)), argv=[])
    plain, _ = _gridded(tmp_path, "plain", None)
    stamped, files = _gridded(tmp_path, "stamped", document)
    attrs, repo = _root_attrs(stamped)
    assert attrs[rc.ATTR]["digest"] == document["digest"] == attrs[rc.ATTR_DIGEST]
    assert attrs[rc.ATTR_SCHEMA] == rc.SCHEMA and rc.ATTR_HISTORY not in attrs
    assert rc.read(stamped)["config"]["config"]["text"] == document["config"]["text"]
    messages = [c.message for c in repo.ancestry(branch="main")]
    assert any(m.endswith(rc.pointer(document)) for m in messages[:1])
    assert rc.read(plain) is None
    assert not _root_attrs(plain)[0].get(rc.ATTR)
    # word-identical arrays, dtypes, dims and attrs
    a, b = _store_snapshot(plain, "d01"), _store_snapshot(stamped, "d01")
    assert set(a) == set(b)
    for name in a:
        if name == "attrs":
            assert a[name] == b[name]
            continue
        if name == "frame_published_unix_ms":
            continue  # the writer's wall clock, not model data
        assert (a[name][1:] == b[name][1:]) and a[name][0].tobytes() == b[name][0].tobytes(), name

    # a second write under the same configuration adds no history; a different one records it
    from woof.energy import icechunk_store as st
    rc.activate(document)
    try:
        st.write_gridded_segment(stamped, files[:3], group="d01")
    finally:
        rc.activate(None)
    attrs, _ = _root_attrs(stamped)
    assert rc.ATTR_HISTORY not in attrs
    changed = rc.collect(Namespace(command="run", config=_config(tmp_path, "[fire]\n")), argv=[])
    from tests.test_icechunk_live_export import publish
    extra = publish(tmp_path / "run-extra", 1, 3)
    rc.activate(changed)
    try:
        st.write_gridded_segment(stamped, [extra], group="d01", extend_axis=True)
    finally:
        rc.activate(None)
    attrs, _ = _root_attrs(stamped)
    assert attrs[rc.ATTR]["digest"] == changed["digest"]
    assert [h["digest"] for h in attrs[rc.ATTR_HISTORY]] == [document["digest"]]


def test_site_store_writers_stamp_too(tmp_path):
    ic = pytest.importorskip("icechunk")
    assert ic
    from woof.energy import icechunk_store as st
    import inspect
    # the writers all commit through commit_with_retry, which stamps the active document
    source = inspect.getsource(st.commit_with_retry)
    assert "run_config.stamp_session" in source and "run_config.pointer" in source
    for writer in (st.init_site_store, st.write_site_region, st.write_gridded_segment):
        assert "commit_with_retry" in inspect.getsource(writer)


def test_cli_prints_the_stored_config(tmp_path, capsys):
    document = rc.collect(Namespace(command="run", config=_config(tmp_path)), argv=[])
    url, _ = _gridded(tmp_path, "cli", document)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    rc.register_cli(sub)
    args = parser.parse_args(["icechunk", "config", url])
    assert args.func(args) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["digest"] == document["digest"] and shown["config"]["config"]["name"] == "run.toml"
    assert "history" not in shown
    args = parser.parse_args(["icechunk", "config", url, "--text"])
    args.func(args)
    assert capsys.readouterr().out == document["config"]["text"]
    args = parser.parse_args(["icechunk", "config", url, "--digest"])
    args.func(args)
    assert capsys.readouterr().out.strip() == document["digest"]
    # a store written before configs were stored
    plain, _ = _gridded(tmp_path, "old", None)
    args = parser.parse_args(["icechunk", "config", plain])
    assert args.func(args) == 1
    assert "no woof_run_config" in capsys.readouterr().err


def test_woof_cli_registers_icechunk_config():
    from woof.cli import build_parser
    args = build_parser().parse_args(["icechunk", "config", "somewhere"])
    assert args.store == "somewhere" and callable(args.func)


# --------------------------------------------------------------------------
# the history writer (tools/rw_icechunk)


def _writer():
    from woof import output_formats as formats
    pytest.importorskip("icechunk")
    pytest.importorskip("netCDF4")
    row, = formats.selected("icechunk")
    binary = formats.find_binary(row)
    if binary is None:
        pytest.skip("build rw_icechunk or install a platform wheel")
    ok, detail = __import__("woof.bridges", fromlist=["x"]).bridge_abi_matches(row["writer"], binary)
    if not ok:
        pytest.skip(f"rw_icechunk predates run-config: {detail}")
    return formats, row, binary


def _invoke(formats, row, binary, tmp_path, store, inputs, document, mode="append"):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(formats.writer_request(row, mode, str(store), inputs, document)))
    return subprocess.run([str(binary), "--request", str(path)], capture_output=True, text=True)


def test_history_writer_records_the_config_and_keeps_data_identical(tmp_path):
    formats, row, binary = _writer()
    import icechunk
    import xarray as xr
    from tests.test_output_formats import write_history
    files = [tmp_path / f"frame-{i}.nc" for i in range(3)]
    for i, path in enumerate(files):
        write_history(path, i)
    one = rc.collect(Namespace(command="go", config=_config(tmp_path)), argv=[])
    two = rc.collect(Namespace(command="go", config=_config(tmp_path, "[fire]\n")), argv=[])
    plain, stamped = tmp_path / "plain", tmp_path / "stamped"
    for inputs, document in (([files[0]], one), ([files[1]], one), ([files[2]], two)):
        for store, doc in ((plain, None), (stamped, document)):
            done = _invoke(formats, row, binary, tmp_path, store, inputs, doc)
            assert done.returncode == 0, done.stderr

    def open_store(path):
        return icechunk.Repository.open(icechunk.local_filesystem_storage(str(path)))

    repo = open_store(stamped)
    attrs = dict(xr.open_zarr(repo.readonly_session("main").store, consolidated=False).attrs)
    assert attrs[rc.ATTR_DIGEST] == two["digest"] == attrs[rc.ATTR]["digest"]
    assert attrs[rc.ATTR_SCHEMA] == rc.SCHEMA
    # the first configuration was replaced by the second only through the history
    assert [h["digest"] for h in attrs[rc.ATTR_HISTORY]] == [one["digest"]]
    assert attrs[rc.ATTR]["config"]["text"].endswith("[fire]\n")
    messages = [c.message for c in repo.ancestry(branch="main")]
    assert messages[0].endswith(rc.pointer(two)) and messages[1].endswith(rc.pointer(one))
    assert all(rc.ATTR not in m for m in [c.message for c in open_store(plain).ancestry(branch="main")])
    assert rc.read(str(stamped))["config"]["digest"] == two["digest"]
    assert rc.read(str(plain)) is None
    # finalize (no config in the request) keeps the stored one
    done = _invoke(formats, row, binary, tmp_path, stamped, [], None, "finalize")
    assert done.returncode == 0, done.stderr
    assert rc.read(str(stamped))["digest"] == two["digest"]
    # the arrays are word-identical to the store written without a config
    with xr.open_zarr(open_store(plain).readonly_session("main").store, consolidated=False,
                      mask_and_scale=False) as a, \
            xr.open_zarr(open_store(stamped).readonly_session("main").store, consolidated=False,
                         mask_and_scale=False) as b:
        assert set(a.variables) == set(b.variables)
        for name in a.variables:
            assert a[name].dtype == b[name].dtype and a[name].dims == b[name].dims
            assert a[name].values.tobytes() == b[name].values.tobytes(), name
            assert a[name].attrs == b[name].attrs
        native = {k: v for k, v in a.attrs.items()}
        assert {k: v for k, v in b.attrs.items() if not k.startswith("woof_run_config")} == native


def test_history_scope_sends_the_member_document(tmp_path, monkeypatch):
    from woof import output_formats as formats
    from woof.ensemble.manifest import ENSEMBLE_MANIFEST_NAME
    monkeypatch.setattr(formats, "require_binary", lambda _: Path("/unused"))
    row, = formats.selected("icechunk")
    (tmp_path / ENSEMBLE_MANIFEST_NAME).write_text(json.dumps(
        {"members": [{"index": 0, "seed": 5, "seed_hex": f"{5:016x}", "perturbation": {"applied": 1}}]}))
    base = rc.collect(Namespace(command="ensemble", config=_config(tmp_path)), argv=[])
    scope = formats.HistoryOutputs(tmp_path, [row], run_config=base)
    member = scope._config_for([tmp_path / "member_000" / "wrfout" / "wrfout_d01_x"])
    assert member["member"]["seed"] == 5 and member["digest"] != base["digest"]
    assert scope._config_for([]) is None  # finalize: the store keeps its own
    assert formats.HistoryOutputs(tmp_path, [row])._config_for([Path("x")]) is None
