"""The table files `woof fetch-tables --schemes fast-sbm` makes hold what WRF's own initialiser computes."""
import hashlib
import json

import _fetched_sets
import numpy as np
import pytest

from tools.fast_sbm_host import host as H, replay as RP
from woof.core import fast_sbm_tables as T


@_fetched_sets.needs_fast_sbm
@pytest.mark.skipif(not H.GLIBC_LIBM, reason=H.NOT_GLIBC_REASON)
@pytest.mark.parametrize("precision,build", (("float32", "o32"), ("float64", "o64")))
def test_the_files_match_the_kernels_own_initialiser(precision, build):
    h = RP.host_for(build, H.flags_corrected())
    with np.load(T.table_folder() / T.OUTPUTS[precision]) as data:
        for name, a in {**dict(zip(H.TABLE_ORDER, h._tables)), **h.derived()}.items():
            assert np.array_equal(data[name], a), name


@_fetched_sets.needs_fast_sbm
@pytest.mark.parametrize("precision", T.OUTPUTS)
def test_made_again_the_files_have_their_pinned_bytes_on_every_machine(precision):
    from woof import tables
    pin, = [row for row in tables._manifest() if row["relative"] == f"fast_sbm/{T.OUTPUTS[precision]}"]
    made = T.npz_bytes(T.packed(precision))
    assert (len(made), hashlib.sha256(made).hexdigest()) == (pin["bytes"], pin["sha256"])


@pytest.mark.parametrize("precision,kind", (("float32", np.float32), ("float64", np.float64)))
@pytest.mark.parametrize("name", ("prob", "rccn"))
def test_a_few_last_units_from_another_maths_library_are_settled(precision, kind, name):
    kind = kind if name in T._REAL_DERIVED else np.float64
    right = (np.array([1.0, 0.3, 7.5e-9, 0.0, 123.456]) / 3).astype(kind)
    digits = T.last_bits(name, right.astype(np.float64), precision)
    off = np.nextafter(np.nextafter(right, kind(np.inf)), kind(np.inf))
    for other in (right, off, np.nextafter(right, kind(-1))):
        assert np.array_equal(T.settle(name, other.astype(np.float64), precision, digits), right)


def test_a_run_without_the_tables_stops_with_the_one_command_that_fetches_them(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: the tables left the package, and a spectral-bin run must not start on others or fail
    halfway with a bare file name."""
    from woof import tables
    monkeypatch.setenv("WOOF_TABLE_ROOT", str(tmp_path))
    for ask in (tables.ensure, tables._ensure_for_load):
        with pytest.raises(tables.MissingTableAssets, match="woof fetch-tables --schemes fast-sbm`") as stopped:
            ask({"mp_physics": 30})
        assert "--replace-damaged" not in str(stopped.value) and not list(tmp_path.iterdir())
    from woof.preparation_assets import stage_tables_for_run
    said = []
    assert "woof fetch-tables --schemes fast-sbm`" in stage_tables_for_run({"mp_physics": 30}, say=said.append) and not said
    with pytest.raises(tables.MissingTableAssets, match="woof fetch-tables --schemes fast-sbm`"):
        tables.table_path("fast-sbm", tmp_path / "tables-float32.npz")


def test_no_set_without_a_licence_is_in_the_package():
    """The wheel takes everything under woof/data: one file left there would ship."""
    from pathlib import Path
    import woof
    root = Path(woof.__file__).parent
    assert sorted(p.name for p in (root / "data/fast_sbm").rglob("*")) == [
        "LICENSE-WRF.txt", "PROVENANCE.md", "derived-last-bits.v1.json"]
    assert not list((root / "data/soil").glob("ruc-soil-class*")) and not (root / "hex/data/albedo-places").exists()


def test_a_damaged_archive_and_flags_that_do_not_go_together_are_refused(tmp_path, capsys):
    from woof.cli import main
    (tmp_path / "SBM_input_33.tgz").write_bytes(b"\x1f\x8b\x08" + bytes(40))
    with pytest.raises(T.FsbmRefusal, match="damaged or cut off"):
        T.install(tmp_path)
    for more in (["--schemes", "fast-sbm"], ["--wif"]):
        assert main(["fetch-tables", "--hrrr-soil", *more]) == 2
        assert "separate" in capsys.readouterr().err


@_fetched_sets.needs_fast_sbm
def test_a_folder_or_the_archive_serves_a_machine_without_a_network(tmp_path, monkeypatch):
    from woof import tables
    source = T.table_folder()
    monkeypatch.setenv("WOOF_TABLE_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr("woof.table_assets._fetch_asset_from_url", lambda *a, **k: pytest.fail("asked the network"))
    report = tables.stage_schemes(["fast-sbm"], source_dir=source / T.TEXT_FOLDER)
    assert len(report.present) == 2 and (tmp_path / "root/fast_sbm" / T.TEXT_FOLDER / "masses33.asc").is_file()
    tables.ensure({"mp_physics": 30})
    broken = tmp_path / "broken"
    broken.mkdir()
    for name in T.TABLE_PINS:
        (broken / name).write_bytes((source / T.TEXT_FOLDER / name).read_bytes())
    (broken / "masses33.asc").write_bytes(b"0" * T.TABLE_PINS["masses33.asc"][0])
    with pytest.raises(T.FsbmRefusal, match="masses33.asc"):
        T.install(broken)
    assert json.loads(T.LAST_BITS.read_text(encoding="utf-8"))["schema"] == "woof-fast-sbm-last-bits/v1"
