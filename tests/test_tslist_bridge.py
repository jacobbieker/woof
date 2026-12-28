"""Exercise the actual Rust ABI, including failed resume before mutation."""
import os
import re
from pathlib import Path
import shutil
import struct
import tempfile
import time
import unittest

import numpy as np

from woof.tslist_bridge import RustTslistWriter, read_stations, place_stations, validate_files


def bits(value):
    return f"{struct.unpack('I', struct.pack('f', value))[0]:08x}"


def placement():
    return "\t".join(["1", "35", "30", bits(34.809), bits(-81.719), bits(176.9),
                      "v1", bits(35), bits(30), "proof", "Native real input"]) + "\n"


class RustAbiTest(unittest.TestCase):
    def directory(self, name):
        # TSLIST_TEST_SCRATCH still chooses where the files go (an oracle
        # build points it at its own scratch); without it each test gets a
        # directory of its own under the system temporary folder, removed
        # afterwards, so a plain pytest run exercises the ABI too.
        root = os.environ.get("TSLIST_TEST_SCRATCH")
        if root is None:
            root = tempfile.mkdtemp(prefix="tslist-abi-")
            self.addCleanup(shutil.rmtree, root, True)
        path = Path(root) / f"{name}-{time.time_ns()}"
        path.mkdir(parents=True)
        return path

    def open(self, path, saved=None, placements=None):
        return RustTslistWriter(path, placement() if placements is None else placements,
            geographic=False, domain=1, levels=2, start="2000-01-24_12:00:00", saved=saved)

    def test_real_abi_checkpoint_resume(self):
        path = self.directory("ffi")
        writer = self.open(path)
        batch = np.ones((2, 1, 29), np.float32)
        batch[:, 0, 0] = [0.05, 0.10]
        writer.write_batch(batch[:1], 1)
        saved = writer.checkpoint()
        writer.write_batch(batch[1:], 1)
        writer.close()
        continued = {p.name: p.read_bytes() for p in path.iterdir()}
        writer = self.open(path, saved)
        writer.write_batch(batch[1:], 1)
        self.assertEqual(continued, {p.name: p.read_bytes() for p in path.iterdir()})
        with self.assertRaisesRegex(RuntimeError, "nonincreasing"):
            writer.write_batch(batch[1:], 1)
        writer.close()

    def test_bad_plan_and_shape_fail_without_rows(self):
        path = self.directory("ffi-errors")
        with self.assertRaisesRegex(RuntimeError, "eleven"):
            self.open(path, placements="bad plan\n")
        self.assertEqual(list(path.iterdir()), [])
        writer = self.open(path)
        before = {p.name: p.read_bytes() for p in path.iterdir()}
        with self.assertRaisesRegex(RuntimeError, "shape"):
            writer.write_batch(np.ones((1, 28), np.float32), 1)
        self.assertEqual(before, {p.name: p.read_bytes() for p in path.iterdir()})
        writer.close()

    def test_native_file_read_and_real_nint(self):
        path = self.directory("placement") / "tslist"
        path.write_bytes((Path(__file__).parents[1] / "tools/tslist_wrf471_oracle/tslist").read_bytes())
        geographic, plan = read_stations(path, 1)
        self.assertFalse(geographic)
        row = place_stations(plan, np.array([35.4999999]), np.array([30.5]), 73, 60).split("\t")
        # REAL first: the first value rounds to binary32 35.5 before NINT.
        self.assertEqual(row[:3], ["1", "36", "31"])
        self.assertEqual(place_stations(plan, np.array([74.]), np.array([30.]), 73, 60), "")

    def test_every_listed_station_is_read_and_the_skipped_ones_are_named(self):
        """Twenty stations listed: all are read with no limit set, and each one without files is named."""
        from types import SimpleNamespace
        from woof.config import RunConfig
        from woof.core.tslist import skipped_stations
        path = self.directory("twenty") / "tslist"
        head = "#" + "-" * 47 + "#\n# 24 characters for name | pfx |   I   |   J   |\n#" + "-" * 47 + "#\n"
        path.write_text(head + "".join(
            f"{'Station ' + str(n):<25} {'s' + str(n):<5} {10 * n:>7} {30:>8}\n" for n in range(1, 21)))
        default = RunConfig.__dataclass_fields__["max_ts_locs"].default
        geographic, plan = read_stations(path, default)
        self.assertFalse(geographic)
        self.assertEqual(len(plan.splitlines()), 20)
        x = np.array([10. * n for n in range(1, 21)])
        placed = place_stations(plan, x, np.full(20, 30.), 185, 60)
        cfg = SimpleNamespace(tslist=str(path), max_ts_locs=default, map_proj=1, grid_id=1)
        said = skipped_stations(cfg, plan, placed)
        self.assertIn("18 of 20 listed station(s) get files", said)
        self.assertIn("off this domain: s19 (Station 19), s20 (Station 20)", said)
        self.assertIsNone(skipped_stations(cfg, plan, place_stations(plan, x, np.full(20, 30.), 200, 60)))
        cfg.max_ts_locs = 5
        _, five = read_stations(path, 5)
        self.assertEqual(len(five.splitlines()), 5)
        said = skipped_stations(cfg, five, place_stations(five, x[:5], np.full(5, 30.), 200, 60))
        self.assertIn("5 of 20 listed station(s) get files", said)
        self.assertIn("past max_ts_locs = 5: s6 (Station 6), s7 (Station 7)", said)
        self.assertIn("and 3 more", said)

    def test_read_only_prefix_validation(self):
        path = self.directory("validation")
        writer = self.open(path)
        batch = np.ones((2, 1, 29), np.float32)
        batch[:, 0, 0] = [0.05, 0.1]
        writer.write_batch(batch[:1], 1)
        saved = writer.checkpoint()
        writer.write_batch(batch[1:], 1)
        writer.close()
        receipt = dict(directory=str(path), plan=placement(), geographic=False,
            domain=1, levels=2, start="2000-01-24_12:00:00", files=saved)
        before = {p.name: p.read_bytes() for p in path.iterdir()}
        validate_files(receipt)
        self.assertEqual(before, {p.name: p.read_bytes() for p in path.iterdir()})
        target = path / "proof.d01.PR"
        damaged = bytearray(target.read_bytes())
        damaged[0] ^= 1
        target.write_bytes(damaged)
        before = {p.name: p.read_bytes() for p in path.iterdir()}
        with self.assertRaisesRegex(RuntimeError, "prefix"):
            validate_files(receipt)
        self.assertEqual(before, {p.name: p.read_bytes() for p in path.iterdir()})

    def open_solar(self, path, record, saved=None):
        return RustTslistWriter(path, placement(), geographic=False, domain=1, levels=2,
            start="2000-01-24_12:00:00", saved=saved, solar=record)

    def test_wrf_solar_record_rows_resume_and_validation(self):
        # process_time_series = 2: the 14 surface values, then 36 more, as
        # WRF 4.8.1's one record or WRF 4.7.1's wrapped one (the 50th value
        # on a record of its own); the profile files are unchanged.
        batch = np.ones((2, 1, 29), np.float32)
        batch[:, 0, 0] = [0.05, 0.10]
        solar = np.arange(72, dtype=np.float32).reshape(2, 1, 36)
        solar[:, 0, 31:] = -999.0
        texts = {}
        for record, lines in (("wrf_481", 1), ("wrf_471", 2)):
            path = self.directory("solar-" + record)
            writer = self.open_solar(path, record)
            with self.assertRaisesRegex(RuntimeError, "write_batch_solar"):
                writer.write_batch(batch[:1], 1)
            with self.assertRaisesRegex(RuntimeError, "shape"):
                writer.write_batch(batch[:1], 1, solar=solar[:1, :, :35].copy())
            writer.write_batch(batch[:1], 1, solar=solar[:1])
            saved = writer.checkpoint()
            writer.write_batch(batch[1:], 1, solar=solar[1:])
            writer.close()
            continued = {p.name: p.read_bytes() for p in path.iterdir()}
            rows = continued["proof.d01.TS"].decode().splitlines()[1:]
            self.assertEqual(len(rows), 2 * lines)
            self.assertEqual(len(rows[0].split()), 5 + (50 if lines == 1 else 49))
            if lines == 2:
                self.assertEqual(rows[1], f"{-999.0:13.5f}")
            texts[record] = continued
            receipt = dict(directory=str(path), plan=placement(), geographic=False,
                domain=1, levels=2, start="2000-01-24_12:00:00", files=saved, solar=record)
            validate_files(receipt)
            # The receipt binds the record: another record or none is refused.
            for other in ({**receipt, "solar": "wrf_481" if lines == 2 else "wrf_471"},
                          {k: v for k, v in receipt.items() if k != "solar"}):
                with self.assertRaisesRegex(RuntimeError, "layout"):
                    validate_files(other)
            writer = self.open_solar(path, record, saved)
            writer.write_batch(batch[1:], 1, solar=solar[1:])
            writer.close()
            self.assertEqual(continued, {p.name: p.read_bytes() for p in path.iterdir()})
        # Only the .TS file differs between the generations.
        for name in texts["wrf_481"]:
            self.assertEqual(texts["wrf_481"][name] == texts["wrf_471"][name],
                             not name.endswith(".TS"), name)
        with self.assertRaisesRegex(ValueError, "solar record"):
            self.open_solar(self.directory("solar-bad"), "wrf_480")
        plain = self.open(self.directory("solar-plain"))
        with self.assertRaisesRegex(RuntimeError, "no WRF-Solar record"):
            plain.write_batch(batch[:1], 1, solar=solar[:1])
        plain.close()


class NativeGoAdmissionTest(unittest.TestCase):
    def test_unsupported_explicit_options_are_not_silently_dropped(self):
        import argparse
        from woof.go_cli import _add_go_arguments, _go_wrfinput, GoRefusal
        parser = argparse.ArgumentParser()
        _add_go_arguments(parser)
        for flags in (("--recipe", "surface-state"), ("--smoke",),
                      ("--hydro", "on"), ("--history-interval", "900")):
            with self.subTest(flags=flags):
                args = parser.parse_args(["--wrfinput", "/absent/native-input", *flags])
                # Admission must fail before trying to read that directory,
                # and the refusal names the option it would have dropped
                # (woof.wrfinput_go.validate_controls).
                with self.assertRaisesRegex(
                        GoRefusal, "WRF inputs do not consume " + flags[0] + "; "
                        "launching would ignore the requested setting"):
                    _go_wrfinput(args)


if __name__ == "__main__":
    unittest.main()
