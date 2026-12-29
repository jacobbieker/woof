"""UDM (mp 27) generations against native WRF 4.8.1 and 4.8.0 boundary captures.

The captures (tests/data/oracles/udm, provenance.json) are one call of the
byte-unmodified module on the WDM7 dt20 column fixture, taken by
tools/udm_wrf471_oracle/build_native.sh. WRF 4.8.1 (P10) writes back every
rain level after the semi-Lagrangian fall; on this call 14 levels in 14
columns hold rain below qrmin that 4.8.0 zeroes. The load gate change
(``qrs>0.`` for ``>qrmin``) cannot move a word here or anywhere:
sedi_semi_cfl = 1e4 makes the fall one iteration, and adjust_number_concent
has just zeroed every level at or below qrmin.
"""
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/oracles/udm"
CAPTURE = "udm-driver-i000001-j000001-s0002"


def _replay(tmp_path, native, version):
    root = tmp_path / f"{native}-{version}"
    (root / "evidence").mkdir(parents=True)
    (root / "captures").mkdir()
    shutil.copy(DATA / "driver-schema.json", root / "evidence/driver-schema.json")
    (root / "captures" / f"{CAPTURE}.input").write_bytes(
        gzip.decompress((DATA / "dt20.s0002.input.gz").read_bytes()))
    (root / "captures" / f"{CAPTURE}.output").write_bytes(
        gzip.decompress((DATA / f"dt20.s0002.{native}.output.gz").read_bytes()))
    out = root / "rows.json"
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools/udm_wrf471_oracle/replay_driver.py"),
         str(root), str(ROOT / "woof/data/udm"), str(root), str(out), version],
        cwd=ROOT, check=False, capture_output=True, text=True)
    # The driver exits 1 when any word differs, and otherwise only on a fault.
    assert done.returncode in (0, 1) and out.exists(), done.stderr[-4000:]
    (row,) = json.loads(out.read_text())
    return {name: field for name, field in row["fields"].items() if field["different"]}


def _nan(word):
    value = int(word, 16)
    return (value & 0x7F800000) == 0x7F800000 and value & 0x007FFFFF


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("native,version", (("wrf481", "wrf_481"), ("wrf480", "wrf_480")))
def test_udm_generation_matches_its_native_release(tmp_path, native, version):
    from woof.numerics import is_strict
    if not is_strict():
        pytest.skip("bitwise native replay requires GPUWM_NUMERICS=strict")
    different = _replay(tmp_path, native, version)
    # The one other word: rain with mass and no number has a reflectivity of NaN, and what WRF's max(-35., dbz) makes of
    # it is the compiler's choice: NaN in this capture's build, -35 in exact mode since 1.2.10 (woof/core/kernels/udm.cu).
    assert set(different) == {"refl_10cm"}
    assert different["refl_10cm"]["different"] == 1
    (word,) = different["refl_10cm"]["first"]
    assert _nan(word["native"]) and int(word["gpu"], 16) == 0xC20C0000


@pytest.mark.gpu
@requires_gpu
def test_udm_481_and_480_are_distinguished_by_the_rain_write_back(tmp_path):
    from woof.numerics import is_strict
    if not is_strict():
        pytest.skip("bitwise native replay requires GPUWM_NUMERICS=strict")
    different = _replay(tmp_path, "wrf481", "wrf_480")
    assert different["qr"]["different"] == 12 and different["nr"]["different"] == 14
    assert set(different) == {"qr", "nr", "refl_10cm"}
