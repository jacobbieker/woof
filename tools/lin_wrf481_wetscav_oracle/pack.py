"""Pack the Lin wet-scavenging oracle (run_lin_wet) into tests/data/oracles/lin/lin-wrf481-wetscav.npz.

    python pack.py BUILD_DIR FIXTURE

in_* are tools/lin_wrf461_oracle's inputs (make_lin_inputs.py), out_* WRF v4.8.1's state and surface outputs, wet_*
the five wet-scavenging arrays (nz, ncol); z_out_* and z_wet_* the same from linz-inputs.bin, those inputs with every
zero made -0.0 (build.sh writes it); provenance as a JSON string.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pack_lin_oracle", HERE.parent / "lin_wrf461_oracle" /
                                               "pack_lin_oracle.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
WET = ("qlsink", "precr", "preci", "precs", "precg")


def signed_zero_inputs(build: Path):
    """lin-inputs.bin with every zero input made -0.0 (linz-inputs.bin), the signed-zero case."""
    raw = bytearray((build / "lin-inputs.bin").read_bytes())
    data = np.frombuffer(raw, dtype="<f4")[2:].copy()
    data[data == 0] = np.float32(-0.0)
    raw[8:] = data.tobytes()
    (build / "linz-inputs.bin").write_bytes(bytes(raw))


def _outputs(build: Path, name: str, ncol: int, nz: int):
    raw = (build / name).read_bytes()
    n3 = ncol * nz
    size = 8 + 4 * (len(base.OUT3) * n3 + len(base.OUT2) * ncol + n3)
    head = build / (name + ".base")
    head.write_bytes(raw[:size])
    expected = base.read_outputs(head, ncol, nz)
    wet = np.frombuffer(raw[size:], dtype="<f4")
    assert wet.size == len(WET) * n3, wet.size
    return raw, expected, {k: wet[i * n3:(i + 1) * n3].reshape(nz, ncol).copy() for i, k in enumerate(WET)}


def main(build: Path, fixture: Path):
    ncol, nz, inputs = base.read_inputs(build / "lin-inputs.bin")
    raw, expected, wet = _outputs(build, "lin-outputs.bin", ncol, nz)
    arrays = {f"in_{k}": v for k, v in inputs.items()}
    arrays.update({f"out_{k}": v for k, v in expected.items()})
    arrays.update({f"wet_{k}": v for k, v in wet.items()})
    # the same columns with every zero input -0.0 (the inputs are in_* with that change; tests rebuild them)
    _raw, zexpected, zwet = _outputs(build, "linz-outputs.bin", ncol, nz)
    arrays.update({f"z_out_{k}": v for k, v in zexpected.items()})
    arrays.update({f"z_wet_{k}": v for k, v in zwet.items()})
    provenance = {"wrf": "v4.8.1", "sources": (HERE / "SOURCES.sha256").read_text(),
                  "toolchain": (build / "toolchain.txt").read_text(),
                  "inputs_sha256": hashlib.sha256((build / "lin-inputs.bin").read_bytes()).hexdigest(),
                  "outputs_sha256": hashlib.sha256(raw).hexdigest()}
    arrays["provenance"] = np.array(json.dumps(provenance, indent=1))
    fixture.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fixture, **arrays)
    print(f"packed {ncol} columns x {nz} levels -> {fixture}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
