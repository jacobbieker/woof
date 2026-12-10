"""Fixed-order reduction audit of the MPAS-Ocean kernels (plan section 2.5, risk R2).

Every sum in woof/hex/mpas_ocean/*.cu is a serial loop in the Fortran's order,
run by one thread per output, so CUDA, Metal and host add the same words in the
same order under strict numerics.  There is no atomic, no shared memory, no
block or warp reduction tree: the only cross-lane operation is the broadcast
of lane j's word (``__shfl_sync``) in btr_transport and ss_bcl, whose adds still
run in level order on every lane (lanes == 32 is a layout of the same loop).
The host-side reductions are integer min/max range checks, exact in any order.

BREAKAGE THIS PREVENTS: a new cross-thread reduction (atomicAdd, a shared-memory
tree, a warp-shuffle sum, a CuPy float sum on device words) entering an ocean
kernel and making the words depend on the backend's scheduling.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "woof" / "hex" / "mpas_ocean"
FORBIDDEN = re.compile(r"atomic\w*\s*\(|__shared__|__syncthreads|__shfl_(?:up|down|xor)_sync|__reduce_|cooperative_groups|\bwarpSum\b")
# the one shuffle in use: lane j's word broadcast to the warp, in two macros
ALLOWED_SHFL = {"btr_subcycle_v842.cu": 1, "split_step_v842.cu": 1}
# device-array float reductions in the Python drivers
PY_REDUCE = re.compile(r"\b(?:cp|cupy)\.(?:sum|nansum|mean|prod|cumsum|dot|vdot|einsum|matmul|linalg\.norm|add\.reduce)\b")


def _code(path):
    return "\n".join(line.split("//")[0] for line in path.read_text(encoding="utf-8").splitlines())


def test_no_cross_thread_reduction_in_the_ocean_kernels():
    sources = sorted(ROOT.glob("*.cu"))
    assert len(sources) >= 15
    for path in sources:
        code = _code(path)
        assert not FORBIDDEN.search(code), (path.name, FORBIDDEN.search(code).group(0))
        assert code.count("__shfl_sync(") == ALLOWED_SHFL.get(path.name, 0), path.name


def test_no_device_float_reduction_in_the_ocean_drivers():
    for path in sorted(ROOT.glob("*.py")):
        code = "\n".join(line.split("#")[0] for line in path.read_text(encoding="utf-8").splitlines())
        assert not PY_REDUCE.search(code), (path.name, PY_REDUCE.search(code).group(0))
