"""The woof.ad headers' CUDA text is what it was before the Metal-only branches.

THE BREAKAGE THIS PREVENTS: the float64 atomic scatter's Metal refusal (code 2 in
the reverse sweeps, a NaN body for ``ad_atomic_add(double*)``) lives in
``#ifdef __WOOF_METAL__`` blocks; an edit that let it leak into the CUDA text
would change every CUDA derivative kernel's bytes, outside the rounding and pin
gates that bind the generated sources.  With the Metal-only blocks removed (their
``#else`` text kept, woof.ad.cuda_text) each header hashes to its CUDA pin below,
the one the CUDA proofs record; a deliberate CUDA change re-pins here."""
from pathlib import Path

import pytest

from woof.ad.cuda_text import cuda_sha256, cuda_view

ROOT = Path(__file__).resolve().parents[1]

CUDA_PINS = {
    "woof/ad/headers/ad_dual_rev.cuh": "85b7d2826f5e72d66f3dc0352d0d8ff62cbf0eb771edb4e6d6a34315ee3dfcbe",
    "woof/hex/ad/compiled/kernels/include/ad_dual_rev.cuh":
        "9b79ee6da96b4480a3e6b25129f5980cf0d862ecb887379a6b408f802ee9a97c",
    "woof/ad/gfsv17_drag_photochem/_drag_ad_ckpt.cuh": "e8e8af2afca4d026554086f414fb36489f5fcf3e6b44a7ed21126aff02ad86ee",
}


@pytest.mark.parametrize("path", sorted(CUDA_PINS))
def test_cuda_text_of_the_ad_header_is_pinned(path):
    assert "__WOOF_METAL__" in (ROOT / path).read_text(encoding="utf-8")
    assert cuda_sha256(ROOT / path) == CUDA_PINS[path]


def test_the_cuda_proofs_pin_the_cuda_text():
    """PROVEN.json and the surface twins' FORWARD_SHA256 still hold with the Metal-only branches in."""
    from woof.ad.gfsv17 import surface
    from woof.ad.regional import proven
    assert surface.forward_changes() == {}
    assert proven.file_sha256("headers/ad_dual_rev.cuh") == CUDA_PINS["woof/ad/headers/ad_dual_rev.cuh"]


def test_cuda_view_keeps_the_else_branch():
    src = "a\n#ifdef __WOOF_METAL__\nm\n#else\nc\n#endif\n#if X\nx\n#endif\nb\n"
    assert cuda_view(src) == "a\nc\n#if X\nx\n#endif\nb\n"
    assert cuda_view("a\n#if X\nx\n#endif\n") == "a\n#if X\nx\n#endif\n"
