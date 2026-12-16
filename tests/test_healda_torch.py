"""woof.healda_torch: the torch forms of HealDA v2's CUDA-only kernels against plain references.

The CUDA kernels themselves (Triton pixel attention, compiled flex disk attention) are compared in
``tools/healda_kernel_parity.py`` on a CUDA host; these tests pin the torch forms' own semantics on
any device. They need torch, which lives in the Earth2Studio interpreter, not in woof's envs:
run them with that interpreter (``$WOOF_EARTH2_PYTHON -m pytest tests/test_healda_torch.py``).
"""
import math

import pytest

torch = pytest.importorskip("torch")

from woof import healda_torch as ht  # noqa: E402


def _reference(Q, tokens, W_k, W_v, cu, n_kv_heads, scale, B_v=None):
    """HealDA's own test reference (tests/unit/test_pixel_cross_attention.py), in float64."""
    n_pixels, n_q_heads, d_head = Q.shape
    per_kv = n_q_heads // n_kv_heads
    Q, tokens, W_k, W_v = (x.double() for x in (Q, tokens, W_k, W_v))
    out = torch.zeros_like(Q)
    for p in range(n_pixels):
        start, end = int(cu[p]), int(cu[p + 1])
        if end == start:
            continue
        K = (tokens[start:end] @ W_k.t()).view(-1, n_kv_heads, d_head)
        V = tokens[start:end] @ W_v.t()
        if B_v is not None:
            V = V + B_v.double()
        V = V.view(-1, n_kv_heads, d_head)
        for h in range(n_q_heads):
            kv = h // per_kv
            weights = torch.softmax((K[:, kv] @ Q[p, h]) * scale, dim=0)
            out[p, h] = weights @ V[:, kv]
    return out


def _inputs(counts, n_q_heads=32, n_kv_heads=2, d_head=16, token_dim=24, bias=True, seed=0):
    gen = torch.Generator().manual_seed(seed)
    kv_dim = n_kv_heads * d_head
    Q = torch.randn(len(counts), n_q_heads, d_head, generator=gen)
    tokens = torch.randn(sum(counts), token_dim, generator=gen)
    W_k = torch.randn(kv_dim, token_dim, generator=gen) * 0.3
    W_v = torch.randn(kv_dim, token_dim, generator=gen) * 0.3
    B_v = torch.randn(kv_dim, generator=gen) * 0.1 if bias else None
    cu = torch.zeros(len(counts) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    return Q, tokens, W_k, W_v, B_v, cu


COUNTS = [0, 1, 3, 0, 7, 8, 9, 16, 17, 0, 2, 40, 1, 0]


@pytest.mark.parametrize("method", ["bucketed", "scatter"])
@pytest.mark.parametrize("n_kv_heads,bias", [(1, False), (2, True), (4, True)])
def test_pixel_attention_fp32_matches_the_reference(method, n_kv_heads, bias):
    Q, tokens, W_k, W_v, B_v, cu = _inputs(COUNTS, n_kv_heads=n_kv_heads, bias=bias)
    scale = 1 / math.sqrt(Q.shape[-1])
    out = ht.pixel_attention(Q, tokens, W_k, W_v, cu, n_kv_heads=n_kv_heads, scale=scale,
                             B_v=B_v, force_fp32=True, method=method)
    ref = _reference(Q, tokens, W_k, W_v, cu, n_kv_heads, scale, B_v)
    assert out.dtype == Q.dtype
    assert torch.allclose(out.double(), ref, atol=2e-5, rtol=1e-5)
    for p, count in enumerate(COUNTS):
        if count == 0:
            assert torch.count_nonzero(out[p]) == 0


def test_pixel_attention_bf16_layouts_agree_and_track_the_reference():
    Q, tokens, W_k, W_v, B_v, cu = _inputs(COUNTS)
    Qb, tb = Q.bfloat16(), tokens.bfloat16()
    bucketed = ht.pixel_attention(Qb, tb, W_k, W_v, cu, n_kv_heads=2, B_v=B_v)
    scatter = ht.pixel_attention(Qb, tb, W_k, W_v, cu, n_kv_heads=2, B_v=B_v, method="scatter")
    assert bucketed.dtype == torch.bfloat16
    # Same rounding points; only fp32 summation order differs, then one bf16 rounding
    assert (bucketed.float() - scatter.float()).abs().max() <= 2 ** -7 * bucketed.float().abs().max()
    ref = _reference(Qb.float(), tb.float(), W_k, W_v, cu, 2, 1 / math.sqrt(16), B_v)
    error = (bucketed.double() - ref).abs().max() / ref.abs().max()
    assert error < 2e-2


def test_pixel_attention_spans_and_tiles_do_not_change_the_result(monkeypatch):
    Q, tokens, W_k, W_v, B_v, cu = _inputs(COUNTS)
    whole = ht.pixel_attention(Q, tokens, W_k, W_v, cu, n_kv_heads=2, B_v=B_v, force_fp32=True)
    monkeypatch.setattr(ht, "PIXEL_TOKEN_SPAN", 10)
    monkeypatch.setattr(ht, "PIXEL_SCORE_BUDGET", 64)
    tiled = ht.pixel_attention(Q, tokens, W_k, W_v, cu, n_kv_heads=2, B_v=B_v, force_fp32=True)
    assert torch.allclose(whole, tiled, atol=1e-6, rtol=1e-6)


def test_pixel_attention_without_tokens_is_zero():
    Q, tokens, W_k, W_v, B_v, cu = _inputs([0, 0, 0])
    out = ht.pixel_attention(Q, tokens, W_k, W_v, cu, n_kv_heads=2, B_v=B_v)
    assert out.shape == Q.shape and torch.count_nonzero(out) == 0


def test_pixel_attention_ignores_autocast():
    Q, tokens, W_k, W_v, B_v, cu = _inputs(COUNTS)
    plain = ht.pixel_attention(Q, tokens, W_k, W_v, cu, n_kv_heads=2, B_v=B_v, force_fp32=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        under = ht.pixel_attention(Q, tokens, W_k, W_v, cu, n_kv_heads=2, B_v=B_v, force_fp32=True)
    assert torch.equal(plain, under)


def _sphere(n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    xyz = torch.randn(n, 3, generator=gen)
    xyz = xyz / xyz.norm(dim=1, keepdim=True)
    # Sort along a space-filling-ish key so blocks are compact, as nest order makes them
    key = torch.atan2(xyz[:, 1], xyz[:, 0]).div(0.3).floor() * 10 + xyz[:, 2].mul(5).floor()
    return xyz[torch.argsort(key)]


@pytest.mark.parametrize("n,block", [(1000, 128), (512, 128), (300, 64)])
def test_disk_neighbours_reproduce_the_dense_disk(n, block):
    xyz = _sphere(n)
    radius = 25.0
    neighbours = ht.DiskNeighbours(xyz, radius, block=block)
    dense = (xyz[:, None, :] * xyz[None, :, :]).sum(-1) >= torch.tensor(
        math.cos(math.radians(radius)), dtype=torch.float32)
    assert torch.equal(neighbours.dense_mask(), dense)
    assert neighbours.mask.sum() == dense.sum()


@pytest.mark.parametrize("n,block", [(1000, 128), (300, 64)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_disk_attention_matches_dense_masked_attention(n, block, dtype, monkeypatch):
    xyz = _sphere(n, seed=1)
    neighbours = ht.DiskNeighbours(xyz, 30.0, block=block)
    gen = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(3, 4, n, 16, generator=gen).to(dtype) for _ in range(3))
    dense = neighbours.dense_mask()
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), attn_mask=dense)
    monkeypatch.setattr(ht, "DISK_SCORE_BUDGET", 3 * 4 * block * neighbours.keys.shape[1] * 2)
    out = ht.disk_attention(q, k, v, neighbours)
    assert out.dtype == dtype and out.shape == q.shape
    tolerance = 1e-5 if dtype == torch.float32 else 3e-2
    assert (out.float() - ref).abs().max() < tolerance


def test_disk_attention_refuses_other_token_counts():
    neighbours = ht.DiskNeighbours(_sphere(256), 20.0)
    q = torch.zeros(1, 1, 300, 8)
    with pytest.raises(ValueError, match="256 tokens"):
        ht.disk_attention(q, q, q, neighbours)


def test_install_refuses_unknown_kernel_modes():
    with pytest.raises(ValueError, match="auto"):
        ht.install("cpu", kernels="triton")


def test_install_changes_nothing_on_cuda_by_default():
    report = ht.install("cuda")
    assert report["kernels"] == "upstream" and report["patched"] == []


def test_triton_stub_defines_kernels_that_refuse_to_launch():
    stubs = ht._triton_stub()
    triton, tl = stubs["triton"], stubs["triton.language"]

    @triton.jit
    def kernel(x, BLOCK: tl.constexpr):
        return x

    assert tl.constexpr(3) == 3
    with pytest.raises(RuntimeError, match="kernel has no form"):
        kernel[(1,)](0, BLOCK=4)


def test_the_forward_wrapper_enables_upstreams_disabled_autocast_off_cuda():
    # Upstream DAModel._forward opens torch.autocast(enabled=device.type == "cuda" and bf16) around
    # the network; the wrapper must make that block bf16 on MPS/CPU, not merely open an outer one.
    from types import SimpleNamespace

    def forward(self, times, frames):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == "cuda" and self.loop.bf16):
            return (torch.ones(2, 2) @ torch.ones(2, 2)).dtype

    original = torch.autocast
    model = SimpleNamespace(device=torch.device("cpu"), loop=SimpleNamespace(bf16=True))
    assert forward(model, None, None) == torch.float32
    assert ht._forward_with_autocast(forward)(model, None, None) == torch.bfloat16
    assert torch.autocast is original
    model.loop.bf16 = False
    assert ht._forward_with_autocast(forward)(model, None, None) == torch.float32


def test_the_triton_stub_answers_find_spec():
    import importlib.util
    import sys
    stubs = ht._triton_stub()
    saved = sys.modules.get("triton")
    sys.modules["triton"] = stubs["triton"]
    try:
        assert importlib.util.find_spec("triton") is not None
    finally:
        if saved is None:
            sys.modules.pop("triton")
        else:
            sys.modules["triton"] = saved


def test_install_on_the_host_patches_healda_once():
    # A real install off CUDA (CPU here, as on MPS): every patch is reported, and the network's
    # forward then runs with bf16 autocast inside upstream's own (disabled) autocast blocks.
    pytest.importorskip("healda")
    import os
    if not os.environ.get("WOOF_HEALDA_ANY_REVISION"):
        try:
            ht._check_revision()
        except RuntimeError:
            pytest.skip("the installed healda is not the pinned revision")
    report = ht.install("cpu")
    assert report["kernels"] == "torch"
    for name in ("pixel cross-attention", "disk spatial attention", "observation featurization",
                 "FiLM tokenizer", "bf16 autocast on cpu"):
        assert any(item.startswith(name) for item in report["patched"]), name
    assert ht.install("cpu") == report
    with pytest.raises(RuntimeError, match="installed for cpu"):
        ht.install("mps")
    from healda.models import attention
    from healda.models.obs_embedding import pixel_cross_attention
    assert pixel_cross_attention.pixel_attention is ht.pixel_attention
    assert attention.DiskSpatialAttention.forward.__qualname__.startswith("install")


def test_film_tokens_in_row_chunks_match_upstreams_whole_table_path(monkeypatch):
    pytest.importorskip("healda")
    from types import SimpleNamespace
    from healda.models.obs_embedding.point_embed_v2 import ObsTokenizerFiLM
    torch.manual_seed(3)
    tokenizer = ObsTokenizerFiLM(meta_dim=6, out_dim=8, platform_embed_dim=3, use_fused_mlp=False)
    n = 37

    def ids(table):
        return torch.randint(0, table.num_embeddings, (n,))

    channel, platform = ids(tokenizer.channel_embedding), ids(tokenizer.platform_embedding)
    obs = SimpleNamespace(obs=torch.randn(n), float_metadata=torch.randn(n, 6),
                          obs_type=ids(tokenizer.embed_table), global_channel=channel,
                          local_channel=channel, global_platform=platform, local_platform=platform)
    with torch.no_grad():
        whole = ObsTokenizerFiLM.forward(tokenizer, obs)
        monkeypatch.setattr(ht, "FILM_ROWS", 5)
        chunked = ht.film_tokens(tokenizer, obs)
        empty = ht.film_tokens(tokenizer, SimpleNamespace(**{k: v[:0] for k, v in vars(obs).items()}))
    assert torch.allclose(whole, chunked, atol=1e-6, rtol=1e-6)
    assert empty.shape == (0,) + tuple(whole.shape[1:])
