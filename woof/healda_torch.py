"""Pure-torch forms of HealDA v2's CUDA-only kernels, for hosts without Triton or CUDA (Metal).

HealDA v2 (``earth2-healda-v2``) runs four pieces of its network and observation pipeline as
Triton or compiled ``flex_attention`` kernels that have no form outside CUDA:

* the ragged pixel cross-attention from each backbone pixel to its observation tokens
  (``healda.models.kernels.triton_pixel_attention.pixel_attention``);
* the spatial self-attention restricted to a 14 degree geodesic disk around each HEALPix token
  (``DiskSpatialAttention``, a compiled ``flex_attention`` with a block mask);
* the observation featurization (``healda.observations.preprocessing.features.featurize``);
* the FiLM tokenizer's fused MLP (``fused_film_triton``), whose pure-torch path HealDA already has.

This module gives torch forms of the first three, with the same inputs, outputs and rounding
points as the CUDA kernels, and :func:`install`, which swaps them into the pinned HealDA revision.
The forms run on any torch device: MPS (Metal), CPU, and CUDA, where they serve as the reference
the CUDA kernels are checked against (``tools/healda_kernel_parity.py``).

It is loaded into the Earth2Studio interpreter by file path (as ``local_gpu.py`` is), so it
imports nothing from woof and nothing beyond torch at module level.

Pixel cross-attention. Pixel ``i`` attends from its ``n_q_heads`` queries to the tokens
``tokens[cu[i]:cu[i + 1]]``, projected to ``n_kv_heads`` keys and values (grouped-query). The
Triton kernel rounds the projected keys and values, and the softmax weights, to the compute dtype
(bf16) and accumulates every product in fp32. Here every product is formed in fp32 from operands
already rounded to the compute dtype, so the result differs from the kernel only by summation order.
Two layouts compute the same segment softmax:

* ``"bucketed"`` (default): pixels are grouped by token count rounded up to a power of two, and
  each group is one batched matmul over its padded token lists, masked. Padding is less than 2x.
* ``"scatter"``: per-token scores, the per-pixel maximum by ``scatter_reduce(amax)``, the
  denominators and the weighted values by ``index_add``. It forms a per-token, per-head copy of the
  values, so it moves ``n_q_heads / n_kv_heads`` times more memory; it is the plain reference.

Disk attention. Queries are taken in blocks of 128 consecutive tokens (HEALPix nest order keeps a
block compact). Each block attends to the union of its queries' disks, gathered as a padded key
list, with the per-query disk as a boolean mask: ``scaled_dot_product_attention`` per block. The
disk test is flex's own predicate, ``dot(xyz_q, xyz_k) >= cos(radius)`` in float32.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import types

import torch
import torch.nn.functional as F

#: The HealDA revision whose internals :func:`install` patches (Earth2Studio 1.0.0's pin).
HEALDA_REVISION = "300366c9576ed1f29ef28f7f357e7a0ac27b6b73"

LOG2E = 1.4426950408889634

# Work per tile: score elements (fp32) of one pixel-attention group, and key rows of one
# disk-attention chunk. They bound the transient memory, not the result.
PIXEL_SCORE_BUDGET = 1 << 26
PIXEL_TOKEN_SPAN = 1 << 20
DISK_BLOCK = 128
FILM_ROWS = 1 << 19  # observation rows per FiLM conditioning MLP call
DISK_SCORE_BUDGET = 1 << 29  # score elements per SDPA chunk (bt x blocks x heads x 128 x keys)


def _no_autocast(device_type: str):
    """The kernels choose their own dtypes, as the CUDA kernels do under autocast."""
    if device_type in ("cuda", "cpu", "mps", "xpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


# --------------------------------------------------------------------------------------------
# Ragged grouped-query pixel cross-attention
# --------------------------------------------------------------------------------------------

def _check_pixel_args(Q, tokens, W_k, W_v, B_v, n_kv_heads):
    n_q_heads, d_head = Q.shape[1], Q.shape[2]
    if n_kv_heads < 1 or n_q_heads % n_kv_heads:
        raise ValueError(f"n_q_heads={n_q_heads} must be a multiple of n_kv_heads={n_kv_heads}")
    kv_dim = n_kv_heads * d_head
    if W_k.shape != (kv_dim, tokens.shape[1]) or W_v.shape != (kv_dim, tokens.shape[1]):
        raise ValueError(f"expected W_k/W_v of shape {(kv_dim, tokens.shape[1])}, got "
                         f"{tuple(W_k.shape)} and {tuple(W_v.shape)}")
    if B_v is not None and B_v.shape != (kv_dim,):
        raise ValueError(f"expected B_v of shape {(kv_dim,)}, got {tuple(B_v.shape)}")


def _project(tokens, W, bias, compute):
    """fp32 product of compute-dtype operands, plus an fp32 bias, rounded to the compute dtype
    (the kernel's ``tl.dot(tokens, W.T)`` then ``.to(COMPUTE_DTYPE)``), returned as fp32."""
    out = tokens.to(compute).float() @ W.to(compute).float().t()
    if bias is not None:
        out = out + bias.float()
    return out.to(compute).float()


def pixel_attention(Q, tokens, W_k, W_v, cu_seqlens_k, n_kv_heads=1, scale=None, B_v=None,
                    force_fp32=False, group_map=None, *, method="bucketed"):
    """Ragged grouped-query attention, ``(P, n_q_heads, d) -> (P, n_q_heads, d)`` in ``Q.dtype``.

    Same signature and contract as HealDA's Triton ``pixel_attention``: pixel ``i`` attends to
    ``tokens[cu_seqlens_k[i]:cu_seqlens_k[i + 1]]`` projected by ``W_k`` and ``W_v`` (+ ``B_v``);
    a pixel with no tokens gives zeros. ``group_map`` only schedules the Triton kernel and is
    ignored. The key bias is not an argument, as in the kernel: softmax cancels it.
    Inference only: it runs under ``no_grad``, so it gives no gradients (the Triton op does).
    """
    del group_map
    _check_pixel_args(Q, tokens, W_k, W_v, B_v, n_kv_heads)
    if scale is None:
        scale = 1.0 / math.sqrt(Q.shape[-1])
    if method not in ("bucketed", "scatter"):
        raise ValueError(f"method must be 'bucketed' or 'scatter', got {method!r}")
    out = torch.zeros_like(Q)
    if tokens.shape[0] == 0 or Q.shape[0] == 0:
        return out
    with _no_autocast(Q.device.type), torch.no_grad():
        compute = torch.float32 if force_fp32 else torch.bfloat16
        n_pixels, n_q_heads, d_head = Q.shape
        q = Q.view(n_pixels, n_kv_heads, n_q_heads // n_kv_heads, d_head)
        cu = cu_seqlens_k.to("cpu", torch.int64)
        run = _pixel_bucketed if method == "bucketed" else _pixel_scatter
        for first, last in _pixel_spans(cu, PIXEL_TOKEN_SPAN):
            start, end = int(cu[first]), int(cu[last])
            if end == start:
                continue
            K = _project(tokens[start:end], W_k, None, compute).view(end - start, n_kv_heads, d_head)
            V = _project(tokens[start:end], W_v, B_v, compute).view(end - start, n_kv_heads, d_head)
            run(out, q, K, V, cu, first, last, scale, compute)
    return out


def _pixel_spans(cu, budget):
    """Consecutive pixel ranges ``[first, last)`` holding about ``budget`` tokens each (a
    single pixel with more is a span of its own)."""
    n = cu.shape[0] - 1
    first = 0
    while first < n:
        limit = int(cu[first]) + budget
        last = int(torch.searchsorted(cu, limit, right=True)) - 1
        last = min(max(last, first + 1), n)
        yield first, last
        first = last


def _pixel_bucketed(out, q, K, V, cu, first, last, scale, compute):
    counts = (cu[first + 1:last + 1] - cu[first:last])
    nonempty = torch.nonzero(counts, as_tuple=True)[0]
    if nonempty.numel() == 0:
        return
    lengths = counts[nonempty]
    # Bucket by count rounded up to a power of two
    width = torch.pow(2, torch.ceil(torch.log2(lengths.double()))).long()
    device = q.device
    n_q_heads = q.shape[1] * q.shape[2]
    base = int(cu[first])
    for L in torch.unique(width).tolist():
        rows = nonempty[width == L]
        step = max(1, PIXEL_SCORE_BUDGET // (L * n_q_heads))
        span = torch.arange(L, device=device)
        for i in range(0, rows.numel(), step):
            local = rows[i:i + step]
            pixels = (local + first).to(device)
            begin = (cu[local + first] - base).to(device)
            count = counts[local].to(device)
            valid = span[None, :] < count[:, None]
            index = torch.where(valid, begin[:, None] + span[None, :], 0)
            keys = K[index]                       # (R, L, kv, d)
            values = V[index]
            scores = torch.einsum("rkqd,rlkd->rkql", q[pixels].to(compute).float(), keys) * (scale * LOG2E)
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
            weights = torch.exp2(scores - scores.amax(-1, keepdim=True))
            total = weights.sum(-1, keepdim=True)
            attended = torch.einsum("rkql,rlkd->rkqd", weights.to(compute).float(), values)
            out[pixels] = (attended / total).reshape(-1, n_q_heads, q.shape[-1]).to(out.dtype)


def _pixel_scatter(out, q, K, V, cu, first, last, scale, compute):
    device = q.device
    counts = (cu[first + 1:last + 1] - cu[first:last]).to(device)
    n_span = last - first
    segment = torch.repeat_interleave(torch.arange(n_span, device=device), counts)
    kv, per_kv, d_head = q.shape[1], q.shape[2], q.shape[3]
    chunk = max(1, PIXEL_SCORE_BUDGET // (kv * per_kv * d_head))
    # Pass 1: the per-pixel maximum of the scaled scores (log2 domain)
    peak = torch.full((n_span, kv, per_kv), float("-inf"), device=device)
    for i in range(0, segment.numel(), chunk):
        seg = segment[i:i + chunk]
        scores = torch.einsum("nkqd,nkd->nkq", q[seg + first].to(compute).float(), K[i:i + chunk]) * (scale * LOG2E)
        peak.scatter_reduce_(0, seg[:, None, None].expand_as(scores), scores, "amax")
    # Pass 2: denominators and weighted values
    total = torch.zeros((n_span, kv, per_kv), device=device)
    acc = torch.zeros((n_span, kv, per_kv, d_head), device=device)
    for i in range(0, segment.numel(), chunk):
        seg = segment[i:i + chunk]
        scores = torch.einsum("nkqd,nkd->nkq", q[seg + first].to(compute).float(), K[i:i + chunk]) * (scale * LOG2E)
        weights = torch.exp2(scores - peak[seg])
        total.index_add_(0, seg, weights)
        acc.index_add_(0, seg, weights.to(compute).float()[..., None] * V[i:i + chunk, :, None, :])
    filled = counts > 0
    rows = torch.nonzero(filled, as_tuple=True)[0]
    result = (acc[rows] / total[rows][..., None]).reshape(-1, kv * per_kv, d_head)
    out[rows + first] = result.to(out.dtype)


# --------------------------------------------------------------------------------------------
# Disk spatial attention
# --------------------------------------------------------------------------------------------

class DiskNeighbours:
    """Per query block, the keys inside any of its queries' disks, and each query's own disk.

    ``keys``: (blocks, U) int64 key index per block, padded with 0; ``mask``: (blocks, B, U) bool,
    True where key ``keys[b, u]`` is inside query ``b * B + i``'s disk (False on padding and on
    the queries past the end in the last block).
    """

    def __init__(self, xyz: torch.Tensor, radius_deg: float, block: int = DISK_BLOCK):
        xyz = xyz.to("cpu", torch.float32)
        n = xyz.shape[0]
        threshold = torch.tensor(math.cos(math.radians(radius_deg)), dtype=torch.float32)
        n_blocks = -(-n // block)
        key_lists, masks = [], []
        for b in range(n_blocks):
            queries = xyz[b * block:(b + 1) * block]
            # Elementwise and summed in x, y, z order, as flex's mask_mod evaluates it
            inside = (queries[:, None, :] * xyz[None, :, :]).sum(-1) >= threshold
            keys = torch.nonzero(inside.any(0), as_tuple=True)[0]
            key_lists.append(keys)
            masks.append(inside[:, keys])
        width = max(k.numel() for k in key_lists)
        self.counts = torch.tensor([k.numel() for k in key_lists], dtype=torch.int64)
        self.keys = torch.zeros((n_blocks, width), dtype=torch.int64)
        self.mask = torch.zeros((n_blocks, block, width), dtype=torch.bool)
        for b, (keys, inside) in enumerate(zip(key_lists, masks)):
            self.keys[b, :keys.numel()] = keys
            self.mask[b, :inside.shape[0], :keys.numel()] = inside
        self.n_tokens, self.block, self.radius_deg = n, block, radius_deg
        self._device = {}

    def on(self, device):
        key = str(device)
        if key not in self._device:
            self._device[key] = (self.keys.to(device), self.mask.to(device))
        return self._device[key]

    def dense_mask(self) -> torch.Tensor:
        """(N, N) bool: the full mask (tests and checks only)."""
        dense = torch.zeros((self.n_tokens, self.n_tokens), dtype=torch.bool)
        for b in range(self.keys.shape[0]):
            first, last = b * self.block, min((b + 1) * self.block, self.n_tokens)
            used = int(self.counts[b])
            dense[first:last, self.keys[b, :used]] = self.mask[b, :last - first, :used]
        return dense


def healpix_xyz(num_tokens: int, pixel_order: str) -> torch.Tensor:
    """Unit vectors of a HEALPix map's pixel centres in HealDA's token order, float32, computed
    as ``healpix_disk_block_mask`` computes them."""
    import earth2grid
    from healda.observations.types import healpix_pixel_order
    nside = int(round(math.sqrt(num_tokens / 12)))
    level = int(round(math.log2(nside)))
    if 12 * nside * nside != num_tokens or 2 ** level != nside:
        raise ValueError(f"{num_tokens} tokens is not a HEALPix map with a power-of-two nside")
    grid = earth2grid.healpix.Grid(level, pixel_order=healpix_pixel_order(pixel_order))
    lon = torch.deg2rad(torch.as_tensor(grid.lon, dtype=torch.float32))
    lat = torch.deg2rad(torch.as_tensor(grid.lat, dtype=torch.float32))
    return torch.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], dim=1)


_NEIGHBOURS: dict = {}


def disk_neighbours(num_tokens: int, radius_deg: float, pixel_order: str) -> DiskNeighbours:
    key = (num_tokens, float(radius_deg), pixel_order)
    if key not in _NEIGHBOURS:
        _NEIGHBOURS[key] = DiskNeighbours(healpix_xyz(num_tokens, pixel_order), radius_deg)
    return _NEIGHBOURS[key]


def disk_attention(q, k, v, neighbours: DiskNeighbours):
    """Masked attention of ``q``, ``k``, ``v`` (BT, H, X, D) over each query's disk, (BT, H, X, D)."""
    bt, heads, n, d = q.shape
    if n != neighbours.n_tokens:
        raise ValueError(f"neighbour lists are for {neighbours.n_tokens} tokens, got {n}")
    keys, mask = neighbours.on(q.device)
    block = neighbours.block
    n_blocks, width = keys.shape
    pad = n_blocks * block - n
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
    out = torch.empty_like(q)
    step = max(1, DISK_SCORE_BUDGET // (bt * heads * block * width))
    for b0 in range(0, n_blocks, step):
        b1 = min(b0 + step, n_blocks)
        nb = b1 - b0
        qc = q[:, :, b0 * block:b1 * block].reshape(bt, heads, nb, block, d)
        qc = qc.permute(0, 2, 1, 3, 4).reshape(bt * nb, heads, block, d)
        index = keys[b0:b1].reshape(-1)
        kc = k[:, :, index].reshape(bt, heads, nb, width, d).permute(0, 2, 1, 3, 4)
        vc = v[:, :, index].reshape(bt, heads, nb, width, d).permute(0, 2, 1, 3, 4)
        kc = kc.reshape(bt * nb, heads, width, d)
        vc = vc.reshape(bt * nb, heads, width, d)
        mc = mask[b0:b1][None, :, None].expand(bt, nb, 1, block, width).clone()
        # The padded queries of a last partial block have an empty mask; give them key 0 so
        # their (discarded) rows stay finite.
        if pad and b1 == n_blocks:
            mc[:, -1, :, block - pad:, 0] = True
        mc = mc.reshape(bt * nb, 1, block, width)
        oc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mc)
        out[:, :, b0 * block:b1 * block] = (
            oc.reshape(bt, nb, heads, block, d).permute(0, 2, 1, 3, 4).reshape(bt, heads, nb * block, d))
    return out[:, :, :n] if pad else out


# --------------------------------------------------------------------------------------------
# Observation featurization
# --------------------------------------------------------------------------------------------

def featurize(columns, order, centers=None, hpx_level=None):
    """Torch form of HealDA's Triton ``features.featurize``: the output id columns and the bf16
    metadata of the rows ``order`` (or all rows), from ``compute_unified_metadata`` and, with
    ``centers``, ``position_features``, both computed in float32 and rounded to bf16 once."""
    from healda.observations.preprocessing import features
    for name, dtype in features.INPUT_COLUMNS.items():
        if columns[name].dtype != dtype:
            raise TypeError(f"{name} is {columns[name].dtype}, expected {dtype}")

    def take(name):
        values = columns[name]
        if values.dtype == torch.uint16:
            values = values.int()
        return values if order is None else values[order]

    with _no_autocast(columns["latitude"].device.type):
        out = {name: take(name).to(dtype) for name, dtype in features.OUTPUT_COLUMNS.items()}
        lon, lat = take("longitude"), take("latitude")
        meta = features.compute_unified_metadata(
            take("target_time_sec"), lon=lon, lat=lat, time=take("absolute_obs_time"),
            height=take("height"), pressure=take("pressure"), scan_angle=take("scan_angle"),
            sat_zenith_angle=take("sat_zenith_angle"), sol_zenith_angle=take("sol_zenith_angle"))
        if centers is not None:
            meta = torch.cat([meta, features.position_features(lon, lat, centers[0], centers[1],
                                                               hpx_level)], dim=1)
    return out, meta.bfloat16()


# --------------------------------------------------------------------------------------------
# Installation into the pinned HealDA
# --------------------------------------------------------------------------------------------

def _triton_stub():
    """A stand-in ``triton`` package for hosts that have none (macOS), so HealDA's modules that
    define Triton kernels next to torch code still import. Defining a kernel works; launching
    one raises, naming the kernel, so a path this module does not replace fails loudly."""

    class _Anything:
        def __init__(self, name):
            self._name = name

        def __getattr__(self, attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return _Anything(f"{self._name}.{attr}")

        def __call__(self, *args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return _Kernel(args[0])
            return _Anything(f"{self._name}()")

        def __getitem__(self, item):
            return self

    class _Kernel:
        def __init__(self, fn):
            self.fn = fn
            self.__name__ = getattr(fn, "__name__", "kernel")

        def __getitem__(self, grid):
            return self

        def __call__(self, *args, **kwargs):
            raise RuntimeError(f"Triton kernel {self.__name__} has no form on this host; "
                               "woof.healda_torch should have replaced its caller")

    def module(name):
        mod = types.ModuleType(name)
        # A spec, so importlib.util.find_spec("triton") answers instead of raising while stubbed
        import importlib.machinery
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        def attribute(attr):
            if attr.startswith("__"):
                # Module protocol probes (inspect reads __file__) must see a plain module
                raise AttributeError(attr)
            return _Anything(f"{name}.{attr}")

        mod.__getattr__ = attribute
        mod.__path__ = []
        mod.__woof_stub__ = True
        return mod

    names = ["triton", "triton.language", "triton.language.extra",
             "triton.language.extra.libdevice", "triton.runtime", "triton.testing"]
    stubs = {name: module(name) for name in names}
    stubs["triton"].jit = lambda fn=None, **kw: _Kernel(fn) if fn is not None else _Kernel
    stubs["triton"].autotune = lambda *a, **k: (lambda fn: fn)
    stubs["triton"].heuristics = lambda *a, **k: (lambda fn: fn)
    stubs["triton"].cdiv = lambda a, b: -(-a // b)
    stubs["triton"].language = stubs["triton.language"]
    stubs["triton.language"].extra = stubs["triton.language.extra"]
    stubs["triton.language.extra"].libdevice = stubs["triton.language.extra.libdevice"]
    stubs["triton.language"].constexpr = lambda value=None: value
    return stubs


def _have_triton() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return not getattr(sys.modules.get("triton"), "__woof_stub__", False)


def install(device_type: str, *, kernels: str = "auto") -> dict:
    """Patch HealDA so it runs on ``device_type`` without Triton, CuTe or compiled flex.

    ``kernels``: ``"torch"`` swaps every kernel this module covers for its torch form;
    ``"auto"`` does so off CUDA and changes nothing on CUDA. Call before
    ``healda.inference.load_da_model`` builds a network. Returns what was patched, for the receipt.
    """
    if kernels not in ("auto", "torch"):
        raise ValueError(f"kernels must be 'auto' or 'torch', got {kernels!r}")
    use_torch = kernels == "torch" or device_type != "cuda"
    report = {"device": device_type, "kernels": "torch" if use_torch else "upstream",
              "healda_revision": HEALDA_REVISION, "patched": []}
    if not use_torch:
        return report
    if _INSTALLED:
        # The patches are process-wide; a second call would stack the wrappers
        if _INSTALLED["device"] != device_type:
            raise RuntimeError(f"woof.healda_torch is installed for {_INSTALLED['device']}, not {device_type}")
        return dict(_INSTALLED)
    _check_revision()
    if not hasattr(os, "sched_getaffinity"):
        # healda.inference sizes its observation thread pool from the affinity mask (Linux only)
        os.sched_getaffinity = lambda pid: set(range(os.cpu_count() or 1))
        report["patched"].append("os.sched_getaffinity")
    # The torch forms loop in Python over data-dependent tiles and are never compiled. Off CUDA
    # (no Triton, so no inductor) nothing is; on CUDA the rest of the network still compiles,
    # without which it does not fit a 48 GB card.
    import torch._dynamo
    if device_type == "cuda":
        eager = torch._dynamo.disable
        report["patched"].append("torch.compile kept, torch forms eager")
    else:
        torch._dynamo.config.disable = True
        eager = lambda fn: fn  # noqa: E731
        report["patched"].append("torch.compile off")

    stubbed = []
    if not _have_triton():
        # torch probes for Triton lazily; let it find none before the stub exists.
        import torch._functorch.aot_autograd  # noqa: F401
        import torch._inductor.codecache  # noqa: F401
        import torch._inductor.compile_fx  # noqa: F401
        from torch.utils._triton import has_triton
        has_triton()
        # Only while HealDA's modules import: they define Triton kernels beside torch code.
        for name, stub in _triton_stub().items():
            if name not in sys.modules:
                sys.modules[name] = stub
                stubbed.append(name)
        report["patched"].append("triton import stub (while healda imports)")
    try:
        import healda.inference as inference_module
        from healda.cli.train import TrainingLoop
        from healda.datasets.da import transform as transform_module
        from healda.models import attention as attention_module
        from healda.models import embedding as embedding_module
        from healda.models import hpx256_latlon
        from healda.models.obs_embedding import pixel_cross_attention as pixel_module
        from healda.observations.preprocessing import features as features_module
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)

    pixel_module.pixel_attention = eager(pixel_attention)
    pixel_module.ensure_pixel_attention_configs = lambda: None
    report["patched"].append("pixel cross-attention -> torch (bucketed segment softmax)")

    def prepare_block_mask(self, num_tokens, device):
        self._neighbours = disk_neighbours(num_tokens, self.radius_deg, self.pixel_order)
        self._neighbours.on(device)

    def disk_forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None,
                     **cross_attention_kwargs):
        del cross_attention_kwargs
        if encoder_hidden_states is not None or attention_mask is not None:
            raise NotImplementedError("DiskSpatialAttention is self-attention with its own mask")
        b, t, x, c = hidden_states.shape
        q, k, v = self._split_heads(self.qkv(hidden_states.reshape(b * t, x, c)))
        if q.dtype not in (torch.bfloat16, torch.float16):
            # Upstream's check: the network is trained and run in bf16; fp32 here means autocast is off
            raise TypeError(f"DiskSpatialAttention needs bf16/fp16, got {q.dtype}; enable "
                            "autocast(bfloat16)")
        neighbours = getattr(self, "_neighbours", None)
        if neighbours is None or neighbours.n_tokens != x:
            self.prepare_block_mask(x, hidden_states.device)
            neighbours = self._neighbours
        out = disk_attention(q, k, v, neighbours)
        out = out.transpose(1, 2).reshape(b * t, x, self.embed_dim)
        return self.dropout(self.proj(out)).reshape(b, t, x, c)

    attention_module.DiskSpatialAttention.prepare_block_mask = prepare_block_mask
    attention_module.DiskSpatialAttention.forward = eager(disk_forward)
    report["patched"].append("disk spatial attention -> neighbour-list SDPA")

    features_module.featurize = eager(featurize)
    transform_module.TransformV2._sort_on_device = _sort_on_device
    report["patched"].append("observation featurization -> torch, chunked tokenization on any GPU")

    upstream_network = TrainingLoop.get_network

    def get_network(self, *args, **kwargs):
        # The FiLM tokenizer's fused Triton MLP has a pure-torch path with the same parameters
        net = upstream_network(self, *args, **kwargs)
        for module in net.modules():
            if getattr(module, "use_fused_mlp", False):
                module.use_fused_mlp = False
        return net

    TrainingLoop.get_network = get_network
    from healda.models.obs_embedding import point_embed_v2
    upstream_film = point_embed_v2.ObsTokenizerFiLM.forward

    def film_forward(self, obs):
        if self.use_fused_mlp:
            return upstream_film(self, obs)
        return film_tokens(self, obs)

    point_embed_v2.ObsTokenizerFiLM.forward = eager(film_forward)
    report["patched"].append("FiLM tokenizer -> pure-torch MLP, FILM_ROWS rows at a time")

    if device_type != "cuda":
        upstream_zenith = embedding_module.solar_zenith_cosine

        def solar_zenith_cosine(timestamp, lat, lon):
            # float64 throughout, as upstream: on the host when the device has no float64 (MPS)
            if lat.device.type == "mps":
                return upstream_zenith(timestamp.cpu(), lat.cpu(), lon.cpu()).to(lat.device)
            return upstream_zenith(timestamp, lat, lon)

        embedding_module.solar_zenith_cosine = solar_zenith_cosine
        hpx256_latlon.solar_zenith_cosine = solar_zenith_cosine
        report["patched"].append("solar zenith in float64 on the host")
        inference_module.DAModel._forward = _forward_with_autocast(inference_module.DAModel._forward)
        report["patched"].append(f"bf16 autocast on {device_type}")
    _INSTALLED.update(report)
    return report


_INSTALLED: dict = {}


def film_tokens(tokenizer, obs):
    """``ObsTokenizerFiLM``'s pure-torch path (HealDA 300366c) ``FILM_ROWS`` rows at a time.

    Upstream's own path builds the whole conditioning and MLP hidden layer at once: for a 4 M-row
    tokenization chunk that is tens of GiB (CUDA ran out of memory on a 48 GB card). Row-wise, so
    the result is the same."""
    channel_ids, platform_ids = tokenizer._channel_and_platform_ids(obs)
    n = obs.obs.shape[0]
    out = None
    for start in range(0, max(n, 1), FILM_ROWS):
        rows = slice(start, start + FILM_ROWS)
        parts = [obs.float_metadata[rows], tokenizer.embed_table(obs.obs_type[rows]),
                 tokenizer.channel_embedding(channel_ids[rows])]
        if tokenizer.use_platform_embedding:
            if platform_ids is None:
                raise ValueError("platform embedding requires platform ids")
            parts.append(tokenizer.platform_embedding(platform_ids[rows]))
        alpha, beta = tokenizer.cond_mlp(torch.cat(parts, dim=-1)).chunk(2, dim=-1)
        # In the MLP's dtype (bf16 under autocast), as the fused kernel returns them: the fp32
        # observations would otherwise promote the whole token table to fp32 (2x its memory).
        tokens = (alpha.float() * obs.obs[rows].float().unsqueeze(-1) + beta.float()).to(alpha.dtype)
        if out is None:
            out = tokens.new_empty((n,) + tuple(tokens.shape[1:]))
        out[rows] = tokens
    return out


def _check_revision():
    """Refuse a HealDA other than the pinned one: the patches replace its internals by name."""
    from importlib import metadata
    try:
        direct = metadata.distribution("healda").read_text("direct_url.json") or ""
    except metadata.PackageNotFoundError as error:
        raise RuntimeError("healda is not installed") from error
    if HEALDA_REVISION not in direct and os.environ.get("WOOF_HEALDA_ANY_REVISION") != "1":
        raise RuntimeError(f"woof.healda_torch patches HealDA {HEALDA_REVISION[:12]}; the installed "
                           f"healda is not that revision ({direct.strip()[:200] or 'no direct_url'}). "
                           "Set WOOF_HEALDA_ANY_REVISION=1 to patch it anyway")


def _forward_with_autocast(forward):
    """``DAModel._forward`` with HealDA's bf16 autocast on a non-CUDA device too.

    Upstream enables autocast only for ``device.type == 'cuda'``; the analysis is trained and run
    in bf16, so the same autocast is opened around the call on MPS and CPU.
    """
    def wrapped(self, times, frames):
        if self.device.type == "cuda" or not self.loop.bf16:
            return forward(self, times, frames)
        # Upstream opens ``torch.autocast(..., enabled=device.type == "cuda" and bf16)`` around the
        # tokenizer and the network; an outer autocast would be switched off again inside those
        # blocks, so the call's autocast is the one that is enabled, for this call only.
        original = torch.autocast
        device_type = self.device.type

        def autocast(*args, **kwargs):
            if kwargs.get("device_type") == device_type and kwargs.get("dtype") == torch.bfloat16:
                kwargs["enabled"] = True
            return original(*args, **kwargs)

        torch.autocast = autocast
        try:
            return forward(self, times, frames)
        finally:
            torch.autocast = original
    return wrapped


def _sort_on_device(self, unsorted, lengths, device, tokenize=None):
    """``TransformV2._sort_on_device`` (HealDA 300366c) with its CUDA branch taken on any
    accelerator: pixel-sorted, featurized and, under ``tokenize``, tokenized a chunk at a time,
    so the whole-table metadata and tokens never exist at once. Pixel centres come from a
    float64 table of the grid's pixels built on the host (MPS has no float64)."""
    from healda.datasets.da import transform as T
    lengths = lengths.to(device, non_blocking=True)
    ang2pix, _ = self._pixel_ops(device, unsorted["latitude"].shape[0])
    pix = ang2pix(unsorted["longitude"], unsorted["latitude"]).int()
    order = packing = None
    if self.attention_prepack:
        order, packing = T.pixel_packing(pix, lengths, self.hpx_level, self.pixel_order,
                                         build_group_map=self.build_attention_group_map)
    if pix.device.type == "cpu":
        if order is not None:
            obs_tensors = {key: T._indexable(unsorted.pop(key))[order] for key in list(unsorted)}
            pix = pix[order]
        else:
            obs_tensors = unsorted
        return obs_tensors, lengths, pix, packing
    if order is not None:
        pix = pix[order]
    centers = None
    if self.features_position:
        table = self._device.get(("pixel_centres", str(device)), lambda: _pixel_centres(self, device))
        centers = table[0][pix.long()], table[1][pix.long()]
    if tokenize is not None:
        obs_tensors = self._featurize_and_tokenize(unsorted, order, centers, pix, lengths,
                                                   packing, device, tokenize)
    else:
        obs_tensors, meta = T.features.featurize(unsorted, order, centers, self.hpx_level)
        obs_tensors["float_metadata"] = meta
    unsorted.clear()
    return obs_tensors, lengths, pix, packing


def _pixel_centres(transform, device):
    grid = transform._grid
    pixels = torch.arange(grid.shape[0], dtype=torch.int64)
    lon, lat = grid.pix2ang(pixels)          # float64 on the host, as the CUDA path computes it
    return lon.float().to(device), lat.float().to(device)
