"""Check woof.healda_torch's torch kernels against HealDA v2's CUDA kernels, on a CUDA host.

Run with the Earth2Studio interpreter that has the ``da-healda-v2`` extra (healda, earth2grid,
triton) on a CUDA card:

    $WOOF_EARTH2_PYTHON tools/healda_kernel_parity.py --checkpoint healda_v2.checkpoint \\
        --out parity.json

Each check feeds the same inputs to the CUDA kernel HealDA runs and to its torch form, with the
real network's layers and weights when ``--checkpoint`` is given:

* pixel cross-attention: Triton ``pixel_attention`` vs ``healda_torch.pixel_attention`` (both
  layouts), and both against a float64 reference on a subset of pixels;
* disk spatial attention: the module's compiled ``flex_attention`` forward vs the neighbour-list
  SDPA forward, and the block mask's predicate on the card vs the host neighbour lists;
* featurization: Triton ``featurize`` vs the torch form (ids exactly, metadata in bf16 ulps);
* FiLM tokenizer: the fused Triton MLP vs the pure-torch path, under bf16 autocast.

The tolerances each check is held to are in ``TOLERANCES``; the report gives every measured error.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import torch

TOLERANCES = {
    # max |torch - CUDA| / max |CUDA|. Outputs are bf16 (2^-8 relative rounding); the two
    # sides round the same intermediates and differ in fp32 summation order only.
    "pixel_attention_rel_max": 1.0e-2,
    # The torch form is held to the float64 truth as tightly as the Triton kernel is
    "pixel_attention_vs_truth_ratio": 1.5,
    "disk_attention_rel_max": 2.0e-2,
    # Disk membership pairs that differ between the card's predicate and the host lists
    "disk_mask_mismatch_fraction": 1.0e-6,
    "featurize_ids_mismatches": 0,
    # Metadata elements differing by more than one bf16 ulp
    "featurize_meta_beyond_one_ulp": 0,
    "film_rel_max": 2.0e-2,
}


def _load_healda_torch():
    path = Path(__file__).resolve().parents[1] / "woof" / "healda_torch.py"
    spec = importlib.util.spec_from_file_location("woof_healda_torch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rel(a, b):
    a, b = a.float(), b.float()
    scale = b.abs().max().clamp_min(1e-30)
    return {"rel_max": float((a - b).abs().max() / scale),
            "rel_rms": float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30))}


def _counts(n_pixels, total, gen):
    """Skewed per-pixel token counts: most pixels empty, a heavy tail, as the analysis has."""
    occupied = torch.rand(n_pixels, generator=gen) < 0.45
    weights = torch.exp(torch.randn(n_pixels, generator=gen) * 1.6) * occupied
    counts = torch.floor(weights / weights.sum() * total).long()
    counts[torch.argmax(weights)] += 3000  # one very large pixel
    return counts


def check_pixel(ht, layer, device, n_pixels, total_tokens, seed):
    from healda.models.kernels import triton_pixel_attention as tpa
    gen = torch.Generator().manual_seed(seed)
    counts = _counts(n_pixels, total_tokens, gen)
    cu = torch.zeros(n_pixels + 1, dtype=torch.int32)
    cu[1:] = counts.cumsum(0).int()
    n_tokens = int(cu[-1])
    hidden = torch.randn(n_pixels, layer.input_dim, generator=gen).to(device, torch.bfloat16)
    tokens = torch.randn(n_tokens, layer.token_dim, generator=gen).to(device, torch.bfloat16)
    cu = cu.to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Q = layer.q_proj(hidden).view(n_pixels, layer.n_q_heads, layer.d_head).contiguous()
    args = (Q, tokens, layer.k_proj.weight, layer.v_proj.weight, cu)
    kwargs = dict(n_kv_heads=layer.n_kv_heads, scale=layer.scale, B_v=layer.v_proj.bias)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    cuda_out = tpa.pixel_attention(*args, **kwargs)
    torch.cuda.synchronize()
    cuda_seconds = time.perf_counter() - begin
    result = {"pixels": n_pixels, "tokens": n_tokens, "max_tokens_per_pixel": int(counts.max()),
              "empty_pixels": int((counts == 0).sum()), "cuda_seconds": round(cuda_seconds, 4)}
    for method in ("bucketed", "scatter"):
        begin = time.perf_counter()
        out = ht.pixel_attention(*args, **kwargs, method=method)
        torch.cuda.synchronize()
        result[method] = {**_rel(out, cuda_out), "seconds": round(time.perf_counter() - begin, 4),
                          "empty_rows_zero": bool((out[counts.to(device) == 0] == 0).all())}
    # Both against float64 on a subset that includes the largest pixel
    subset = torch.cat([torch.nonzero(counts > 0).flatten()[:1500], torch.argmax(counts)[None]])
    truth = _truth(Q, tokens, layer, cu.cpu(), subset)
    out = ht.pixel_attention(*args, **kwargs)
    result["cuda_vs_truth"] = _rel(cuda_out[subset.to(device)].double(), truth)
    result["torch_vs_truth"] = _rel(out[subset.to(device)].double(), truth)
    result["pass"] = (max(result[m]["rel_max"] for m in ("bucketed", "scatter"))
                      <= TOLERANCES["pixel_attention_rel_max"]
                      and result["torch_vs_truth"]["rel_max"] <= TOLERANCES["pixel_attention_vs_truth_ratio"]
                      * max(result["cuda_vs_truth"]["rel_max"], 1e-6)
                      and all(result[m]["empty_rows_zero"] for m in ("bucketed", "scatter")))
    return result


def _truth(Q, tokens, layer, cu, subset):
    kv, d = layer.n_kv_heads, layer.d_head
    per = layer.n_q_heads // kv
    Wk = layer.k_proj.weight.double()
    Wv = layer.v_proj.weight.double()
    bv = None if layer.v_proj.bias is None else layer.v_proj.bias.double()
    out = torch.zeros(len(subset), layer.n_q_heads, d, dtype=torch.float64, device=Q.device)
    for row, p in enumerate(subset.tolist()):
        tok = tokens[int(cu[p]):int(cu[p + 1])].double()
        K = (tok @ Wk.t()).view(-1, kv, d)
        V = tok @ Wv.t()
        V = (V + bv if bv is not None else V).view(-1, kv, d)
        q = Q[p].double().view(kv, per, d)
        w = torch.softmax(torch.einsum("kqd,nkd->kqn", q, K) * layer.scale, dim=-1)
        out[row] = torch.einsum("kqn,nkd->kqd", w, V).reshape(layer.n_q_heads, d)
    return out


def check_disk(ht, module, upstream_forward, upstream_prepare, device, frames, seed):
    gen = torch.Generator().manual_seed(seed)
    n = 12 * 4 ** 6
    hidden = torch.randn(1, frames, n, module.embed_dim, generator=gen).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        # install() turned dynamo off for the torch forms; the upstream forward is the compiled
        # flex_attention one, which without dynamo falls back to a dense N x N score matrix.
        with torch._dynamo.config.patch(disable=False):
            upstream_prepare(module, n, device)
            torch.cuda.synchronize()
            upstream_forward(module, hidden)  # compile outside the timing
            torch.cuda.synchronize()
            begin = time.perf_counter()
            cuda_out = upstream_forward(module, hidden)
            torch.cuda.synchronize()
        cuda_seconds = time.perf_counter() - begin
        module._neighbours = None
        begin = time.perf_counter()
        out = module(hidden)
        torch.cuda.synchronize()
        torch_seconds = time.perf_counter() - begin
    neighbours = module._neighbours
    result = {"tokens": n, "frames": frames, "heads": module.num_heads, "head_dim": module.head_dim,
              "radius_deg": module.radius_deg, "pixel_order": module.pixel_order,
              "keys_per_block_max": int(neighbours.keys.shape[1]),
              "keys_per_query_mean": float(neighbours.mask.sum() / n),
              "cuda_seconds": round(cuda_seconds, 4), "torch_seconds": round(torch_seconds, 4),
              **_rel(out, cuda_out)}
    # The block mask's predicate evaluated on the card, as flex's mask_mod evaluates it. The
    # coordinates are this module's (host-computed) ones, so this checks the dot-product test and
    # the list bookkeeping; a point that upstream's on-card float32 coordinates would put on the
    # other side of the 14 degree boundary shows only in the attention rel_max above.
    xyz = ht.healpix_xyz(n, module.pixel_order).to(device)
    threshold = math.cos(math.radians(module.radius_deg))
    host = neighbours.dense_mask().to(device)
    mismatches = 0
    for start in range(0, n, 2048):
        card = (xyz[start:start + 2048, None, :] * xyz[None, :, :]).sum(-1) >= threshold
        mismatches += int((card != host[start:start + 2048]).sum())
    result["mask_pairs"] = int(host.sum())
    result["mask_mismatches"] = mismatches
    result["pass"] = (result["rel_max"] <= TOLERANCES["disk_attention_rel_max"]
                      and mismatches <= TOLERANCES["disk_mask_mismatch_fraction"] * result["mask_pairs"])
    return result


def check_featurize(ht, upstream, device, n, seed):
    gen = torch.Generator().manual_seed(seed)
    target = 1_768_435_200
    conv = torch.rand(n, generator=gen) < 0.3
    nan = torch.tensor(float("nan"))
    columns = {
        "latitude": torch.rand(n, generator=gen) * 180 - 90,
        "longitude": torch.rand(n, generator=gen) * 360,
        "absolute_obs_time": (target + (torch.rand(n, generator=gen) * 6 - 3) * 3600).long() * 1_000_000_000,
        "target_time_sec": torch.full((n,), target, dtype=torch.int64),
        "height": torch.where(conv, torch.rand(n, generator=gen) * 20000, nan),
        "pressure": torch.where(conv, torch.rand(n, generator=gen) * 1000 + 10, nan),
        "scan_angle": torch.rand(n, generator=gen) * 100 - 50,
        "sat_zenith_angle": torch.rand(n, generator=gen) * 120 - 60,
        "sol_zenith_angle": torch.rand(n, generator=gen) * 160 + 10,
        "observation": torch.randn(n, generator=gen),
        "global_channel_id": torch.randint(0, 2000, (n,), generator=gen).to(torch.uint16),
        "local_channel_id": torch.randint(0, 600, (n,), generator=gen).to(torch.uint16),
        "platform_id": torch.randint(0, 40, (n,), generator=gen).to(torch.uint16),
        "observation_type": torch.randint(0, 300, (n,), generator=gen).to(torch.uint16),
    }
    columns = {k: v.to(device) for k, v in columns.items()}
    order = torch.randperm(n, generator=gen).to(device)
    center_lon = (columns["longitude"][order] + torch.randn(n, generator=gen).to(device) * 0.3) % 360
    center_lat = (columns["latitude"][order] + torch.randn(n, generator=gen).to(device) * 0.3).clamp(-90, 90)
    cuda_cols, cuda_meta = upstream(columns, order, (center_lon, center_lat), 6)
    cols, meta = ht.featurize(columns, order, (center_lon, center_lat), 6)
    ids = sum(int((cols[k] != cuda_cols[k]).sum()) for k in cuda_cols if k != "observation")
    obs_equal = bool(torch.equal(cols["observation"], cuda_cols["observation"]))
    a, b = meta.float(), cuda_meta.float()
    # One bf16 ulp, with an absolute floor: the Triton kernel's fast_sinf/fast_cosf differ from
    # torch's sin/cos by ~1e-6 absolute, which near a zero crossing is many relative ulps.
    ulp = torch.clamp(b.abs() * 2.0 ** -7, min=2.0 ** -14)
    beyond = int(((a - b).abs() > ulp * 1.0001).sum())
    result = {"rows": n, "id_mismatches": ids, "observation_equal": obs_equal,
              "meta_elements": int(b.numel()), "meta_exact_fraction": float((a == b).float().mean()),
              "meta_beyond_one_ulp": beyond, "meta_max_abs": float((a - b).abs().max())}
    result["pass"] = (ids <= TOLERANCES["featurize_ids_mismatches"] and obs_equal
                      and beyond <= TOLERANCES["featurize_meta_beyond_one_ulp"])
    return result, cols, meta


def check_film(tokenizer, device, cols, meta):
    from types import SimpleNamespace
    obs = SimpleNamespace(
        obs=cols["observation"], float_metadata=meta[:, :tokenizer.cond_mlp[0].in_features
                                                     - tokenizer.obs_type_embed_dim
                                                     - tokenizer.channel_embed_dim
                                                     - tokenizer.platform_embed_dim],
        obs_type=cols["observation_type"] % tokenizer.embed_table.num_embeddings,
        global_channel=cols["global_channel_id"] % tokenizer.channel_embedding.num_embeddings,
        local_channel=cols["local_channel_id"] % tokenizer.channel_embedding.num_embeddings,
        global_platform=cols["platform_id"], local_platform=cols["platform_id"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        tokenizer.use_fused_mlp = True
        fused = tokenizer(obs)
        tokenizer.use_fused_mlp = False
        plain = tokenizer(obs)
    result = {"rows": int(fused.shape[0]), "dim": int(fused.shape[1]),
              "fused_dtype": str(fused.dtype), "plain_dtype": str(plain.dtype), **_rel(plain, fused)}
    result["pass"] = result["rel_max"] <= TOLERANCES["film_rel_max"]
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, help="healda_v2.checkpoint (the network's layers)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pixel-tokens", type=int, default=20_000_000)
    parser.add_argument("--featurize-rows", type=int, default=2_000_000)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA card: it compares against HealDA's CUDA kernels")
    device = torch.device("cuda")
    ht = _load_healda_torch()
    import healda.inference as hi
    from healda.models import attention
    from healda.models.obs_embedding.pixel_cross_attention import PixelCrossAttention
    from healda.models.obs_embedding.point_embed_v2 import ObsTokenizerFiLM
    upstream_forward = attention.DiskSpatialAttention.forward
    upstream_prepare = attention.DiskSpatialAttention.prepare_block_mask
    # Built before install(): the layers under test are upstream's (check_film switches the fused
    # MLP itself).
    model = hi.load_da_model(args.checkpoint, "cpu")
    pixel = next(m for m in model.net.modules() if isinstance(m, PixelCrossAttention)).to(device)
    disk = next(m for m in model.net.modules() if isinstance(m, attention.DiskSpatialAttention)).to(device)
    film = next(m for m in model.net.modules() if isinstance(m, ObsTokenizerFiLM)).to(device)
    # Upstream featurize kept before install replaces the module attribute
    from healda.observations.preprocessing import features
    triton_featurize = features.featurize
    report = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0),
              "install": ht.install("cuda", kernels="torch"), "tolerances": TOLERANCES}
    n_pixels = args.frames * 12 * 4 ** 6
    report["pixel_attention"] = check_pixel(ht, pixel, device, n_pixels, args.pixel_tokens, args.seed)
    print(json.dumps({"pixel_attention": report["pixel_attention"]}), flush=True)
    report["disk_attention"] = check_disk(ht, disk, upstream_forward, upstream_prepare, device,
                                          args.frames, args.seed)
    print(json.dumps({"disk_attention": report["disk_attention"]}), flush=True)
    report["featurize"], cols, meta = check_featurize(ht, triton_featurize, device, args.featurize_rows, args.seed)
    print(json.dumps({"featurize": report["featurize"]}), flush=True)
    report["film_tokenizer"] = check_film(film, device, cols, meta)
    print(json.dumps({"film_tokenizer": report["film_tokenizer"]}), flush=True)
    report["pass"] = all(report[k]["pass"] for k in
                         ("pixel_attention", "disk_attention", "featurize", "film_tokenizer"))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pass": report["pass"]}))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
