"""Run one NVIDIA Earth-2 model through Earth2Studio and write its NetCDF.

Executed by the interpreter that has ``earth2studio`` installed (named by
``WOOF_EARTH2_PYTHON``), never imported by woof itself: it imports no
woof module, so the model runtime and its CUDA stack stay in their own
environment.  Every model-specific fact arrives on the command line from
the Earth-2 model table (``woof/authorities/earth2-models.v1.json``); this
file names no model.

    python earth2_runner.py REQUEST.json

REQUEST: {"model_class", "ic_class", "init", "steps", "output",
          "area": [south, west, north, east] (west/east in 0..360) or null}
Prints one JSON line: load and run seconds, peak GPU memory, output path.

Written against the Earth2Studio 1.x interfaces (DataArray fields and
coordinate signatures, explicit model state, ``set_rng``). The NetCDF frames
keep the layout the packaged profiles read (the 0.19 writer's encoding:
time in hours since 0001-01-01, integer lead hours), written here with
netCDF4 rather than Earth2Studio's IO backend, whose encoding is not part of
woof's profile contract.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, ExitStack
import json
import sys
import time


def select_batch_size(request, coords, *, free_bytes, total_bytes):
    """Estimate capacity after loading weights, using the row workspace budget."""
    import math
    policy = request.get("member_policy") or {}
    count = len(request["members"])
    limit = request.get("batch_size", policy.get("batch_size", 1))
    cap = count if limit in (None, "auto") else min(count, int(limit))
    if cap < 1:
        raise ValueError("Earth-2 batch size must be positive")
    native = policy.get("native_rng", {})
    serial_rng = bool(native and not native.get("state_initializer") and
                      (native.get("seed_attribute") or native.get("seed_method") or
                       native.get("generator") == "torch"))
    if serial_rng:
        cap = 1
    memory = policy.get("memory")
    estimate = {"free_bytes_after_model_load": int(free_bytes),
                "total_bytes": int(total_bytes), "requested_cap": cap,
                "native_rng_serial": serial_rng, "capacity_is_estimate": True}
    if memory:
        state = math.prod(max(1, size) for axis, size in _sizes(coords).items()
                          if axis not in ("batch", "ensemble")) * int(memory["element_bytes"])
        per_member = state * int(memory["resident_state_copies"])
        fixed = int(memory["workspace_bytes"]) + int(memory["reserve_bytes"]) + state
        capacity = (int(free_bytes) - fixed) // per_member
        if capacity < 1:
            # The row contract is an unmeasured allowance; it sizes BATCHES.
            # One member at a time is the sequential forward every single
            # forecast of this row already runs (FCN3: 72 h Helene on an RTX
            # 5090, 2026-10-19, peak 29.06 GiB), so the batch degrades to it
            # and the runner's measured peak goes in the receipt. A real
            # out-of-memory still fails loudly as one. Breakage it prevents:
            # an 18-member FCN3 batch was refused on the 32 GB card that runs
            # the same model's single forecasts (contract 29.95e9 B for one
            # member, 28.76e9 B free after weights).
            print(f"earth2 runner: row memory contract needs {fixed + per_member} B for one member "
                  f"and {free_bytes} B are free after weights; running members one at a time "
                  "(the row's single-forecast path) and recording the measured peak",
                  file=sys.stderr, flush=True)
            estimate.update(below_contract=True)
            capacity = 1
        cap = min(cap, capacity)
        estimate.update(state_bytes=state, per_member_bytes=per_member,
                        fixed_bytes=fixed, policy=memory)
    elif limit in (None, "auto") and not serial_rng:
        raise ValueError("automatic Earth-2 batching requires a row memory contract")
    estimate.update(batch_size=cap, sub_batches=(count + cap - 1) // cap)
    return cap, estimate


def _sizes(signature):
    """Axis lengths of an Earth2Studio 1.x coordinate signature, or of a plain
    mapping of axis labels (dynamic axes count as empty)."""
    if hasattr(signature, "sizes") and hasattr(signature, "dims"):
        dynamic = set(signature.attrs.get("earth2studio_dynamic_dims", ()))
        return {str(axis): (0 if axis in dynamic else int(size))
                for axis, size in signature.sizes.items()}
    return {str(axis): len(values) for axis, values in signature.items()}


def _labels(signature, axis):
    """The labels of one axis of a coordinate signature (DataArray or mapping)."""
    import numpy as np
    if hasattr(signature, "coords") and hasattr(signature, "dims"):
        return np.asarray(signature.coords[axis].values)
    return np.asarray(signature[axis])


def _torch_values(x):
    """A field's values as a torch tensor on its device, without a copy where possible."""
    import torch
    accessor = getattr(x, "e2s", None)
    if accessor is not None:
        return accessor.to_torch()[0]
    return torch.as_tensor(x.values)


def _with_values(tensor, like):
    """A field with ``like``'s labels and the tensor's values."""
    try:
        from earth2studio.utils.cupy import from_torch
    except ImportError:
        return like.copy(data=tensor.detach().cpu().numpy())
    return from_torch(tensor, like)


def _host_values(x):
    """A field's values as a NumPy array on the host (CuPy arrays are copied down)."""
    import numpy as np
    data = x.data
    if hasattr(data, "get") and not isinstance(data, np.ndarray):
        return data.get()
    if hasattr(data, "detach"):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def _native_rng_seed(model, native, seed):
    """Seed the model's own stream, Earth2Studio 1.x ``set_rng(seed, reset=True)``.

    ``seed_method`` may name an attribute path (``model.set_rng`` reaches the
    wrapped network's generator, which FCN3's noise state draws from).
    """
    target = model
    *path, method = native["seed_method"].split(".")
    for name in path:
        target = getattr(target, name)
    getattr(target, method)(seed=int(seed), reset=True)


def member_perturbation(model, policy, seeds):
    """Configure native noise or an Earth2Studio perturbation from TABLE DATA.

    Native models expose different RNG protocols. The table declares either a
    method plus a per-member state initializer, or the global torch generator.
    State initialization is rebound once per sub-batch, retaining the model's
    own iterator and forward path, including its stochastic time evolution.
    """
    import torch
    import earth2studio.perturbation as perturbations
    perturb = policy["perturbation"]
    operation = getattr(perturbations, perturb["class"])(**perturb.get("parameters", {}))
    scaled = scaled_noise(operation, perturb.get("amplitude_scale"))
    active_seeds = []
    native = policy.get("native_rng")
    if native and native.get("state_initializer"):
        original = getattr(model, native["state_initializer"])

        def initialize(num_ensemble, num_time):
            if num_ensemble != len(active_seeds):
                raise ValueError("native RNG member count differs from workflow batch")
            states = []
            for seed in active_seeds:
                _native_rng_seed(model, native, seed)
                original(1, num_time)
                states.append(getattr(model, native["state_attribute"])[0])
            setattr(model, native["state_attribute"], states)

        setattr(model, native["state_initializer"], initialize)

    def apply(x):
        active_seeds[:] = [int(seeds[int(index)]) for index in _labels(x, "ensemble")]
        if native and (native.get("seed_attribute") or
                       (native.get("seed_method") and not native.get("state_initializer"))):
            if len(active_seeds) != 1:
                raise ValueError("model-level native RNG requires batch_size=1 for per-member replay")
            if native.get("seed_attribute"):
                setattr(model, native["seed_attribute"], active_seeds[0])
            if native.get("seed_method") and not native.get("state_initializer"):
                _native_rng_seed(model, native, active_seeds[0])
        if native and native.get("generator") == "torch":
            if len(active_seeds) != 1:
                raise ValueError("global torch native RNG requires batch_size=1 for per-member replay")
            torch.manual_seed(active_seeds[0])
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(active_seeds[0])
        if policy["kind"] == "perturbation":
            # Each member draws alone under its own seed, so its noise does
            # not depend on the batch it ran in.
            values = _torch_values(x).clone()
            axis = list(x.dims).index("ensemble")
            for index, seed in enumerate(active_seeds):
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                member = x.isel(ensemble=slice(index, index + 1))
                values.narrow(axis, index, 1).copy_(_torch_values(scaled(member)))
            return _with_values(values, x)
        return scaled(x)
    return apply


def scaled_noise(operation, scale):
    """Give a perturbation's amplitude the units of each channel, from TABLE DATA.

    Earth2Studio's SphericalGaussian adds ``noise_amplitude`` times a unit
    random field in PHYSICAL units, the same number on every channel. With
    ``amplitude_scale: "channel_spatial_std"`` the amplitude is multiplied by
    each channel's spatial standard deviation in the state being perturbed, so
    0.001 means a thousandth of that field's own variability on every channel.
    Breakage it prevents: SFNO's single member (seed 333) got +-0.001 kg/kg on
    q50, 878 times that channel's normalisation std, and forecast 10-18 m/s
    winds at Kansas City from a 2.7 m/s calm by +6 h (a recorded run;
    the same state unperturbed gives 3.1 m/s against GFS's 4.4 m/s).
    """
    if scale is None:
        return operation
    if scale != "channel_spatial_std":
        raise ValueError(f"unknown perturbation amplitude_scale {scale!r}")
    import torch
    base = operation.noise_amplitude

    def apply(x):
        # Spatial axes are the last two, the layout SphericalGaussian checks.
        values = _torch_values(x).float()
        finite = torch.isfinite(values)
        count = finite.sum(dim=(-2, -1), keepdim=True).clamp(min=1)
        filled = torch.where(finite, values, torch.zeros_like(values))
        mean = filled.sum(dim=(-2, -1), keepdim=True) / count
        spread = torch.where(finite, (values - mean) ** 2, torch.zeros_like(values))
        spread = (spread.sum(dim=(-2, -1), keepdim=True) / count).sqrt()
        operation.noise_amplitude = base.to(values.device) * spread
        try:
            return operation(x)
        finally:
            operation.noise_amplitude = base
    return apply


# Bytes of one expanded DISCO slice (batch x channels x kernel x lat x lon,
# float32). Breakage it prevents: the whole expansion is ~20 GiB at 0.25
# degrees and FCN3 did not fit a 32 GB card beside the model (2.9.4
# follow-up, test host 2026-10-21).
DISCO_CHUNK_BYTES = 2 * 2**30


def _band_rows(rows):
    return max(1, rows // 96)


def _distribution_version(name):
    """The installed version of distribution ``name``, or None when it is absent."""
    from importlib.metadata import PackageNotFoundError, version as installed
    for spelling in (name, name.replace("-", "_")):
        try:
            return installed(spelling)
        except PackageNotFoundError:
            continue
    return None


def _band_contracted_disco(capability=None):
    """Fit torch-harmonics' DISCO convolution on a 32 GB card.

    The DISCO forward expands its input to (batch, channels, kernel, lat, lon)
    and contracts that with the weights in one einsum; the einsum's matmul
    first materialises a permuted copy of the whole expanded tensor (about
    20 GiB at 0.25 degrees), and the transpose convolution does the same on
    its way in.  Contracting one latitude band at a time computes the same
    sums without that copy.  Two layouts exist:

    * torch-harmonics 0.9 (``disco.optimized``): its k-packed kernel skips
      the copy on SM 9.0 and 10.0 only, so the runner patches it elsewhere
      (SM 12.0: RTX 5090, RTX PRO 6000).
    * torch-harmonics 0.8.1 (the a632ca7 revision earth2studio 0.19.0 pins
      and the managed environment installs): ``DiscreteContinuousConvS2``
      and ``DiscreteContinuousConvTransposeS2`` contract in their own
      ``forward`` on every card, so both are patched.

    Breakage it prevents (2.9.4 follow-up, test host 2026-10-21): on the 0.8.1
    stack the 0.9 patch found no ``disco.optimized`` module and returned
    without patching, FCN3 peaked at 60,212 MiB (49.3 GiB allocated) and
    every 32 GB card was refused. Returns the patched layout, or ``False``
    when torch-harmonics is absent or has neither layout.
    """
    try:
        import torch
    except Exception:
        return False
    try:
        from torch_harmonics.disco.optimized import disco_optimized as disco
    except Exception:
        disco = None
    if disco is not None:
        if capability is not None and tuple(capability) in ((9, 0), (10, 0)):
            return False

        def forward(ctx, inp, weight, roff_idx, ker_idx, row_idx, col_idx, vals,
                    split_roff_idx, split_nnz_off, split_ker_idx, split_row_idx,
                    split_col_idx, split_vals, kernel_size, nlat_out, nlon_out,
                    groups, groupsize, split_row_offsets=(), split_nnz_offsets=()):
            itype = inp.dtype
            expanded = disco.disco_kernels.forward.default(
                inp.contiguous(), roff_idx, ker_idx, row_idx, col_idx,
                vals.to(disco._compute_dtype(itype)), kernel_size, nlat_out, nlon_out,
            ).to(itype)
            batch, channels, kernel, rows, columns = expanded.shape
            expanded = expanded.reshape(batch, groups, groupsize, kernel, rows, columns)
            weight = weight.to(itype)
            out = torch.empty((batch, groups, weight.shape[1], rows, columns),
                              dtype=itype, device=expanded.device)
            band = _band_rows(rows)
            for row in range(0, rows, band):
                out[..., row:row + band, :] = torch.einsum(
                    "bgckxy,gock->bgoxy", expanded[..., row:row + band, :], weight)
            return out.reshape(batch, groups * weight.shape[1], rows, columns)

        disco._DiscoSaveXConvFn.forward = staticmethod(forward)
        return "torch-harmonics 0.9 disco.optimized"
    try:
        from torch_harmonics.disco import convolution
    except Exception:
        return False
    conv = getattr(convolution, "DiscreteContinuousConvS2", None)
    transpose = getattr(convolution, "DiscreteContinuousConvTransposeS2", None)
    if conv is None or transpose is None or not hasattr(convolution, "_disco_s2_contraction_torch"):
        return False

    def contract(self, x):
        if self.optimized_kernel:
            return convolution._disco_s2_contraction_optimized(
                x, self.psi_roff_idx, self.psi_ker_idx, self.psi_row_idx, self.psi_col_idx,
                self.psi_vals, self.kernel_size, self.nlat_out, self.nlon_out)
        return convolution._disco_s2_contraction_torch(x, self.psi.to(x.device), self.nlon_out)

    def contract_transpose(self, x):
        if self.optimized_kernel:
            return convolution._disco_s2_transpose_contraction_optimized(
                x, self.psi_roff_idx, self.psi_ker_idx, self.psi_row_idx, self.psi_col_idx,
                self.psi_vals, self.kernel_size, self.nlat_out, self.nlon_out)
        return convolution._disco_s2_transpose_contraction_torch(x, self.psi_st.to(x.device), self.nlon_out)

    def chunks(count, per_item_bytes):
        # Slices of `count` items whose expanded tensors stay near CHUNK_BYTES.
        step = max(1, min(count, DISCO_CHUNK_BYTES // max(1, per_item_bytes)))
        return [slice(start, min(count, start + step)) for start in range(0, count, step)]

    def conv_forward(self, x):
        # out[b, g, o] = sum over (c, k) of expanded[b, g, c, k] * w[g, o, c, k].
        # The expansion is linear per input channel, so it runs a slice of
        # channels (or of groups) at a time and accumulates: the expanded
        # tensor never exists whole.
        batch, channels, rows_in, columns_in = x.shape
        weight = self.weight.reshape(self.groups, -1, self.weight.shape[1], self.weight.shape[2])
        kernel = weight.shape[3]
        rows, columns = self.nlat_out, self.nlon_out
        out = torch.zeros((batch, self.groups, weight.shape[1], rows, columns),
                          dtype=torch.result_type(x, weight), device=x.device)
        band = _band_rows(rows)
        per_channel = batch * kernel * rows * columns * 4
        grouped = self.groups > 1
        x = x.reshape(batch, self.groups, self.groupsize, rows_in, columns_in)
        for part in chunks(self.groups if grouped else self.groupsize,
                           per_channel * (self.groupsize if grouped else 1)):
            piece = x[:, part] if grouped else x[:, :, part]
            groups = piece.shape[1]
            expanded = contract(self, piece.reshape(batch, -1, rows_in, columns_in))
            expanded = expanded.reshape(batch, groups, -1, kernel, rows, columns)
            w = weight[part] if grouped else weight[:, :, part]
            target = out[:, part] if grouped else out
            for row in range(0, rows, band):
                target[..., row:row + band, :] += torch.einsum(
                    "bgckxy,gock->bgoxy", expanded[..., row:row + band, :], w)
            del expanded
        out = out.reshape(batch, -1, rows, columns)
        if self.bias is not None:
            out = out + self.bias.reshape(1, -1, 1, 1)
        return out

    def transpose_forward(self, x):
        # expanded[b, g, o, k] = sum over c of x[b, g, c] * w[g, o, c, k], then
        # the transpose contraction maps each (g, o) channel independently, so
        # both run a slice of output channels (or groups) at a time.
        batch, channels, rows, columns = x.shape
        x = x.reshape(batch, self.groups, self.groupsize, rows, columns)
        weight = self.weight.reshape(self.groups, -1, self.weight.shape[1], self.weight.shape[2])
        kernel = weight.shape[3]
        grouped = self.groups > 1
        band = _band_rows(rows)
        per_channel = batch * kernel * rows * columns * 4
        parts = []
        for part in chunks(self.groups if grouped else weight.shape[1],
                           per_channel * (weight.shape[1] if grouped else 1)):
            piece = x[:, part] if grouped else x
            w = weight[part] if grouped else weight[:, part]
            expanded = torch.empty((batch, w.shape[0], w.shape[1], kernel, rows, columns),
                                   dtype=torch.result_type(x, weight), device=x.device)
            for row in range(0, rows, band):
                expanded[..., row:row + band, :] = torch.einsum(
                    "bgcxy,gock->bgokxy", piece[..., row:row + band, :], w)
            parts.append(contract_transpose(self, expanded.reshape(batch, -1, kernel, rows, columns)))
            del expanded
        if grouped:
            out = torch.cat(parts, dim=1)
        else:
            out = torch.cat([p.reshape(batch, 1, -1, *p.shape[-2:]) for p in parts], dim=2)
        out = out.reshape(batch, -1, *out.shape[-2:])
        if self.bias is not None:
            out = out + self.bias.reshape(1, -1, 1, 1)
        return out

    conv.forward = conv_forward
    transpose.forward = transpose_forward
    return "torch-harmonics 0.8 DiscreteContinuousConv(Transpose)S2.forward"


def _cgroup_cpu_quota():
    """CPUs the container's CFS quota grants (cgroup v2 cpu.max or v1), else None.

    Mirrors woof.ingest.preparation_workers.cgroup_cpu_count; this runner
    imports no woof module, so the reader is repeated here.
    """
    from pathlib import Path
    root = Path("/sys/fs/cgroup")
    try:
        membership = Path("/proc/self/cgroup").read_text()
    except OSError:
        return None
    groups = [(root, True)]
    for line in membership.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, relative = parts
        relative = relative.strip().strip("/")
        chain = [Path(*relative.split("/")[:depth]) for depth in range(1, len(relative.split("/")) + 1)] if relative else []
        if not controllers:
            groups.extend((root / path, True) for path in chain)
        elif "cpu" in controllers.split(","):
            for controller in (controllers, "cpu", "cpu,cpuacct"):
                groups.extend((root / controller / path, False) for path in [Path()] + chain)
    limits = []
    for group, v2 in groups:
        try:
            if v2:
                quota, period = (group / "cpu.max").read_text().split()
            else:
                quota = (group / "cpu.cfs_quota_us").read_text().strip()
                period = (group / "cpu.cfs_period_us").read_text().strip()
        except (OSError, ValueError):
            continue
        if quota in ("max", "-1") or int(period) <= 0:
            continue
        limits.append(max(1, int(int(quota) // int(period))))
    return min(limits) if limits else None


def _cpu_count():
    """Threads this process may really use: affinity capped by the cgroup CPU quota.

    Breakage it prevents: affinity alone reported 48 inside a container whose
    quota is smaller, so OpenMP/Torch pools were oversized and CFS throttled
    them (FCN3 model_load on G12, 2026-10-20).
    """
    import os
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = _cgroup_cpu_quota() if sys.platform.startswith("linux") else None
    return max(1, min(affinity, quota or affinity))


# Torch CPU threads while a model is constructed. Construction is a stream of
# small tensor ops: a big OpenMP pool only spins. Measured FCN3 load_model on
# G12 (48 cores, shared), 2026-10-20: 8 threads 26-33 s idle or loaded; 48
# threads 41 s idle and 1,551 s (or never, killed at 900 s) under load.
BUILD_THREADS = 8


def _progress(begin, message):
    """One flushed progress line; earth2_run.py sends stderr to earth2-runner.log.

    Breakage it prevents: a 52+ minute FCN3 construction on an oversubscribed
    box (2026-10-20) left earth2-runner.log empty, so nobody could tell a slow
    stage from a hung one.
    """
    print(f"earth2 runner: +{time.perf_counter() - begin:.1f}s {message}", file=sys.stderr, flush=True)


def _disco_precompute_on_gpu():
    """Compute torch-harmonics' DISCO filter basis on the card, not the CPU.

    DiscreteContinuousConvS2 precomputes its sparse filter tensor in its
    constructor with CPU tensors: an O(kernel x nlat x nnz) loop that took
    20-40 min of 48 CPU threads for FCN3 on a shared host while the leased
    card sat at 0 % (G12, 2026-10-20). The same function runs under a CUDA
    default device and hands back CPU tensors, so the constructor and its
    psi preprocessing run unchanged. Measured on FCN3 (G12, 2026-10-20):
    build 15.4 s against 23.8 s on 8 CPU threads; every index buffer is
    identical and psi values differ from the CPU basis by at most 2 float32
    ulp (GPU libm), i.e. fast numerics. A no-op when torch-harmonics is
    absent or no card is visible.
    """
    try:
        import torch
        import importlib
        convolution = importlib.import_module("torch_harmonics.disco.convolution")
    except Exception:
        return False
    if not torch.cuda.is_available():
        return False
    original = convolution._precompute_convolution_tensor_s2
    if getattr(original, "_gpuwm_on_gpu", False):
        return True

    def moved(value, device):
        if isinstance(value, (tuple, list)):
            return type(value)(moved(item, device) for item in value)
        return value.to(device) if hasattr(value, "to") else value

    def on_cpu(grid):
        # torch-harmonics memoises its quadrature grids (lru_cache) and shares
        # them with resampling and the SHT. Build them on the CPU, as before,
        # and hand the basis a CUDA copy, so the cache never holds a CUDA
        # tensor. Breakage it prevents: torch_harmonics.resample got the
        # cached CUDA longitudes and failed in searchsorted (G12, 2026-10-20).
        def shim(*args, **kwargs):
            with torch.device("cpu"):
                result = grid(*args, **kwargs)
            return moved(result, "cuda")
        return shim

    def precompute(*args, **kwargs):
        grids = {name: getattr(convolution, name) for name in ("precompute_latitudes", "precompute_longitudes")
                 if hasattr(convolution, name)}
        try:
            for name, grid in grids.items():
                setattr(convolution, name, on_cpu(grid))
            with torch.device("cuda"):
                result = original(*args, **kwargs)
        finally:
            for name, grid in grids.items():
                setattr(convolution, name, grid)
        return moved(tuple(result), "cpu")

    precompute._gpuwm_on_gpu = True
    for name in ("torch_harmonics.disco.convolution",
                 "torch_harmonics.distributed.distributed_convolution",
                 "torch_harmonics.attention.attention"):
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        if getattr(module, "_precompute_convolution_tensor_s2", None) is original:
            module._precompute_convolution_tensor_s2 = precompute
    return True


def _sha256(path):
    import hashlib
    from pathlib import Path
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": Path(path).stat().st_size,
            "sha256": digest.hexdigest()}


def _package(request, model_class):
    """The weight package the row's loader opens, local root first."""
    local_root = request.get("package_root") or request.get("weights_package")
    if local_root:
        from earth2studio.models.auto import Package
        return Package(str(local_root), cache=False)
    package = model_class.load_default_package()
    if request.get("model_package"):
        from earth2studio.models.auto import Package
        package = Package(request["model_package"], cache_options=package.cache_options)
    return package


def constructed_identity(request, loader_inputs, kwargs):
    """Everything a CPU-constructed model depends on: class, weights, loader
    arguments and inputs, and every installed distribution's version."""
    import hashlib
    from importlib.metadata import distributions
    installed = sorted({(item.metadata["Name"] or "").lower(): item.version
                        for item in distributions()}.items())
    identity = dict(schema=1, model_class=request["model_class"],
                    package=str(request.get("package_root") or request.get("weights_package")
                                or request.get("model_package") or "default"),
                    expected_weights=request.get("expected_weights"), loader_kwargs=kwargs,
                    loader_inputs=[item["sha256"] for item in loader_inputs],
                    python=sys.version, distributions=installed)
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()


def _constructed_paths(request, key):
    from pathlib import Path
    root = Path(request["weight_cache"]) / "constructed"
    stem = f"{request['model_class']}-{key[:24]}"
    return root, root / (stem + ".pt"), root / (stem + ".json")


def _constructed_manifest(request, key):
    """The cache manifest, only while every recorded weight file is unchanged."""
    import os
    _, model_path, manifest_path = _constructed_paths(request, key)
    try:
        manifest = json.loads(manifest_path.read_text())
        if manifest["key"] != key or os.stat(model_path).st_size != manifest["bytes"]:
            return None
        for asset in manifest["assets"]:
            status = os.stat(asset["path"])
            if status.st_size != asset["bytes"] or status.st_mtime_ns != asset["mtime_ns"]:
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return manifest


def load_constructed(request, key, audit):
    """A model the CPU stage built, or None. Its weight files are re-hashed by
    the audit beside the run and must equal the bytes it was built from."""
    manifest = _constructed_manifest(request, key)
    if manifest is None:
        return None, None
    import torch
    _, model_path, _ = _constructed_paths(request, key)
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    audit.adopt(manifest["assets"])
    return model, dict(path=str(model_path), bytes=manifest["bytes"], cache_hit=True)


@contextmanager
def exclusive_lock(handle):
    """Hold an exclusive whole-file lock on an open lock file until the block ends: flock on POSIX, a one-byte
    msvcrt lock on Windows.

    Breakage it prevents (public ci cpu windows-2025, 2026-10-25/26): the runner imported fcntl unconditionally, so
    on Windows every cached construction and every loader-input preparation failed with "No module named 'fcntl'".
    """
    try:
        import fcntl
    except ImportError:
        fcntl = None
    if fcntl is not None:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
        return
    import msvcrt
    handle.seek(0)
    while True:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            break
        except OSError:  # LK_LOCK gives up after 10 s; keep waiting like flock does
            continue
    try:
        yield
    finally:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def build_constructed(request, loader_inputs, kwargs, workers):
    """CPU-construct the model once per identity and keep it for the GPU run."""
    import os
    import torch
    key = constructed_identity(request, loader_inputs, kwargs)
    root, model_path, manifest_path = _constructed_paths(request, key)
    root.mkdir(parents=True, exist_ok=True)
    with (root / (model_path.stem + ".lock")).open("a") as lock, exclusive_lock(lock):
        manifest = _constructed_manifest(request, key)
        if manifest is not None:
            return dict(path=str(model_path), bytes=manifest["bytes"], cache_hit=True,
                        input_coords=manifest["input_coords"], weights=manifest["assets"])
        import earth2studio.models.px as px
        model_class = getattr(px, request["model_class"])
        audit = PackageAudit(request["weight_cache"], workers, request.get("expected_weights"))
        try:
            model = model_class.load_model(_package(request, model_class), **kwargs)
        finally:
            assets = audit.finish()
        for asset in assets:
            asset["mtime_ns"] = os.stat(asset["path"]).st_mtime_ns
        coords = model.input_coords()
        input_coords = dict(variable=[str(value) for value in _labels(coords, "variable")],
                            lead_time_ns=[int(value) for value in
                                          _labels(coords, "lead_time").astype("timedelta64[ns]").astype("int64")])
        temporary = model_path.with_suffix(".pt.new")
        torch.save(model, temporary)
        temporary.replace(model_path)
        manifest = dict(key=key, bytes=model_path.stat().st_size, assets=assets,
                        input_coords=input_coords, model_class=request["model_class"])
        temporary = manifest_path.with_suffix(".json.new")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(manifest_path)
        return dict(path=str(model_path), bytes=manifest["bytes"], cache_hit=False,
                    input_coords=input_coords, weights=assets)


def prefetch_initial_conditions(request, input_coords, workers):
    """Pull the rollout's initial state into this run's data cache on the CPU."""
    import numpy as np
    import torch
    from earth2studio.data import fetch_data
    torch.set_num_threads(workers)
    if request["ic_class"] == WOOF_ANALYSIS and not request.get("ic_kwargs", {}).get("frames"):
        # The analyses this forecast starts from had only their CPU stage; their frames come with a card.
        return dict(source=WOOF_ANALYSIS, init=request["init"], cache=None, variables=len(input_coords["variable"]),
                    deferred="the Earth-2 analysis frames are made by the generating run")
    source = _whole_open_data_files(_ic_source(request))
    if isinstance(source, WoofAnalysisSource):
        source.require(input_coords["variable"],
                       {"lead_time": np.array(input_coords["lead_time_ns"], dtype="timedelta64[ns]")},
                       init=request["init"])
    x = fetch_data(source=source, time=np.array([np.datetime64(request["init"])]),
                   variable=np.array(input_coords["variable"]),
                   lead_time=np.array(input_coords["lead_time_ns"], dtype="timedelta64[ns]"),
                   device=torch.device("cpu"))
    absent = absent_initial_fields(x)
    if absent:
        # Breakage it prevents: WOOF owner a trial run (AIFS from the GFS analysis, 2026-10-26): GFS has
        # no skt, stl1, stl2, swvl1, swvl2 or tcw, the model ran on NaN inputs and every output field was NaN, found
        # only in preparation as "geopotential_height contains missing/non-finite source values".
        raise ValueError(f"initial-condition source {type(source).__name__} supplies no {', '.join(absent)} at "
                         f"{request['init']} (every value missing), and the model needs them as input; start from a "
                         "source that publishes them")
    return dict(source=type(source).__name__, init=request["init"], cache=request["data_cache"],
                variables=len(input_coords["variable"]))


def absent_initial_fields(x) -> list[str]:
    """Input variables whose values are all missing or non-finite (a field partly missing, such as SST over land,
    is the source's own mask and stays). ``x`` is a fetched field with a ``variable`` axis."""
    import numpy as np
    axis = list(x.dims).index("variable")
    values = np.moveaxis(_host_values(x), axis, 0).reshape(x.sizes["variable"], -1)
    finite = np.isfinite(values).any(axis=1)
    return [str(name) for name, ok in zip(_labels(x, "variable"), finite.tolist()) if not ok]


@contextmanager
def loader_cache_lock(request):
    """Protect fixed loader filenames only for rows that actually write them."""
    preparations = request.get("loader_preparations", ())
    if not preparations:
        yield
        return
    from pathlib import Path
    from earth2studio.models.auto import Package
    roots = sorted({Path(Package.default_cache(item["cache_subdir"])).resolve()
                    for item in preparations})
    with ExitStack() as stack:
        for root in roots:
            root.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((root / ".gpuwm-loader-inputs.lock").open("a"))
            stack.enter_context(exclusive_lock(lock))
        yield


def prepare_loader_inputs(request):
    """Materialize row-declared initial-state assets for unparameterized loaders.

    The caller holds the cache lock through model construction, so two cycles
    cannot replace a loader's fixed cache filename underneath each other.
    """
    import hashlib
    from pathlib import Path
    receipts = []
    for preparation in request.get("loader_preparations", ()):
        begin = time.perf_counter()
        from earth2studio.models.auto import Package
        root = Path(Package.default_cache(preparation["cache_subdir"])).resolve()
        path = (root / preparation["filename"]).resolve()
        if path.parent != root or preparation["format"] != "torch":
            raise ValueError("loader preparation needs a direct cache filename and torch format")
        root.mkdir(parents=True, exist_ok=True)
        clock = request["init"] if preparation["time"] == "$init" else preparation["time"]
        source_class = preparation.get("data_class", request["ic_class"])
        source_kwargs = preparation.get("data_kwargs", request.get("ic_kwargs", {}))
        identity = dict(preparation=preparation, cycle=clock, data_class=source_class,
                        data_kwargs=source_kwargs, pinned_version=request["pinned_version"])
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        manifest = path.with_suffix(path.suffix + ".woof.json")
        try:
            saved = json.loads(manifest.read_text())
            asset = _sha256(path)
            cache_hit = saved["signature"] == signature and saved["sha256"] == asset["sha256"]
        except (OSError, ValueError, KeyError, TypeError):
            cache_hit = False
        if cache_hit:
            receipts.append(dict(asset, source=source_class, cycle=clock,
                                 variables=preparation["variables"], cache_hit=True,
                                 seconds=round(time.perf_counter() - begin, 3),
                                 parallelism="1 thread, cache verification"))
            continue
        import numpy as np
        import torch
        from earth2studio.data import fetch_data
        torch.set_num_threads(_cpu_count())
        source = _whole_open_data_files(_ic_source(request, source_class, source_kwargs))
        x = fetch_data(source=source, time=np.array([np.datetime64(clock)]),
                       variable=preparation["variables"], device=torch.device("cpu"))
        temporary = path.with_suffix(path.suffix + ".new")
        # float32, as 0.19's tensor fetch returned; the loader reads this file.
        torch.save(_torch_values(x).to(torch.float32).squeeze(), temporary)
        temporary.replace(path)
        asset = _sha256(path)
        temporary_manifest = manifest.with_suffix(manifest.suffix + ".new")
        temporary_manifest.write_text(json.dumps(dict(signature=signature, **asset)) + "\n")
        temporary_manifest.replace(manifest)
        receipts.append(dict(asset, source=type(source).__name__, cycle=clock, cache_hit=False,
                             variables=preparation["variables"], seconds=round(time.perf_counter() - begin, 3),
                             parallelism=f"{_cpu_count()} threads / network"))
    return receipts


class PackageAudit:
    """Pin HF revisions and hash the assets the loader actually opens.

    Covers auxiliary packages as well as the checkpoint. Credentials on disk
    are never consulted. Package.open performs the transfer and the hashing
    workers run beside subsequent load/inference work.
    """
    def __init__(self, cache, workers, expected=None):
        import os
        from concurrent.futures import ThreadPoolExecutor
        from earth2studio.models.auto import Package
        from huggingface_hub import HfApi
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.assets = {}
        self.pending = {}
        self.recorded = {}
        self.expected = expected or {}
        self.original_init = Package.__init__
        self.original_open = Package.open
        audit = self
        token = os.environ.get("HF_TOKEN") or False

        def init(package, root, *args, **kwargs):
            import hashlib
            from pathlib import Path
            # All callers use public weights. The environment token is the
            # only allowed HF credential; a saved login is never loaded.
            if root.startswith("hf://"):
                repository, _, subpath = root[5:].partition("/")
                project, sep, tail = subpath.partition("/")
                repository += "/" + project
                if "@" in repository:
                    repository, revision = repository.split("@", 1)
                else:
                    revision = "main"
                revision = HfApi(token=token).model_info(repository, revision=revision).sha
                root = "hf://" + repository + "@" + revision + ("/" + tail if sep else "")
                kwargs["fs_options"] = dict(kwargs.get("fs_options") or {}, token=token)
            if root.startswith("ngc://"):
                kwargs["fs_options"] = dict(kwargs.get("fs_options") or {}, authenticated_api=False)
            if root.startswith(("gs://", "gcs://")):
                kwargs["fs_options"] = dict(kwargs.get("fs_options") or {}, token="anon", version_aware=True)
            if "://" in root:
                # Some loaders request same_names=True. Their fixed basename
                # must never alias a different resolved package revision.
                options = dict(kwargs.get("cache_options") or {})
                identity = hashlib.sha256(root.encode()).hexdigest()
                options["cache_storage"] = str(Path(cache) / "packages" / identity)
                kwargs["cache_options"] = options
            audit.original_init(package, root, *args, **kwargs)

        def opened(package, name):
            revision = None
            if str(package.root).startswith(("gs://", "gcs://")):
                identity = (str(package.root).split("://", 1)[1].rstrip("/") + "/" + name)
                if (audit.expected.get("revision_kind") == "object_generation"
                        and identity == audit.expected.get("repository")):
                    revision = str(audit.expected["revision"])
                    name += "#" + revision
            stream = audit.original_open(package, name)
            path = str(stream.name)
            key = (str(package.root), str(name))
            if key not in audit.assets:
                audit.assets[key] = {"root": str(package.root), "asset": str(name),
                                     "revision": revision or (str(package.root).split("@", 1)[1].split("/", 1)[0]
                                     if "@" in str(package.root) else None)}
                audit.pending[key] = audit.executor.submit(_sha256, path)
            return stream

        Package.__init__ = init
        Package.open = opened

    def adopt(self, assets):
        """Audit the files a cached constructed model was built from."""
        for asset in assets:
            key = (asset["root"], asset["asset"])
            self.assets[key] = {name: asset[name] for name in ("root", "asset", "revision")}
            self.recorded[key] = asset["sha256"]
            self.pending[key] = self.executor.submit(_sha256, asset["path"])

    def finish(self):
        from earth2studio.models.auto import Package
        try:
            assets = [dict(self.assets[key], **future.result())
                      for key, future in self.pending.items()]
            for (key, recorded), asset in zip(((key, self.recorded.get(key)) for key in self.pending), assets):
                if recorded is not None and asset["sha256"] != recorded:
                    raise ValueError(f"Weight bytes changed after the constructed model was built: {asset['asset']}")
            for expected in self.expected.get("files", ()):
                name = expected.get("path", expected.get("name"))
                matching = [asset for asset in assets if asset["asset"] == name]
                for asset in matching:
                    if expected.get("sha256") and asset["sha256"] != expected["sha256"]:
                        raise ValueError(f"Weight sha256 differs from the model row: {name}")
            for asset in assets:
                if not asset["revision"]:
                    asset["revision"] = asset["sha256"]
                    asset["revision_kind"] = "content_sha256"
            return assets
        finally:
            self.executor.shutdown(wait=True)
            Package.__init__ = self.original_init
            Package.open = self.original_open


def _whole_grib(path) -> bool:
    """Whether ``path`` starts and ends as GRIB messages do: an empty or cut-short download does not."""
    import os
    try:
        with open(path, "rb") as stream:
            head = stream.read(4)
            stream.seek(-4, os.SEEK_END)
            return head == b"GRIB" and stream.read(4) == b"7777"
    except OSError:
        return False


def _whole_open_data_files(source):
    """Keep only whole ECMWF open-data files in Earth2Studio's cache.

    Earth2Studio 0.19.0 has the client write straight to the cache path and takes any file there as the field.
    Breakage it prevents: a download that timed out on a slow link (2026-12-18T23:37Z) left a zero-byte file, and
    every later run of that cycle stopped with "OSError: not that many messages in file" until the file was deleted
    by hand. A download now goes to a name of its own and takes the cache name only when it is whole, and a file an
    earlier run left cut short is fetched again. A source without that cache (``source`` is the built one) is left
    as it is.
    """
    import os
    from pathlib import Path
    owner = next((kind for kind in type(source).__mro__ if "_download_ifs_grib_cached" in vars(kind)), None)
    if owner is None:
        return source
    original = owner._download_ifs_grib_cached
    if getattr(getattr(original, "_gpuwm_original", original), "_gpuwm_whole", False):
        return source

    async def download(self, time, lead_time, variable, levtype, level):
        client = self.client
        retrieve = client.retrieve

        def whole(request):
            target = str(request["target"])
            part = f"{target}.{os.getpid()}.part"
            try:
                result = retrieve({**request, "target": part})
                if not _whole_grib(part):
                    raise OSError(f"ECMWF open data sent an empty or cut-short file for {variable} ({levtype}) at "
                                  f"{time:%Y-%m-%dT%H}Z; nothing was kept, run it again")
                os.replace(part, target)
            finally:
                Path(part).unlink(missing_ok=True)
            return result

        client.retrieve = whole
        try:
            path = await original(self, time, lead_time, variable, levtype, level)
            if not _whole_grib(path):
                Path(path).unlink()
                path = await original(self, time, lead_time, variable, levtype, level)
            return path
        finally:
            client.retrieve = retrieve

    download._gpuwm_whole = True
    owner._download_ifs_grib_cached = download
    return source


def _surface_levtype_requests(names):
    """Ask ECMWF open data for surface ``names`` with ``levtype=sfc``.

    Earth2Studio 0.19.0's open-data client leaves ``levtype`` out of every
    request (its NOTE: a soil-level workaround), so a surface parameter that
    shares its short name with pressure-level messages is matched to every
    message of that name and the reader takes the first one. Breakage it
    prevents: surface geopotential ``z`` from IFS 2026-12-08T00Z came back as
    149,195 to 164,076 m2 s-2 everywhere, the 100 hPa geopotential, and a
    model taking it as its orography would run on a flat 16 km high Earth.
    Only the named surface parameters change; other requests are untouched.
    """
    from earth2studio.data import ecmwf
    names = frozenset(names)
    source = ecmwf._ECMWFOpenDataSource
    if not names or getattr(source._download_ifs_grib_cached, "_gpuwm_levtype", None) == names:
        return sorted(names)
    original = getattr(source._download_ifs_grib_cached, "_gpuwm_original", source._download_ifs_grib_cached)

    async def download(self, time, lead_time, variable, levtype, level):
        if levtype != "sfc" or variable not in names:
            return await original(self, time, lead_time, variable, levtype, level)
        client = self.client
        retrieve = client.retrieve
        # retrieve is synchronous: nothing else runs on this client until it returns.
        client.retrieve = lambda request: retrieve({**request, "levtype": "sfc"})
        # The cache file name hashes the levels, which a surface request never sends: the marker
        # keeps a file cached by the unfixed request (the wrong level) from being read back.
        marked = [*([level] if isinstance(level, str) else list(level)), "levtype=sfc"]
        try:
            return await original(self, time, lead_time, variable, levtype, marked)
        finally:
            client.retrieve = retrieve

    download._gpuwm_levtype = names
    download._gpuwm_original = original
    source._download_ifs_grib_cached = download
    return sorted(names)


class TransformersForecaster:
    """A Hugging Face transformers weather-forecasting model as an Earth2Studio prognostic.

    Everything model-specific is TABLE DATA from the row's ``transformers`` block:
    the model and processor classes, the map from the model's long variable names
    to the Earth-2 short names, the latitude order, the input fields derived from
    other initial fields, and the lead-zero fill of accumulated outputs. It serves
    any model with the transformers weather-forecasting API: a processor that turns
    a physical state into model inputs (``input_variables``, ``static_variables``,
    ``forcing_variables``, ``pressure_levels``, ``time_step_hours``,
    ``num_input_timesteps``, ``compute_forcings``, ``sample_noise``) and a model
    whose ``generate(state, feature_extractor, seconds_since_epoch, num_steps,
    noise, attention_mask)`` advances it.

    Noise: each member owns a CPU ``torch.Generator`` seeded with its member seed
    (``set_rng``), and the member's noise is drawn from it once per step exactly
    as ``generate(generator=...)`` would draw it. A member's output therefore
    depends only on its seed and inputs: it replays alone, on any card.
    """

    def __init__(self, spec, package_root):
        import importlib
        import torch
        transformers = importlib.import_module("transformers")
        self.spec = spec
        self.package_root = str(package_root)
        kwargs = dict(spec.get("load_kwargs", {}))
        if kwargs.get("dtype"):
            kwargs["dtype"] = getattr(torch, kwargs["dtype"])
        # Kernels are applied explicitly after the move to the card (to()), never
        # by the library's own default, so the row decides whether they run.
        self.use_kernels = bool(kwargs.pop("use_kernels", False))
        # A row may ask for torch's deterministic algorithms. Breakage it prevents: with the Hub kernels'
        # default path one 0.25 degree WeatherNext 2 step does not repeat bitwise on the same card and inputs
        # (0.016 m2 s-2 in geopotential between two identical calls, RTX PRO 6000, 2026-12-18), so a member
        # replayed alone matched itself inside the ensemble only to rounding. Deterministic mode repeats bitwise
        # there for about 4% more step time and the same memory.
        self.deterministic = bool(spec.get("deterministic_algorithms", False))
        if self.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.processor = getattr(transformers, spec["processor_class"]).from_pretrained(self.package_root)
        self.model = getattr(transformers, spec["model_class"]).from_pretrained(
            self.package_root, use_kernels=False, **kwargs).eval()
        processor = self.processor
        levels = [int(level) for level in processor.pressure_levels]
        if spec.get("levels_hpa") and [int(level) for level in spec["levels_hpa"]] != levels:
            raise ValueError(f"{spec['processor_class']} levels {levels} differ from the row's {spec['levels_hpa']}")
        needed = set(processor.input_variables) - set(processor.forcing_variables)
        missing = sorted(needed - set(spec["inputs"]))
        unknown = sorted(set(spec["outputs"]) - set(processor.target_variables))
        if missing or unknown:
            # Breakage it prevents: a row whose vocabulary lacks a model input fails deep in the
            # processor (KeyError) after the initial conditions were fetched.
            raise ValueError(f"row vocabulary: model inputs without a name {missing}; outputs the model lacks {unknown}")
        self.levels = levels
        self.step_hours = int(processor.time_step_hours)
        self.history = int(processor.num_input_timesteps)
        self.nlat, self.nlon = int(processor.grid_latitudes), int(processor.grid_longitudes)
        self.mask = processor.attention_mask
        self.device = torch.device("cpu")
        self.seeds = None
        self.kernels = None

    # -- the vocabulary, from table data ------------------------------------
    @staticmethod
    def _expand(template, levels):
        return [template.format(level=level) for level in levels] if "{level}" in template else [template]

    @classmethod
    def initial_variables(cls, spec, levels):
        """The Earth-2 short names the initial-condition source must supply, in a fixed order."""
        derived = spec.get("derived_inputs", {})
        names = []
        for long_name, template in spec["inputs"].items():
            if template in derived:
                for step in derived[template]:
                    names += [step.get("copy")] + [step.get("where", {}).get("field")]
            else:
                names += cls._expand(template, levels)
        return [name for name in dict.fromkeys(names) if name]

    def output_variables(self):
        return [name for template in self.spec["outputs"].values() for name in self._expand(template, self.levels)]

    @classmethod
    def coords_for(cls, spec, levels, step_hours, history, nlat, nlon):
        import numpy as np
        from collections import OrderedDict
        lead = np.array([np.timedelta64(-step_hours * k, "h") for k in range(history - 1, -1, -1)])
        return OrderedDict(batch=np.empty(0), time=np.empty(0), lead_time=lead,
                           variable=np.array(cls.initial_variables(spec, levels)),
                           lat=np.linspace(90.0, -90.0, nlat), lon=np.arange(nlon) * (360.0 / nlon))

    @classmethod
    def input_coords_from_package(cls, spec, package_root):
        """Input coordinates read from the processor's own config file, without importing the model."""
        from pathlib import Path
        config = json.loads((Path(package_root) / "preprocessor_config.json").read_text(encoding="utf-8"))
        return cls.coords_for(spec, config["pressure_levels"], int(config["time_step_hours"]),
                              int(config["num_input_timesteps"]), int(config["grid_latitudes"]),
                              int(config["grid_longitudes"]))

    def input_coords(self):
        return self.coords_for(self.spec, self.levels, self.step_hours, self.history, self.nlat, self.nlon)

    def output_coords(self, input_coords):
        import numpy as np
        coords = input_coords.copy()
        coords["lead_time"] = input_coords["lead_time"][-1:] + np.timedelta64(self.step_hours, "h")
        coords["variable"] = np.array(self.output_variables())
        return coords

    # -- device and noise --------------------------------------------------------
    def to(self, device):
        import torch
        device = torch.device(device)
        if device == self.device:
            return self
        self.model = self.model.to(device)
        if self.mask is not None:
            self.mask = self.mask.to(device)
        self.device = device
        if self.use_kernels and device.type != "cpu" and self.kernels is None:
            self.model.set_use_kernels(True)
            self.kernels = self._kernel_record()
        return self

    def _kernel_record(self):
        """The Hub kernel snapshots whose layers replaced the model's forwards."""
        import inspect
        paths = set()
        for module in self.model.modules():
            try:
                path = inspect.getsourcefile(type(module).forward)
                bound = inspect.getsourcefile(module.forward)
            except (TypeError, AttributeError):
                continue
            for candidate in (path, bound):
                if candidate and "/build/" in candidate.replace("\\", "/"):
                    paths.add(candidate.replace("\\", "/").split("/build/")[0])
        return sorted(paths)

    def set_rng(self, seed, reset=True):
        self.seeds = [int(seed)]

    # -- state conversion ------------------------------------------------------
    def _derive(self, fields, recipe):
        import torch
        out = None
        for step in recipe:
            if "copy" in step:
                out = fields[step["copy"]].clone()
                continue
            condition = step["where"]
            field = fields[condition["field"]]
            mask = {">": torch.gt, ">=": torch.ge, "<": torch.lt, "<=": torch.le}[condition["op"]](
                field, float(condition["value"]))
            value = float("nan") if step["set"] == "nan" else float(step["set"])
            out = torch.where(mask, torch.full_like(out, value), out)
        return out

    def _fields(self, x, variables):
        """Short-name fields [rows, history, lat, lon] in the model's latitude order."""
        if self.spec.get("latitude_order", "descending") == "ascending":
            x = x.flip(-2)
        return {name: x[:, :, index] for index, name in enumerate(variables)}

    def _state(self, fields):
        import torch
        processor = self.processor
        derived = self.spec.get("derived_inputs", {})
        fields = dict(fields)
        for name, recipe in derived.items():
            fields[name] = self._derive(fields, recipe)
        state = {}
        for long_name, template in self.spec["inputs"].items():
            names = self._expand(template, self.levels)
            if long_name in processor.static_variables:
                state[long_name] = fields[names[0]][0, -1]
            elif "{level}" in template:
                state[long_name] = torch.stack([fields[name] for name in names], dim=2)
            else:
                state[long_name] = fields[names[0]]
        return state, fields

    def _frame(self, forecast, rows):
        """Model output (long names) to [rows, variables, lat, lon] in Earth-2 latitude order."""
        import torch
        channels = []
        for long_name, template in self.spec["outputs"].items():
            values = forecast[long_name]
            channels += list(values.unbind(1)) if "{level}" in template else [values]
        frame = torch.stack(channels, dim=1).float()
        if self.spec.get("latitude_order", "descending") == "ascending":
            frame = frame.flip(-2)
        return frame

    def create_iterator(self, x, coords):
        import numpy as np
        import torch
        dims = list(coords)
        lead_axis = dims.index("lead_time")
        leading = x.shape[:dims.index("time")]
        times = coords["time"]
        rows = int(np.prod(leading, dtype=np.int64)) * len(times)
        flat = x.reshape(rows, *x.shape[lead_axis:])
        members = int(np.prod(leading, dtype=np.int64))
        if self.seeds is None or len(self.seeds) != members:
            # Breakage it prevents: rows without a seed of their own would share one noise
            # stream, and the ensemble would be one member written several times.
            raise ValueError(f"{members} ensemble rows need one member seed each (set_rng); have {self.seeds}")
        generators = [torch.Generator().manual_seed(self.seeds[row // len(times)]) for row in range(rows)]
        init = np.array([np.datetime64(times[row % len(times)], "s").astype(np.int64) for row in range(rows)])
        fields = self._fields(flat.to(self.device, torch.float32), list(coords["variable"]))
        state, fields = self._state(fields)
        processor = self.processor
        conditioning = init[:, None] - self.step_hours * 3600 * np.arange(self.history - 1, -1, -1)
        state.update(processor.compute_forcings(conditioning))
        out_coords = coords.copy()
        out_coords["lead_time"] = coords["lead_time"][-1:]
        out_coords["variable"] = np.array(self.output_variables())
        # Lead zero: the analysis itself; outputs the analysis lacks take the row's lead-zero fill.
        fill = self.spec.get("lead_zero_fill", {})
        analysis = {}
        for long_name, template in self.spec["outputs"].items():
            names = self._expand(template, self.levels)
            if long_name in state and long_name not in processor.static_variables:
                analysis[long_name] = state[long_name][:, -1]
            else:
                value = fill.get(template)
                if value is None:
                    raise ValueError(f"output {long_name} is not an input and the row declares no lead_zero_fill")
                analysis[long_name] = torch.full((rows, self.nlat, self.nlon), float(value), device=self.device)
        frame = self._frame(analysis, rows)
        yield frame.reshape(*leading, len(times), 1, *frame.shape[1:]), out_coords.copy()
        valid = torch.as_tensor(init + self.step_hours * 3600)
        step = 0
        while True:
            step += 1
            noise = torch.cat([processor.sample_noise(1, generator=generator, device=self.device)
                               for generator in generators])[None]
            with torch.no_grad():
                result = self.model.generate(state=state, feature_extractor=processor, seconds_since_epoch=valid,
                                             num_steps=1, noise=noise, attention_mask=self.mask)
            state, valid = result.state, result.valid_time
            frame = self._frame(result.forecasts[0], rows)
            del result
            out_coords["lead_time"] = coords["lead_time"][-1:] + np.timedelta64(self.step_hours * step, "h")
            yield frame.reshape(*leading, len(times), 1, *frame.shape[1:]), out_coords.copy()

    def identity(self):
        from importlib.metadata import version
        return dict(runtime="transformers", transformers=version("transformers"),
                    model_class=self.spec["model_class"], processor_class=self.spec["processor_class"],
                    dtype=str(self.model.dtype), attention=getattr(self.model.config, "_attn_implementation", None),
                    use_kernels=self.use_kernels, kernels=self.kernels,
                    deterministic_algorithms=self.deterministic)
def _frame_worker_init():
    # Run before task unpickling imports numpy: all cores belong to the
    # process pool, rather than to a BLAS pool inside every writer.
    import os
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"


_LEAD_UNITS = {"h": "hours", "D": "days", "s": "seconds", "m": "minutes", "Y": "years"}


def _write_frame(path, arrays, coords, variables, member, seed, attributes=None, geolocation=None):
    """Write one member/lead NetCDF frame in the layout the packaged profiles read.

    The layout is the one Earth2Studio 0.19's NetCDF4Backend wrote and every
    earth2 profile was authored against: one dimension coordinate per axis,
    ``time`` as float hours since 0001-01-01 (proleptic Gregorian), lead
    times as integers in the profile's declared unit, one float32 variable per
    channel over all axes. Each process owns an independent HDF5 file; NetCDF
    is not thread safe.
    """
    import os
    begin, cpu_begin = time.time(), time.process_time()
    os.environ["OMP_NUM_THREADS"] = "1"
    from datetime import datetime, timezone
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    from cftime import date2num
    from netCDF4 import Dataset
    coords = OrderedDict(coords)
    for key, values in coords.items():
        if np.issubdtype(values.dtype, np.timedelta64):
            units = (attributes or {}).get(key, {}).get("units", "hours")
            code = {"hours": "h", "seconds": "s", "minutes": "m",
                    "days": "D", "years": "Y"}[units]
            converted = values.astype(f"timedelta64[{code}]")
            if not np.all(converted == values):
                raise ValueError(f"NetCDF forecast coordinate {key} needs whole {units}; fractional leads cannot be rounded")
            coords[key] = converted
    root = Dataset(path, mode="w", format="NETCDF4")
    try:
        for name, values in coords.items():
            values = np.asarray(values)
            root.createDimension(name, values.shape[0])
            if np.issubdtype(values.dtype, np.datetime64):
                variable = root.createVariable(name, "f8", (name,))
                variable.units = "hours since 0001-01-01 00:00:00.0"
                variable.calendar = "proleptic_gregorian"
                seconds = (values - np.datetime64(0, "s")) / np.timedelta64(1, "s")
                moments = [datetime.fromtimestamp(float(value), timezone.utc).replace(tzinfo=None)
                           for value in seconds]
                data = date2num(moments, units=variable.units, calendar=variable.calendar)
            elif np.issubdtype(values.dtype, np.timedelta64):
                unit, _ = np.datetime_data(values.dtype)
                variable = root.createVariable(name, "i8", (name,))
                variable.units = _LEAD_UNITS[unit]
                variable.calendar = "gregorian"
                variable.setncattr("dtype", "timedelta64[ns]")
                data = values / np.timedelta64(1, unit)
            else:
                variable = root.createVariable(name, values.dtype, (name,))
                data = values
            variable[:] = data
        for name, values in zip(variables, arrays):
            variable = root.createVariable(name, "float32", tuple(coords))
            variable[:] = np.asarray(values, dtype=np.float32)
        for name, values in (attributes or {}).items():
            if name in root.variables:
                root[name].setncatts(values)
        for name, field in (geolocation or {}).items():
            variable = root.createVariable(name, "f8", tuple(field["axes"]))
            variable[:] = field["values"]
            variable.units = field["units"]
        root.setncattr("earth2_member", member)
        root.setncattr("earth2_generation_seed", seed)
    finally:
        root.close()
    return dict(_sha256(path), member=member, seed=seed, worker_pid=os.getpid(),
                started_unix=begin, seconds=round(time.time() - begin, 3),
                cpu_seconds=round(time.process_time() - cpu_begin, 3),
                lead_hours=int(coords["lead_time"][-1] / np.timedelta64(1, "h")))


def greenwich_columns(lon, west, east):
    """The columns of a 0..360 axis from west eastward over 0 degrees to east, and their longitudes.

    Two pieces of the axis, joined in the order a map reads them.  The western piece is written as
    negative degrees, so the joined axis increases by one spacing throughout (-11.5 .. 3.5)."""
    import numpy as np
    lon = np.asarray(lon)
    left, right = np.flatnonzero(lon >= west), np.flatnonzero(lon <= east)
    if not left.size and not right.size:
        raise ValueError(f"no model column lies between {west:g} and {east:g} degrees east")
    return np.concatenate([left, right]), np.concatenate([lon[left] - 360., lon[right]])


class ParallelFrames:
    """Earth2Studio IO backend, one member/lead per independent worker file."""
    columns = None  # (indices, longitudes) of a box across Greenwich, which one slice of the model's axis cannot hold

    def __init__(self, output, members, seed, workers, seeds=None, attributes=None,
                 geolocation=None, member_outputs=None, axis_names=None):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        from pathlib import Path
        self.attributes = attributes or {}
        self.member_outputs = member_outputs
        self.output = Path(output)
        self.members = members
        self.seed = seed
        self.seeds = seeds or [seed] * len(members)
        self.geolocation = geolocation
        self.axis_names = axis_names or {}
        self.executor = ProcessPoolExecutor(max_workers=workers,
                                            mp_context=multiprocessing.get_context("spawn"),
                                            initializer=_frame_worker_init)
        self.pending = []
        self.workers = workers

    def add_array(self, template):
        self.template = template

    def write(self, x):
        """Queue one batch of member frames from a field with an ``ensemble`` axis."""
        import numpy as np
        # The fields have already been cropped by Earth2Studio on the GPU.
        values = np.asarray(_host_values(x), dtype=np.float32)
        dims = [str(dim) for dim in x.dims]
        names = [str(name) for name in _labels(x, "variable")]
        member_axis, variable_axis = dims.index("ensemble"), dims.index("variable")
        frame_dims = [dim for dim in dims if dim not in ("ensemble", "variable")]
        frame_coords = OrderedDict((self.axis_names.get(dim, dim), _labels(x, dim)) for dim in frame_dims)
        lead = int(frame_coords["lead_time"][-1] / np.timedelta64(1, "h"))
        if self.columns is not None:
            indices, longitudes = self.columns
            values = np.take(values, indices, axis=dims.index("lon"))
            frame_coords[self.axis_names.get("lon", "lon")] = longitudes
        for index, ensemble_index in enumerate(_labels(x, "ensemble")):
            member = self.members[int(ensemble_index)]
            path = self.output.with_name(self.output.stem + f"-m{member:04d}-f{lead:04d}.nc")
            if self.member_outputs:
                stem = self.output.__class__(self.member_outputs[int(ensemble_index)])
                path = stem.with_name(stem.stem + f"-f{lead:04d}.nc")
            selected = np.take(values, index, axis=member_axis)
            axis = variable_axis - (1 if member_axis < variable_axis else 0)
            frame = [np.take(selected, channel, axis=axis) for channel in range(len(names))]
            self.pending.append(self.executor.submit(_write_frame, str(path), frame,
                                                      frame_coords, names, member, self.seeds[int(ensemble_index)],
                                                      self.attributes, self.geolocation))
        # Bound queued host arrays while the GPU advances. Workers already
        # writing independent files can keep pace without retaining a run.
        if len(self.pending) > self.workers * 2:
            self.pending[-self.workers * 2 - 1].result()

    def flush(self):
        pass

    def close(self):
        try:
            return [future.result() for future in self.pending]
        finally:
            self.executor.shutdown(wait=True)


def forced_rollout(request, model, source, io, perturbation, output_coords, seed):
    """Roll out a model that declares forcing (StormCast conditioning, ACE2 forcings).

    ``run.ensemble`` supplies no forcing in Earth2Studio 1.x, so these rows go
    through ``PrognosticRunner``, which fetches each forcing slot from the
    model's recommended sources at every step. Members run one at a time
    (one WorkItem each). Each runner takes the member's table seed as its base
    seed under one fixed member ID, so a stochastic model's noise
    (``member_seed(table seed, init, 0)``) depends on that seed alone and a
    member replayed by itself draws the same noise. Rows without table seeds
    use Earth2Studio's ``member_seed(row seed, init, member)``. The woof
    perturbation seeds from the same table seed through the member's
    ensemble label.
    """
    import numpy as np
    import torch
    from earth2studio.run import PrognosticRunner, WorkItem, map_field

    class MemberPerturbation:
        """Give the single-member field the ensemble label ``apply`` seeds from."""

        def __init__(self, index):
            self.index = index

        def __call__(self, x):
            if "ensemble" in x.dims:
                return perturbation(x.assign_coords(ensemble=[self.index])).assign_coords(
                    ensemble=x.coords["ensemble"].values)
            return perturbation(x.expand_dims(ensemble=[self.index])).isel(ensemble=0, drop=True)

    init = np.datetime64(request["init"], "s")
    seeds = request.get("seeds")
    members = [int(member) for member in request["members"]]
    added = False
    for index, member in enumerate(members):
        # Without table seeds, Earth2Studio's own member_seed(row seed, init,
        # member): the request seed is the row seed plus the first member, so
        # a member replayed alone draws what it drew in the full ensemble.
        base, member_id = ((int(seeds[index]), 0) if seeds else
                           (int(seed) - members[0], member))
        runner = PrognosticRunner(model, source=source, seed=base,
                                  perturbation=MemberPerturbation(index))
        runner.to(torch.device("cuda"))
        item = WorkItem(init, runner.step * int(request["steps"]), (member_id,))
        for fields in runner.run_item(item):
            x = fields["forecast"]
            if "ensemble" in x.dims:
                x = x.assign_coords(ensemble=np.array([index]))
            else:
                x = x.expand_dims(ensemble=np.array([index]))
            if output_coords:
                x = map_field(x, OrderedDict((key, value) for key, value in output_coords.items()
                                             if key in x.dims))
            if not added:
                io.add_array(x)
                added = True
            io.write(x)


def analysis_device(torch, request):
    """The device an ``assimilation`` row runs on: the CUDA card, else Apple's Metal GPU (torch MPS).

    ``healda_kernels`` in the request (``auto``, the default, or ``torch``) picks HealDA's attention
    kernels; ``auto`` keeps the upstream Triton and compiled ones on CUDA and takes the torch forms of
    woof/healda_torch.py on MPS, where those have no form."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    raise RuntimeError("an Earth2 analysis requires a GPU; neither a CUDA device nor Metal (torch MPS) "
                       "was found")


def _healda_kernels(device, request):
    """Install the torch forms of HealDA's CUDA-only kernels where the device needs them.

    Loaded by path like local_gpu.py: this interpreter imports no woof package."""
    from pathlib import Path
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("_woof_healda_torch", Path(__file__).with_name("healda_torch.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.install(device, kernels=request.get("healda_kernels", "auto"))


def _load_compile_cache():
    """woof/earth2_compile_cache.py, loaded by path."""
    from pathlib import Path
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("_woof_earth2_compile_cache", Path(__file__).with_name("earth2_compile_cache.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The caller's own torch and Triton cache settings, read before torch is imported and sets its own.
_COMPILE_CACHE = _load_compile_cache()
_GIVEN_COMPILE_CACHE = _COMPILE_CACHE.given_settings()


def _healda_compile_cache(torch, device, request):
    """Keep HealDA's compiled kernels beside the weights; ``None`` off CUDA."""
    from pathlib import Path
    if device != "cuda" or not request.get("weight_cache"):
        return None
    key = _COMPILE_CACHE.cache_key(torch, model=request["model_class"], code=("healda", "earth2studio"),
                                   weights=request.get("package_root") or request.get("model_package"))
    return _COMPILE_CACHE.configure(Path(request["weight_cache"]) / "compiled", key, _GIVEN_COMPILE_CACHE)


def _background_module():
    """woof/earth2_background.py (the off-cycle timing and blending rules), loaded by path."""
    from pathlib import Path
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("_gpuwm_earth2_background", Path(__file__).with_name("earth2_background.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _replaced(module, name, value):
    """``module.name`` is ``value`` inside the block (an in-process override; no installed file changes)."""
    saved = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, saved)


def _analysis_time(request):
    from datetime import datetime, timezone
    moment = datetime.fromisoformat(request["init"])
    return moment.astimezone(timezone.utc).replace(tzinfo=None) if moment.tzinfo else moment


def _healda_clock(request, frames):
    """HealDA v2 off its three-hour clock: the frames moved onto the nearest clock time, and the record.

    HealDA's loaders take analysis times on the three-hour clock only and read each report by its
    six-hourly archive file. Off the clock the analysis runs at the nearest clock time ``T0`` with every
    report moved by ``T0 - T`` (``earth2_background.shift_frame``), so each report keeps its offset from
    ``T``; the analysis is labelled ``T``. The model's own time inputs (time of day, solar geometry) are
    those of ``T0``. On the clock nothing changes. Returns ``(frames, record, T0)``."""
    background = _background_module()
    moment = _analysis_time(request)
    if background.on_clock(moment, 3):
        return frames, {"binning": "archive files (on the three-hour clock)"}, None
    anchor = background.nearest_on_clock(moment, 3)
    delta = anchor - moment
    moved = [None if frame is None else background.shift_frame(
        frame.to_pandas() if type(frame).__module__.startswith("cudf") else frame,
        delta, anchor) for frame in frames]
    minutes = int(delta.total_seconds() // 60)
    return moved, {"binning": f"reports moved {minutes:+d} min onto {anchor:%Y-%m-%dT%H:%M}, the nearest "
                              f"three-hour time, keeping each report's offset from {moment:%Y-%m-%dT%H:%M}; "
                              f"the model's time of day is {anchor:%H:%M}",
                   "model_time": anchor.isoformat(), "shift_minutes": minutes}, anchor


def _synchronize(torch, device):
    (torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize)()


def _assimilation_memory(torch, device, capability):
    """The receipt's memory fields: CUDA's caching-allocator peaks, or Metal's driver allocation at the end
    (torch MPS keeps no peak)."""
    if device == "cuda":
        return {"peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_reserved_gpu_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                "compute_capability": ".".join(str(part) for part in capability)}
    return {"peak_gpu_gib": None, "peak_reserved_gpu_gib": None, "compute_capability": None,
            "mps_driver_gib": round(torch.mps.driver_allocated_memory() / 2**30, 3)}


def assimilate(request, workers, clock, audit, stage, device="cuda"):
    """Run one observation-only analysis (an ``assimilation`` row, HealDA v2).

    The model reads the row's observation streams over its own window (HealDA
    v2: eight six-hourly frames over [t - 45 h, t + 3 h], NNJA archive) and
    returns the analysis at ``init``. It is written as the lead-0 frame of
    member 0 in the layout the row's profile reads. Returns the observation
    inventory (rows per stream), the files and timings for the run receipt.
    """
    from datetime import timedelta
    import numpy as np
    import torch
    import earth2studio.data as data
    from earth2studio.data import fetch_dataframes
    obs = request["observations"]
    if request.get("cuda_only") and device != "cuda":
        raise RuntimeError(request["cuda_only"])
    if request["model_class"] == "AIDA":
        return assimilate_aida(request, workers, clock, stage, device)
    # The kernels go in before earth2studio.models.da is imported: it imports healda once, and
    # off CUDA healda imports Triton, which only the install's stub supplies.
    if device != "cuda" and request["model_class"] != "HealDAv2":
        raise RuntimeError(f"{request['model_class']} has no torch kernel forms; it runs only on CUDA")
    kernels = None
    if request["model_class"] == "HealDAv2":
        compile_cache = _healda_compile_cache(torch, device, request)
        kernels = _healda_kernels(device, request)
        if compile_cache is not None:
            kernels = dict(kernels, compile_cache=compile_cache)
            _progress(clock, f"compiled kernels kept in: {compile_cache['location']}"
                      + (f" ({compile_cache['why']})" if "why" in compile_cache else ""))
    import earth2studio.models.da as da
    model_class = getattr(da, request["model_class"])
    begin = time.perf_counter()
    model = model_class.load_model(_package(request, model_class), **request.get("loader_kwargs", {}))
    model = model.to(torch.device(device))
    stage("model_load", begin, f"{workers} CPU threads / network")
    _progress(clock, f"{request['model_class']} on {device}; model_load {time.perf_counter() - begin:.1f}s"
              + (f"; kernels {kernels['kernels']}" if kernels else ""))
    tolerance = tuple(timedelta(hours=int(hours)) for hours in obs["window_hours"])
    timeout = int(obs.get("async_timeout_seconds", 1800))
    conv = getattr(data, obs["conventional_class"])(
        time_tolerance=tolerance, original_event=True,
        exclude_message_types=tuple(obs.get("exclude_message_types", ())),
        layout="wide", async_timeout=timeout)
    winds = getattr(data, obs["winds_class"])(time_tolerance=tolerance, layout="wide",
                                               async_timeout=timeout)
    schemas = list(model.input_coords())
    streams = list(getattr(model, "_streams", ()))[:len(schemas)]
    sources = [conv, conv, winds]
    if obs.get("satellite", True):
        sat = getattr(data, obs["satellite_class"])(
            time_tolerance=tolerance, sensor_indices=model.sensor_indices, layout="wide",
            async_timeout=timeout)
        sources += [sat] * (len(schemas) - 3)
    else:
        schemas = schemas[:3]
    begin = time.perf_counter()
    wis2 = obs.get("wis2")
    sources_by_stream = None
    spec, ensemble = _analysis_ensemble(request)
    not_loaded = []
    if wis2 is None:
        # A stream --da-obs-deny names as a whole is not fetched; the model takes None as it takes an empty table.
        named = streams[:len(schemas)]
        if spec is not None and spec.get("deny") and len(named) == len(schemas):
            not_loaded = ensemble.denied_streams(spec["deny"], named)
        wanted = [index for index in range(len(schemas)) if not (not_loaded and named[index] in not_loaded)]
        fetched = fetch_dataframes([(sources[index], schemas[index]) for index in wanted],
                                   np.array([np.datetime64(request["init"])]))
        frames = [None] * len(schemas)
        for index, frame in zip(wanted, fetched):
            frames[index] = frame
    else:
        names = [streams[index] if index < len(streams) else f"stream{index}" for index in range(len(schemas))]
        if len(streams) < len(schemas):  # unnamed streams would silently fall back to the archive
            raise ValueError(f"--earth2-obs {wis2['mode']}: the model names {len(streams)} of its "
                             f"{len(schemas)} observation streams")
        frames, sources_by_stream = _observations_with_wis2(wis2, names, sources, schemas, request["init"],
                                                            fetch_dataframes)
    stage("observations", begin, f"{workers} CPU threads / network")
    counts = {(streams[index] if index < len(streams) else f"stream{index}"):
              (0 if frame is None else int(len(frame))) for index, frame in enumerate(frames)}
    counts.update({stream: None for stream in not_loaded})  # denied, so never counted
    _progress(clock, f"observations fetched in {time.perf_counter() - begin:.1f}s: {counts}")
    if not any(counts.values()):
        denied = f" outside the denied {', '.join(not_loaded)}" if not_loaded else ""
        raise ValueError(f"no observations in the window around {request['init']}{denied}; "
                         "an analysis from no observations is refused")
    binning = None
    if request["model_class"] == "HealDAv2":
        frames, binning, model_time = _healda_clock(request, frames)
    names = [streams[index] if index < len(streams) else f"stream{index}" for index in range(len(frames))]
    io, inference, members, control = None, 0.0, [], None
    for index, member, written in _member_runs(request, spec):
        # Member 0 with no --da-obs-deny reads the frames as fetched: the deterministic analysis.
        member_frames, record = ((frames, None) if spec is None
                                 else ensemble.apply_member(frames, names, spec, member, not_loaded))
        _synchronize(torch, device)
        begin = time.perf_counter()
        analysis = model(*member_frames)
        if binning is not None and model_time is not None:
            analysis = analysis.assign_coords(time=np.array([np.datetime64(_analysis_time(request), "ns")]))
        _synchronize(torch, device)
        seconds = time.perf_counter() - begin
        inference += seconds
        stage("analysis" if spec is None else f"analysis-m{member:04d}", begin, "GPU")
        _progress(clock, f"analysis in {seconds:.1f}s" + ("" if spec is None else f" (member {member})"))
        analysis = analysis.expand_dims(ensemble=np.array([index]), axis=0).expand_dims(
            lead_time=np.array([np.timedelta64(0, "h")]), axis=2)
        area = request.get("area")
        if area:
            south, west, north, east = (float(value) for value in area)
            lat, lon = _labels(analysis, "lat"), _labels(analysis, "lon")
            # One axis at a time: a device-backed array then never sees a two-array (pointwise) index.
            analysis = analysis.isel(lat=np.flatnonzero((lat >= south) & (lat <= north)))
            analysis = analysis.isel(lon=np.flatnonzero((lon >= west) & (lon <= east)))
        analysis, control = _inflated(analysis, control, spec, member)
        if not written:
            continue
        if io is None:
            io = ParallelFrames(request["output"], request["members"], int(request["seed"]), workers,
                                _frame_seeds(request, spec), request.get("output_attributes"))
            io.add_array(analysis)
        io.write(analysis)
        if record is not None:
            members.append(dict(record, inference_seconds=round(seconds, 3)))
    begin = time.perf_counter()
    files = io.close()
    stage("staging_tail", begin, f"{workers} processes")
    inventory = dict(counts=counts, window_hours=obs["window_hours"],
                     satellite=bool(obs.get("satellite", True)), archive=obs.get("archive"))
    if binning is not None:
        inventory.update(analysis_time=request["init"], observation_binning=binning["binning"],
                         model_time=binning.get("model_time"), shift_minutes=binning.get("shift_minutes", 0),
                         time_of_day_out_of_training=_background_module().time_of_day_out_of_training(
                             request["model_class"], _analysis_time(request)))
    if sources_by_stream is not None:
        inventory.update(source=wis2["mode"], by_source=sources_by_stream, wis2=wis2.get("receipt"))
    result = dict(files=files, observations=inventory, inference_seconds=round(inference, 3), device=device,
                  kernels=kernels)
    if spec is not None:
        result["ensemble"] = _ensemble_record(spec, members)
    return result


def _load_obs_module(name):
    """``woof/obs/<name>.py`` loaded by path: this interpreter imports no woof package."""
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    spec = spec_from_file_location(f"_gpuwm_{name}", Path(__file__).with_name("obs") / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _analysis_frame(analysis):
    """An analysis as the (ensemble, time, lead_time, variable, lat, lon) lead-0 frame the writer takes."""
    import numpy as np
    if "batch" in analysis.dims:
        analysis = analysis.isel(batch=0, drop=True)
    if "lead_time" in analysis.dims:
        leads = np.asarray(analysis.coords["lead_time"].values).astype("timedelta64[ns]")
        if leads.shape != (1,) or leads[0] != np.timedelta64(0, "ns"):
            raise ValueError(f"the analysis is at leads {leads}, not the cycle itself")
        analysis = analysis.assign_coords(lead_time=np.array([np.timedelta64(0, "h")]))
    else:
        analysis = analysis.expand_dims(lead_time=np.array([np.timedelta64(0, "h")]), axis=1)
    return analysis.expand_dims(ensemble=np.array([0]), axis=0)


def assimilate_aida(request, workers, clock, stage, device):
    """Run one AIDA analysis: an IFS ENS member and OISST, updated by observations every 3 h.

    The background and SST come from the model's own ``default_sources`` (Earth2Studio 1.0.0: IFS ENS
    member 1 on the Google Cloud mirror, prior-day OISST) at the background lead
    (``observations.background_lead_hours``); the observation slots from NNJA, or with WIS2 laid out by
    ``woof/obs/e2s_aida.py``. The network stays on the GPU; the analysis is written as the lead-0 frame
    of member 0. Returns the observation inventory (rows per slot, by source, and the gap matrix), the
    background and the files and timings.
    """
    import numpy as np
    import torch
    import earth2studio.models.da as da
    from earth2studio.data import fetch_data, fetch_dataframes
    from earth2studio.grids import infer_grid
    obs = request["observations"]
    aida = _load_obs_module("e2s_aida")
    begin = time.perf_counter()
    model = da.AIDA.load_model(_package(request, da.AIDA), **request.get("loader_kwargs", {}))
    model = model.to(torch.device(device))
    stage("model_load", begin, f"{workers} CPU threads / network")
    _progress(clock, f"AIDA on {device}, {model.assimilation_steps} updates; model_load "
              f"{time.perf_counter() - begin:.1f}s")
    signatures = list(model.input_coords())
    sources = list(model.default_sources())
    slots = list(aida.SLOTS)
    if len(signatures) != 2 + len(slots) or len(sources) != len(signatures):
        raise ValueError(f"AIDA declares {len(signatures)} inputs and {len(sources)} sources; "
                         f"woof maps 2 fields and {len(slots)} observation slots")
    init = np.array([np.datetime64(request["init"])], dtype="datetime64[ns]")
    lead = np.asarray(signatures[0].coords["lead_time"].values).astype("timedelta64[ns]")
    if int(lead[-1] / np.timedelta64(1, "h")) != int(obs["background_lead_hours"]):
        raise ValueError(f"AIDA's background lead is {lead}, the request's {obs['background_lead_hours']} h")
    begin = time.perf_counter()
    plan = obs.get("background_plan")
    if plan is None or (plan["mode"] == "exact" and plan.get("source", "ifs-ens") == "ifs-ens"):
        # The model's own sources: the IFS ENS member at its step 0 and the lagged OISST day
        background, sst = (fetch_data(source, init, np.asarray(signature.coords["variable"].values),
                                      lead_time=lead, target_grid=infer_grid(signature))
                           for source, signature in zip(sources[:2], signatures[:2]))
        background_record = dict(source=type(sources[0]).__name__, sst=type(sources[1]).__name__,
                                 kwargs=obs.get("background", {}).get("kwargs"),
                                 lead_hours=int(obs["background_lead_hours"]))
        if plan is not None:
            background_record.update(plan=plan)
    else:
        background, sst, background_record = _planned_aida_background(
            plan, obs, signatures[:2], init, lead, fetch_data, infer_grid)
    stage("background", begin, "network")
    valid = str((init[0] + lead[-1]).astype("datetime64[s]"))
    background_record.update(valid=valid)
    _progress(clock, f"background ({background_record['source']}, {background_record.get('sst')}) valid {valid} "
              f"in {time.perf_counter() - begin:.1f}s")
    request_time = init
    wis2 = obs.get("wis2")
    keep = aida.archive_slots(wis2["mode"] if wis2 else "nnja")
    pairs = [(slot, source, signature) for slot, source, signature in zip(slots, sources[2:], signatures[2:])
             if source is not None and slot in keep]
    begin = time.perf_counter()
    archive = {}
    if pairs:
        fetched = fetch_dataframes([(source, signature) for _, source, signature in pairs], request_time)
        archive = {slot: frame for (slot, _, _), frame in zip(pairs, fetched)}
    if wis2 is None:
        frames = [archive.get(slot) for slot in slots]
        by_source = None
    else:
        merge = _load_obs_module("e2s_obs_merge")
        streams = merge.read_frames(wis2["directory"], wis2["frames"], wis2.get("channels"))
        frames, by_source = aida.combine(wis2["mode"], archive, aida.adapt(streams), request_time)
    stage("observations", begin, f"{workers} CPU threads / network")
    counts = {slot: (0 if frame is None else int(len(frame))) for slot, frame in zip(slots, frames)}
    _progress(clock, f"observations in {time.perf_counter() - begin:.1f}s: {counts}")
    if not any(counts.values()):
        raise ValueError(f"no observations in the window around {request['init']}; "
                         "an analysis from no observations is refused")
    spec, ensemble = _analysis_ensemble(request)
    io, inference, members, control = None, 0.0, [], None
    for index, member, written in _member_runs(request, spec):
        # Member 0 with no --da-obs-deny reads the frames as fetched and the default background: the
        # deterministic analysis.
        member_frames, record = ((frames, None) if spec is None
                                 else ensemble.apply_member(frames, slots, spec, member))
        member_background = background
        if spec is not None and spec.get("background_members") and member:
            begin = time.perf_counter()
            ens_member = int(spec["background_mapping"][str(member)])
            member_background, member_record = _aida_member_background(
                obs, signatures[:2], sources, init, lead, fetch_data, infer_grid, ens_member)
            stage(f"background-m{member:04d}", begin, "network")
            record = dict(record, background=dict(member_record, valid=valid))
        elif record is not None:
            record = dict(record, background={"ens_member": (background_record.get("kwargs") or {}).get("member"),
                                              "source": background_record.get("source"), "shared": True})
        _synchronize(torch, device)
        begin = time.perf_counter()
        with ExitStack() as stack:
            binning = _aida_windows(model, obs, request, stack)
            analysis = model(member_background, sst, *member_frames)
        _synchronize(torch, device)
        seconds = time.perf_counter() - begin
        inference += seconds
        stage("analysis" if spec is None else f"analysis-m{member:04d}", begin, "GPU")
        _progress(clock, f"analysis in {seconds:.1f}s" + ("" if spec is None else f" (member {member})"))
        analysis = _analysis_frame(analysis)
        if index:
            analysis = analysis.assign_coords(ensemble=np.array([index]))
        area = request.get("area")
        if area:
            south, west, north, east = (float(value) for value in area)
            lat, lon = _labels(analysis, "lat"), _labels(analysis, "lon")
            analysis = analysis.isel(lat=np.flatnonzero((lat >= south) & (lat <= north)))
            analysis = analysis.isel(lon=np.flatnonzero((lon >= west) & (lon <= east)))
        analysis, control = _inflated(analysis, control, spec, member)
        if not written:
            continue
        if io is None:
            io = ParallelFrames(request["output"], request["members"], int(request["seed"]), workers,
                                _frame_seeds(request, spec), request.get("output_attributes"))
            io.add_array(analysis)
        io.write(analysis)
        if record is not None:
            members.append(dict(record, inference_seconds=round(seconds, 3)))
    begin = time.perf_counter()
    files = io.close()
    stage("staging_tail", begin, f"{workers} processes")
    inventory = dict(counts=counts, window_hours=obs["window_hours"], satellite=True, archive=obs.get("archive"),
                     assimilation_steps=int(model.assimilation_steps), gap_matrix=aida.GAP_MATRIX,
                     wis2_not_taken=list(aida.NOT_TAKEN), background=background_record,
                     analysis_time=request["init"], **binning,
                     time_of_day_out_of_training=_background_module().time_of_day_out_of_training(
                         "AIDA", _analysis_time(request)))
    if by_source is not None:
        inventory.update(source=wis2["mode"], by_source=by_source, wis2=wis2.get("receipt"))
    result = dict(files=files, observations=inventory, inference_seconds=round(inference, 3), device=device,
                  kernels=None)
    if spec is not None:
        result["ensemble"] = _ensemble_record(spec, members)
    return result


def _aida_member_background(obs, signatures, sources, init, lead, fetch_data, infer_grid, ens_member):
    """An analysis-ensemble member's AIDA background (``--da-background-members``): IFS ENS member
    ``ens_member`` in place of the default member 1, by the same route as the control's (the model's own
    IFS_ENS step 0 at a whole six-hour background, else the planned lead or blend). The SST stays the
    control's. Returns ``(background, record)``."""
    import numpy as np
    plan = obs.get("background_plan")
    if plan is None or (plan["mode"] == "exact" and plan.get("source", "ifs-ens") == "ifs-ens"):
        kwargs = dict(obs.get("background", {}).get("kwargs") or {}, member=int(ens_member))
        source = type(sources[0])(**kwargs)
        background = fetch_data(source, init, np.asarray(signatures[0].coords["variable"].values),
                                lead_time=lead, target_grid=infer_grid(signatures[0]))
        return background, dict(source=type(sources[0]).__name__, kwargs=kwargs, ens_member=int(ens_member),
                                lead_hours=int(obs["background_lead_hours"]))
    background, _, record = _planned_aida_background(plan, obs, signatures, init, lead, fetch_data, infer_grid,
                                                     ens_member=ens_member, with_sst=False)
    return background, dict(record, ens_member=int(ens_member))


def _analysis_ensemble(request):
    """An analysis ensemble's spec (``request["ensemble"]``) and woof/obs/e2s_da_ensemble.py, or ``(None, None)``
    for the deterministic analysis."""
    spec = request.get("ensemble")
    if not spec:
        return None, None
    return spec, _load_obs_module("e2s_da_ensemble")


def _member_runs(request, spec):
    """``(index, member, written)`` per analysis: every requested member of an ensemble, one after the other with
    the model loaded once (no batch axis: each member reads its own observation frames); otherwise the one member.
    With ``--da-inflate`` the control (member 0) runs first, and is run unwritten when it is not requested: every
    other member is scaled about it."""
    members = [int(member) for member in request["members"]]
    if spec is None:
        return [(0, members[0], True)]
    runs = [(index, member, True) for index, member in enumerate(members)]
    if spec.get("inflate") is None:
        return runs
    return ([run for run in runs if run[1] == 0] or [(0, 0, False)]) + [run for run in runs if run[1] != 0]


def _inflated(analysis, control, spec, member):
    """``(analysis, control)`` after ``--da-inflate ALPHA``: member 0 is kept as the control, bit for bit; any
    other member becomes ``x0 + ALPHA (x - x0)`` (multiplicative inflation of its departure from the control).
    Unchanged without the option."""
    if spec is None or spec.get("inflate") is None:
        return analysis, control
    if member == 0:
        return analysis, analysis.data
    if control is None or control.shape != analysis.shape:
        raise ValueError(f"--da-inflate: member {member} has no control analysis of its shape to scale about")
    alpha = float(spec["inflate"])
    return analysis.copy(data=control + alpha * (analysis.data - control)), control


def _frame_seeds(request, spec):
    """Each member frame's ``earth2_generation_seed``: the control keeps the run's seed (its frame is today's),
    the others their spawned seed. ``None`` (the run's seed) without an ensemble."""
    if spec is None or not spec.get("member_plan"):
        return None
    seeds = {int(item["member"]): int(item["seed"]) for item in spec["member_plan"]}
    # The control's seed is the row's (a plain member-0 run's), whatever the member list's order (2,0 runs with the
    # request seed of member 2).
    control = int(spec.get("control_seed", request["seed"]))
    return [control if int(member) == 0 else seeds[int(member)] for member in request["members"]]


def _ensemble_record(spec, members):
    """The runner's account of an analysis ensemble: how the members ran and what each read."""
    plan = {int(item["member"]): item for item in spec.get("member_plan") or ()}
    blank = {"seed": None, "spawn_key": None, "noise_ids": {}}
    extra = {}
    if spec.get("inflate") is not None:  # the control ran first; the records keep the request's order
        order = [int(member) for member in spec.get("members") or ()]
        members = sorted(members, key=lambda record: order.index(int(record["member"]))
                         if int(record["member"]) in order else len(order))
        extra["inflate"] = {"alpha": float(spec["inflate"]), "about": "member 0 (the control)",
                            "control_written": 0 in order}
    return {"execution": "loop", **extra,
            "why": "the model is loaded once and called once per member: each member reads its own observation "
                   "frames (and, with --da-background-members, its own background), which the analysis "
                   "models take one analysis time at a time, with no member (batch) axis",
            "base_seed": spec.get("base_seed"),
            "members": [dict(record, seed=plan.get(int(record["member"]), blank)["seed"],
                             spawn_key=plan.get(int(record["member"]), blank)["spawn_key"],
                             noise_ids=plan.get(int(record["member"]), blank)["noise_ids"]) for record in members]}


def _aida_windows(model, obs, request, stack):
    """AIDA's update windows: half-widths (narrowed on request) and the hourly files each update reads.

    Earth2Studio 1.0.0 hands an update at ``valid`` the files in ``(valid - 2 h, valid + 2 h]``: right at a
    whole hour, but at 07:40 it drops the files ending at 10:00 and 07:00, which hold the 09 and 06 UTC
    synoptic reports inside the +-1.5 h windows of the 07:40 and 04:40 updates. Off the hour the selection
    is made relative to the update time (``earth2_background.aida_bins``) by an in-process override."""
    background = _background_module()
    half = float(obs.get("half_width_hours", 1.5))
    window = (-half, half)
    if "trained_half_width_hours" in obs:
        meshes = [mesh for encoder in model._runtime._model.obs_encoders for mesh in encoder.meshes]
        trained = float(obs["trained_half_width_hours"])
        declared = {tuple(float(edge) for edge in mesh.da_window_size) for mesh in meshes}
        if declared != {(-trained, trained)} or not 0 < half <= trained:
            raise ValueError(f"an AIDA half-width of {half:g} h: the model's meshes read {sorted(declared)}")
        for mesh in meshes:
            stack.enter_context(_replaced(mesh, "da_window_size", window))
    record = {"half_width_hours": window[1]}
    if background.on_clock(_analysis_time(request), 1):
        record["observation_binning"] = "hourly files within (update - 2 h, update + 2 h] (Earth2Studio)"
        return record
    import earth2studio.models.da.aida as wrapper

    def select(runtime, source, hours, valid_time, cap):
        kept = background.aida_bins(hours, valid_time, window)
        if not kept:
            import torch
            return torch.empty((1, 0, 0), device=runtime.device)
        return runtime.prepare_observations(source, kept, valid_time, max_observations=cap)
    stack.enter_context(_replaced(wrapper, "_prepare_packed", select))
    record["observation_binning"] = "hourly files overlapping each update's window (relative to the update)"
    return record


def _planned_aida_background(plan, obs, signatures, init, lead, fetch_data, infer_grid, ens_member=None,
                             with_sst=True):
    """AIDA's background and SST from ``plan`` (``earth2_background.background_plan``): one lead, or two
    bracketing leads blended per variable; the SST from the bracketing daily OISST fields.

    The fields are relabelled to the analysis's own (time, lead) so the model takes them as its
    background at ``init + lead``. ``ens_member`` (an analysis ensemble's ``--da-background-members``) takes
    that IFS ENS member instead of the choice's own; ``with_sst`` False leaves the SST (``None``) to the
    caller. Returns ``(background, sst, record)``."""
    from datetime import datetime
    import numpy as np
    background_module = _background_module()
    name = plan.get("source", "ifs-ens")
    choice = obs["background_choices"]["woof" if name.startswith("woof:") else name]
    background_signature, sst_signature = signatures
    variables = [str(item) for item in np.asarray(background_signature.coords["variable"].values)]
    kwargs = choice.get("kwargs") if ens_member is None else dict(choice.get("kwargs") or {}, member=int(ens_member))
    record = dict(source=choice["class"], kwargs=kwargs, choice=name, plan=plan,
                  lead_hours=int(obs["background_lead_hours"]))
    if choice.get("note"):
        record["note"] = choice["note"]
    if name.startswith("woof:"):
        fields = _woof_background(plan, variables, background_signature)
    else:
        import earth2studio.data as data
        import earth2studio.lexicon as lexicon
        vocabulary = getattr(lexicon, choice["lexicon"]).VOCAB
        if choice.get("lexicon_additions"):
            # In-process: the background's own files carry these fields under the keys the mapping names
            for key, value in choice["lexicon_additions"].items():
                vocabulary.setdefault(key, value)
            record["lexicon_additions"] = choice["lexicon_additions"]
        missing = [item for item in variables if item not in vocabulary]
        if missing:
            raise ValueError(f"the {name} background has no {missing}; AIDA takes no background with a field missing")
        source = getattr(data, choice["class"])(**(kwargs or {}))
        leads = np.array([np.timedelta64(int(hours), "h") for hours in plan["leads_hours"]]).astype("timedelta64[ns]")
        start = np.array([np.datetime64(datetime.fromisoformat(plan["init"]))], dtype="datetime64[ns]")
        fields = fetch_data(source, start, np.asarray(variables), lead_time=leads,
                            target_grid=infer_grid(background_signature))
    fields = fields.transpose("time", "lead_time", "variable", "lat", "lon")
    values = np.asarray(_host_values(fields))
    if len(plan["leads_hours"]) == 1:
        blended = values[0, 0]
        record["kinds"] = ["one lead, unchanged"]
    else:
        step = plan["leads_hours"][1] - plan["leads_hours"][0]
        blended, kinds = background_module.blend(values[0, 0], values[0, 1], plan["weights"][1], variables,
                                                 periods=(step, step))
        record["kinds"] = sorted(set(kinds.values()))
    background = _relabelled(fields.isel(lead_time=[0]), blended, init, lead)
    if not with_sst:
        return background, None, record
    sst, record["sst"] = _planned_sst(obs, sst_signature, init, lead, fetch_data, infer_grid)
    return background, sst, record


def _relabelled(template, values, init, lead):
    """``template`` (one time, one lead) holding ``values`` at the analysis's time and the model's lead."""
    import numpy as np
    shaped = np.asarray(values).reshape(template.shape)
    out = template.copy(data=shaped)
    return out.assign_coords(time=np.asarray(init, dtype="datetime64[ns]"),
                             lead_time=np.asarray(lead[-1:], dtype="timedelta64[ns]"))


def _planned_sst(obs, signature, init, lead, fetch_data, infer_grid):
    """OISST at the background's lagged time, interpolated between the bracketing daily fields (12 UTC each),
    or the earlier one held when the later is not published. Returns ``(sst, record)``."""
    from datetime import datetime, timedelta
    import numpy as np
    import earth2studio.data as data
    background_module = _background_module()
    lag = int(obs["background"].get("sst_kwargs", {}).get("lag_days", 1))
    valid = (init[0] + lead[-1]).astype("datetime64[s]").astype(datetime)
    variables = np.asarray(signature.coords["variable"].values)
    fields = {}

    def day(stamp):
        if stamp not in fields:
            source = data.OISST(lag_days=0, lookback_days=1)
            fields[stamp] = fetch_data(source, np.array([np.datetime64(f"{stamp}T00:00")], dtype="datetime64[ns]"),
                                       variables, lead_time=np.array([np.timedelta64(0, "ns")]),
                                       target_grid=infer_grid(signature))
        return fields[stamp]

    def published(date):
        try:
            day(f"{date:%Y-%m-%d}")
            return True
        except Exception:  # not yet posted (or unreachable): the earlier day is held
            return False
    moment = valid - timedelta(days=lag)
    plan = background_module.sst_plan(moment, published=published)
    parts = [np.asarray(day(stamp).values) for stamp in plan["days"]]
    values = sum(weight * part for weight, part in zip(plan["weights"], parts))
    sst = _relabelled(day(plan["days"][0]), values, init, lead)
    return sst, dict(plan, source="OISST", lag_days=lag, at=f"{moment:%Y-%m-%dT%H:%M}")


def _woof_background(plan, variables, signature):
    """A woof Earth-2 forecast's frames (``--da-background woof:<dir>``) at the plan's leads, as one
    (time, lead_time, variable, lat, lon) array on the model's grid; a missing variable is refused."""
    import json
    from pathlib import Path
    import numpy as np
    import xarray as xr
    root = Path(plan["source"].split(":", 1)[1])
    receipt = json.loads((root / "earth2-run.json").read_text())
    files = {int(item["lead_hours"]): item["path"] for item in receipt["runner"]["files"] if item["member"] == 0}
    arrays = []
    for hours in plan["leads_hours"]:
        if hours not in files:
            raise ValueError(f"the woof forecast in {root} has no lead {hours} h (it has {sorted(files)})")
        with xr.open_dataset(files[hours]) as frame:
            missing = [name for name in variables if name not in frame.data_vars]
            if missing:
                raise ValueError(f"the woof forecast in {root} lacks the background's {missing}; "
                                 "AIDA takes no background with a field missing")
            stack = np.stack([np.asarray(frame[name].values).reshape(frame[name].shape[-2:]) for name in variables])
            lat, lon = np.asarray(frame["lat"].values), np.asarray(frame["lon"].values)
        arrays.append(stack)
    grid_lat = np.asarray(signature.coords["lat"].values)
    grid_lon = np.asarray(signature.coords["lon"].values)
    if lat.shape != grid_lat.shape or lon.shape != grid_lon.shape or not (
            np.allclose(lat, grid_lat) and np.allclose(lon, grid_lon)):
        raise ValueError(f"the woof forecast in {root} is on a {lat.size}x{lon.size} grid, not AIDA's "
                         f"{grid_lat.size}x{grid_lon.size} 0.25 degree grid; it is not regridded")
    return xr.DataArray(np.stack(arrays)[None], dims=("time", "lead_time", "variable", "lat", "lon"),
                        coords={"time": [np.datetime64(plan["init"], "ns")],
                                "lead_time": np.array([np.timedelta64(int(h), "h") for h in plan["leads_hours"]]),
                                "variable": variables, "lat": grid_lat, "lon": grid_lon})


WOOF_ANALYSIS = "WoofAnalysis"


def whole_seconds(times, *, raw=None, unit_seconds=3600.0):
    """Decoded times on the nearest whole second when they lie within the f64 rounding error of it.

    The rule is the Rust decoders' (mapped engine, rw_netcdf ``snap_to_whole_second``): a time is
    snapped when it is within ``4 * eps * |value| * unit_seconds`` of a whole second, ``value`` being
    the raw coordinate in its CF unit. Give ``raw`` and ``unit_seconds`` when the reader has them.
    Without them the bound is taken on Earth2Studio's clock (f8 hours since 0001-01-01, the units
    these frames carry), which is ``4 * eps * |seconds since 0001-01-01|``: tens of microseconds in
    this era, the tightest bound that still covers that clock's rounding. f8 hours since 0001-01-01
    cannot hold a minute such as 07:40 exactly and decodes it microseconds off; a genuine fraction of
    a second (0.0005 s) is never moved."""
    import numpy as np
    values = np.atleast_1d(np.asarray(times, dtype="datetime64[ns]"))
    nanos = values.astype("int64")
    second = 1_000_000_000
    nearest = np.floor_divide(nanos + second // 2, second) * second
    if raw is not None:
        tolerance = 4.0 * np.finfo(np.float64).eps * np.abs(np.atleast_1d(np.asarray(raw, dtype=float))) \
            * float(unit_seconds)
    else:
        epoch = np.datetime64("0001-01-01T00:00:00", "s")
        since = (nearest // second).astype("datetime64[s]") - epoch
        tolerance = 4.0 * np.finfo(np.float64).eps * np.abs(since.astype("int64").astype(float))
    close = np.abs(nanos - nearest) <= tolerance * 1e9
    return np.where(close, nearest, nanos).astype("datetime64[ns]")


def _ic_source(request, class_name=None, kwargs=None):
    """The initial-condition data source a request names: an Earth2Studio class, or woof's analysis frames."""
    name = request["ic_class"] if class_name is None else class_name
    kwargs = request.get("ic_kwargs", {}) if kwargs is None else kwargs
    if name == WOOF_ANALYSIS:
        return WoofAnalysisSource(**kwargs)
    import earth2studio.data as data
    return getattr(data, name)(**kwargs)


class WoofAnalysisSource:
    """An Earth2Studio data source over the Earth-2 analyses woof made (``ic_class`` ``WoofAnalysis``).

    ``frames`` maps each analysis time (naive UTC ISO) to member 0's lead-0 frame of that analysis run, the
    NetCDF layout ``_write_frame`` writes (and :func:`_woof_background` reads). ``source(time, variable)``
    gives an ``xr.DataArray`` over ``(time, variable, lat, lon)`` in ARCO's conventions (latitude from north
    to south, longitude 0..360 east); history leads are times here. Once :meth:`require` has the model's
    ``input_coords``, the source itself selects the model's lat/lon labels exactly (720 rows of HealDA's 721,
    a 1-degree grid from a 0.25-degree one) and checks the shape, rather than relying on Earth2Studio's
    ``map_field`` (whose fallback is a nearest-label selection). A time or variable the analyses lack is
    refused; nothing is regridded or filled."""

    def __init__(self, frames, analysis=None, model=None, lat=None, lon=None, **_):
        import numpy as np
        self.analysis = analysis or "Earth-2"
        self.model = model or "the model"
        self.frames = {whole_seconds(np.datetime64(str(moment), "ns"))[0]: str(path)
                       for moment, path in dict(frames).items()}
        self._variables = None
        self._grid = None
        self._target = None
        if lat is not None and lon is not None:
            self.target(lat, lon)

    def _read(self, path):
        import xarray as xr
        return xr.open_dataset(path)

    def _inventory(self):
        if self._variables is None:
            import numpy as np
            with self._read(next(iter(self.frames.values()))) as frame:
                self._variables = [str(name) for name in frame.data_vars
                                   if frame[name].ndim >= 2 and name not in ("lat", "lon")]
                self._grid = (np.asarray(frame["lat"].values), np.asarray(frame["lon"].values))
        return self._variables, self._grid

    def target(self, lat, lon):
        """Serve the model's own lat/lon labels (selected exactly from the analysis grid, never regridded)."""
        import numpy as np
        self._target = (np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))

    def require(self, variables, coords=None, *, init=None):
        """Refuse a model whose inputs the analysis lacks, whose grid it does not hold exactly, or whose
        input times (``init`` + each ``input_coords`` lead) are not among the analyses woof made."""
        import numpy as np
        have, (lat, lon) = self._inventory()
        missing = [str(name) for name in np.asarray(variables).tolist() if str(name) not in have]
        if missing:
            raise ValueError(f"{self.model}: the {self.analysis} analysis has no {', '.join(missing)}, which the "
                             "model takes as input; start it from another source")
        if coords is None:
            return
        sizes = _sizes(coords)
        if "lat" in sizes and "lon" in sizes:
            want_lat = np.round(np.asarray(_labels(coords, "lat"), dtype=float), 6)
            want_lon = np.round(np.asarray(_labels(coords, "lon"), dtype=float) % 360.0, 6)
            if not (np.isin(want_lat, np.round(lat.astype(float), 6)).all()
                    and np.isin(want_lon, np.round(lon.astype(float) % 360.0, 6)).all()):
                raise ValueError(f"{self.model} reads a {want_lat.size}x{want_lon.size} grid the {self.analysis} "
                                 f"analysis ({lat.size}x{lon.size}) does not hold; it is not regridded")
            self.target(_labels(coords, "lat"), _labels(coords, "lon"))
        if init is not None and "lead_time" in sizes:
            leads = np.asarray(_labels(coords, "lead_time")).astype("timedelta64[ns]")
            start = whole_seconds(np.datetime64(str(init), "ns"))[0]
            absent = [start + lead for lead in leads if start + lead not in self.frames]
            if absent:
                raise ValueError(
                    f"{self.model} reads its input at "
                    + ", ".join(str(start + lead)[:16] for lead in leads)
                    + f"; woof made the {self.analysis} analyses at "
                    + ", ".join(str(moment)[:16] for moment in sorted(self.frames))
                    + f" (no {', '.join(str(moment)[:16] for moment in absent)}). The table's "
                    "input_history_hours for this row disagree with the model; it is not started")

    def __call__(self, time, variable):
        import numpy as np
        import xarray as xr
        times = whole_seconds(time)
        variables = [variable] if isinstance(variable, str) else [str(name) for name in np.asarray(variable).tolist()]
        stacks, grid = [], None
        for moment in times:
            path = self.frames.get(moment)
            if path is None:
                raise ValueError(f"no {self.analysis} analysis at {moment}; woof made them at "
                                 + ", ".join(str(key) for key in sorted(self.frames)))
            with self._read(path) as frame:
                missing = [name for name in variables if name not in frame.data_vars]
                if missing:
                    raise ValueError(f"the {self.analysis} analysis at {moment} has no {', '.join(missing)}; "
                                     "a model input is never filled")
                stack = np.stack([np.asarray(frame[name].values).reshape(frame[name].shape[-2:])
                                  for name in variables])
                lat, lon = np.asarray(frame["lat"].values), np.asarray(frame["lon"].values) % 360.0
            # ARCO's order: latitude north to south, longitude ascending from 0.
            lat_order, lon_order = np.argsort(-lat, kind="stable"), np.argsort(lon, kind="stable")
            stack, lat, lon = stack[:, lat_order][:, :, lon_order], lat[lat_order], lon[lon_order]
            if grid is not None and not (np.array_equal(grid[0], lat) and np.array_equal(grid[1], lon)):
                raise ValueError(f"the {self.analysis} analyses are on different grids")
            grid = (lat, lon)
            stacks.append(stack)
        values, (lat, lon) = np.stack(stacks), grid
        if self._target is not None:
            values, lat, lon = self._select(values, lat, lon)
        return xr.DataArray(values, dims=("time", "variable", "lat", "lon"),
                            coords={"time": times, "variable": np.array(variables), "lat": lat, "lon": lon})

    def _select(self, values, lat, lon):
        """The model's lat/lon labels, each an exact analysis label (rounded to 1e-6 degrees)."""
        import numpy as np
        want_lat, want_lon = self._target
        rows = {value: index for index, value in enumerate(np.round(lat.astype(float), 6).tolist())}
        columns = {value: index for index, value in enumerate(np.round(lon.astype(float) % 360.0, 6).tolist())}
        try:
            row_index = [rows[value] for value in np.round(want_lat, 6).tolist()]
            column_index = [columns[value] for value in np.round(want_lon % 360.0, 6).tolist()]
        except KeyError as error:
            raise ValueError(f"{self.model} reads a {want_lat.size}x{want_lon.size} grid the {self.analysis} "
                             f"analysis ({lat.size}x{lon.size}) does not hold; it is not regridded") from error
        values = values[:, :, row_index][:, :, :, column_index]
        if values.shape[-2:] != (want_lat.size, want_lon.size):
            raise ValueError(f"{self.model}: the {self.analysis} analysis selected onto {values.shape[-2:]}, "
                             f"not the model's {want_lat.size}x{want_lon.size}")
        return values, want_lat, want_lon


def _observations_with_wis2(wis2, streams, sources, schemas, init, fetch_dataframes):
    """The model's frames with WIS2's (``woof/obs/e2s_obs_merge.py``, loaded by path), and rows by source."""
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    import numpy as np
    spec = spec_from_file_location("_gpuwm_e2s_obs_merge",
                                   Path(__file__).with_name("obs") / "e2s_obs_merge.py")
    merge = module_from_spec(spec)
    spec.loader.exec_module(merge)
    keep = merge.nnja_streams(wis2["mode"], streams)
    pairs = [(stream, source, schema) for stream, source, schema in zip(streams, sources, schemas)
             if stream in keep]
    request_time = np.array([np.datetime64(init)], dtype="datetime64[ns]")
    archive = {}
    if pairs:
        fetched = fetch_dataframes([(source, schema) for _, source, schema in pairs], request_time)
        archive = {stream: frame for (stream, _, _), frame in zip(pairs, fetched)}
    frames = merge.read_frames(wis2["directory"], wis2["frames"], wis2.get("channels"))
    return merge.combine(wis2["mode"], streams, archive, frames, request_time)


def _load_earth2bufr() -> None:
    """Load earth2bufr's Rust extension once, before any decoder thread starts.

    earth2bufr 0.1.x loads ``earth2bufr._lib`` lazily from ``_get_lib()`` with
    no lock. When Earth2Studio's NNJA sources decode several BUFR files at once
    (``asyncio.to_thread``; an off-cycle AIDA analysis reads the 06 and 12 UTC
    files together), a second thread can import while the first is still
    loading: ``import earth2bufr._lib as m`` then reads the package's
    ``_lib = None`` placeholder, and ``set_num_threads`` fails with
    ``'NoneType' object has no attribute 'set_num_threads_rust'``. Loading it
    here, on one thread, leaves every later call the loaded module. Runtimes
    without earth2bufr are untouched."""

    try:
        import earth2bufr
    except ImportError:
        return
    loader = getattr(earth2bufr, "_get_lib", None)
    if loader is not None:
        loader()


def main(argv) -> int:
    import os
    # Growable segments keep the decoder allocation beside live tensors.
    # Preserve an allocator setting supplied by the caller.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Earth2Studio 1.x swaps Torch's CUDA allocator for RMM on import, which
    # breaks torch.cuda memory statistics (the run receipt's peaks, the batch
    # sizing measured against the caching allocator). Keep Torch's allocator,
    # as under 0.19; a caller may still set EARTH2STUDIO_DISABLE_RMM=0.
    os.environ.setdefault("EARTH2STUDIO_DISABLE_RMM", "1")
    from pathlib import Path
    from importlib.util import module_from_spec, spec_from_file_location
    # Load the shared opt-out contract without importing the engine package
    # into the isolated Earth2Studio environment. This also guards direct use.
    spec = spec_from_file_location("_gpuwm_local_gpu", Path(__file__).with_name("local_gpu.py"))
    local_gpu = module_from_spec(spec)
    spec.loader.exec_module(local_gpu)
    prepare_only = len(argv) == 3 and argv[1] == "--prepare-loader-inputs"
    if not prepare_only and local_gpu.no_local_gpu():
        raise ValueError(f"{local_gpu.NO_LOCAL_GPU_ENV} is set; Earth2 generation cannot open the local GPU")
    from importlib.metadata import version
    request = json.loads(Path(argv[2] if prepare_only else argv[1]).read_text(encoding="utf-8"))
    if version("earth2studio") != request["pinned_version"]:
        raise ValueError("Earth2Studio version differs from the pinned runtime table")
    pinned = (request.get("transformers") or {}).get("pinned_version")
    if pinned and version("transformers") != pinned:
        # The model's code ships inside transformers: another release is another model implementation.
        raise ValueError(f"transformers {version('transformers')} differs from the row's pinned {pinned}")
    # Configure allocation before importing Torch or initializing CUDA.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    workers = _cpu_count()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(workers)
    os.environ.update({key: str(value) for key, value in request.get("runtime_env", {}).items()})
    os.environ["EARTH2STUDIO_MODEL_CACHE"] = request["weight_cache"]
    os.environ["EARTH2STUDIO_CACHE"] = request["data_cache"]
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    _load_earth2bufr()
    if prepare_only:
        # The CPU stage, run before GPU admission with every device hidden:
        # loader inputs, CPU model construction into the constructed-model
        # cache, and the initial conditions into this run's data cache.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        started = time.perf_counter()
        stages = []

        def staged(name, begin, parallelism):
            stages.append({"stage": name, "started_unix": time.time() - (time.perf_counter() - begin),
                           "seconds": round(time.perf_counter() - begin, 3), "parallelism": parallelism})
        constructed = initial = None
        with loader_cache_lock(request):
            begin = time.perf_counter()
            loader_inputs = prepare_loader_inputs(request)
            staged("loader_input_prepare", begin, f"{workers} CPU threads / network")
            if request.get("model_class") and request.get("kind") != "assimilation":
                seed = int(request.get("seed", 0))
                kwargs = {key: seed if value == "$seed" else value
                          for key, value in request.get("loader_kwargs", {}).items()}
                begin = time.perf_counter()
                constructed = build_constructed(request, loader_inputs, kwargs, workers)
                staged("model_construct_cpu", begin, f"{workers} CPU threads"
                       + (", constructed-model cache" if constructed["cache_hit"] else ""))
        if request.get("transformers"):
            # A transformers row builds in seconds on the card; its CPU stage is the
            # initial conditions, whose fields the row's vocabulary names.
            _surface_levtype_requests(request["transformers"].get("ic_surface_levtype", ()))
            coords = TransformersForecaster.input_coords_from_package(request["transformers"],
                                                                      request["package_root"])
            begin = time.perf_counter()
            initial = prefetch_initial_conditions(request, dict(
                variable=[str(value) for value in coords["variable"]],
                lead_time_ns=[int(value) for value in coords["lead_time"].astype("timedelta64[ns]").astype("int64")]),
                workers)
            staged("initial_conditions", begin, f"{workers} CPU threads / network")
        if constructed is not None:
            begin = time.perf_counter()
            initial = prefetch_initial_conditions(request, constructed["input_coords"], workers)
            staged("initial_conditions", begin, f"{workers} CPU threads / network")
        print(json.dumps({"schema": "gpuwm-earth2-loader-preparation-v2",
                          "loader_inputs": loader_inputs, "stages": stages,
                          "constructed_model": constructed, "initial_conditions": initial,
                          "seconds": round(time.perf_counter() - started, 3),
                          "parallelism": f"{workers} CPU threads / network",
                          "model_constructed": constructed is not None, "gpu_used": False}), flush=True)
        return 0
    import numpy as np
    import torch
    import earth2studio.data as data
    import earth2studio.models.px as px
    import earth2studio.run as run
    from earth2studio.perturbation import Zero

    # An analysis row also runs on Apple's Metal GPU (torch MPS); every forecast row needs CUDA.
    device = (analysis_device(torch, request) if request.get("kind") == "assimilation"
              else "cuda" if torch.cuda.is_available() else None)
    if device is None:
        raise RuntimeError("Earth2 generation requires a GPU; no CUDA device was admitted")
    clock = time.perf_counter()
    torch.set_num_threads(workers)
    build_threads = min(workers, BUILD_THREADS)
    disco_on_gpu = _disco_precompute_on_gpu()
    # A log line never fails a run: stand-in torch modules (tests) carry no
    # version or device name.
    device_name = (getattr(torch.cuda, "get_device_name", lambda index: "cuda")(0) if device == "cuda"
                   else "Metal (torch MPS)")
    _progress(clock, f"torch {getattr(torch, '__version__', 'unknown')} on {device_name}; {workers} host threads")
    seed = int(request["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    capability = None
    patched = None
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        # torch-harmonics 0.9's k-packed kernel already skips the copy on SM 9.0
        # and 10.0; every other card, and the 0.8.1 layout on any card, is banded.
        capability = tuple(torch.cuda.get_device_capability(0))
        patched = _band_contracted_disco(capability)
    audit = PackageAudit(request["weight_cache"], workers, request.get("expected_weights"))
    started = time.perf_counter()
    stages = []
    def stage(name, begin, parallelism, parent=None):
        record = {"stage": name, "started_unix": time.time() - (time.perf_counter() - begin),
                  "seconds": round(time.perf_counter() - begin, 3), "parallelism": parallelism}
        if parent:
            record["parent_stage"] = parent
        stages.append(record)
    if request.get("kind") == "assimilation":
        try:
            result = assimilate(request, workers, clock, audit, stage, device)
        finally:
            assets = audit.finish()
            Path(request["output"]).with_suffix(".weights.json").write_text(
                json.dumps(assets, indent=2) + "\n", encoding="utf-8")
        finished = time.perf_counter()
        # An analysis ensemble (woof/obs/e2s_da_ensemble.py): one model call per member, its record beside.
        extra = ({} if result.get("ensemble") is None else
                 {"ensemble": result["ensemble"], "workflow_calls": len(request["members"]),
                  "seeds": _frame_seeds(request, request["ensemble"]),
                  "seed_scope": "analysis ensemble: member 0 is the deterministic control; members past it "
                                "draw their observation thinning and perturbation from SeedSequence(base_seed)"
                                ".spawn(N); the analysis models themselves draw no random numbers"})
        print(json.dumps({
            "schema": "gpuwm-earth2-run-v2", "kind": "assimilation", "stages": stages,
            "package_root": request.get("package_root") or request.get("weights_package"),
            "steps": 0, "output": request["output"],
            "load_seconds": next((item["seconds"] for item in stages if item["stage"] == "model_load"), None),
            "run_seconds": round(finished - started, 3),
            **_assimilation_memory(torch, device, capability),
            "device": device, "kernels": result["kernels"],
            "earth2studio": version("earth2studio"), "torch": torch.__version__,
            "model_runtime": {name: _distribution_version(name)
                              for name in request.get("runtime_distributions", ())},
            "members": request["members"], "seed": seed, "seeds": None,
            "seed_scope": "deterministic analysis; no random stream",
            "workflow_calls": 1, "batch_size": 1, "batch_memory": None,
            "files": result["files"], "observations": result["observations"],
            "inference_seconds": result["inference_seconds"],
            "loader_inputs": [], "constructed_model": None,
            "weight_cache": request["weight_cache"], "weights": assets, **extra,
        }), flush=True)
        return 0
    io = None
    transformers_spec = request.get("transformers")
    weight_hashes = None
    try:
        model_class = None if transformers_spec else getattr(px, request["model_class"])
        kwargs = {key: seed if value == "$seed" else value
                  for key, value in request.get("loader_kwargs", {}).items()}
        waiting = time.perf_counter()
        with loader_cache_lock(request):
            stage("loader_lock_wait", waiting, "1 CPU thread, cache lock", "model_load")
            preparing = time.perf_counter()
            loader_inputs = prepare_loader_inputs(request)
            stage("loader_input_prepare", preparing, f"{workers} CPU threads / network", "model_load")
            constructing = time.perf_counter()
            if transformers_spec:
                # The row's files, hashed beside the run and checked against the row at the end.
                from concurrent.futures import ThreadPoolExecutor
                hasher = ThreadPoolExecutor(max_workers=min(4, workers))
                weight_hashes = [(item, hasher.submit(_sha256, Path(request["package_root"]) / item["path"]))
                                 for item in (request.get("expected_weights") or {}).get("files", ())]
                hasher.shutdown(wait=False)
                _surface_levtype_requests(transformers_spec.get("ic_surface_levtype", ()))
                _progress(clock, f"loading {transformers_spec['model_class']} from {request['package_root']}")
                model = TransformersForecaster(transformers_spec, request["package_root"])
                constructed = dict(cache_hit=False, runtime="transformers")
                stage("model_construct", constructing, f"{workers} CPU threads", "model_load")
                _progress(clock, f"constructed in {time.perf_counter() - constructing:.1f}s")
            else:
                # The CPU stage (fetch --prepare-only) built this model already
                # when its identity matches; otherwise construct it here.
                model, constructed = load_constructed(
                    request, constructed_identity(request, loader_inputs, kwargs), audit)
                if model is not None:
                    stage("model_construct_cached", constructing,
                          f"{workers} CPU threads, constructed-model cache", "model_load")
                    _progress(clock, f"constructed model loaded from cache in {time.perf_counter() - constructing:.1f}s")
                else:
                    _progress(clock, f"constructing {request['model_class']} ({build_threads} host threads"
                                     + (", GPU basis" if disco_on_gpu else "") + ")")
                    torch.set_num_threads(build_threads)
                    try:
                        model = model_class.load_model(_package(request, model_class), **kwargs)
                    finally:
                        torch.set_num_threads(workers)
                    constructed = dict(cache_hit=False)
                    stage("model_construct", constructing, f"{workers} CPU threads", "model_load")
                    _progress(clock, f"constructed in {time.perf_counter() - constructing:.1f}s")
        for call in request.get("model_calls", []):
            kwargs = {key: seed if value == "$seed" else value
                      for key, value in call.get("kwargs", {}).items()}
            getattr(model, call["method"])(**kwargs)
        model = model.to(torch.device("cuda"))
        loaded = time.perf_counter()
        stage("model_load", started, f"{build_threads} threads" + (" + GPU basis" if disco_on_gpu else "")
              + " / network")
        _progress(clock, f"model on cuda; model_load {loaded - started:.1f}s")
        source = _whole_open_data_files(_ic_source(request))
        if isinstance(source, WoofAnalysisSource):
            # The model's own inputs, before any rollout: every variable, on a grid the analysis holds.
            # Then the model's input times, init + each input_coords lead, must be analyses woof made,
            # and the source serves the model's lat/lon labels itself.
            source.require(_labels(model.input_coords(), "variable"), model.input_coords(), init=request["init"])
        output_coords = OrderedDict()
        area = request.get("area")
        # Use the model's declared output grid, including 720-row or regional
        # grids. No model-specific grid guesses belong in this runner.
        native = model.output_coords(model.input_coords())
        grid = request.get("output_grid")
        geolocation = {}
        axis_names = {}
        columns = None
        if grid:
            # Regional grids retain the model's declared native window.
            # Cropping by a geographic rectangle would change its projection
            # window and invalidate the packaged source coordinates. The
            # profile names the axes (grid y/x); Earth2Studio 1.x names them
            # native_y/native_x (HRRR: y/x, formerly hrrr_y/hrrr_x).
            native_axes = [grid.get("native_y", grid["y"]), grid.get("native_x", grid["x"])]
            axis_names = {native_axes[0]: grid["y"], native_axes[1]: grid["x"]}
            axes = [grid["y"], grid["x"]]
            shape = tuple(_sizes(native)[axis] for axis in native_axes)
            for kind, unit in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
                values = getattr(model, grid[kind + "_attribute"])
                if hasattr(values, "detach"):
                    values = values.detach().cpu().numpy()
                values = np.asarray(values)
                if values.shape != shape:
                    raise ValueError(f"{kind} geolocation shape differs from declared output axes")
                geolocation[grid.get(kind + "_variable", "lat" if kind == "latitude" else "lon")] = {
                    "axes": axes, "values": values, "units": unit}
        elif area:
            south, west, north, east = (float(value) for value in area)
            lat, lon = _labels(native, "lat"), _labels(native, "lon")
            output_coords["lat"] = lat[(lat >= south) & (lat <= north)]
            if west <= east:
                output_coords["lon"] = lon[(lon >= west) & (lon <= east)]
            else:  # across Greenwich: the frames take the two pieces themselves
                columns = greenwich_columns(lon, west, east)
        timings = {"inference_seconds": 0., "initial_data_seconds": 0., "initial_data_calls": 0}
        original_fetch = run.fetch_data
        def timed_fetch(*args, **kwargs):
            begin = time.perf_counter()
            try:
                return original_fetch(*args, **kwargs)
            finally:
                timings["initial_data_seconds"] += time.perf_counter() - begin
                timings["initial_data_calls"] += 1
                _progress(clock, f"initial data fetch {timings['initial_data_calls']}: "
                                 f"{time.perf_counter() - begin:.1f}s")
        run.fetch_data = timed_fetch
        # PrognosticRunner (forced rows) fetches through its own module's name.
        from earth2studio.run import runner as run_runner
        run_runner.fetch_data = timed_fetch
        original_iterator = model.create_iterator
        steps_done = [0]
        def timed_iterator(*args, **kwargs):
            iterator = original_iterator(*args, **kwargs)
            sent = None
            try:
                while True:
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    try:
                        value = iterator.send(sent) if steps_done[0] else next(iterator)
                    except StopIteration:
                        return
                    torch.cuda.synchronize()
                    timings["inference_seconds"] += time.perf_counter() - begin
                    steps_done[0] += 1
                    _progress(clock, f"rollout step {steps_done[0]}: {time.perf_counter() - begin:.2f}s")
                    sent = yield value
            finally:
                iterator.close()
        model.create_iterator = timed_iterator
        policy = request.get("member_policy")
        perturbation = (member_perturbation(model, policy, request["seeds"])
                        if policy else Zero())
        # Release temporary loader blocks so the query includes reusable space.
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        batch_size, batch_memory = select_batch_size(request, model.input_coords(),
            free_bytes=free_bytes, total_bytes=total_bytes)
        io = ParallelFrames(request["output"], request["members"], seed, workers,
                            request.get("seeds"), request.get("output_attributes"),
                            geolocation, request.get("member_outputs"), axis_names)
        io.columns = columns
        forcing = model.forcing_coords() if callable(getattr(model, "forcing_coords", None)) else None
        if forcing is None:
            run.ensemble([request["init"]], int(request["steps"]), len(request["members"]),
                         model, source, io, perturbation, batch_size=batch_size,
                         output_coords=output_coords, device=torch.device("cuda"))
        else:
            forced_rollout(request, model, source, io, perturbation, output_coords, seed)
        ran = time.perf_counter()
        stage("initial_conditions_and_rollout", loaded, "GPU / " + str(workers) + " threads")
        _progress(clock, "rollout done; closing writers")
        closing, io = io, None
        files = closing.close()
        stage("staging_tail", ran, f"{workers} processes")
        _progress(clock, f"writers closed: {len(files)} files")
    finally:
        primary_error = sys.exc_info()[1]
        cleanup_errors = []
        if io is not None:
            try:
                io.close()
            except Exception as error:
                cleanup_errors.append(error)
        try:
            assets = audit.finish()
            for item, future in weight_hashes or ():
                asset = dict(future.result(), root=request["package_root"], asset=item["path"],
                             revision=(request.get("expected_weights") or {}).get("revision"))
                if item.get("sha256") and asset["sha256"] != item["sha256"]:
                    raise ValueError(f"Weight sha256 differs from the model row: {item['path']}")
                assets.append(asset)
            Path(request["output"]).with_suffix(".weights.json").write_text(
                json.dumps(assets, indent=2) + "\n", encoding="utf-8")
        except Exception as error:
            cleanup_errors.append(error)
        if cleanup_errors:
            if primary_error is None:
                raise cleanup_errors[0]
            for error in cleanup_errors:
                primary_error.add_note(f"Earth2 cleanup also failed: {error!r}")
    finished = time.perf_counter()
    print(json.dumps({
        "schema": "gpuwm-earth2-run-v2", "stages": stages,
        "package_root": request.get("package_root") or request.get("weights_package"),
        "steps": int(request["steps"]),
        "output": request["output"],
        "load_seconds": round(loaded - started, 3),
        "run_seconds": round(finished - loaded, 3),
        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_reserved_gpu_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "band_contracted_disco": patched,
        # What the patch decision depended on, so a receipt tells a correct
        # False (torch-harmonics 0.9 on SM 9.0/10.0) from a silent no-op (the
        # 0.8.1 stack that found no layout and peaked at 60 GB, 2026-10-21).
        "compute_capability": ".".join(str(part) for part in capability),
        "torch_harmonics": _distribution_version("torch-harmonics"),
        "earth2studio": version("earth2studio"), "torch": torch.__version__,
        "members": request["members"], "seed": seed, "seeds": request.get("seeds"),
        "seed_scope": ("per-member replay seeds via row native RNG or perturbation protocol" if policy
                       else "one GPU RNG stream for the ordered member batch"),
        "workflow_calls": 1,
        "batch_size": batch_size, "batch_memory": batch_memory, "files": files,
        **{key: round(value, 3) for key, value in timings.items()},
        "loader_inputs": loader_inputs, "constructed_model": constructed,
        "weight_cache": request["weight_cache"], "weights": assets,
        **({"transformers": model.identity()} if transformers_spec else {}),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
