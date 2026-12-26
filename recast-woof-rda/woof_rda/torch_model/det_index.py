"""Gathers whose backward is a gather too: the window's index reads on the Metal GPU, with no scatter in the adjoint.

On MPS, torch's backward of ``index_select`` / ``gather`` is a scatter-add (``scatter_reduce_mps``), which has no
deterministic implementation (``torch.use_deterministic_algorithms`` refuses it), and RDA's scatter-adds are
deterministic. The window's reads are of two kinds, and both have a fixed-order adjoint:

  * a permutation of the levels (``take_rows``): its transpose is the inverse permutation, a gather;
  * one level per column (``take_level``): a one-hot sum over the levels, whose backward is a product with the same
    one-hot (one term per column, so the forward value is the gathered value exactly).

CUDA and the CPU keep torch's own gathers (``use_det_index`` is false there), unchanged.
"""
from __future__ import annotations

from typing import Any


def use_det_index(device: Any) -> bool:
    return getattr(device, "type", str(device)) == "mps"


def _perm_fn():
    import torch

    class _TakeRows(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, perm, inv):
            ctx.save_for_backward(inv)
            return x.index_select(0, perm)

        @staticmethod
        def backward(ctx, g):
            (inv,) = ctx.saved_tensors
            return g.index_select(0, inv), None, None

    return _TakeRows


_TAKE_ROWS = None


def take_rows(x, perm, inv):
    """``x.index_select(0, perm)`` for a permutation ``perm`` (``inv`` its inverse); the backward is a gather."""
    global _TAKE_ROWS
    if _TAKE_ROWS is None:
        _TAKE_ROWS = _perm_fn()
    return _TAKE_ROWS.apply(x, perm, inv)


def take_level(x, k):
    """``x.gather(0, k[None])[0]`` for ``x`` (nz, nc) and ``k`` (nc,): a one-hot sum over the levels."""
    import torch

    onehot = (torch.arange(x.shape[0], device=x.device)[:, None] == k.reshape(1, -1)).to(x.dtype)
    return (x * onehot).sum(0)
