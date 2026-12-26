"""Sparse operators applied on the device with a fixed summation order (no atomics).

``DeviceSparse(A)`` applies a SciPy sparse matrix ``A`` (m, n) along the last axis of a device tensor: ``y[..., i] =
sum_j A[i, j] x[..., j]``. The products are a gather of ``x`` at the stored columns times the stored values; each row's
products are then summed by a padded gather (``width`` columns at a time, padding pointing at a zero), and a row longer
than ``width`` is summed in chunks whose sums are summed the same way, level after level. Every sum therefore runs over
the same terms in the same order on every call and on every device: the deterministic counterpart of ``index_add`` /
``scatter_add`` (whose order on a GPU depends on the scheduling of its atomics), as RDA's scatter-adds must be.

The transpose of an operator is another ``DeviceSparse`` of ``A.T`` (``DeviceSparse.pair``), so an adjoint is a gather
too. The index tables are built once on the host from the CSR structure and uploaded once.

With ``dtype=ff.FF64`` (emulated float64) the values are double-float pairs, ``x`` is an ``ff.FF``, the products are
double-float products and each padded gather is summed by ``ff.fsum`` (pairwise, fixed order) over the same tables.
"""
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
from scipy import sparse

from .ff import FF, as_ff, fsum, is_ff

#: Terms summed by one padded gather; a longer row is summed in chunks of this many, then the chunk sums.
REDUCE_WIDTH = 32


def _reduction_levels(indptr: np.ndarray, width: int) -> List[np.ndarray]:
    """Index tables, one per level, that reduce the entries of each CSR row to one value in a fixed order.

    Level ``l`` maps the ``L_l`` values of the previous level (plus a zero appended at position ``L_l``) to ``(rows_l,
    w_l)`` gathers summed over the last axis. The last level has one row per CSR row."""
    seg = np.asarray(indptr, dtype=np.int64)
    n_vals = int(seg[-1])
    levels: List[np.ndarray] = []
    while True:
        counts = np.diff(seg)
        w = int(counts.max()) if counts.size else 0
        if w <= width:
            w = max(w, 1)
            lane = np.arange(w, dtype=np.int64)
            idx = seg[:-1, None] + lane[None, :]
            idx[lane[None, :] >= counts[:, None]] = n_vals
            levels.append(idx)
            return levels
        n_chunks = (counts + width - 1) // width                       # 0 for an empty row
        row_of_chunk = np.repeat(np.arange(counts.size, dtype=np.int64), n_chunks)
        first_chunk = np.concatenate([[0], np.cumsum(n_chunks)])
        k_in_row = np.arange(int(first_chunk[-1]), dtype=np.int64) - first_chunk[:-1][row_of_chunk]
        starts = seg[:-1][row_of_chunk] + k_in_row * width
        stops = np.minimum(starts + width, seg[1:][row_of_chunk])
        lane = np.arange(width, dtype=np.int64)
        idx = starts[:, None] + lane[None, :]
        idx[lane[None, :] >= (stops - starts)[:, None]] = n_vals
        levels.append(idx)
        seg = first_chunk.astype(np.int64)
        n_vals = int(seg[-1])


class DeviceSparse:
    """``x -> A x`` along the last axis of a device tensor, with a fixed summation order."""

    def __init__(self, A: Any, device: Any, dtype: Any, *, width: int = REDUCE_WIDTH):
        import torch

        A = sparse.csr_matrix(A, copy=True)  # sorted below; the host's matrices may share one index array
        A.sort_indices()
        self.shape: Tuple[int, int] = (int(A.shape[0]), int(A.shape[1]))
        self.nnz = int(A.nnz)
        self.cols = torch.as_tensor(A.indices.astype(np.int64), device=device)
        self.ff = is_ff(dtype)
        if self.ff:
            self.vals = FF.from_float64(np.asarray(A.data, dtype=np.float64), device)
        else:
            self.vals = torch.as_tensor(np.asarray(A.data, dtype=np.float64), device="cpu").to(device=device, dtype=dtype)
        self.levels = [torch.as_tensor(idx, device=device) for idx in _reduction_levels(A.indptr, int(width))]
        self.depth = len(self.levels)

    @classmethod
    def pair(cls, A: Any, device: Any, dtype: Any, **kw) -> Tuple["DeviceSparse", "DeviceSparse"]:
        """``A`` and its transpose ``A.T`` (the adjoint), each a fixed-order gather."""
        A = sparse.csr_matrix(A)
        return cls(A, device, dtype, **kw), cls(A.T.tocsr(), device, dtype, **kw)

    def __call__(self, x: Any) -> Any:
        import torch

        if self.ff:
            return self._call_ff(x)
        lead = x.shape[:-1]
        z = x.index_select(-1, self.cols) * self.vals                    # (..., nnz), CSR order
        for idx in self.levels:
            z = torch.cat([z, z.new_zeros(lead + (1,))], dim=-1)
            z = z.index_select(-1, idx.reshape(-1)).reshape(lead + tuple(idx.shape)).sum(dim=-1)
        return z

    def _call_ff(self, x: Any) -> FF:
        import torch

        x = as_ff(x)
        lead = tuple(x.shape[:-1])
        z = x.index_select(-1, self.cols) * self.vals                    # (..., nnz), CSR order
        for idx in self.levels:
            pad = torch.zeros(lead + (1,), dtype=torch.float32, device=z.device)
            z = FF(torch.cat([z.hi, pad], dim=-1), torch.cat([z.lo, pad], dim=-1))
            z = fsum(z.index_select(-1, idx.reshape(-1)).reshape(lead + tuple(idx.shape)), dim=-1)
        return z
