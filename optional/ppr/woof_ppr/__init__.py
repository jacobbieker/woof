# WOOF-OPTIN: ppr
# MODIFIED VERSION. Not part of PPR as its author distributes it: the Python
# door, written for WOOF in December 2026, to the port of
# https://github.com/dengwirda/PPR (commit
# 3c2246463d5de14f492139987bd84978b84e86ea) in remap.cu. It is kept under the
# same terms as that port (PPR's header, whole):
#
# This program may be freely redistributed under the
# condition that the copyright notices (including this
# entire header) are not removed, and no compensation
# is received through use of the software.  Private,
# research, and institutional use is free.  You may
# distribute modified versions of this code UNDER THE
# CONDITION THAT THIS CODE AND ANY MODIFICATIONS MADE
# TO IT IN THE SAME FILE REMAIN UNDER COPYRIGHT OF THE
# ORIGINAL AUTHOR, BOTH SOURCE AND OBJECT CODE ARE
# MADE FREELY AVAILABLE WITHOUT CHARGE, AND CLEAR
# NOTICE IS GIVEN OF THE MODIFICATIONS.  Distribution
# of this code as part of a commercial system is
# permissible ONLY BY DIRECT ARRANGEMENT WITH THE
# AUTHOR.  (If you are not directly supplying this
# code to a customer, and you are instead telling them
# how they can obtain it for free, then you are not
# required to make any arrangement with me.)
#
# Disclaimer:  Neither I nor: Columbia University, the
# National Aeronautics and Space Administration, nor
# the Massachusetts Institute of Technology warrant
# or certify this code in any way whatsoever.  This
# code is provided "as-is" to be used at your own risk.
"""PPR's piecewise polynomial column remap for WOOF's vertical remapping (interface 1)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

#: what woof.hex.mpas_ocean_e3sm.vertical_remap expects of :func:`remap`
INTERFACE = 1
LIMITERS = {"none": 0, "monotonic": 1, "weno": 2}
ORDERS = (1, 2, 3, 5)  # PCM, PLM, PPM (p3e edges), PQM (p5e edges)
_BLOCK = 64


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    source = Path(__file__).with_name("remap.cu").read_text(encoding="utf-8")
    image, _ = compile_using_nvrtc(source, options, None, "woof_ppr_remap.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(name: str, n: int, args: tuple) -> None:
    import cupy as cp
    from woof.hex.mpas_ocean.tend_v842 import launch_options
    if n > 0:
        _module_on(cp.cuda.Device().id, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def remap(fields, depth_now, depth_new, top, bottom, *, order: int, limiter: str) -> None:
    """Move the cell means of every field, in levels top..bottom (1-based) of
    each column (none where bottom < top; within 1..levels, which the caller
    holds), from the layers bounded by depth_now to those bounded by
    depth_new, in place. Fields are contiguous binary64 device arrays
    (columns, levels[, values]), depths (columns, levels + 1) and increasing."""
    import cupy as cp
    if order not in ORDERS or limiter not in LIMITERS:
        raise ValueError(f"order {order!r} or limiter {limiter!r} is not PPR's")
    i32 = np.int32
    for field in fields:
        nc, nl = field.shape[:2]
        nv = field.shape[2] if field.ndim == 3 else 1
        if (field.dtype != np.float64 or not field.flags.c_contiguous
                or any(d.shape != (nc, nl + 1) or d.dtype != np.float64 or not d.flags.c_contiguous
                       for d in (depth_now, depth_new))
                or any(k.shape != (nc,) or k.dtype != np.int32 for k in (top, bottom))):
            raise ValueError("a field, its depths or its level bounds have the wrong shape or type")
        new = cp.empty_like(field)
        _launch("woof_ppr_rmap1d", nc * nv, (
            new, field, depth_now, depth_new, top, bottom, i32(nc), i32(nl), i32(nv), i32(order),
            i32(LIMITERS[limiter])))
        _launch("woof_ppr_store", nc * nl, (field, new, top, bottom, i32(nc), i32(nl), i32(nv)))
