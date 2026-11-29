"""FFI driver for the compiled CPU twin of ``urban_ucm.cu``.

All numerical work is the same C++ source the GPU compiles. This module
only validates and packs arrays and passes their pointers to the native twin.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from woof.core.urban_ucm import (
    UCM_COLUMN_INPUTS, UCM_COLUMN_OUTPUTS, UCM_STATE_PLANES,
    column_morph_planes,
)

#: The coupled wrappers' grid fields and Noah rural hand-over, in the kernels'
#: GF_* / RH_* order (woof.core.urban_ucm._GRID_FIELDS, _NOAH_RURAL).
_GRID_FIELDS = ("albedo", "hfx", "qfx", "lh", "grdflx", "tsk", "qsfc", "ust",
                "chs", "chs2", "cqs2", "glw", "znt", "swdown", "rainbl")
_NOAH_RURAL = ("t1", "sheat", "eta_kinematic", "eta", "ssoil", "albedok",
               "q1", "sfctmp", "q2k", "sfcprs", "zlvl", "soldn",
               "rainbl_used")
#: The kernel's MP_* plane names (woof.core.urban_ucm.UCM_MORPH_PLANES).
_MORPH_STATE = ("mh_urb2d", "stdh_urb2d", "lp_urb2d", "hgt_urb2d", "lb_urb2d",
                "frc_urb2d")


class HostTwin:
    """A compiled ``urban_ucm_host.cpp`` shared library, loaded explicitly."""

    def __init__(self, path: str | Path):
        self.lib = ctypes.CDLL(str(Path(path).resolve()))
        void = ctypes.c_void_p
        self.lib.ucm_host_columns.argtypes = ([void] * 8
                                              + [ctypes.c_int, ctypes.c_int])
        self.lib.ucm_host_columns.restype = None
        i, f = ctypes.c_int, ctypes.c_float
        self.lib.ucm_host_noah_after_lsm.argtypes = (
            [void] * 13 + [i, f, i, void, i, i])
        self.lib.ucm_host_noahmp_after_lsm.argtypes = (
            [void] * 17 + [i, f, i, void, i, i])
        for name in ("ucm_host_noah_after_lsm", "ucm_host_noahmp_after_lsm"):
            getattr(self.lib, name).restype = None

    def run_columns(self, params, inputs, state, *, generation=None,
                    morph=None):
        """Return outputs, renewed state and status codes as host arrays.

        ``morph`` as for :func:`woof.core.urban_ucm.run_columns`."""
        from woof.core.urban_ucm import water_balance_params
        params = water_balance_params(params, generation)
        n = int(np.asarray(inputs["ta"]).size)
        incoming = []
        for name in UCM_COLUMN_INPUTS:
            dtype = np.int32 if name in ("utype", "jmonth") else np.float32
            array = np.ascontiguousarray(inputs[name], dtype=dtype)
            if array.shape != (n,):
                raise ValueError(f"{name}: expected {(n,)}, got {array.shape}")
            incoming.append(array)
        incoming_map = dict(zip(UCM_COLUMN_INPUTS, incoming))
        outgoing = [np.zeros(n, np.float32) for _ in UCM_COLUMN_OUTPUTS]
        renewed = []
        for name, layers in UCM_STATE_PLANES:
            shape = (n,) if layers == 0 else (layers, n)
            array = np.array(state.get(name, np.zeros(shape, np.float32)),
                             dtype=np.float32, order="C", copy=True)
            if array.shape != shape:
                raise ValueError(f"{name}: expected {shape}, got {array.shape}")
            renewed.append(array)
        table = np.ascontiguousarray(params.table, dtype=np.float32)
        globals_ = np.ascontiguousarray(params.globals_, dtype=np.float32)
        switches = np.ascontiguousarray(params.switches, dtype=np.int32)
        inptrs = np.asarray([a.ctypes.data for a in incoming], np.uint64)
        outptrs = np.asarray([a.ctypes.data for a in outgoing], np.uint64)
        stateptrs = np.asarray([a.ctypes.data for a in renewed], np.uint64)
        codes = np.zeros(n, np.int32)
        planes = ([] if morph is None
                  else column_morph_planes(params, incoming_map, morph))
        morphptrs = np.asarray([a.ctypes.data for a in planes] or [0],
                               np.uint64)
        self.lib.ucm_host_columns(
            inptrs.ctypes.data, outptrs.ctypes.data, stateptrs.ctypes.data,
            table.ctypes.data, globals_.ctypes.data, switches.ctypes.data,
            codes.ctypes.data, morphptrs.ctypes.data, int(morph is not None), n,
        )
        return (dict(zip(UCM_COLUMN_OUTPUTS, outgoing)),
                {name: a for (name, _), a in zip(UCM_STATE_PLANES, renewed)},
                codes)

    def after_lsm(self, params, *, lsm, urban, utype, frc, u1, v1, hrang,
                  fields, state, dt, jmonth, rural=None, atmosphere=None,
                  morphology=None, generation=None):
        """The coupled ``after_lsm`` wrapper on (ny, nx) host arrays, IN PLACE.

        Mirrors :func:`woof.core.urban_ucm.after_lsm`: ``fields`` (every
        :data:`_GRID_FIELDS` name) and ``state`` (every UCM_STATE_PLANES name,
        (ny, nx) or (4, ny, nx) float32) are updated in place; Noah (``lsm``
        2) reads ``rural`` (the :data:`_NOAH_RURAL` names), Noah-MP (4)
        ``atmosphere`` (temperature, qv, p8w1, p8w2, dz1 as (ny, nx)).
        ``morphology`` maps the urban_var_init-filtered ``mh_urb2d stdh_urb2d
        lf_urb2d (4, ny, nx) lp_urb2d hgt_urb2d lb_urb2d frc_urb2d`` to host
        arrays and runs the NUDAPT arm (the widths come from ``params`` by
        ``utype``); None is the table-morphology path.  Returns the status
        word."""
        from woof.core.urban_ucm import water_balance_params
        params = water_balance_params(params, generation)
        ny, nx = fields["tsk"].shape
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        urban = np.ascontiguousarray(urban, dtype=np.int32)
        utype = np.ascontiguousarray(utype, dtype=np.int32)
        planes = {n: f32(a) for n, a in dict(
            frc=frc, u1=u1, v1=v1, hrang=hrang).items()}
        for name in _GRID_FIELDS:
            if fields[name].dtype != np.float32 or not fields[name].flags.c_contiguous:
                raise ValueError(f"fields[{name!r}] must be C-contiguous float32")
        grid = [fields[n] for n in _GRID_FIELDS]
        st = [state[n] for n, _ in UCM_STATE_PLANES]
        for a in st:
            if a.dtype != np.float32 or not a.flags.c_contiguous:
                raise ValueError("state planes must be C-contiguous float32")
        ptrs = lambda arrays: np.asarray([a.ctypes.data for a in arrays],
                                         np.uint64)
        gp, sp = ptrs(grid), ptrs(st)
        table = np.ascontiguousarray(params.table, dtype=np.float32)
        globals_ = np.ascontiguousarray(params.globals_, dtype=np.float32)
        switches = np.ascontiguousarray(params.switches, dtype=np.int32)
        if morphology is None:
            keep, morph_ptrs, nudapt = [], np.zeros(1, np.uint64), 0
        else:
            if params.widths is None:
                raise ValueError("params carry no BUILDING_WIDTH/STREET_WIDTH rows")
            index = np.clip(utype.astype(np.int64) - 1, 0, params.widths.shape[1] - 1)
            lf = f32(morphology["lf_urb2d"])
            keep = ([f32(morphology[n]) for n in _MORPH_STATE[:2]]
                    + [np.ascontiguousarray(lf[k]) for k in range(4)]
                    + [f32(morphology[n]) for n in _MORPH_STATE[2:]]
                    + [np.ascontiguousarray(
                        np.where(utype > 0, row[index], np.float32(0)),
                        dtype=np.float32) for row in params.widths])
            morph_ptrs, nudapt = ptrs(keep), 1
        err = np.zeros(1, np.uint32)
        lead = (urban.ctypes.data, utype.ctypes.data, planes["frc"].ctypes.data,
                planes["u1"].ctypes.data, planes["v1"].ctypes.data)
        tail = (sp.ctypes.data, table.ctypes.data, globals_.ctypes.data,
                switches.ctypes.data, morph_ptrs.ctypes.data, nudapt,
                float(dt), int(jmonth), err.ctypes.data, ny, nx)
        if int(lsm) == 2:
            keep_rural = [f32(rural[n]) for n in _NOAH_RURAL]
            rp = ptrs(keep_rural)
            self.lib.ucm_host_noah_after_lsm(
                *lead, planes["hrang"].ctypes.data, rp.ctypes.data,
                gp.ctypes.data, *tail)
        elif int(lsm) == 4:
            atm = [f32(atmosphere[n]) for n in
                   ("temperature", "qv", "p8w1", "p8w2", "dz1")]
            self.lib.ucm_host_noahmp_after_lsm(
                *lead, *(a.ctypes.data for a in atm),
                planes["hrang"].ctypes.data, gp.ctypes.data, *tail)
        else:
            raise ValueError(f"sf_surface_physics={lsm} never calls module_sf_urban")
        return int(err[0])
