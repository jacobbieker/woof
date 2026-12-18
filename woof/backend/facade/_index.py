"""NumPy indexing on facade arrays.

Basic indexing (integers, slices, ``...``, ``None``) is a view: new shape,
strides and offset over the same storage, as NumPy and CuPy do.  Anything
else (integer arrays, boolean masks) gathers on read and scatters on write.
"""

from __future__ import annotations

import numpy as np

from woof.backend.facade._array import ndarray


def _is_basic(key) -> bool:
    items = key if isinstance(key, tuple) else (key,)
    return all(isinstance(k, (int, np.integer, slice)) or k is Ellipsis or k is None
               for k in items)


def basic_view(a: ndarray, key) -> ndarray:
    items = list(key) if isinstance(key, tuple) else [key]
    n_index = sum(1 for k in items if k is not None and k is not Ellipsis)
    if items.count(Ellipsis) > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    if Ellipsis in items:
        at = items.index(Ellipsis)
        items[at:at + 1] = [slice(None)] * (a.ndim - n_index)
    else:
        items += [slice(None)] * (a.ndim - n_index)
    if sum(1 for k in items if k is not None) != a.ndim:
        raise IndexError(f"too many indices for array: array is {a.ndim}-dimensional")
    shape, strides, offset, axis = [], [], a._offset, 0
    for k in items:
        if k is None:
            shape.append(1)
            strides.append(0)
            continue
        n, s = a.shape[axis], a.strides[axis]
        if isinstance(k, (int, np.integer)):
            k = int(k)
            if k < -n or k >= n:
                raise IndexError(f"index {k} is out of bounds for axis {axis} with size {n}")
            offset += (k % n) * s
        else:
            start, stop, step = k.indices(n)
            length = len(range(start, stop, step))
            shape.append(length)
            strides.append(s * step)
            if length:
                offset += start * s
        axis += 1
    return ndarray(tuple(shape), a.dtype, _storage=a._st, _offset=offset, _strides=tuple(strides))


def _advanced_key(key):
    """Translate facade arrays inside a key to mx arrays for gather/scatter."""
    import mlx.core as mx
    items = key if isinstance(key, tuple) else (key,)
    out = []
    for k in items:
        if isinstance(k, ndarray) and k.dtype == np.bool_:
            # NumPy's nonzero(mask), on the GPU (one count read)
            from woof.backend.facade._indexglue import nonzero
            positions = nonzero(k) if k.ndim else None
            if positions is not None:
                out.extend(p._values() for p in positions)
                continue
            k = k.get()
        if isinstance(k, ndarray):
            out.append(k._values())
        elif isinstance(k, np.ndarray):
            if k.dtype == np.bool_:
                # mx has no boolean-mask indexing; a mask over m axes is
                # NumPy's nonzero(mask): one position array per axis.
                out.extend(mx.array(i.astype(np.int64)) for i in np.nonzero(k))
                continue
            out.append(mx.array(k.astype(np.int64)))
        elif isinstance(k, (list, tuple)):
            # a sequence inside a key indexes like a list: a[:, (0, -1)];
            # a boolean one is a mask, as an np.ndarray mask is above
            host = np.asarray(k)
            if host.dtype == np.bool_:
                out.extend(mx.array(i.astype(np.int64)) for i in np.nonzero(host))
                continue
            out.append(mx.array(host.astype(np.int64)))
        else:
            out.append(k)
    return tuple(out) if isinstance(key, tuple) or len(out) != 1 else out[0]


def _host_key(key):
    """A key with its facade arrays copied to the host."""
    if isinstance(key, tuple):
        return tuple(k.get() if isinstance(k, ndarray) else k for k in key)
    return key.get() if isinstance(key, ndarray) else key


def getitem(a: ndarray, key):
    if _is_basic(key):
        return basic_view(a, key)
    if a.dtype == np.complex128:
        # word pairs carry a trailing axis an advanced key would see: gather
        # on the host, as complex128 arithmetic runs
        from woof.backend.facade._ops import from_host
        return from_host(a.get()[_host_key(key)])
    values = a._values()[_advanced_key(key)]
    out = ndarray(tuple(values.shape), a.dtype)
    out._write(values)
    return out


def setitem(a: ndarray, key, value):
    from woof.backend.facade import _capture
    from woof.backend.facade._ops import operand_values
    if _capture.defer(setitem, a, key, value):
        return
    if _is_basic(key):
        view = basic_view(a, key)
        view._write(operand_values(value, a.dtype))
        return
    if a.dtype == np.complex128:
        host = a.get()
        host[_host_key(key)] = value.get() if isinstance(value, ndarray) else value
        a.set(host)
        return
    from woof.backend.facade._write import scatter_last
    if scatter_last(a, key, value):
        return
    # Advanced: scatter into the full view, then write the view back.
    whole = a._values()
    values = operand_values(value, a.dtype)
    import mlx.core as mx
    if whole.dtype == mx.uint64:
        # MLX's GPU scatter has no 64-bit word type (float64 is stored as
        # uint64 words): scatter the two 32-bit halves of each word, which a
        # trailing axis carries past the key untouched.
        halves = whole.reshape(-1).view(mx.uint32).reshape(tuple(whole.shape) + (2,))
        v = values.reshape(-1).view(mx.uint32).reshape(tuple(values.shape) + (2,))
        k = _advanced_key(key)
        k = k if isinstance(k, tuple) else (k,)
        # name the halves axis after an ellipsis, so no key form (an ellipsis,
        # a short key, a newaxis) can reach it
        k = k + ((slice(None),) if any(x is Ellipsis for x in k) else (Ellipsis, slice(None)))
        halves[k] = v
        a._write(halves.reshape(-1).view(mx.uint64).reshape(tuple(whole.shape)))
        return
    whole[_advanced_key(key)] = values
    a._write(whole)
