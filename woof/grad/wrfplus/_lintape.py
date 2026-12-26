"""A linear tape for the simplified-physics TL/AD (mkessler, sfcdrag,
ducu, physics): the array-op modules that run without a .cu kernel.

Each module evaluates its base state once, column-vectorised with the
CuPy (or facade) array operations, and records the derivative of every
statement as a linear map on the tape:

- :meth:`Tape.lin` ``y = sum(c_i * x_i)``, with coefficients that are
  arrays or scalars broadcast against the inputs (a level of ``rho``
  times a column of its surface value, say);
- :meth:`Tape.pick` a slice of one variable (a level, the surface row)
  and its transpose :meth:`Tape.place` (a slice written into zeros: a
  routine's columns in the whole domain);
- :meth:`Tape.cat` variables joined along an axis (the levels again);
- :meth:`Tape.sum` and :meth:`Tape.reshape`;
- :meth:`Tape.gather` and its transpose :meth:`Tape.scatter`: a value
  per (origin, column) taken from, or added into, a level picked per
  origin by a one-hot mask (DUCU's cloud top ``kt``).

Every recorded variable is a new array (no statement writes into
another's), so :meth:`Tape.tl` runs the tape forward and :meth:`Tape.ad`
runs its transpose: pop ``a[y]``, add ``reduce(c_i * a[y])`` into each
``a[x_i]``, summing the axes a coefficient broadcast over.  The adjoint is
therefore the TL's transpose by construction; the dot-product tests check
the bookkeeping (shapes, broadcasts, the slices) and the branch masks.

A branch is a coefficient: ``where(base_mask, c, 0)``, as WRFPLUS's
G_/A_ routines follow the base state's branch.  ``Tape(on=False)``
(the base-only build, :func:`woof.grad.wrfplus._mode.base_only`) records
nothing and returns ``None`` for every variable, so a module's base path
is its TL path without the tangent work; coefficient code sits under
``if T.on``.
"""

from __future__ import annotations


def join(xp, arrays, axis: int = 0, stack: bool = False):
    """``xp.concatenate(arrays, axis)`` (``xp.stack`` when ``stack``), the
    same words.  While a tape graph captures (:mod:`._tapegraph`), more
    than eight arrays are joined by slice assignment: CuPy's one-kernel
    join uploads a table of pointers from the host, which a capture
    refuses."""
    from ._tapegraph import capturing
    if len(arrays) <= 8 or not capturing():
        return xp.stack(arrays, axis=axis) if stack else xp.concatenate(arrays, axis=axis)
    if stack:
        arrays = [xp.expand_dims(a, axis) for a in arrays]
    shape = list(arrays[0].shape)
    shape[axis] = sum(int(a.shape[axis]) for a in arrays)
    out = xp.empty(shape, dtype=arrays[0].dtype)
    idx = [slice(None)] * len(shape)
    lo = 0
    for a in arrays:
        n = int(a.shape[axis])
        idx[axis] = slice(lo, lo + n)
        out[tuple(idx)] = a
        lo += n
    return out


def _reduce(a, shape):
    """Sum ``a`` down to ``shape`` (the inverse of a broadcast)."""
    shape = tuple(shape)
    if tuple(a.shape) == shape:
        return a
    lead = a.ndim - len(shape)
    if lead:
        a = a.sum(axis=tuple(range(lead)))
    axes = tuple(i for i, (n, m) in enumerate(zip(shape, a.shape)) if n == 1 and m != 1)
    if axes:
        a = a.sum(axis=axes, keepdims=True)
    return a


class Tape:
    """Linear statements on variables numbered from 0.  ``xp`` is the
    array module (cupy or its facade), ``dtype`` the real type."""

    def __init__(self, xp, dtype, on: bool = True):
        self.xp = xp
        self.dtype = dtype
        self.on = on
        self.shapes: list = []
        self.ops: list = []

    def _new(self, shape) -> int:
        self.shapes.append(tuple(int(s) for s in shape))
        return len(self.shapes) - 1

    def input(self, shape):
        """An independent variable (a TL seed, an adjoint result)."""
        if not self.on:
            return None
        v = self._new(shape)
        self.ops.append(("in", v, None))
        return v

    def lin(self, *terms, shape=None):
        """``sum(c * x)`` over ``(c, x)`` pairs; ``c`` is a scalar or an
        array, ``x`` a variable or ``None`` (no tangent: the term drops).
        ``shape`` defaults to the broadcast of every term's shape."""
        if not self.on:
            return None
        live = [(c, x) for c, x in terms if x is not None]
        if shape is None:
            import numpy as np
            shapes = [self.shapes[x] for _, x in live]
            shapes += [tuple(c.shape) for c, _ in live if hasattr(c, "shape")]
            shape = np.broadcast_shapes(*shapes) if shapes else ()
        v = self._new(shape)
        self.ops.append(("lin", v, live))
        return v

    def pick(self, x, key):
        """``x[key]`` (basic indexing: ints and slices)."""
        if not self.on or x is None:
            return None
        import numpy as np
        shape = np.empty(self.shapes[x], dtype=np.int8)[key].shape
        v = self._new(shape)
        self.ops.append(("pick", v, (x, key)))
        return v

    def place(self, x, key, shape):
        """Zeros of ``shape`` with ``x`` at ``key``: the transpose of
        :meth:`pick`."""
        if not self.on or x is None:
            return None
        v = self._new(shape)
        self.ops.append(("place", v, (x, key)))
        return v

    def cat(self, xs, axis: int = 0):
        """The variables ``xs`` joined along ``axis`` (all recorded)."""
        if not self.on:
            return None
        shapes = [self.shapes[x] for x in xs]
        shape = list(shapes[0])
        shape[axis] = sum(s[axis] for s in shapes)
        v = self._new(shape)
        self.ops.append(("cat", v, (list(xs), axis)))
        return v

    def sum(self, x, axis: int):
        """``x`` summed over ``axis``."""
        if not self.on or x is None:
            return None
        shape = list(self.shapes[x])
        del shape[axis]
        v = self._new(shape)
        self.ops.append(("sum", v, (x, axis)))
        return v

    def reshape(self, x, shape):
        if not self.on or x is None:
            return None
        v = self._new(shape)
        self.ops.append(("reshape", v, x))
        return v

    def gather(self, x, onehot):
        """``y[o] = sum_k onehot[k, o] x[k]``: ``x`` (K, ...), ``onehot``
        (K, O, ...) with at most one 1 along K."""
        if not self.on or x is None:
            return None
        v = self._new(tuple(onehot.shape[1:]))
        self.ops.append(("gather", v, (x, onehot)))
        return v

    def scatter(self, x, onehot):
        """``y[k] = sum_o onehot[k, o] x[o]``: the transpose of
        :meth:`gather` (``x`` (O, ...) into K levels)."""
        if not self.on or x is None:
            return None
        v = self._new((onehot.shape[0],) + tuple(onehot.shape[2:]))
        self.ops.append(("scatter", v, (x, onehot)))
        return v

    def custom(self, xs, shapes, tl, ad):
        """A routine's linearisation as one statement (a fused kernel):
        variables of ``shapes`` from the variables ``xs``.  ``tl(dxs)``
        maps the inputs' tangents (arrays, in ``xs``'s order) to the
        outputs'; ``ad(gs)`` maps the outputs' adjoints (an array or
        ``None`` each) to the inputs' (an array or ``None`` each), which
        must be ``tl``'s transpose."""
        if not self.on:
            return [None] * len(shapes)
        outs = [self._new(s) for s in shapes]
        self.ops.append(("custom", outs[0], (list(xs), outs, tl, ad)))
        return outs

    # ------------------------------------------------------------ the passes

    def _zeros(self, v):
        return self.xp.zeros(self.shapes[v], dtype=self.dtype)

    def tl(self, seeds: dict) -> dict:
        """Run forward from ``seeds`` (variable -> array; an input missing
        from it is zero); returns every variable's tangent."""
        xp = self.xp
        d = {}
        for kind, v, arg in self.ops:
            if kind == "in":
                s = seeds.get(v)
                d[v] = self._zeros(v) if s is None else s
            elif kind == "lin":
                acc = None
                for c, x in arg:
                    t = c * d[x]
                    acc = t if acc is None else acc + t
                if acc is None:
                    acc = self._zeros(v)
                elif tuple(acc.shape) != self.shapes[v]:
                    acc = xp.broadcast_to(acc, self.shapes[v]).copy()
                d[v] = acc
            elif kind == "pick":
                x, key = arg
                d[v] = d[x][key].copy()
            elif kind == "place":
                x, key = arg
                y = self._zeros(v)
                y[key] = d[x]
                d[v] = y
            elif kind == "sum":
                x, axis = arg
                d[v] = d[x].sum(axis=axis)
            elif kind == "reshape":
                d[v] = d[arg].reshape(self.shapes[v])
            elif kind == "gather":
                x, oh = arg
                d[v] = (oh * d[x][:, None]).sum(axis=0)
            elif kind == "scatter":
                x, oh = arg
                d[v] = (oh * d[x][None]).sum(axis=1)
            elif kind == "custom":
                xs, outs, fn, _ = arg
                for o, r in zip(outs, fn([d[x] for x in xs])):
                    d[o] = r
            else:
                xs, axis = arg
                d[v] = join(xp, [d[x] for x in xs], axis=axis)
        return d

    def ad(self, cot: dict) -> dict:
        """Run the transpose from ``cot`` (variable -> adjoint); returns the
        adjoint of every input (zero arrays for the untouched)."""
        a = dict(cot)
        ins = {}

        def add(x, g):
            g = _reduce(g, self.shapes[x])
            prev = a.get(x)
            a[x] = g if prev is None else prev + g

        for kind, v, arg in reversed(self.ops):
            if kind == "custom":
                xs, outs, _, fn = arg
                gs = [a.pop(o, None) for o in outs]
                if any(g is not None for g in gs):
                    for x, g in zip(xs, fn(gs)):
                        if g is not None:
                            add(x, g)
                continue
            g = a.pop(v, None)
            if kind == "in":
                ins[v] = self._zeros(v) if g is None else g
                continue
            if g is None:
                continue
            if kind == "lin":
                for c, x in arg:
                    add(x, c * g)
            elif kind == "pick":
                x, key = arg
                full = self._zeros(x)
                full[key] = g
                add(x, full)
            elif kind == "place":
                x, key = arg
                add(x, g[key])
            elif kind == "sum":
                x, axis = arg
                add(x, self.xp.broadcast_to(self.xp.expand_dims(g, axis), self.shapes[x]))
            elif kind == "reshape":
                add(arg, g.reshape(self.shapes[arg]))
            elif kind == "gather":
                x, oh = arg
                add(x, (oh * g[None]).sum(axis=1))
            elif kind == "scatter":
                x, oh = arg
                add(x, (oh * g[:, None]).sum(axis=0))
            else:
                xs, axis = arg
                lo = 0
                for x in xs:
                    n = self.shapes[x][axis]
                    idx = [slice(None)] * len(self.shapes[v])
                    idx[axis] = slice(lo, lo + n)
                    add(x, g[tuple(idx)])
                    lo += n
        return ins
