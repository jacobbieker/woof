"""The generated YSU and Noah derivative units on a card, Metal included.

Breakage this prevents: the generated YSU adjoint (ysu_480_ad) or the Noah
tangent-linear/adjoint (noah_column_tl/_ad, built out of line on Metal by
INLINE_POLICY_BY_KERNEL) failing to build or run on a backend; either one's
adjoint not being the transpose of its tangent-linear (G2); and out-of-line
Noah words that change with what else ran in the process (out-of-line Metal
builds have given history-dependent words before, translate/__init__.py), checked by
running Noah's handlers from the same seeded inputs before and after the YSU
handlers and a recorded forward step ran in the same process, byte for byte.
"""
import subprocess
import sys
import textwrap

from conftest import requires_gpu


@requires_gpu
def test_generated_ysu_and_noah_hold_g2_and_noah_words_do_not_depend_on_history():
    import cupy  # noqa: F401
    code = textwrap.dedent("""
        import numpy as np
        import cupy as cp
        from woof.ad import regional
        from woof.ad.regional import cases as C, session
        from woof.ad.regional.gates import kernel_dot_tests
        rec = regional.attach()
        st0, cfg = C.build_case("storm32")
        a = session.Adjoint(C.snapshot(C.snapshot(st0)), cfg, held_radiation="allow")
        rec.capture = True
        rec.captures = {}
        try:
            a._record(1)
        finally:
            rec.capture = False
        caps = dict(rec.captures)
        assert {"ysu_column", "noah_column"} <= set(caps), sorted(caps)
        handlers, jvp, _ = session.load_handlers()
        consts = session.constant_arguments()

        def noah_words():
            cap = caps["noah_column"]
            rng = np.random.default_rng(5)
            held = consts.get("noah_column", set())
            dx = {}
            for i in cap["floats"]:
                if i in held:
                    continue
                v = cap["pre_args"][i].get().astype(np.float64)
                fin = np.isfinite(v) & (np.abs(v) < 1e30)
                d = rng.standard_normal(v.shape) * (float(np.std(v[fin])) if fin.any() else 1.0)
                d[~fin] = 0.0
                dx[i] = cp.asarray(d)
            w = {o: cp.asarray(rng.standard_normal(tuple(cap["pre_args"][o].shape)))
                 for o in cap["outputs"] if isinstance(cap["pre_args"][o], cp.ndarray)}
            tl = jvp["noah_column"](cap["meta"], cap["pre_args"], {i: v.copy() for i, v in dx.items()})
            g = {i: cp.zeros(cap["pre_args"][i].shape, dtype=cp.float64) for i in cap["floats"]}
            handlers["noah_column"](cap["meta"], cap["pre_args"], {o: v.copy() for o, v in w.items()}, g)
            out = [np.ascontiguousarray(v.get()) for _, v in sorted(tl.items()) if v is not None]
            out += [np.ascontiguousarray(v.get()) for _, v in sorted(g.items())]
            assert all(np.isfinite(x).all() for x in out)
            return b"".join(x.view(np.uint8).tobytes() for x in out)

        first = noah_words()
        # only the two generated units: every captured unit under the tests' strict numerics is a cold
        # Metal build each, past the timeout; YSU's handlers run between the two Noah runs
        res = kernel_dot_tests({k: caps[k] for k in ("ysu_column", "noah_column")}, jvp, constants=consts)
        for name in ("ysu_column", "noah_column"):
            assert res[name]["holds"], (name, res[name])
        assert noah_words() == first, "noah_column words changed after the other units ran"
        print("ok")
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=2400)
    assert proc.returncode == 0 and "ok" in proc.stdout, proc.stderr[-4000:]
