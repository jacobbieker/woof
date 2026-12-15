"""Generate tools/cuda_libm64/cuda_libm64.cuh from the PTX in tools/cuda_libm64/ptx/ and the measured
rcp.approx.ftz.f64 table (tools/cuda_libm64/rcp64h_sm86_step.bin, measure_rcp64h.py).

OPT-IN ONLY (WOOF_METAL_CUDA_LIBM=1, woof.core.metal_cuda_libm; NOTICE, "CUDA binary64 libm
transcription").  The PTX is NVIDIA's: what NVRTC 13.4 emits for CUDA's binary64 exp, log, pow, tanh,
expm1, atan and log10 (libdevice) under woof.ad's regional options (-std=c++17 --fmad=false), one kernel per
function (ptx/<name>.ptx).  This script turns each instruction into one C statement, mechanically: every
operation keeps its PTX rounding (the _rn forms), and the control flow becomes a block switch (Metal has
no goto).  Nothing is re-derived, so the C gives the PTX's words wherever its two approximate
instructions do:

* ``rcp.approx.ftz.f64`` (the reciprocal seed log, log10, pow, tanh, atan refine with two FMAs): its result
  depends only on the top 20 mantissa bits of the operand, scales exactly with the exponent and is
  the truncated correctly rounded reciprocal plus 0 or 1 unit in the 20th bit.  Which, is the
  measured table: one bit per mantissa, from an RTX A6000 (sm_86; measure_rcp64h.py).  Other GPU
  generations may differ.
* ``ex2.approx.ftz.f32`` (2^k for the integral k of exp's argument reduction, in tanh and expm1): exact
  for an integral operand, as computed here (``woof_cl_ex2_int``).

Run from the repository root:  python tools/cuda_libm64/generate.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUNCTIONS = {"exp": 1, "log": 1, "pow": 2, "tanh": 1, "expm1": 1, "atan": 1, "log10": 1}

_F64 = "%fd"
_TYPES = (("%fd", "double"), ("%rd", "unsigned long long"), ("%f", "float"), ("%r", "unsigned int"),
          ("%p", "bool"))


def _ctype(reg: str) -> str:
    for prefix, ctype in _TYPES:
        if reg.startswith(prefix) and reg[len(prefix):].isdigit():
            return ctype
    raise ValueError(f"unknown register {reg}")


def _var(reg: str) -> str:
    return "v_" + reg[1:]


class Body:
    """One PTX function body -> C statements in labelled blocks."""

    def __init__(self, name: str, lines: list[str], kernel: bool, nargs: int):
        self.name, self.kernel, self.nargs = name, kernel, nargs
        self.regs: dict[str, str] = {}
        self.blocks: list[tuple[str, list[str]]] = [("entry", [])]
        self.args: list[str] = []
        self.call_args: list[str] = []
        self.instructions = self._instructions(lines)
        self.skip = self._address_closure() if kernel else set()
        self.param_of = self._param_bases() if kernel else {}

    @staticmethod
    def _instructions(lines):
        out, pending = [], ""
        for raw in lines:
            line = raw.split("//", 1)[0].strip()
            if not line or line in ("{", "}") or line.startswith((".reg", ".param", ".local", ".shared")):
                continue
            if re.match(r"^\$\w+:$", line):
                out.append(line)
                continue
            pending += " " + line
            if pending.rstrip().endswith(";"):
                out.append(" ".join(pending.split()).rstrip(";").strip())
                pending = ""
        if pending.strip():
            raise ValueError(f"unterminated instruction: {pending}")
        return out

    def _param_bases(self) -> dict[str, int]:
        """Which kernel parameter each address register points into (ld.param.u64, then cvta and add.s64
        offsets): a load reads the argument its address comes from, whatever order NVRTC schedules it in."""
        base: dict[str, int] = {}
        for ins in self.instructions:
            m = re.match(r"^ld\.param\.u64\s+(%\w+),\s*\[\w+_param_(\d+)\]$", ins)
            if m:
                base[m.group(1)] = int(m.group(2))
                continue
            m = re.match(r"^(?:cvta\.to\.global\.u64|mov\.u64|add\.s64)\s+(%\w+),\s*(.*)$", ins)
            if m:
                found = {base[s.strip()] for s in m.group(2).split(",") if s.strip() in base}
                if len(found) > 1:
                    raise ValueError(f"{self.name}: {m.group(1)} mixes two parameters' addresses")
                if found:
                    base[m.group(1)] = found.pop()
        return base

    def _address_closure(self) -> set[int]:
        """Indices of the kernel's addressing instructions (thread index, pointers): dropped."""
        addr = set()
        for ins in self.instructions:
            m = re.match(r"^(ld|st)\.global\.f64\s+(.*)$", ins)
            if m:
                addr.update(re.findall(r"\[(%\w+)\]", m.group(2)))
        skip, changed = set(), True
        while changed:
            changed = False
            for i, ins in enumerate(self.instructions):
                if i in skip or ins.startswith("$"):
                    continue
                op, ops = self._split(ins)
                if op.startswith(("ld.param.u64", "cvta.to.global")) or "%tid" in ins or "%ctaid" in ins \
                        or "%ntid" in ins:
                    skip.add(i)
                    addr.update(o for o in ops if o.startswith("%"))
                    changed = True
                    continue
                if ops and ops[0] in addr and not op.startswith(("ld.global", "st.global")):
                    skip.add(i)
                    addr.update(o for o in ops[1:] if o.startswith("%"))
                    changed = True
        return skip

    @staticmethod
    def _split(ins: str):
        if ins.startswith("@"):
            pred, rest = ins.split(None, 1)
            op, ops = Body._split(rest)
            return pred + " " + op, ops
        parts = ins.split(None, 1)
        op = parts[0]
        if len(parts) == 1:
            return op, []
        text = parts[1]
        ops, depth, cur = [], 0, ""
        for ch in text:
            if ch in "{[(":
                depth += 1
            elif ch in "}])":
                depth -= 1
            if ch == "," and depth == 0:
                ops.append(cur.strip())
                cur = ""
            else:
                cur += ch
        if cur.strip():
            ops.append(cur.strip())
        return op, ops

    def reg(self, r: str) -> str:
        self.regs[r] = _ctype(r)
        return _var(r)

    def val(self, o: str, want: str | None = None) -> str:
        """An operand as a C expression (registers, 0d/0f hex words, integers)."""
        if o.startswith("%"):
            return self.reg(o)
        if o.startswith("0d"):
            return f"woof_cl_d(0x{o[2:]}ULL)"
        if o.startswith("0f"):
            return f"__int_as_float((int)0x{o[2:]}U)"
        if re.fullmatch(r"-?\d+", o):
            n = int(o)
            if want == "unsigned long long":
                return f"{n & 0xFFFFFFFFFFFFFFFF}ULL"
            return f"{n & 0xFFFFFFFF}U"
        raise ValueError(f"operand {o!r} in {self.name}")

    def emit(self, stmt: str):
        self.blocks[-1][1].append(stmt)

    def convert(self):
        for i, ins in enumerate(self.instructions):
            if i in self.skip:
                continue
            if ins.startswith("$"):
                self.blocks.append((ins[:-1], []))
                continue
            self._one(ins)
        return self

    def _one(self, ins: str):
        op, ops = self._split(ins)
        guard = None
        if op.startswith("@"):
            guard, op = op.split(None, 1)
            guard = guard[1:]
        if op in ("bra", "bra.uni"):
            target = ops[0]
            if guard is None:
                self.emit(f"__L = {self._label(target)}; continue;")
            else:
                neg = guard.startswith("!")
                p = self.reg(guard.lstrip("!"))
                self.emit(f"if ({'!' if neg else ''}{p}) {{ __L = {self._label(target)}; continue; }}")
            return
        if guard is not None:
            raise ValueError(f"guarded {op} in {self.name}")
        d = ops[0] if ops else None
        V = self.val
        if op == "ret":
            self.emit("return __ret;")
            return
        if op == "ld.global.f64":
            addr = re.fullmatch(r"\[(%\w+)\]", ops[1])
            k = self.param_of.get(addr.group(1)) if addr else None
            if k is None or k >= self.nargs:
                raise ValueError(f"{self.name}: load {ins!r} is not from one of the first {self.nargs} parameters")
            if k in self.args:
                raise ValueError(f"{self.name}: parameter {k} loaded twice")
            self.emit(f"{self.reg(d)} = a{k};")
            self.args.append(k)
            return
        if op == "st.global.f64":
            self.emit(f"__ret = {V(ops[1])};")
            return
        if op == "ld.param.f64":
            src = ops[1]
            if "retval0" in src:
                self.emit(f"{self.reg(d)} = __call;")
            else:
                k = int(re.search(r"_param_(\d+)\]", src).group(1))
                if k >= self.nargs:
                    raise ValueError(f"{self.name}: reads parameter {k} of {self.nargs}")
                self.emit(f"{self.reg(d)} = a{k};")
            return
        if op == "st.param.f64":
            if "func_retval0" in ops[0]:
                self.emit(f"__ret = {V(ops[1])};")
            else:
                self.call_args.append(V(ops[1]))
            return
        if op == "call.uni":
            callee = ops[1]
            self.emit(f"__call = woof_cl_{callee.strip('_')}({', '.join(self.call_args)});")
            self.call_args = []
            return
        binf64 = {"add.rn.f64": "woof_cl_add", "sub.rn.f64": "woof_cl_sub", "mul.rn.f64": "woof_cl_mul",
                  "mul.rn.f32": "__fmul_rn"}
        if op in binf64:
            self.emit(f"{self.reg(d)} = {binf64[op]}({V(ops[1])}, {V(ops[2])});")
            return
        if op == "fma.rn.f64":
            self.emit(f"{self.reg(d)} = woof_cl_fma({V(ops[1])}, {V(ops[2])}, {V(ops[3])});")
            return
        if op == "neg.f64":
            self.emit(f"{self.reg(d)} = woof_cl_neg({V(ops[1])});")
            return
        if op == "abs.f64":
            self.emit(f"{self.reg(d)} = woof_cl_abs({V(ops[1])});")
            return
        if op == "abs.f32":
            self.emit(f"{self.reg(d)} = woof_cl_absf({V(ops[1])});")
            return
        if op == "copysign.f64":        # d = b with a's sign
            self.emit(f"{self.reg(d)} = woof_cl_copysign({V(ops[1])}, {V(ops[2])});")
            return
        if op in ("mov.f64", "mov.u32", "mov.b32", "mov.u64", "mov.b64", "mov.f32", "mov.s32"):
            return self._mov(op, d, ops[1])
        ints = {"add.s32": "+", "sub.s32": "-", "and.b32": "&", "or.b32": "|", "xor.b32": "^",
                "add.s64": "+", "sub.s64": "-", "and.b64": "&", "or.b64": "|", "xor.b64": "^"}
        if op in ints:
            t = _ctype(d)
            self.emit(f"{self.reg(d)} = ({t})({V(ops[1], t)} {ints[op]} {V(ops[2], t)});")
            return
        if op in ("shl.b32", "shr.u32", "shr.s32", "shl.b64", "shr.u64", "shr.s64"):
            fn = "woof_cl_" + op.replace(".", "_")
            self.emit(f"{self.reg(d)} = {fn}({V(ops[1])}, {V(ops[2])});")
            return
        if op.startswith("selp."):
            t = _ctype(d)
            self.emit(f"{self.reg(d)} = {V(ops[3])} ? ({t})({V(ops[1], t)}) : ({t})({V(ops[2], t)});")
            return
        if op.startswith("setp."):
            _, cmp, typ = op.split(".")
            t = _ctype(ops[1]) if ops[1].startswith("%") else None
            self.emit(f"{self.reg(d)} = {self._compare(cmp, typ, V(ops[1], t), V(ops[2], t))};")
            return
        if op in ("and.pred", "or.pred"):
            j = "&&" if op == "and.pred" else "||"
            self.emit(f"{self.reg(d)} = {V(ops[1])} {j} {V(ops[2])};")
            return
        if op == "not.pred":
            self.emit(f"{self.reg(d)} = !{V(ops[1])};")
            return
        cvts = {"cvt.f64.f32": "(double)({})", "cvt.rn.f32.f64": "__double2float_rn({})",
                "cvt.rzi.f64.f64": "woof_cl_trunc({})", "cvt.rni.f32.f32": "woof_cl_rintf({})",
                "cvt.rn.f64.s32": "__int2double_rn((int){})", "cvt.rzi.s32.f64": "(unsigned int)__double2int_rz({})",
                "cvt.s64.s32": "(unsigned long long)(long long)(int){}",
                "cvt.u64.u32": "(unsigned long long){}", "cvt.u32.u64": "(unsigned int){}"}
        if op in cvts:
            self.emit(f"{self.reg(d)} = {cvts[op].format(V(ops[1]))};")
            return
        if op == "ex2.approx.ftz.f32":
            self.emit(f"{self.reg(d)} = woof_cl_ex2_int({V(ops[1])});")
            return
        if op == "rcp.approx.ftz.f64":
            self.emit(f"{self.reg(d)} = woof_cl_rcp64h({V(ops[1])});")
            return
        raise ValueError(f"no C for PTX {op} ({ins}) in {self.name}")

    def _mov(self, op, d, s):
        if d.startswith("{"):                                   # unpack a 64-bit word into {lo, hi}
            lo, hi = [x.strip() for x in d[1:-1].split(",")]
            src = self.val(s)
            if lo != "%temp":
                self.emit(f"{self.reg(lo)} = woof_cl_lo({src});")
            if hi != "%temp":
                self.emit(f"{self.reg(hi)} = woof_cl_hi({src});")
            return
        if s.startswith("{"):                                   # pack {lo, hi}
            lo, hi = [x.strip() for x in s[1:-1].split(",")]
            self.emit(f"{self.reg(d)} = woof_cl_pack({self.val(lo)}, {self.val(hi)});")
            return
        dt = _ctype(d)
        st = _ctype(s) if s.startswith("%") else None
        src = self.val(s, dt)
        if st is None or st == dt:
            self.emit(f"{self.reg(d)} = {src};")
        elif dt == "double" and st == "unsigned long long":
            self.emit(f"{self.reg(d)} = __longlong_as_double((long long){src});")
        elif dt == "unsigned long long" and st == "double":
            self.emit(f"{self.reg(d)} = (unsigned long long)__double_as_longlong({src});")
        elif dt == "float" and st == "unsigned int":
            self.emit(f"{self.reg(d)} = __int_as_float((int){src});")
        elif dt == "unsigned int" and st == "float":
            self.emit(f"{self.reg(d)} = (unsigned int)__float_as_int({src});")
        else:
            raise ValueError(f"mov {d} <- {s} in {self.name}")

    @staticmethod
    def _compare(cmp, typ, a, b):
        if typ in ("f64", "f32"):
            ordered = {"eq": "({a} == {b})", "lt": "({a} < {b})", "le": "({a} <= {b})",
                       "gt": "({a} > {b})", "ge": "({a} >= {b})", "ne": "({a} < {b} || {a} > {b})",
                       "equ": "!({a} < {b} || {a} > {b})", "neu": "!({a} == {b})", "ltu": "!({a} >= {b})",
                       "leu": "!({a} > {b})", "gtu": "!({a} <= {b})", "geu": "!({a} < {b})",
                       "num": "({a} == {a} && {b} == {b})", "nan": "({a} != {a} || {b} != {b})"}
            return ordered[cmp].format(a=a, b=b)
        cast = {"s32": "(int)", "u32": "(unsigned int)", "b32": "(unsigned int)",
                "s64": "(long long)", "u64": "(unsigned long long)", "b64": "(unsigned long long)"}[typ]
        sym = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">=",
               "lo": "<", "ls": "<=", "hi": ">", "hs": ">="}[cmp]
        return f"({cast}{a} {sym} {cast}{b})"

    def _label(self, target: str) -> int:
        return self._labels()[target]

    def _labels(self):
        names = ["entry"] + [ins[:-1] for i, ins in enumerate(self.instructions)
                             if ins.startswith("$") and i not in self.skip]
        return {n: k for k, n in enumerate(names)}

    def c(self, cname: str) -> str:
        params = ", ".join(f"double a{k}" for k in range(self.nargs))
        decl = {}
        for r, t in sorted(self.regs.items(), key=lambda kv: (kv[1], len(kv[0]), kv[0])):
            decl.setdefault(t, []).append(_var(r) + (" = false" if t == "bool" else " = 0"))
        out = [f"__device__ __noinline__ double {cname}({params}) {{"]
        for t, names in decl.items():
            for k in range(0, len(names), 8):
                out.append(f"    {t} {', '.join(names[k:k + 8])};")
        out.append("    double __ret = 0.0, __call = 0.0;" if "__call" in self._text() else "    double __ret = 0.0;")
        out.append("    int __L = 0;")
        out.append("    for (;;) {")
        out.append("        switch (__L) {")
        for k, (label, stmts) in enumerate(self.blocks):
            out.append(f"        case {k}:  // {label}")
            for s in stmts:
                out.append("            " + s)
            if not stmts or not stmts[-1].startswith(("return", "__L =")):
                out.append(f"            __L = {k + 1}; continue;" if k + 1 < len(self.blocks) else "            return __ret;")
        out.append("        default: return __ret;")
        out.append("        }")
        out.append("    }")
        out.append("}")
        return "\n".join(out)

    def _text(self):
        return "\n".join(s for _, b in self.blocks for s in b)


def functions(ptx: str):
    """(kind, name, body lines, number of .b64 parameters) per .entry / .func definition."""
    out = []
    for m in re.finditer(r"^\.(visible \.entry|func)\s+(?:\([^)]*\)\s*)?(\w+)\s*\(([^)]*)\)\s*\{", ptx, re.M):
        start, depth, j = m.end(), 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(ptx[j], 0)
            j += 1
        out.append(("entry" if "entry" in m.group(1) else "func", m.group(2), ptx[start:j - 1].splitlines(),
                    len(re.findall(r"\.param\s+\.b64\s+\w+", m.group(3)))))
    return out


def table_words() -> list[int]:
    """The measured reciprocal-seed steps: bit m of the table is 1 where rcp.approx.ftz.f64 of 1 + m 2^-20
    is one unit (in the 20th mantissa bit) above the truncated correctly rounded reciprocal."""
    import struct
    data = (HERE / "rcp64h_sm86_step.bin").read_bytes()
    if len(data) != 4 * 32768:
        raise SystemExit("rcp64h_sm86_step.bin: expected 32768 little-endian words")
    return list(struct.unpack("<32768I", data))


PRELUDE = r"""
__device__ __forceinline__ double woof_cl_d(unsigned long long u) { return __longlong_as_double((long long)u); }
__device__ __forceinline__ unsigned long long woof_cl_u(double x) { return (unsigned long long)__double_as_longlong(x); }
__device__ __forceinline__ unsigned int woof_cl_lo(double x) { return (unsigned int)(woof_cl_u(x) & 0xFFFFFFFFULL); }
__device__ __forceinline__ unsigned int woof_cl_hi(double x) { return (unsigned int)(woof_cl_u(x) >> 32); }
__device__ __forceinline__ double woof_cl_pack(unsigned int lo, unsigned int hi) {
    return woof_cl_d(((unsigned long long)hi << 32) | (unsigned long long)lo); }
__device__ __forceinline__ double woof_cl_neg(double x) { return woof_cl_d(woof_cl_u(x) ^ 0x8000000000000000ULL); }
__device__ __forceinline__ double woof_cl_abs(double x) { return woof_cl_d(woof_cl_u(x) & 0x7FFFFFFFFFFFFFFFULL); }
__device__ __forceinline__ float woof_cl_absf(float x) { return __int_as_float(__float_as_int(x) & 0x7FFFFFFF); }
// Binary64 NaN results as the GPU gives them: a NaN operand propagates quieted (the first, in operand order),
// as the IEEE helpers do; an invalid operation (inf - inf, 0 * inf) gives 0xFFF8000000000000, where the
// soft-float default NaN is 0x7FF8000000000000.
__device__ __forceinline__ bool woof_cl_isnan(double x) { return (woof_cl_u(x) & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL; }
__device__ __forceinline__ double woof_cl_invalid(double r, bool operand_nan) {
    return (!operand_nan && woof_cl_isnan(r)) ? woof_cl_d(0xFFF8000000000000ULL) : r; }
__device__ __forceinline__ double woof_cl_add(double a, double b) {
    return woof_cl_invalid(__dadd_rn(a, b), woof_cl_isnan(a) || woof_cl_isnan(b)); }
__device__ __forceinline__ double woof_cl_sub(double a, double b) {
    return woof_cl_invalid(__dsub_rn(a, b), woof_cl_isnan(a) || woof_cl_isnan(b)); }
__device__ __forceinline__ double woof_cl_mul(double a, double b) {
    return woof_cl_invalid(__dmul_rn(a, b), woof_cl_isnan(a) || woof_cl_isnan(b)); }
__device__ __forceinline__ double woof_cl_fma(double a, double b, double c) {
    return woof_cl_invalid(__fma_rn(a, b, c), woof_cl_isnan(a) || woof_cl_isnan(b) || woof_cl_isnan(c)); }
// PTX copysign.f64 d, a, b: b's magnitude, a's sign
__device__ __forceinline__ double woof_cl_copysign(double a, double b) {
    return woof_cl_d((woof_cl_u(b) & 0x7FFFFFFFFFFFFFFFULL) | (woof_cl_u(a) & 0x8000000000000000ULL)); }
// PTX shifts clamp the count at the register width
__device__ __forceinline__ unsigned int woof_cl_shl_b32(unsigned int a, unsigned int n) { return n > 31u ? 0u : a << n; }
__device__ __forceinline__ unsigned int woof_cl_shr_u32(unsigned int a, unsigned int n) { return n > 31u ? 0u : a >> n; }
__device__ __forceinline__ unsigned int woof_cl_shr_s32(unsigned int a, unsigned int n) {
    return (unsigned int)((int)a >> (n > 31u ? 31u : n)); }
__device__ __forceinline__ unsigned long long woof_cl_shl_b64(unsigned long long a, unsigned int n) { return n > 63u ? 0ULL : a << n; }
__device__ __forceinline__ unsigned long long woof_cl_shr_u64(unsigned long long a, unsigned int n) { return n > 63u ? 0ULL : a >> n; }
__device__ __forceinline__ unsigned long long woof_cl_shr_s64(unsigned long long a, unsigned int n) {
    return (unsigned long long)((long long)a >> (n > 63u ? 63u : n)); }
// cvt.rzi.f64.f64 (exact)
__device__ __forceinline__ double woof_cl_trunc(double x) {
    unsigned long long u = woof_cl_u(x);
    int e = (int)((u >> 52) & 0x7FF) - 1023;
    if (e >= 52) return x;                                      // integral, inf, NaN
    if (e < 0) return woof_cl_d(u & 0x8000000000000000ULL);     // |x| < 1
    return woof_cl_d(u & ~((1ULL << (52 - e)) - 1ULL));
}
// cvt.rni.f32.f32 (to nearest, ties to even; exact)
__device__ __forceinline__ float woof_cl_rintf(float x) {
    unsigned int u = (unsigned int)__float_as_int(x);
    int e = (int)((u >> 23) & 0xFF) - 127;
    if (e >= 23) return x;
    if (e < -1) return __int_as_float((int)(u & 0x80000000u));
    unsigned int frac = e < 0 ? 0x7FFFFFFFu : (0x7FFFFFu >> e);
    unsigned int half = e < 0 ? 0x3F000000u : (0x400000u >> e);
    unsigned int mag = u & 0x7FFFFFFFu;
    if (e < 0) {                                                // 0.5 <= |x| < 1
        unsigned int r = mag > 0x3F000000u ? 0x3F800000u : 0u;
        return __int_as_float((int)((u & 0x80000000u) | r));
    }
    unsigned int base = u & ~frac, rest = u & frac;
    unsigned int one = frac + 1u;
    if (rest > half || (rest == half && (base & one))) base += one;
    return __int_as_float((int)base);
}
// ex2.approx.ftz.f32 on the integral operands it has here (exact there): 2^k, flushed below 2^-126
__device__ __forceinline__ float woof_cl_ex2_int(float k) {
    if (k != k) return k;
    if (k >= 128.0f) return __int_as_float(0x7F800000);
    if (k < -126.0f) return 0.0f;
    return __int_as_float((int)(((unsigned int)((int)k + 127)) << 23));
}
"""

RCP = r"""
// rcp.approx.ftz.f64 as an RTX A6000 (sm_86) computes it: the reciprocal of the operand's top 32 bits,
// to 20 mantissa bits (low word zero): the truncated correctly rounded reciprocal of 1.m, plus the
// measured step (woof_cl_rcp64h_step, one bit per m), scaled by the exponent; subnormal operands and
// results flush to zero (FTZ).
__device__ __forceinline__ double woof_cl_rcp64h(double x) {
    unsigned int hi = woof_cl_hi(x);
    unsigned int sign = hi & 0x80000000u, e = (hi >> 20) & 0x7FFu, m = hi & 0xFFFFFu;
    if (e == 0x7FFu) {                                  // only the top word is read: a NaN whose payload is all
        if (m != 0u) return woof_cl_pack(0u, 0x7FFFFFFFu);    // in the low word is an infinity here
        return woof_cl_pack(0u, sign);                                                  // 1/inf = 0
    }
    if (e == 0u) return woof_cl_pack(0u, sign | 0x7FF00000u);                           // FTZ: 1/0 = inf
    double one_m = woof_cl_pack(0u, 0x3FF00000u | m);
    unsigned int r = woof_cl_hi(__ddiv_rn(1.0, one_m));
    r += (woof_cl_rcp64h_step[m >> 5] >> (m & 31u)) & 1u;
    // 1/(1.m 2^(e-1023)) = r 2^(1023-e); r's exponent is 1022 or 1023
    int re = (int)((r >> 20) & 0x7FFu) + 1023 - (int)e;
    if (re <= 0) return woof_cl_pack(0u, sign);                                         // FTZ
    if (re >= 0x7FF) return woof_cl_pack(0u, sign | 0x7FF00000u);
    return woof_cl_pack(0u, sign | ((unsigned int)re << 20) | (r & 0xFFFFFu));
}
"""

HEADER = """// OPT-IN ONLY.  CUDA's binary64 exp, log, pow, tanh, expm1, atan and log10, as NVRTC 13.4 compiles them
// (libdevice) for an RTX A6000 (sm_86) under woof.ad's regional options (-std=c++17 --fmad=false), for
// the Metal translation of woof.ad's derivative units under WOOF_METAL_CUDA_LIBM=1
// (woof.core.metal_cuda_libm).  The default is woof/backend/translate/vendor_libm64.cuh (correctly
// rounded or Rust libm).  This file is not package data: no wheel (recast-woof, metal-woof) and no
// default build contains it.  See NOTICE, "CUDA binary64 libm transcription".
//
// PROVENANCE.  A transcription of NVIDIA's code: GENERATED by tools/cuda_libm64/generate.py from the
// PTX in tools/cuda_libm64/ptx/ (one C statement per PTX instruction, rounding as the PTX's) and from
// the reciprocal-seed table an A6000 measured (tools/cuda_libm64/measure_rcp64h.py).  Do not edit.
// Checked word for word against CUDA on the A6000 (tools/cuda_libm64/check_cuda.py).
#ifndef WOOF_CUDA_LIBM64
#define WOOF_CUDA_LIBM64
"""


def generate() -> str:
    parts = [HEADER, PRELUDE]
    words = table_words()
    rows = [", ".join(f"0x{w:08X}u" for w in words[k:k + 8]) for k in range(0, len(words), 8)]
    parts.append("__device__ const unsigned int woof_cl_rcp64h_step[32768] = {\n" + ",\n".join(rows) + "\n};\n")
    parts.append(RCP)
    for name, nargs in FUNCTIONS.items():
        ptx = (HERE / "ptx" / f"{name}.ptx").read_text(encoding="utf-8")
        fns = functions(ptx)
        for kind, fname, lines, arity in sorted(fns, key=lambda f: f[0] != "func"):
            if kind == "func":
                body = Body(fname, lines, kernel=False, nargs=arity).convert()
                parts.append(body.c("woof_cl_" + fname.strip("_")))
            else:
                body = Body(fname, lines, kernel=True, nargs=nargs).convert()
                if sorted(body.args) != list(range(nargs)):
                    raise SystemExit(f"{name}: {len(body.args)} loads, expected {nargs}")
                parts.append(body.c(f"woof_cuda_{name}"))
    parts.append("#endif  // WOOF_CUDA_LIBM64\n")
    return "\n".join(parts)


def main():
    text = generate()
    out = HERE / "cuda_libm64.cuh"
    if "--check" in sys.argv[1:]:
        if out.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{out} is stale: rerun tools/cuda_libm64/generate.py")
        return
    out.write_text(text, encoding="utf-8")
    print(out, len(text), "bytes")


if __name__ == "__main__":
    main()
