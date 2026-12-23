"""Generated column units deeper than 256 levels (refusal audit row 26, 3.0.18).

The generated Thompson column (``thompson_column``, the WRF 4.4 generation),
UDM (mp_physics 27) and RCON (mp_physics 29) keep every column array of
their one-thread-per-column driver in the thread's local frame, sized by a
compiled capacity of 64, 128 or 256 levels.  The 256 limit was that
storage, and above it storage is also what makes the units impossible to
launch: the driver reserves the local frame for the card's whole
resident-thread capacity, so the 256 capacity alone already reserves
about 52 GiB (Thompson column), 40 GiB (UDM) or 68 GiB (RCON) on a
170-SM card.  A larger in-frame capacity would only move the wall.

Above 256 levels the same unit is compiled with its column arrays moved to
a device workspace: each ``T name[<CAP expression>];`` declaration of the
unit and its generated header becomes ``T* name`` into a per-thread slot
of the workspace, at a byte offset fixed when the source is composed.  No
statement, expression or order changes, only where the words live, so a
column gives the same words through the workspace route as through the
frame (tests/test_deep_columns_gpu.py).  The launcher runs the columns in
chunks so the workspace stays near :data:`WORKSPACE_BUDGET_BYTES`, and the
preparation gate prices it (woof.core.preflight).

The WSM and WDM column units and the reflectivity units (:data:`FRAME_UNITS`)
take the same route above 256 levels through :func:`unit_to_workspace`.

At 256 levels or fewer nothing here runs: every unit compiles exactly the
string it compiled before.
"""
from __future__ import annotations

import re
from functools import lru_cache

#: The unit -> its capacity define.
UNITS = {
    "thompson_column": "THOMPSON_COLUMN_KMAX",
    "udm": "UDM_COLUMN_KMAX",
    "rcon": "RCON_COLUMN_KMAX",
}

#: Column units with several entry kernels or in-frame level tiers of their
#: own: the unit -> its capacity define.  :func:`unit_to_workspace` moves
#: their arrays, and up to 256 levels each keeps its own tier ladder.
FRAME_UNITS = {
    "wsm3": "WSM3_KMAX",
    "wsm5": "WSM5_KMAX",
    "wsm7": "WSM7_KMAX",
    "wdm5": "WDM5_KMAX",
    "wdm7": "WDM6_KMAX",
    "refl": "REFL_KMAX",
    "wdm6_refl": "REFL_KMAX",
    "wdm7_refl": "REFL_KMAX",
    "goddard": "GDD_MAX_LEVELS",
    "qnsepbl": "QNSE_KMAX",
    "boulac": "BOULAC_KMAX",
    "sase": "SASE_KMAX",
    "kessler": "KESS_KMAX",
    "lin": "LIN_KMAX",
    "lin_refl": "REFL_KMAX",
    "gsfcgce_refl": "REFL_KMAX",
    "morrison_aero_refl": "REFL_KMAX",
    "sbu_ylin": "SBU_KMAX",
    "nssl2": "NSSL2_KMAX_GENERIC",
    "nssl2_driver_support": "NSSL2_KMAX_GENERIC",
    "nssl2_shape_driver": "NSSL2_KMAX_GENERIC",
}

_NSSL2_DRIVER_ENTRIES = frozenset(
    f"nssl2_{name}_sediment_{suffix}"
    for name in ("cloud", "rain", "ice", "snow", "graupel", "hail")
    for suffix in ("64", "256")) | {
    "nssl2_graupel_sediment_cached_256", "nssl2_hail_sediment_cached_256"}

#: Units where only some entry kernels reach column arrays (their own or a
#: called function's).  The others keep their signature and launch.
WORKSPACE_ENTRIES = {
    "sase": frozenset({
        "sase_vertical_channel", "sase_thomas_momentum", "sase_thomas_scalar",
        "sase_moist_n2", "sase_plume_vent_flux"}),
    "sbu_ylin": frozenset({"sbu_ylin_column"}),
    "nssl2": _NSSL2_DRIVER_ENTRIES - {
        "nssl2_cloud_sediment_64", "nssl2_cloud_sediment_256",
        "nssl2_graupel_sediment_cached_256", "nssl2_hail_sediment_cached_256"},
    "nssl2_driver_support": _NSSL2_DRIVER_ENTRIES,
    "nssl2_shape_driver": _NSSL2_DRIVER_ENTRIES,
}

#: Integer constants a unit's array bounds name beside its capacity.
_BOUND_CONSTANTS = {"goddard": {"nband_sw": 11, "nband_lw": 10}}

#: Local frame each :data:`FRAME_UNITS` unit keeps on the workspace route.
#: Driver readings (max over the unit's launched kernels and both
#: arithmetic modes), read back by tests/test_wsm_wdm_1024_levels_gpu.py.
WORKSPACE_FRAME_BYTES = {
    "wsm3": 1024,
    "wsm5": 1024,
    "wsm7": 1024,
    "wdm5": 1024,
    "wdm7": 1024,
    "refl": 1024,
    "wdm6_refl": 1024,
    "wdm7_refl": 1024,
    "goddard": 2048,
    "qnsepbl": 1024,
    "boulac": 1024,
    "sase": 1024,
    "kessler": 1024,
    "lin": 1024,
    "lin_refl": 1024,
    "gsfcgce_refl": 1024,
    "morrison_aero_refl": 1024,
    "sbu_ylin": 1024,
    "nssl2": 1024,
    "nssl2_driver_support": 1024,
    "nssl2_shape_driver": 1024,
}

#: Entry kernels of :data:`FRAME_UNITS` that run one thread for one column
#: (test probes), so they have no column index to offset.
_ONE_THREAD_ENTRIES = frozenset({"wsm7_remap_probe"})

#: In-frame capacities, unchanged.
FRAME_CAPACITIES = (64, 128, 256)

#: The integer define that asks for the workspace route.
WORKSPACE_DEFINE = "GPUWM_COLUMN_WORKSPACE"

#: Deepest column the workspace route compiles (the dynamical core's own
#: ceiling, woof.core.acoustic.MAX_ACOUSTIC_LEVELS).
MAX_LEVELS = 1024

#: Deep capacities round nz up to this many levels, so a sweep over nz
#: does not compile a module per level.
DEEP_STEP = 32

#: Columns per launch are chosen so one chunk's workspace stays near this.
WORKSPACE_BUDGET_BYTES = 2 << 30

_SIZES = {"float": 4, "double": 8, "int": 4, "bool": 1}
_ALIGN = 8

_DECLARATION = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<type>float|double|int|bool)[ \t]+"
    r"(?P<items>[A-Za-z_]\w*[ \t]*\[[^\]\n]*\][ \t]*"
    r"(?:,[ \t]*[A-Za-z_]\w*[ \t]*\[[^\]\n]*\][ \t]*)*);")
_ITEM = re.compile(r"([A-Za-z_]\w*)[ \t]*\[([^\]\n]*)\]")


def capacity(nz: int) -> int:
    """The compiled capacity a column of ``nz`` levels takes."""
    nz = int(nz)
    if nz < 1:
        raise ValueError(f"nz must be positive, got {nz}")
    for tier in FRAME_CAPACITIES:
        if nz <= tier:
            return tier
    if nz > MAX_LEVELS:
        raise ValueError(
            f"generated column units hold at most {MAX_LEVELS} levels on the "
            f"workspace route, got nz={nz}: the dynamical core's implicit "
            "solve stops there")
    return -(-nz // DEEP_STEP) * DEEP_STEP


#: Units whose in-frame ladder already went past 256 levels.
FRAME_LIMITS = {"lin": 512, "lin_refl": 512}


#: Units that never take the workspace on Metal.  Through it WSM7 and WDM7 gave
#: whole threadgroups other words for the same columns, in a share of launches
#: that changed from process to process; with their arrays in thread memory
#: they did not.
METAL_THREAD_MEMORY = frozenset({"wsm7", "wdm7"})

#: Units whose in-frame form Metal's compiler builds only to fewer levels.
METAL_FRAME_LEVELS = {"goddard": 128}


def uses_workspace(nz: int, unit: str = "", backend: str | None = None) -> bool:
    """``backend`` is the card's being priced; a launch leaves it to the running one."""
    limit = FRAME_LIMITS.get(unit, FRAME_CAPACITIES[-1])
    if unit in METAL_THREAD_MEMORY or unit in METAL_FRAME_LEVELS:
        from woof.backend import active
        if (backend or active()) == "mlx":
            if unit in METAL_THREAD_MEMORY:
                return False
            limit = min(limit, METAL_FRAME_LEVELS[unit])
    return capacity(nz) > limit


def unit_defines(unit: str, nz: int) -> tuple[tuple[str, int], ...]:
    """The integer defines the unit compiles with for ``nz`` levels.

    A :data:`FRAME_UNITS` unit asks here only where it takes the workspace."""
    cap = capacity(nz)
    deep = uses_workspace(nz, unit)
    if unit in FRAME_UNITS and not deep:
        raise ValueError(f"{unit} keeps its own level tiers at {nz} levels")
    defines = ((UNITS.get(unit) or FRAME_UNITS[unit], cap),)
    return defines + ((WORKSPACE_DEFINE, 1),) if deep else defines


def _elements(expression: str, macro: str, cap: int) -> int:
    text = expression.replace(macro, str(int(cap)))
    if not re.fullmatch(r"[0-9+*\-() \t]+", text):
        raise ValueError(f"column array bound {expression!r} is not an integer expression")
    value = int(eval(text, {"__builtins__": {}}, {}))  # digits and + - * ( ) only
    if value < 1:
        raise ValueError(f"column array bound {expression!r} is not positive")
    return value


def to_workspace(text: str, unit: str, cap: int) -> tuple[str, int]:
    """``text`` (the unit's header and body) with its capacity-sized arrays
    moved to the workspace; returns ``(source, bytes per column)``."""
    macro = UNITS[unit]
    offset = 0
    moved = 0

    def declaration(match):
        nonlocal offset, moved
        kind = match.group("type")
        size = _SIZES[kind]
        kept, pointers = [], []
        for name, bound in _ITEM.findall(match.group("items")):
            if macro not in bound:
                kept.append(f"{name}[{bound}]")
                continue
            offset = -(-offset // _ALIGN) * _ALIGN
            pointers.append(f"{kind}* {name} = ({kind}*)gpuwm_cws({offset}ull);")
            offset += size * _elements(bound, macro, cap)
            moved += 1
        if not pointers:
            return match.group(0)
        out = " ".join(pointers)
        if kept:
            out = f"{kind} {', '.join(kept)}; " + out
        return match.group("indent") + out

    body = _DECLARATION.sub(declaration, text)
    left = [line for line in body.splitlines()
            if macro in line and "#define" not in line and "#ifndef" not in line]
    if left:
        raise ValueError(f"{unit}: capacity-sized storage the workspace route "
                         f"cannot move: {left[:3]}")
    if not moved:
        raise ValueError(f"{unit}: no capacity-sized column array found")
    stride = -(-offset // 16) * 16

    pieces, last, entries = [], 0, 0
    for match in re.finditer(r'extern "C" __global__ void \w+\(', body):
        depth, k = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(body[k], 0)
            k += 1
        brace = body.index("{", k)
        pieces += [body[last:k - 1], ", char* gpuwm_cws_param, int gpuwm_col0)",
                   body[k:brace + 1],
                   "\n    if(threadIdx.x==0)gpuwm_cws_shared[0]=gpuwm_cws_param;__syncthreads();"]
        last = brace + 1
        entries += 1
    pieces.append(body[last:])
    body = "".join(pieces)
    if entries != 1:
        raise ValueError(f"{unit}: expected one entry kernel, found {entries}")
    kernel_at = body.index('extern "C" __global__')
    index = re.compile(r"blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x")
    tail, count = index.subn("gpuwm_col0+blockIdx.x*blockDim.x+threadIdx.x",
                             body[kernel_at:], count=1)
    if count != 1:
        raise ValueError(f"{unit}: entry kernel has no one-thread-per-column index")
    body = body[:kernel_at] + tail
    prelude = (
        "// GPUWM_COLUMN_WORKSPACE: column arrays in a device workspace, one\n"
        "// contiguous slot per thread of the launch (woof.core.column_workspace).\n"
        "__shared__ char* gpuwm_cws_shared[1];\n"
        f"#define GPUWM_CWS_STRIDE {stride}ull\n"
        "__device__ __forceinline__ char* gpuwm_cws(unsigned long long offset)\n"
        "{\n"
        "    return gpuwm_cws_shared[0]\n"
        "        + (unsigned long long)(blockIdx.x * blockDim.x + threadIdx.x)\n"
        "          * GPUWM_CWS_STRIDE + offset;\n"
        "}\n")
    return prelude + body, stride


_PRELUDE = (
    "// GPUWM_COLUMN_WORKSPACE: column arrays in a device workspace, one\n"
    "// contiguous slot per thread of the launch (woof.core.column_workspace).\n"
    "__shared__ char* gpuwm_cws_shared[1];\n"
    "#define GPUWM_CWS_STRIDE {stride}ull\n"
    "__device__ __forceinline__ char* gpuwm_cws(unsigned long long offset)\n"
    "{{\n"
    "    return gpuwm_cws_shared[0]\n"
    "        + (unsigned long long)(blockIdx.x * blockDim.x + threadIdx.x)\n"
    "          * GPUWM_CWS_STRIDE + offset;\n"
    "}}\n")

_UNIT_SIZES = {**_SIZES, "unsigned char": 1, "GReal": 8, "real": 4}
_UNIT_DECLARATION = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<type>unsigned char|float|double|int|bool|GReal|real)[ \t]+"
    r"(?P<items>[A-Za-z_]\w*[ \t]*\[[^\]\n]*\]\s*(?:=\s*\{0?\}\s*)?"
    r"(?:,\s*[A-Za-z_]\w*[ \t]*\[[^\]\n]*\]\s*(?:=\s*\{0?\}\s*)?)*);")
_UNIT_VIEWS = re.compile(r"(?m)^[ \t]*(?P<type>GArray<(?:GReal|float),\d>)[ \t]+\w+=\{.*;[ \t]*$")
_UNIT_TABLE = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<type>float|double|int)[ \t]+(?P<name>\w+)[ \t]*"
    r"\[(?P<bound>[^\]\n]*)\][ \t]*\[(?P<row>\d+)\][ \t]*;")
_UNIT_ITEM = re.compile(r"([A-Za-z_]\w*)[ \t]*\[([^\]\n]*)\]\s*(=\s*\{0?\})?")
#: The head of a device function template, up to its opening brace.
_UNIT_IMPLEMENTATION = re.compile(
    r"template <[^<>]*>\s*__device__[^{};]*\{")
_ENTRY = re.compile(r'extern "C" __global__\s+void\s+(\w+)\s*\(')
#: The block's row of a per-block reduction table (kernels/sase.cu).
_BLOCK_ROW = re.compile(r"\bnblocks \+ blockIdx\.x\b")
_COLUMN_INDEX = re.compile(r"blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x")


def _functions(code: str) -> dict[str, str]:
    """Name -> body of every function in comment-free ``code``."""
    found, depth, start, last = {}, 0, 0, 0
    for match in re.finditer(r"[{}]", code):
        if match.group() == "{":
            if depth == 0:
                start = match.start()
            depth += 1
            continue
        depth -= 1
        if depth == 0:
            head = code[last:start]
            name = re.search(r"\b(\w+)\s*\((?:[^()]|\([^()]*\))*\)\s*$", head)
            if name:
                found[name.group(1)] = (found.get(name.group(1), "")
                                        + code[start:match.end()])
            last = match.end()
    return found


def array_entries(text: str) -> frozenset[str]:
    """The entry kernels of a rewritten unit whose calls reach a workspace
    slot, followed through every function the unit defines."""
    code = re.sub(r"(?m)^[ \t]*#[^\n]*(?:\\\n[^\n]*)*", "", _strip_comments(text))
    bodies = _functions(code)
    reach = {name for name, body in bodies.items()
             if re.search(r"\bgpuwm_cws\(\d", body)}
    calls = {name: set(re.findall(r"\b(\w+)\s*(?:<[^<>;]*>)?\s*\(", body))
             for name, body in bodies.items()}
    while True:
        more = {name for name, called in calls.items()
                if name not in reach and called & reach}
        if not more:
            break
        reach |= more
    return frozenset(m.group(1) for m in _ENTRY.finditer(code)
                     if m.group(1) in reach)


def _strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def unit_to_workspace(text: str, unit: str, cap: int) -> tuple[str, int]:
    """:func:`to_workspace` for a :data:`FRAME_UNITS` unit.

    The unit may hold several entry kernels: each takes the workspace and
    its first column as two trailing arguments.  Arrays sized by a template
    parameter named ``KMAX`` count at the unit's capacity, which is the only
    value the unit may instantiate them with.
    """
    macro = FRAME_UNITS[unit]
    names = (macro, "KMAX")
    sized = re.compile(r"\b(?:" + "|".join(names) + r")\b")
    code = _strip_comments(text)
    foreign = {arg for arg in re.findall(r"\b\w+<\s*(\w*KMAX)\s*>\s*\(", code)
               if arg not in names}
    if foreign:
        raise ValueError(f"{unit}: templates instantiated at {sorted(foreign)}, "
                         f"not at {macro}")
    offset = moved = 0

    def declaration(match):
        nonlocal offset, moved
        kind = match.group("type")
        kept, pointers = [], []
        for name, bound, zero in _UNIT_ITEM.findall(match.group("items")):
            if not sized.search(bound):
                kept.append(f"{name}[{bound}]{zero}")
                continue
            offset = -(-offset // _ALIGN) * _ALIGN
            pointers.append(f"{kind}* {name} = ({kind}*)gpuwm_cws({offset}ull);")
            for constant, value in _BOUND_CONSTANTS.get(unit, {}).items():
                bound = re.sub(rf"\b{constant}\b", str(value), bound)
            count = _elements(sized.sub(str(int(cap)), bound), macro, cap)
            if zero:
                pointers.append(f"for (int gpuwm_z = 0; gpuwm_z < {count}; ++gpuwm_z) "
                                f"{name}[gpuwm_z] = 0;")
            offset += _UNIT_SIZES[kind] * count
            moved += 1
        if not pointers:
            return match.group(0)
        if kept:
            pointers.insert(0, f"{kind} {', '.join(kept)};")
        return match.group("indent") + " ".join(pointers)

    def table(match):
        """``float q[KMAX + 1][5];`` becomes a pointer to rows of 5."""
        nonlocal offset, moved
        kind, name, bound, row = match.group("type", "name", "bound", "row")
        if not sized.search(bound):
            return match.group(0)
        offset = -(-offset // _ALIGN) * _ALIGN
        count = _elements(sized.sub(str(int(cap)), bound), macro, cap)
        at = offset
        offset += _UNIT_SIZES[kind] * count * int(row)
        moved += 1
        return (f"{match.group('indent')}{kind} (*{name})[{row}] = "
                f"({kind}(*)[{row}])gpuwm_cws({at}ull);")

    body = _UNIT_TABLE.sub(table, _UNIT_DECLARATION.sub(declaration, text))
    # One view per statement (kernels/goddard.cu): Metal gives a declaration
    # one address space, and only some of the viewed arrays moved.
    body = _UNIT_VIEWS.sub(lambda m: re.sub(
        r"\}[ \t]*,[ \t]*(\w+=\{)", rf"}};{m.group('type')} \1", m.group(0)), body)
    if not moved:
        raise ValueError(f"{unit}: no capacity-sized column array found")
    left = [name + bound for name, bound in re.findall(
        r"(\w+)((?:[ \t]*\[[^\]\n]*\])+)", _strip_comments(body)) if sized.search(bound)]
    if left:
        raise ValueError(f"{unit}: capacity-sized storage the workspace route "
                         f"cannot move: {left[:3]}")
    stride = -(-offset // 16) * 16

    entries = list(_ENTRY.finditer(body))
    if not entries:
        raise ValueError(f"{unit}: no entry kernel found")
    holders = WORKSPACE_ENTRIES.get(unit)
    shared_index = False
    if holders is not None:
        missed = array_entries(body) ^ holders
        if missed:
            raise ValueError(f"{unit}: WORKSPACE_ENTRIES disagrees with the "
                             f"entries that reach column arrays: {sorted(missed)}")
        # A column index formed in the called function reads the launch's
        # first column from shared memory, as the arrays' base is read.
        code = body
        for match in reversed(list(_UNIT_IMPLEMENTATION.finditer(code))):
            end = body.find("\n}", match.end())
            part = body[match.end():end]
            if "gpuwm_cws(" not in part:
                continue
            part, count = _COLUMN_INDEX.subn(
                "gpuwm_col0_shared[0]+blockIdx.x*blockDim.x+threadIdx.x",
                part, count=1)
            if count:
                body = body[:match.end()] + part + body[end:]
                shared_index = True
        entries = list(_ENTRY.finditer(body))
    pieces, last = [], 0
    for n, match in enumerate(entries):
        if holders is not None and match.group(1) not in holders:
            continue
        depth, k = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(body[k], 0)
            k += 1
        brace = body.index("{", k)
        end = entries[n + 1].start() if n + 1 < len(entries) else len(body)
        # The entry's own body only: a called function may follow it.
        close = body.index("\n}", brace)
        own, count = _COLUMN_INDEX.subn(
            "gpuwm_col0+blockIdx.x*blockDim.x+threadIdx.x",
            body[brace + 1:close], count=1)
        tail = own + body[close:end]
        if (not count and not shared_index
                and match.group(1) not in _ONE_THREAD_ENTRIES):
            raise ValueError(f"{unit}: {match.group(1)} has no "
                             "one-thread-per-column index")
        tail = _BLOCK_ROW.sub(
            "nblocks + gpuwm_col0 / blockDim.x + blockIdx.x", tail)
        pieces += [body[last:k - 1], ", char* gpuwm_cws_param, int gpuwm_col0)",
                   body[k:brace + 1],
                   "\n    if(threadIdx.x==0)gpuwm_cws_shared[0]=gpuwm_cws_param;"
                   + ("if(threadIdx.x==0)gpuwm_col0_shared[0]=gpuwm_col0;"
                      if shared_index else "") + "__syncthreads();",
                   tail]
        last = end
    pieces.append(body[last:])
    prelude = _PRELUDE.format(stride=stride)
    if shared_index:
        prelude = prelude.replace("char* gpuwm_cws_shared[1];\n",
                                  "char* gpuwm_cws_shared[1];\n"
                                  "__shared__ int gpuwm_col0_shared[1];\n")
    return prelude + "".join(pieces), stride


@lru_cache(maxsize=None)
def stride_bytes(unit: str, cap: int) -> int:
    """Workspace bytes one column of ``unit`` takes at capacity ``cap``."""
    from woof.core.kernels import _KDIR, _extra_header_text, _unit_text
    text = _extra_header_text(unit, _KDIR) + _unit_text(unit, _KDIR)
    if unit in FRAME_UNITS:
        return unit_to_workspace(text, unit, cap)[1]
    return to_workspace(text, unit, cap)[1]


def chunk_columns(unit: str, nz: int, columns: int) -> int:
    """Columns per launch on the workspace route (a multiple of 32)."""
    per = stride_bytes(unit, capacity(nz))
    chunk = max(32, (WORKSPACE_BUDGET_BYTES // per) // 32 * 32)
    return min(chunk, -(-int(columns) // 32) * 32)


def workspace_bytes(unit: str, nz: int, columns: int, backend: str | None = None) -> int:
    """Device bytes the workspace route allocates for one launch, or zero."""
    if not uses_workspace(nz, unit, backend):
        return 0
    if unit == "sase":  # its launcher passes whole blocks of threads
        from woof.core.sase_limits import THREADS_PER_BLOCK as block
        columns = -(-int(columns) // block) * block
    return chunk_columns(unit, nz, columns) * stride_bytes(unit, capacity(nz))


def launch(kernel, unit: str, nz: int, columns: int, args, *, block: int = 32):
    """Launch ``kernel`` over ``columns`` columns on the workspace route."""
    import cupy as cp
    import numpy as np
    chunk = chunk_columns(unit, nz, columns)
    if chunk < int(columns):
        chunk = max(block, chunk // block * block)  # whole blocks per launch
    workspace = cp.empty(chunk * stride_bytes(unit, capacity(nz)), dtype=cp.uint8)
    for first in range(0, int(columns), chunk):
        count = min(chunk, int(columns) - first)
        kernel(((count + block - 1) // block,), (block,),
               tuple(args) + (workspace, np.int32(first)))
    del workspace


def launch_columns(kernel, unit: str, nz: int, columns: int, args, *,
                   block: int = 32):
    """One launch over ``columns`` columns up to 256 levels, in blocks of
    ``block``; chunks through the workspace above, in the 32s they are cut to."""
    if uses_workspace(nz, unit):
        launch(kernel, unit, nz, columns, args)
    else:
        kernel(((int(columns) + block - 1) // block,), (block,), tuple(args))


__all__ = [
    "DEEP_STEP", "FRAME_CAPACITIES", "FRAME_UNITS", "MAX_LEVELS", "UNITS",
    "WORKSPACE_BUDGET_BYTES",
    "WORKSPACE_DEFINE", "capacity", "chunk_columns", "launch", "launch_columns",
    "stride_bytes", "to_workspace", "unit_defines", "unit_to_workspace",
    "uses_workspace", "workspace_bytes",
]
