"""Source rewrites for Metal compiler faults, applied to a CUDA unit before translation.

Each entry names the fault, the function it rewrites (``scope``: the definition that carries ``marker``) and
the edits inside that function.  A rewrite spells the same arithmetic in a form the Metal compiler builds
correctly; the CUDA unit, its pins and every other backend keep the original text.  A unit that carries an
entry's ``marker`` but whose function no longer carries the text an edit replaces is refused by name, so an
edit to the CUDA source cannot silently drop a workaround.
"""

from __future__ import annotations

from dataclasses import dataclass


class WorkaroundDrift(RuntimeError):
    """A unit carries a workaround's marker but not the text the rewrite replaces."""


@dataclass(frozen=True)
class Rewrite:
    name: str
    scope: str
    marker: str
    edits: tuple[tuple[str, str], ...]
    #: A function that carries this is a generated twin with its own types: Metal builds it as it stands.
    twin: str


# Noah's SSTEP under WRF_HYDRO (woof/core/kernels/noah.cu, noah_sstep<HYDRO>).  Writing SMC through the
# caller's pointer in the layer loop and again in the WRF_HYDRO redistribution makes the Metal compiler
# store zeros for SMOIS layers 2-4 of noah_column_hydro under default numerics, on columns that never enter
# the redistribution (M3 Max, macOS Metal compiler of 2026-12; tests/test_noah_wrf_hydro_parity.py: 120
# words, smois[1:3] == 0).  The unrolled scalar form noah.cu carries since 2026-11-07 stopped being enough.
# Building SMC in a local array and writing it through the pointer once, after the redistribution, gives
# every word of the CUDA unit (0 ULP on the WRF -DWRF_HYDRO oracle, both numerics modes).
_NOAH_SSTEP = Rewrite(
    name="noah_sstep local SMC",
    # the tangent-linear and adjoint of the Noah column (woof/ad/regional, tests/test_ad_regional_metal_words.py)
    twin="    ad_t wplus = 0.0f;\n",
    scope="__device__ static void noah_sstep(",
    marker="noah_wplus_up(s0, wplus, smcmax, -zsoil[0], 0, infxs1rt);",
    edits=(
        ("    real wplus = 0.0f;\n    real ddz = -zsoil[0];\n",
         "    real wplus = 0.0f;\n    real ddz = -zsoil[0];\n    real sm[NSOIL];\n"),
        ("        smc[k] = fmaxf(fminf(stot, smcmax), 0.02f);\n"
         "        sh2oout[k] = fmaxf(smc[k] - sice[k], 0.0f);\n",
         "        sm[k] = fmaxf(fminf(stot, smcmax), 0.02f);\n"
         "        sh2oout[k] = fmaxf(sm[k] - sice[k], 0.0f);\n"),
        ("            real s0 = smc[0], s1 = smc[1], s2 = smc[2];\n",
         "            real s0 = sm[0], s1 = sm[1], s2 = sm[2];\n"),
        ("            smc[0] = s0;\n"
         "            smc[1] = s1;\n"
         "            smc[2] = s2;\n"
         "            sh2oout[3] = fmaxf(smc[3] - sice[3], 0.0f);\n"
         "            sh2oout[2] = fmaxf(s2 - sice[2], 0.0f);\n"
         "            sh2oout[1] = fmaxf(s1 - sice[1], 0.0f);\n"
         "        }\n"
         "    }\n",
         "            sm[0] = s0;\n"
         "            sm[1] = s1;\n"
         "            sm[2] = s2;\n"
         "            sh2oout[3] = fmaxf(sm[3] - sice[3], 0.0f);\n"
         "            sh2oout[2] = fmaxf(s2 - sice[2], 0.0f);\n"
         "            sh2oout[1] = fmaxf(s1 - sice[1], 0.0f);\n"
         "        }\n"
         "    }\n"
         "    for (int k = 0; k < NSOIL; ++k) smc[k] = sm[k];\n"),
    ),
)

# The RTE+RRTMGP adjoint's (1 - exp(-z)) / z (rrtmgp_rte_ad.cu).  In a process that narrows the unit to binary32 the
# template's exp(-z.v) of a float still takes the f64 overload here (MSL has no exp(float) in the global scope), and
# the conditional's two arms, float and f64, do not convert to one type.
_RTE_ONE_MINUS_EXP = Rewrite(
    name="dn_one_minus_exp_over one type",
    twin="ad_t",
    scope="DualN<N> dn_one_minus_exp_over(",
    marker="(exp(-z.v) - r.v) / z.v;",
    edits=(("(exp(-z.v) - r.v) / z.v;", "(static_cast<decltype(z.v)>(exp(-z.v)) - r.v) / z.v;"),),
)

# CAM radiation's absorption workers (woof/core/kernels/cam3_emissivity.cu, cam_absorption; WRF-route ra_lw_physics
# = 3).  The fast image (woof/core/cam3_fast.py) copies the parent column's CamState header into a private local, so
# that CUDA's compiler can drop the members a level worker never reads.  On Metal that local is a thread-space
# CamState, and every CAM routine already takes the column's state in device memory (the main driver keeps it in
# the workspace): the scratch frame then holds its state in two address spaces, which the translator refuses
# ("'CamScratchFrame' holds pointers in two address spaces").  Metal keeps the header in the worker's own
# workspace slot (CAM_ABS_WORK_BYTES reserves its 2048 bytes), as the strict image does; only where the header
# lives changes, not one operation.
_CAM_ABSORPTION_HEADER = Rewrite(
    name="CAM absorption header in the workspace",
    twin="__woof_never_a_twin__",
    scope="void cam_absorption(",
    marker="CamState private_state=*(const CamState*)(parents+column*CAM_WORK_BYTES);",
    edits=(("CamState private_state=*(const CamState*)(parents+column*CAM_WORK_BYTES);\nCamState* state=&private_state;",
            "CamState* state=(CamState*)(workspace+thread*CAM_ABS_WORK_BYTES);\n"
            "*state=*(const CamState*)(parents+column*CAM_WORK_BYTES);"),),
)

REWRITES: tuple[Rewrite, ...] = (_NOAH_SSTEP, _RTE_ONE_MINUS_EXP, _CAM_ABSORPTION_HEADER)


def apply(source: str) -> str:
    """``source`` with every rewrite whose marker it carries; unchanged otherwise.

    Each rewrite edits only the function that carries its marker (from the last ``scope`` before the marker
    to the first line holding a lone ``}`` after it), so another definition of the same name in the unit (the
    UA unit's own noah_sstep) keeps its text."""
    for rewrite in REWRITES:
        start = 0
        while True:
            at = source.find(rewrite.marker, start)
            if at < 0:
                break
            head = source.rfind(rewrite.scope, 0, at)
            tail = source.find("\n}\n", at)
            if head < 0 or tail < 0:
                raise WorkaroundDrift(f"Metal workaround {rewrite.name!r}: {rewrite.marker!r} is not inside a "
                                      f"{rewrite.scope!r} definition; update woof/backend/metal/workarounds.py")
            body = source[head:tail]
            if rewrite.twin in body:
                start = tail
                continue
            for old, new in rewrite.edits:
                if body.count(old) != 1:
                    raise WorkaroundDrift(
                        f"Metal workaround {rewrite.name!r}: the function carrying {rewrite.marker!r} has "
                        f"{body.count(old)} copies of the text it rewrites ({old.strip().splitlines()[0]!r}); "
                        "update woof/backend/metal/workarounds.py with the CUDA source")
                body = body.replace(old, new)
            source = source[:head] + body + source[tail:]
            start = head + len(body)
    return source
