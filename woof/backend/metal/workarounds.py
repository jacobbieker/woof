"""Source rewrites for Metal compiler faults, applied to a CUDA unit before translation.

Each entry names the fault, the unit text it rewrites (``anchor``) and the text that replaces it. A rewrite
spells the same arithmetic in a form the Metal compiler builds correctly; the CUDA unit, its pins and every
other backend keep the original text.  A unit that carries an entry's ``marker`` but no longer carries its
anchor is refused by name, so an edit to the CUDA source cannot silently drop a workaround.
"""

from __future__ import annotations

from dataclasses import dataclass


class WorkaroundDrift(RuntimeError):
    """A unit carries a workaround's marker but not the text the rewrite replaces."""


@dataclass(frozen=True)
class Rewrite:
    name: str
    marker: str
    edits: tuple[tuple[str, str], ...]


# Noah's SSTEP under WRF_HYDRO (woof/core/kernels/noah.cu, noah_sstep<HYDRO>).  Writing SMC through the
# caller's pointer in the layer loop and again in the WRF_HYDRO redistribution makes the Metal compiler
# store zeros for SMOIS layers 2-4 of noah_column_hydro under default numerics, on columns that never enter
# the redistribution (M3 Max, macOS Metal compiler of 2026-12; tests/test_noah_wrf_hydro_parity.py: 120
# words, smois[1:3] == 0).  The unrolled scalar form noah.cu carries since 2026-11-07 stopped being enough.
# Building SMC in a local array and writing it through the pointer once, after the redistribution, gives
# every word of the CUDA unit (0 ULP on the WRF -DWRF_HYDRO oracle, both numerics modes).
_NOAH_SSTEP = Rewrite(
    name="noah_sstep local SMC",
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

REWRITES: tuple[Rewrite, ...] = (_NOAH_SSTEP,)


def apply(source: str) -> str:
    """``source`` with every rewrite whose marker it carries; unchanged otherwise."""
    for rewrite in REWRITES:
        if rewrite.marker not in source:
            continue
        for old, new in rewrite.edits:
            if source.count(old) != 1:
                raise WorkaroundDrift(
                    f"Metal workaround {rewrite.name!r}: the unit carries {rewrite.marker!r} but "
                    f"{source.count(old)} copies of the text it rewrites ({old.strip().splitlines()[0]!r}); "
                    "update woof/backend/metal/workarounds.py with the CUDA source")
            source = source.replace(old, new)
    return source
