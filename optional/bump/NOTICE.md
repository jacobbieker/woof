# BUMP opt-in: terms and provenance

Everything under `optional/bump/` is an **opt-in**. It is off by default. It is
in no wheel (`metal-woof`, `recast-woof`), no sdist and no default build, and
the release snapshot excludes it (`RELEASE-EXCLUDE.txt`). It loads only through
`woof.optin.load("bump")`, with `WOOF_ENABLE_BUMP=1` set in a source checkout.

## Licence

The Python here ports files of BUMP, the covariance library inside JCSDA's
SABER. SABER's repository licence is Apache-2.0, but each BUMP Fortran source
says "Licensing: this code is distributed under the CeCILL-C license" and
"Copyright 2015-... UCAR, CERFACS, METEO-FRANCE and IRIT". This port follows
the per-file statement. `LICENSE` is the CeCILL-C Free Software License
Agreement (English version), copied verbatim from
<https://cecill.info/licences/Licence_CeCILL-C_V1-en.txt>, sha256
`6d042f4f5610b9d37acceea18ff84877f5d47f8641acc59395dbba548dd4a7e7`.

CeCILL-C is a copyleft at the level of the files. Modified files stay under
CeCILL-C, and anyone who distributes them must provide their source. Software
that only uses them (a Related Module, such as `woof.hex.var`) may keep its own
licence. These files are modified software (a NumPy transcription, not BUMP's
source) and are distributed under CeCILL-C. The licence's warranty and
liability limits (Articles 8 and 9) apply. No endorsement by JCSDA, UCAR,
CERFACS, METEO-FRANCE or IRIT is implied.

## Source

JCSDA SABER tag `1.13.0` (`68475c9686b74fcb87863e4b0d2f6ade994d30bf`), the version
MPAS-JEDI 4.0.1 builds with, `src/saber/bump/`. Author of the BUMP sources:
Benjamin Menetrier.

| WOOF file | BUMP source (sha256 prefix) |
| --- | --- |
| `woof_bump/nicas.py` `Linop` | `type_linop.fypp` (`f237b5fa`) |
| `woof_bump/nicas.py` `Com` | `type_com.fypp` (`3e100719`) |
| `woof_bump/nicas.py` `NicasComponent` | `type_nicas_cmp.fypp` (`25962913`) |
| `woof_bump/nicas.py` `NicasCorrelation` | `type_nicas.fypp` (`c9a50b1f`), `type_nicas_blk.fypp` (`170516cd`) |
| `woof_bump/vbal.py` `VerticalBalance` | `type_vbal.fypp` (`30838c33`), `type_vbal_blk.fypp` (`59af4881`) |
| `woof_bump/vbal.py` `c2_to_c0_nearest` | `type_samp.fypp` (`3ccd1b51`), the default `si` interpolation with no radius |

SABER's Apache-2.0 C++ (`StdDev.cc`, `SaberOuterBlockChain.h`,
`ErrorCovariance.h`) and OOPS's minimisers are ported in the default tree
(`licenses/LICENSE-JCSDA-OOPS-UFO-IODA-Apache-2.0.txt`).
