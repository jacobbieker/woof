# GOTM opt-in: terms and provenance

Everything under `optional/gotm/` is an **opt-in** under the **GNU General Public License**. It is off by default.
It is in no wheel (`metal-woof`, `recast-woof`), no sdist, no container image and no default build. It loads only
through `woof.optin.load("gotm")`, with `WOOF_ENABLE_GOTM=1` set in a source checkout. The source repository, and so
the source archives GitHub makes of its tags, do hold this folder.

**With it on, the combined program is subject to the GPL if you pass it on to others**: the whole of it, with its
source. Running it yourself, and what you do with its output, is not restricted.

## Licence, as found

The kernels are translated from GOTM, the General Ocean Turbulence Model, as E3SM v3.2.0 carries it:
E3SM-Project/GOTMcode, commit `cbdc189c27335be253bc0b9f2bde359a3586c9bf`.

* Every file ported here, and every one compiled into the oracle, says "Copyright by the GOTM-team under the GNU
  Public License - www.gnu.org". None states a version. GOTM's `COPYING` is the GPL version 2, June 1991; `LICENSE`
  here is that file, unchanged (sha256 `dcc100d4161cc0b7177545ab6e47216f84857cda3843847c792a25289852dcaa`). Its
  section 9 says which versions a recipient may take when a program names none.
* Of the 42 files that GOTM's `src/CMakeLists.txt` lists for its `util` and `turbulence` libraries, 41 have that line.
  `src/util/field_manager.F90` has no licence line. It is not ported, and not compiled into the oracle.

Each translated file keeps its original's copyright line and authors, and says that it was changed and when.
The files here are distributed under the same terms, without any warranty (sections 11 and 12).

`woof_gotm/kernels/interface.cu` and `woof_gotm/mixing.py` also follow E3SM v3.2.0's
`components/mpas-ocean/src/shared/mpas_ocn_vmix_gotm.F`, under E3SM's own BSD-style licence
(`licenses/LICENSE-E3SM-BSD-3-Clause.txt`).

## Files

| here (`woof_gotm/`) | GOTM source (sha256 prefix) |
| --- | --- |
| `kernels/tridiagonal.cuh` | `src/util/tridiagonal.F90` (`09209eb9`) |
| `kernels/diff_face.cuh` | `src/util/diff_face.F90` (`55fd569f`) |
| `kernels/fk_craig.cuh` | `src/turbulence/fk_craig.F90` (`419067e0`) |
| `kernels/turbulence.cuh`, `kernels/interface.cu` (`gotm_init_model`), `scalars.py`, `namelist.py` | `src/turbulence/turbulence.F90` (`2ba2e4ed`) |
| `kernels/production.cuh` | `src/turbulence/production.F90` (`778a4fc0`) |
| `kernels/alpha_mnb.cuh` | `src/turbulence/alpha_mnb.F90` (`838d45e6`) |
| `kernels/cmue_c.cuh` | `src/turbulence/cmue_c.F90` (`24f3b9bc`) |
| `kernels/cmue_d.cuh` | `src/turbulence/cmue_d.F90` (`e4f543e3`) |
| `kernels/cmue_ma.cuh` | `src/turbulence/cmue_ma.F90` (`8e5ecb5a`) |
| `kernels/cmue_rf.cuh` | `src/turbulence/cmue_rf.F90` (`7963905a`) |
| `kernels/cmue_sg.cuh` | `src/turbulence/cmue_sg.F90` (`8dfe50fb`) |
| `kernels/compute_rist.cuh` | `src/turbulence/compute_rist.F90` (`869af42a`) |
| `kernels/compute_cpsi3.cuh` | `src/turbulence/compute_cpsi3.F90` (`51156545`) |
| `kernels/tkealgebraic.cuh` | `src/turbulence/tkealgebraic.F90` (`636f7657`) |
| `kernels/tkeeq.cuh` | `src/turbulence/tkeeq.F90` (`a78ea406`) |
| `kernels/q2over2eq.cuh` | `src/turbulence/q2over2eq.F90` (`088c9b38`) |
| `kernels/kbalgebraic.cuh` | `src/turbulence/kbalgebraic.F90` (`f49a5705`) |
| `kernels/kbeq.cuh` | `src/turbulence/kbeq.F90` (`7ab11f27`) |
| `kernels/epsbalgebraic.cuh` | `src/turbulence/epsbalgebraic.F90` (`a69675e1`) |
| `kernels/ispralength.cuh` | `src/turbulence/ispralength.F90` (`fc93e866`) |
| `kernels/algebraiclength.cuh` | `src/turbulence/algebraiclength.F90` (`f9740904`) |
| `kernels/potentialml.cuh` | `src/turbulence/potentialml.F90` (`0c372af8`) |
| `kernels/dissipationeq.cuh` | `src/turbulence/dissipationeq.F90` (`b41f0925`) |
| `kernels/genericeq.cuh` | `src/turbulence/genericeq.F90` (`28a26028`) |
| `kernels/lengthscaleeq.cuh` | `src/turbulence/lengthscaleeq.F90` (`a77b407a`) |
| `kernels/internal_wave.cuh` | `src/turbulence/internal_wave.F90` (`70d112ef`) |

`tools/translate.py` writes the `.cuh` files from that source; `--check` compares. It adds woof's own corrections,
marked as such, to `potentialml.cuh`. `kernels/column.cuh`,
`kernels/interface.cu` and `mixing.py` are written by hand. `oracle/cases.py` holds the test namelists, and
`tests/fixtures/oracle-gotm.npz` what E3SM's step with GOTM gives for them.
