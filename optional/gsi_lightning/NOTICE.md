# GSI lightning proxy opt-in: terms and provenance

Everything under `optional/gsi_lightning/` is an **opt-in**. It is off by
default. It is in no wheel (`metal-woof`, `recast-woof`), no sdist and no
default build, and the release snapshot excludes it (`RELEASE-EXCLUDE.txt`).
It loads only through `woof.optin.load("gsi_lightning")`, with
`WOOF_ENABLE_GSI_LIGHTNING=1` set in a source checkout. The fork's rule is
that LGPL code lives only behind an explicit opt-in.

## Licence

The Python here is a port of two files of NOAA-EMC's Gridpoint Statistical
Interpolation (GSI), which is distributed under the **GNU Lesser General
Public License v3.0**. `LICENSE` holds GSI's own `LICENSE.md`, copied
verbatim; LGPL-3.0 incorporates the GNU GPL v3.0, whose text is in
`COPYING.GPL-3` (verbatim from <https://www.gnu.org/licenses/gpl-3.0.txt>).
The port, being derived from those files, is offered under the same
LGPL-3.0. Anyone who conveys it must follow the LGPL: keep these notices,
pass on the licence, and let recipients modify and replace this part.

No endorsement by NOAA, EMC or GSL is implied. GSI comes with no warranty.

## Source

NOAA-EMC/GSI, commit `f5be29ce1ac3a1c89f88f4e67f4153e2092c982b`.

| WOOF file | GSI source (sha256) |
| --- | --- |
| `woof_gsi_lightning/convert.py` `convert_lghtn2ref` | `src/GSD/gsdcloud/convert_lghtn2ref.f90` (`6cd2549c…`) |
| `woof_gsi_lightning/convert.py` `read_lightning2cld` | `src/GSD/gsdcloud/read_Lightning_cld.f90` (`171c3fad…`) |
| (precision only) | `src/GSD/gsdcloud/kinds.f90` (`fcdd1c04…`) |

`convert_lghtn2ref` was written by Ming Hu (GSD/AMB, 2008-11-17). The driver
facts the adapter relies on (`src/gsi/gsdcloudanalysis.F90`,
`src/gsi/read_Lightning.f90`, `src/gsi/read_obs.F90`) and the preprocessor
facts (NOAA-GSL `rrfs_utl` `lightning.fd/process_Lightning.f90` and
`namelist.lightning`, commit `593a5501`) were read, not ported.

`woof_gsi_lightning/adapter.py` and `woof_gsi_lightning/windows.py` are
WOOF's own code; they call the port and so travel under the same terms.

## Oracle

`oracle/convert/build.sh` compiles the three GSI files UNCHANGED from the
caller's GSI tree (sha256-pinned) with `gfortran -O0 -ffp-contract=off`. The
winter driver uses a copy whose one statement `season=1` reads `season=2`;
the build checks that nothing else differs. What is committed under
`oracle/fixtures` is case inputs and the oracle's binary output, plus
`run_convert.F90` (WOOF's driver) and `make_cases.py`; no GSI source.
