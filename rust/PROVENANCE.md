# Vendored gpuwm-hex helper crates

`host-prep/` and `physics-tables/` are copied byte for byte from the
gpuwm-hex 0.4.14 source distribution on PyPI, the hex release
`components/hex` tracks:

- archive: `gpuwm_hex-0.4.14.tar.gz`
- sha256: `c47368e24d63c4b8fc69845b530938164957c4ec12853ac83bbc3c9a8c4f2db5`
- paths in the archive: `gpuwm_hex-0.4.14/rust/host-prep/`, `gpuwm_hex-0.4.14/rust/physics-tables/`

`ugwp-oro/` is copied byte for byte from the gpuwm-hex 0.8.0 source
distribution on PyPI (its method `hex-ugwp-oro/3`; until 2026-12-26 it was the
0.4.14 copy, method `hex-ugwp-oro/1`):

- archive: `gpuwm_hex-0.8.0.tar.gz`
- sha256: `29d8100d24d179f5f366d599b0449839b119eaab0afab0d38f35b7c349687c2e`
- path in the archive: `gpuwm_hex-0.8.0/rust/ugwp-oro/` (`src/main.rs`, `tests/box_place.rs`,
  `tests/large_scale.rs`, `Cargo.toml`, `Cargo.lock`; the manifest and lock are the same bytes as 0.4.14's)

They are not edited here. `diff -r` against each archive's directories is
empty; a change belongs upstream, then a new copy with this note updated.

Licence: all three crates are gpuwm-hex project code under Apache-2.0
(`LICENSE-gpuwm-hex`, the archive's `LICENSE`; the 0.8.0 archive's `LICENSE` is
the same bytes, and PyPI records 0.8.0's licence expression as `Apache-2.0`). `NOTICE-gpuwm-hex` is the
archive's `NOTICE`; its section 12 names host-prep and physics-tables
("project code, Apache-2.0", Rust standard library only). Neither of those has
a dependency outside the Rust standard library (each `Cargo.lock` lists only
the crate itself), so no third-party licence text travels with them.

`ugwp-oro` (`Cargo.toml`: `license = "Apache-2.0"`) is written from the
published method (Kim & Arakawa 1995, Kim & Doyle 2005, Beljaars et al. 2004,
the NOAA GSL drag documentation, and the method MPAS-A v8.4.2's
`mpas_gsl_oro_data_lg_scale.F` describes), as its header says; it ports no
code from MPAS-A, UFS_UTILS or any other model. It reads the 30-arc-second
GMTED2010 terrain the static already reads (`topo_gmted2010_30s`, staged by
`woof fetch-geog`; nothing here carries or redistributes it). Its
2.5-arc-minute "ls" terrain is made from that same 30" terrain (5 x 5 pixel
block means with WPS's smoother-desmoother pass), so it needs no other
dataset; MPAS-A's own `topo_ugwp_2.5m` is not read. Its build pulls
these crates.io crates (its `Cargo.lock`, built `--locked`); none is copied
into this tree and no wheel carries the build:

| crate | version | licence |
|---|---|---|
| rayon, rayon-core | 1.12.0, 1.13.0 | MIT OR Apache-2.0 |
| crossbeam-deque, crossbeam-epoch, crossbeam-utils | 0.8.8, 0.9.21, 0.8.23 | MIT OR Apache-2.0 |
| either | 1.19.0 | MIT OR Apache-2.0 |
| serde_json, serde, serde_core, serde_derive | 1.0.154, 1.0.229 (x3) | MIT OR Apache-2.0 |
| itoa | 1.0.18 | MIT OR Apache-2.0 |
| memchr | 2.8.3 | Unlicense OR MIT |
| zmij | 1.0.23 | MIT |
| proc-macro2, quote, syn | 1.0.107, 1.0.47, 3.0.9 | MIT OR Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |

What they build:

- `host-prep/`: `hex_contract_hostprep`, the regional contract deck's float32
  host references (`woof.hex.drivers.contract_hostprep`).
- `ugwp-oro/`: `rw_hex_ugwp_oro`, the GSL drag's orographic statistics
  (`<mesh>.ugwp_oro_data.nc`: RRFS's twenty fields, then `elvmax`) for any
  mesh (`woof.hex.ugwp_oro`). Its receipt names the method it runs
  (`made_as`), and the wrapper refuses a program of any other method. A build
  from this copy writes the same words as the `rw_hex_ugwp_oro` in the
  published gpuwm-hex 0.8.0 Linux wheel (`hexcore/libexec`, sha256
  3c445532...): 53,802 of 53,802 (21 fields) on the x1.2562 mesh, and
  `components/hex/tests/test_ugwp_oro.py` holds the words on a synthetic
  terrain.
- `physics-tables/`: the MPAS suite route's table decoders (`liblookup_decode`,
  `table_decode`, `rw_mpas_rrtmg_lw_tables`, `rw_mpas_rrtmg_sw_tables`,
  `ruc_table_decode`, `tempo_table_compute`, `tempo_table_init`;
  `woof.hex.mpasphys.resources_build`).

Why: the hex release publishes these helpers only in its Linux helper archive,
so a macOS checkout could not run the contract stage on a new regional geometry,
the MPAS v8.4.2 suite route, or the GSL drag on a mesh RRFS publishes no
statistics file for. Build them with `tools/build_hex_helpers.sh`.
They are built from source only: `rust/` is not a Python package, so no wheel
(metal-woof or recast-woof) carries them.
