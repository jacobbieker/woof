# WRF Fu-Liou-Gu source and coefficient provenance

Licence checked at the public source before completing the column port:

- Source: https://raw.githubusercontent.com/wrf-model/WRF/v4.7.1/phys/module_ra_flg.F
- Identical native pin: https://raw.githubusercontent.com/wrf-model/WRF/v4.6.1/phys/module_ra_flg.F
- Both source SHA256: `c4977cdf2ddf3f2279c9be7e1fc659ef23bbb37376e5cf11f9a98a73d33b0266`.
- Licence source: https://raw.githubusercontent.com/wrf-model/WRF/v4.7.1/README.md, lines 5 to 22. SHA256: `077da78ac41e9d6dfb7e94de1c3a5adb129aaf89a29470f26be92d9cd33929f6`.
- The WRF public-domain statement covers this distributed source. The FLG file has no additional restrictive licence. The retained notice is `licenses/LICENSE-WRF-public-domain.txt`.

All 198 table entries in `manifest.json` are extracted from that source,
including its module DATA and routine-local DATA. No external coefficient
library is required. `tools/flg_wrf461_oracle/extract_tables.py` generates a
Fortran extractor; `package_tables.py` records shapes, offsets and hashes.
The source commit is WRF v4.6.1 `d66e442fccc04111067e29274c9f9eaccc3cef28`.

- `tables.bin`: 159,708 bytes, SHA256 `d93bdc9b5ddd33cb6ca61704fb5cddf768f0d922244e07169d28905f6a3b3c23`.
- `manifest.json`: SHA256 `06c467ffbe95732b72dc32075a984233fda8ebe3207fe5d04164937fbc7492b5`.

The source's `ice6.dps` declaration has no DATA initialization. The pinned
gfortran object exposes 24 zero BSS words; the manifest names that origin.
The stock forecast uses `nice=2`, so this compiler-scoped ice-6 detail does
not affect the real-column replay. No competitor code was used.

Strict elementary-function headers retain their existing permissive
notices, including Arm MIT and CORE-MATH MIT in `licenses/`.

## Patched-nvx oracle for 101 to 1,024 layers

Stock WRF sizes FLG's level scratch by `PARA_FILE`'s `nvx = 100`
(`nv1x = nvx + 1`), so stock WRF cannot run a column deeper than 100
layers. Columns of 101 to 256 layers are verified against the same pinned
source with only that parameter raised to 256. This is the whole patch,
`tools/flg_wrf461_oracle/nvx256.patch`, SHA256
`b1e28863f9d089db2574252f268a2b8c507c8a8f8df3550b0d00117d2ca0d788`:

```diff
--- a/phys/module_ra_flg.F
+++ b/phys/module_ra_flg.F
@@ -8,7 +8,7 @@
 !   &                      ndfs2  = ndfs * 2, &
 !   &                      mdfs   = nv + 1,   &
 !   &                      ndfs4  = 4 * ndfs, &
-   &                      nvx    = 100,      &
+   &                      nvx    = 256,      &
    &                      nv1x   = nvx + 1 
      
 !spectral band parameters  
```

The patched source's SHA256 is
`a6b183cbc1ba103ff585ea9a5f80291c1cdfafb0879b6644b3613f00263e5a48`.

Columns of 257 to 1,024 layers use the same patch with 1024 in place of 256:
`tools/flg_wrf461_oracle/nvx1024.patch`, SHA256
`1a40d686ae22913132d3f76cfeb079ba954a6bcbc913f4f27cb2770571d1ae24`, patched
source `971098f0635f67cbadef2cfc6e9936946e49ba448d17f87a3399ae6772f18274`. The
1,024 build also returns every word of the 256-layer fixture. No stock-WRF
reference exists above 100 layers.

Why this patch and no other: in the pinned source every level-dimensioned
automatic array is sized by the call's own `nv`/`nv1`; `nvx` sizes only the
aerosol arrays (`aprofs`, `tae`, `wae`, `wwae`, `a_tau1` and relatives),
which stock `RAD_FLG` (`naero = 0`) passes but never reads. Raising `nvx` is
therefore the minimal edit that lets the stock column code accept deeper
columns, and it changes no arithmetic: `build_nvx.sh` builds the pristine
and patched libraries side by side, and `make_nvx_fixture.py` refuses to
write a fixture unless both return the same words for every output of a
24-layer and a 100-layer deck (1,632 and 6,648 words). The CUDA port mirrors
the parameter as `FLG_NVX` (default 100, the unchanged stock bound; 256 or 1024 for
deeper columns), see `woof/core/flg_levels.py`. No coefficient table changes.
