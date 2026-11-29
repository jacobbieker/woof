WRF v4.8.1 HAILCAST oracle (hailcast_version = "wrf_481").

synthetic.bin: 256 idealised columns x 64 levels, oracle.py's input layout (ncol, nz; per column
11 float32 profiles T, z, p, rho, qv, qi, qc, qr, qs, qg, w; ht; wdur), written by
tools/hail_wrf461/compare_words.py inputs (sha256 e79e2caf2a4113de...).  The 94 real storm columns
are ../real_columns.npz (compare_words.py writes them as real.bin, sha256 f5f1246ea756f92e...).

synthetic.wrf_481.bin, real.wrf_481.bin: the five embryo diameters (mm, float32 [column, 5]) from
tools/hail_wrf461/oracle.py --form wrf_481, built from WRF v4.8.1 phys/module_diag_hailcast.F
byte-unmodified (tools/hail_wrf461/upstream_wrf481, sha256 21f99c1b...).
synthetic.wrf_461.bin: the same from --form wrf_461 (WRF v4.6.1); for the real columns the 4.6.1
oracle is ../real_columns.npz["wrf_461"], which the rebuild reproduced byte for byte.

Toolchain: GNU Fortran 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1), glibc 2.39 (wrf-oracle:u2404
container), x86-64 with FMA.  Two arms per form, byte-identical outputs: -O0 -ffp-contract=off and
WRF's scalar FCOPTIM (-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize).

WRF 4.6.1 and 4.8.1 oracles differ in 271 of 1280 synthetic words and 63 of 470 real words: the
icefactor divisor (5. -> 7., module_diag_hailcast.F:650) is the file's only change.
