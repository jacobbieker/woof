# WRF 4.8.0 solar replay

WOOF-ArWen's radiation-call sun (`radconst` + `calc_coszen`, and the calendar
that feeds them) against the native strict referee build's own object
code, word for word. See docs/dev/solar-generations.md for the result.

On a development machine (`~/wrf480-port` holds the referee builds):

```
podman run --rm -v $HOME/wrf480-port:/w -v $PWD:/r -w /r localhost/wrfref2404:1 \
  bash /r/tools/wrf480_solar_replay/build_native.sh /w/build/WRF-4.8.0-serial-pristine /r/native-480
python -m tools.wrf480_solar_replay.replay inputs RUN
for g in iowa3km world2deg; do ./native-480 RUN/$g.in RUN/$g.host480; done      # host libm
python -m tools.wrf480_solar_replay.replay gpu RUN --generation wrf_480 --path solar
python -m tools.wrf480_solar_replay.replay gpu RUN --generation wrf_480 --path geometry_at
python -m tools.wrf480_solar_replay.replay compare RUN host480 gpu-wrf_480-solar
```

The native binary is dynamically linked. Its ASIN result depends on the
runtime glibc, so say which libm it ran on. `timing.py` times one radiation
call's calendar plus kernel on the A071 grid.

## WRF 4.8.1

`radconst` and `calc_coszen` are byte-identical in 4.8.0 and 4.8.1
(`module_radiation_driver.F` is unchanged), so `solar_generation =
"wrf_480"` is the 4.8.1 code. The lane also records the strict 4.8.1
serial build (`v4.8.1` e209f84a1a81, `FCOPTIM = -O2 -fno-fast-math
-ffp-contract=off -fno-tree-vectorize`, GNU Fortran 13.3.0, built by
`tools/wrf481_source/build481.sh scalar481`):

```
docker run --rm -v $F:/f -v $PWD:/r -w /r wrf-oracle:u2404 \
  bash /r/tools/wrf480_solar_replay/build_native.sh /f/src/WRF-4.8.1-scalar /r/native-481
```

The result is 0 of 257,248,756 words different for `wrf_480` against
`native-481` on the host's glibc 2.44 libm. This holds on CUDA (A6000) for
the `solar` and `geometry_at` paths, both in exact mode and by default.
On Metal (M3 Max) the default mode is also 0 of 257,248,756 for both
paths. Exact mode on the Mac differs by 38,731 words (DECLIN on 1 of 82
`iowa3km` calls and 7 of 3,812 `world2deg` calls) from both the host and
the CUDA exact output. The cause is the scalar ASIN bridge: the Mac's
`libstatic_fields` resolves the second qualified profile (gfortran's
scalar ASIN, probe words `0xbd137c6a 0xbd222bdb 0xbd289c32`), while the
pb host resolves the glibc one, one ulp higher on those probes. Run
`replay.py gpu` with `WOOF_BACKEND=mlx`; woof is imported before `cupy`
so the Metal facade is used. Inside the build container (glibc 2.39), the
gap is the same 1,227,093-word ASIN residue as at 4.8.0 (129 DECLIN words).
The host and container runs of the same `native-481` differ by exactly
that residue. `native-481` sha256 69e4babe90788f62; its
`module_radiation_driver.o` a957072fea4f4007.
