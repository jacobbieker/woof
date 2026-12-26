# WOOF-RDA: rapid data assimilation (experimental, opt-in)

WOOF-RDA brings Level II weather radar and surface station reports into a WOOF-HEX-A forecast by 4D-Var,
then runs the forecast and draws its maps. It is experimental and off by default: it is a separate
distribution, `recast-woof-rda`, and `recast-woof` without it has no rda door; its help and every
other door are the same with or without it.

```bash
python -m pip install 'recast-woof[rda,gpu]'
woof-rda --help
woof-rda doctor --engine fast --gpu 0
```

Once it is installed the same program is also reached as woof rda (for example woof rda --help); this page
writes `woof-rda`, the command that exists on every install of the distribution.

Its page, with a whole cycle from a regional mesh to maps, its engines, the cards they need and their
limits, is `recast-woof-rda/README.md` in this repository (the PyPI page of recast-woof-rda).

- It runs on WOOF-HEX-A as installed (`woof.hex`) and draws with WOOF's Rust renderer; nothing of
  gpuwm-hex is installed beside it.
- The contiguous United States only; the `fast` engine takes one 32 GB card, the `4dvar` engine one
  96 GB card.
- No forecast skill is claimed for this release.

## RDA on a hex state: analysis bundles in and out (fork, RH1)

`woof rda run --engine 4dvar --area global` analyses any global MPAS mesh from its grid and an init-form state at
the window's start. With the fork's bundle flags it reads and writes the hex analysis bundle
(`woof/hex/analysis_bundle.py`, `components/hex/docs/analysis-bundle.md`):

```bash
woof rda run --engine 4dvar --area global --bundle-in HEX_BUNDLE --bundle-out RDA_BUNDLE \
    --bundle-iau-window 1800 --raw-dir GDAS_DIR --out-dir WORK
woof hex forecast --analysis RDA_BUNDLE --mesh x1.40962 --grid GRID --static STATIC --hours 6 --out FC
```

- `--bundle-in`: an init-form bundle (a hex init, or `woof hex var --bundle` with an init-form background or
  `--iau-window/--iau-background`). Its analysis is RDA's `--init-nc`, its carried grid (or `--grid-nc`) RDA's grid,
  and `--start` defaults to its valid time. An mpasout-form bundle is refused (no reference state), as are
  `--hex-work-dir` and `--init-nc` beside it, a `--start` at another time and a grid of another mesh.
- `--bundle-out`: RDA's `analysis.nc` (its init with the analysed theta, rho, qv and u) as a bundle on the input's
  mesh, static and physics (kind `control`, recipe `rda-global-4dvar`; the recipe hash covers RDA's driver,
  version and window; `notes.rda` carries J). `--bundle-iau-window S` adds `increment.nc` (analysis minus the state
  RDA started from); `--bundle-carry-mesh` carries the grid and static. Without `--bundle-in`, `--grid-nc` and
  `--init-nc` are the inputs and `--bundle-mesh-id`, `--bundle-static`, `--bundle-physics-suite` (default
  `gfs_v17`, the global 4D-Var's inner physics) and `--bundle-physics-mode` describe the output.
- An input bundle's own `increment.nc` and IAU window are not carried: RDA starts from its analysis, and the
  output's increment is about that analysis.
- Every other flag goes to `woof rda run` unchanged; RDA's `--start`, `--init-nc`, `--grid-nc`, `--out-dir`,
  `--engine`, `--area` and `--hex-work-dir` must be given in full. A failed bundle write leaves `--bundle-out` as it
  was. The regional engines are refused with these flags: they
  analyse on the meshes their own recipes build. The flags are read by the `woof rda` door, not by the
  `woof-rda` console script.

Gate (Mac Metal, `rda-mlx`, WOOF-RDA 1.2.7):
- Input: a 120 km (x1.40962) hex init at 2026-12-17 00 UTC as `--bundle-in`, with GDAS prepbufr and GPS-RO from `--raw-dir`.
- RDA's global 4D-Var (30 min window, 6 L-BFGS iterations) lowers J from 70513 to 58353 (-17%).
- `--bundle-iau-window 1800` gives an init bundle with an IAU increment.
- `woof hex forecast --analysis` runs it 1 hour with IAU on.
