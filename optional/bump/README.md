# BUMP readers (opt-in)

CeCILL-C; read `NOTICE.md` and `LICENSE` before using or redistributing.

```
WOOF_ENABLE_BUMP=1 WOOF_MPASJEDI_H3_DATA=... pixi run -e default python -m pytest tests/test_hex_var_h3_bump.py
```

Ported: BUMP's NICAS correlation (univariate strategy, one MPI task, one
component) and its vertical balance (default nearest-point sampling
interpolation), both read from the local files BUMP writes. Hex 3D-Var
(`woof.hex.var.bmatrix.NicasB`, `woof hex var` with `covariance: {kind: nicas}`)
uses them for MPAS-JEDI parity. Without the opt-in, hex 3D-Var runs with
WOOF-RDA's covariance (`kind: rda`). See docs/var.md, "Hex 3D-Var".
