# GSI lightning-to-reflectivity proxy (opt-in, LGPL-3.0)

Read `NOTICE.md`, `LICENSE` and `COPYING.GPL-3` first.

NOAA GSI's cloud analysis turns gridded lightning into a 3-D reflectivity
proxy (`convert_lghtn2ref`) and feeds it to the radar latent-heating builder
(`radar_ref2tten`). This opt-in ports that routine and its input reader
exactly, adapts WOOF's flash counts to it, and writes the windows WOOF's
`[radar_heating]` door reads, so a forecast or a restart leg can be heated
from lightning where there is no radar.

```
# grade the port against GSI (fixtures committed; no GSI tree needed)
WOOF_ENABLE_GSI_LIGHTNING=1 python -m pytest tests/test_gsi_lightning_parity.py

# rebuild the oracle from your own GSI tree
python optional/gsi_lightning/oracle/convert/make_cases.py optional/gsi_lightning/oracle/fixtures
pixi exec -s gfortran -- bash optional/gsi_lightning/oracle/convert/build.sh \
    /path/to/GSI /tmp/gsi-oracle optional/gsi_lightning/oracle/fixtures

# heating windows for a prepared root (a tree gets WINDOWS/dNN/...)
WOOF_ENABLE_GSI_LIGHTNING=1 python optional/gsi_lightning/tools/lightning_ref_windows.py \
    --prepared PREPARED --flashes 'LI-2-LFL/*.nc' --out WINDOWS \
    --start 2026-02-09T12:00Z --window-minutes 10 --windows 1
```

```python
from woof import optin
gsi = optin.load("gsi_lightning")          # refuses by name unless enabled
ref, receipt = gsi.proxy_reflectivity(counts, height_agl_m)
```

What GSI does, and the adapter's assumptions, are in the docstrings of
`woof_gsi_lightning/adapter.py` and in `docs/lightning-da.md`.
