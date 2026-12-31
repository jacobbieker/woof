# Reference for correction FQ36

`run.sh` compiles WRF 4.8.1's unmodified revised MM5 surface layer and SFDDAGD, runs the surface layer's ice call on 24
sea-ice columns, and gives SFDDAGD the regime it computed, then regime 0 (what stock WRF is left with over thick ice).
It writes the fixture `tests/data/ice_regime_wrf481.json`, with the sources' hashes.

    bash run.sh /path/to/WRF-4.8.1 /path/to/output

It needs GNU Fortran 13.3.0 and python3 with numpy. It reuses the drivers in `sfclayrev_wrf480_oracle` and
`fdda_sfc_wrf461_oracle`. The defect and the correction are described in
`components/hex/docs/declared-divergences.md`, section 6.
