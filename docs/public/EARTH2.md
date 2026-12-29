# WOOF Earth-2 quickstart

The example scripts use `woof earth2`; set `WOOF_BIN=woof` for the engine spelling.

The managed environment pins Earth2Studio 1.0.0; the measurements below were taken under 0.19.0. For a separate
environment, set `WOOF_EARTH2_PYTHON` to that environment's Python executable.

FCN3 inference needs 17 GiB of free GPU memory, a 24 GB card or larger (measured peak 16,552 MiB; smaller cards refuse before any download).

FCN3 members run batched by default. Each member's starting noise comes from its own seed, but later steps
evolve all of a batch's noise from one generator. A member rerun alone therefore matches its batched run
through the first step (+6 h) and then drifts by about the member spread. Under 0.19.0 it drifted from the
first step. To replay a member exactly, rerun it with the same members in the same batch.

Wind Gust AFNO is refused because its published weights use the NVIDIA Community Model License.

Run a short AI-driven WOOF-ArWen regional forecast on a 16 GB card:

```sh
woof earth2 --model ucast --cycle 2024-09-24T12 --hours 12 \
  --area 24,-90,30,-84 --out earth2-forecast
```

The runnable version is `examples/earth2/forecast.sh --short --out earth2-forecast`.
This short version uses UCast's 12 hour cadence. UCast inference peaked at
4.746 GiB of allocated GPU memory; the regional run with receipt-checked forcing
reuse completed in 146.3 seconds at 4,467 MiB peak device memory above baseline.
SFNO failed on the 16 GB card: its process used 14.1 GiB and its next
1.49 GiB allocation had only 1.36 GiB free.

Run a short storm nest on a 16 GB card using a completed FCN3 fetch:

```sh
woof earth2 --model fcn3 --storm auto --nest 2.5km --card 16gb \
  --cycle 2024-09-24T12 --hours 6 --earth2-input /path/to/completed-fetch --out earth2-storm
```

Fresh FCN3 inference requires the larger card described above. This six hour
short version reuses a completed larger-card fetch and runs tracking,
preparation and the 2.5 km nest on the 16 GB card. Keep the original receipt,
request and named forecast/analysis files together; reuse checks their receipt.
The input must match the model and cycle, contain every requested lead, and
cover the authored domain and moving corridor. A bounded explicit input defines
the area available to automatic storm search. An incompatible input refuses
before inference; omitting it keeps the normal model acquisition path.
A fresh nest fetch with `--area` covers that area plus a half-degree halo,
and the storm is placed only after it, so the storm-centred 12 km (or 10 km)
parent can reach past it. The job then refuses right after setup, before
preparation, naming the parent's forcing area and a widened `--area` that
covers it. To avoid the rerun, leave at least half the preset parent (about
1,200 km east-west, 960 km north-south, plus a 2 degree forcing margin)
between the storm and the `--area` edges; a parent grown along the track needs more.
The runnable version is
`examples/earth2/storm_nest.sh --short --fetch-receipt /path/to/earth2-run.json --out earth2-storm`.
It completed in 297.7 seconds at 3,218 MiB peak device
memory above baseline. The measured automatic center was 16.396 N, 99.821 W.

Run a short mixed ensemble on the same card:

```sh
woof earth2 --model ucast --mix ucast:1,gefs:1 \
  --cycle 2024-09-24T12 --hours 12 --area 24,-90,30,-84 --out earth2-mix
```

This small-N, 12 hour version uses one UCast member and one GEFS control.
The runnable version is `examples/earth2/mixed_ensemble.sh --short --out earth2-mix`.
It completed with receipt-checked acquisition reuse in 284.2 seconds at
6,633 MiB peak device memory above baseline. These two members demonstrate
the mixed-source workflow; they do not establish ensemble calibration.

### ML members in a hex regional ensemble

The hex regional door takes members of the Earth-2 ML global ensembles next to physics-driven members. Each ML
member drives the start and the boundaries of one hex physics member:

```sh
woof hex regional --point 41.5,-75.0 --radius-km 220 --fine-dx-m 3000 --background-km 96 \
  --cycle 2025-06-15T00 --hours 12 --source earth2-fcn3 \
  --members n0333-n0334,earth2-aifs-ens:n0333-n0334,gfs --work-dir RUN
```

- Member words. A generated row's member is its noise id `n<seed>`, the word `woof earth2` and the WRF
  trajectories use. Member `k` of a row is seed `first_seed + k` of the model row, so `n0333` is member 0 of
  FCN3 and AIFS-ENS. `ROW:MEMBERS` names members of another generated or ensemble row in the same spec
  (`earth2-aifs-ens:n0333-n0336`, `gefs:1-4`). Keys carry the model (`fcn3-n0333`, `aifs-ens-n0333`). `all` on
  a generated row (1,000 seeds) is refused; name a range.
- One card job per model and cycle. Before any member is prepared, every member and boundary lead of one
  model and inference cycle is generated in one Earth-2 job into `RUN/earth2/<model>-<cycle>/`. Each member's
  door then reads its frames from there (`--earth2-input`, verified by SHA-256, member and seed), so no lead
  runs inference again and no ML job runs beside the physics forecasts. This batching is the default (it was
  one solo inference per member and lead). Batched and solo output are not promised to be bit-identical: the
  The work pinning Earth2Studio 1.0 (E2DA-0) recorded an FCN3 batch-vs-solo drift. On the ML-1 gate case (FCN3,
  2025-06-14T18 inference cycle, pb, the pinned 0.19 stack), member 0 alone matched member 0 of the two-member
  batch bit for bit in all 72 fields at every frame (f000-f018).
- Precomputed batches. `--earth2-input DIR` (repeatable) hands the ensemble, or one region, completed
  generations made elsewhere: a Mac run reads a batch generated on a CUDA host and opens no card for ML.
- Starting analysis. An ML member starts from its model's own analysis, the one WRF's members use: IFS for the
  AIFS rows (`aifs`, `aifs2`, `aifs-ens`, `aifs2-ens`), ERA5 for the others. `--earth2-ic-source NAME` (`era5`,
  `gfs`, `hrrr`, `ifs`) picks another, for every ML member of the run. A single region keeps its row's declared
  start unless given the word. On WRF, `woof earth2` now starts the AIFS rows from IFS too (`--ic-source` picks
  another), and `woof fetch --earth2-ic-source` does the same for generated members.
- Physics. A row's default physics can differ by source (GFS starts get the aerosol profile). A roster that
  mixes ML and physics members and names no physics runs every member on the physics a GFS-only ensemble's
  members get (`convection_permitting`, correct mode, `hrrr-like-aerosol`), and the run log says so. An all-ML
  roster keeps its row's physics. Name `--forecast-arg=--physics-suite=...` for another. Members whose plans
  still differ are refused, naming the keys.
- Licences. CC BY 4.0 (the AIFS rows, GenCast-mini, WeatherNext 2) and the NVIDIA Open Model License (Atlas)
  run by default. Their attribution is in the row (`license.attribution`), in `ensemble.json` and in the
  ensemble products receipt. On WRF the run receipts (`earth2-run.json`, `earth2-batch.json`) carry an
  `attribution` line for these licences. Other non-default rows still need `--accept-licence NAME`, which the
  regional door now takes and hands to every member.
- Memory. AIFS-ENS needs more memory than a 48 GB card leaves, so its members on such hosts come from batches
  made elsewhere (`--earth2-input`).
- Records. With an ML member, `ensemble.json` gives every member a `parent_family` (`ai` or `physics`) and each
  ML member an `ml` block (model, noise id, seed, IC source, spinup, inference cycle, licence, attribution).
  The record gains `weights` (`member-count`, `uncalibrated`) and `attribution`. The family products weigh
  each family by its share of the members. A roster without ML members is recorded exactly as before.

Start 3 km WOOF-ArWen runs from a WeatherNext 2 global ensemble, one member to one member:

```sh
woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 30 \
  --member 0,1 --out wn2-fetch
woof earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 24 \
  --area 28,-100,38,-82 --earth2-input wn2-fetch --out wn2-arwen
woof earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 2 --ensemble 2 \
  --area 28,-100,38,-82 --earth2-input wn2-fetch --out wn2-arwen-ens
```

`--earth2-input` reads the completed fetch in place and runs no model. A single
run takes member 0 of a multi-member fetch. With `--ensemble N`, WOOF-ArWen member k
is started and bounded by member k of the fetch (noise members `n0333`,
`n0334`, ... from the row's first seed); each member's lineage records its
source member and generation seed, and the members get no physics or surface
draws of their own. The fetch must hold every requested member, the cycle, the
start source and the leads, or the job refuses before it runs. Without
`--earth2-input`, `--ensemble N` makes its own members on the card.
The WeatherNext 2 rows start from the IFS analysis and take land, soil, snow
and sea-surface fields from the same-cycle ECMWF open-data analysis (skin
temperature over water as the SST), with sea ice from the same-cycle GFS
analysis.

On one RTX PRO 6000 (96 GB) the fetch of two members to 30 hours took 101 s at
15,546 MiB peak card memory. The 24 hour single run (584 x 390 x 49 at 3 km,
default physics) completed in 1,088 s: preparation 150.5 s, simulation 904.0 s
at 17,882 MiB peak card memory, while another job shared the machine's eight
CPU cores. The two-member, two hour ensemble on the same grid completed in
227 s at 29,718 MiB peak.

Fetch the public FCN3 weights with the example below. It reads the model's
repository from the model authority and passes `token=False` to Hugging Face.

```sh
python3 examples/earth2/hf_fetch.py --model fcn3 --out earth2-weights
```

Use a Python environment with `huggingface_hub` installed and a new output
directory. The example writes `hf-fetch-receipt.json`, including the resolved
repository revision, file sizes and elapsed download time. It creates no account.


Export the regional forecast for Earth2Studio and calculate weights-free
10 m wind speed with its DerivedWS diagnostic:

```sh
woof earth2 --model ucast --export earth2 --diagnose derived-ws10m \
  --cycle 2024-09-24T12 --hours 12 --area 24,-90,30,-84 --out earth2-export
woof render --cf earth2-export/diagnostics/derived-ws10m/diagnostic.nc \
  --variable ws10m --bounds=-90,-84,24,30 --out earth2-export/diagnostic-maps \
  --receipt earth2-export/diagnostic-map-receipt.json
```

The runnable version is `examples/earth2/export_diagnostic.sh --short --out earth2-export`.
This 12 hour short version completed, including its native diagnostic map,
with receipt-checked forcing reuse in 151.2 seconds at
2,926 MiB peak device memory above baseline. DerivedWS needs no weights;
the map displays wind speed in knots.

## WeatherNext 2 (experimental)

WeatherNext 2 is Google DeepMind's global medium-range model, run here from its Hugging Face checkpoints
(`weathernext-community/weathernext2`, CC BY 4.0) with transformers 5.27.1 (Apache-2.0). It is a research model per
Google DeepMind's own model card, not an official warning system; its rows are experimental and never a default.
Initial conditions are the ECMWF IFS 0.25 degree analysis from ECMWF open data (CC BY 4.0, Google Cloud mirror), two
frames six hours apart, read anonymously with no account or token. Open data has no sea surface temperature, so the
row derives it from skin temperature over water, floored at 271.46 K, 271.46 K under sea ice, missing over land
(0.26 K mean absolute difference from ERA5's SST on a December test day).

Run a 10-day, 8-member global ensemble at 0.25 degree:

```sh
woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 \
  --member 0,1,2,3,4,5,6,7 --out wn2-ensemble
```

Each member and 6-hour lead is one NetCDF file (`earth2-weathernext2-<cycle>-m<member>-f<lead>.nc`) in the vocabulary
every Earth-2 row writes, carrying `earth2_member` and `earth2_generation_seed`. Member k uses seed 333 + k and the
row runs torch's deterministic algorithms, so a member run alone repeats bitwise. Measured on one RTX PRO 6000 (96 GB)
in the row's float32 with the Hub kernels: 1.7 to 2.3 minutes of inference per member for its 40 steps and a card peak
of 15,666 MiB; the command above took 23 minutes there end to end and wrote 110 GB. The row refuses a card with less
than 16 GiB free before any download, so the 0.25 degree rows need a 24 GB card or larger.

`weathernext2-model2`, `-model3` and `-model4` are the other three published training runs at the same size;
`weathernext2-mini` is the 1 degree model and needs 4 GiB.

<!-- earth2-models:begin -->
Generated from `woof/authorities/earth2-models.v1.json`.
Authority SHA-256: `4565d92ab27e5909fef2a961d24e55919061ae9dfe5eedd67171db994eaccc1f`.

These are authority declarations, not a list of measured forecasts.
Gated rows declared here: none.
Account-required rows declared here: none.

| ID | Model | Step (h) | Licence declared for weights | Use | Weight access declared | Profile | Inference memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ace2 | ACE2ERA5 | 6 | Apache-2.0 | See declared licence | No account declared | Not declared | Capacity floor not declared |
| aida | AIDA | 3 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; Measured on an RTX A6000 (2026-11-05T00, NNJA, 6.3 M observations): peak 11.5 GiB allocated, 13.4 GiB reserved. The runtime itself checks for 16 GiB free before loading; earth2studio's AIDA badge says gpu:40gb, and a larger observation volume raises the need. |
| aifs | AIFS | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aifs-ens | AIFSENS | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aifs2 | AIFS2 | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aifs2-ens | AIFS2ENS | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| atlas | Atlas CRPS, selected member | 6 | NVIDIA Open Model License | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| atlas-crps | Atlas CRPS | 6 | NVIDIA Open Model License | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| atlas-si | Atlas stochastic interpolant | 6 | NVIDIA Open Model License | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora | Aurora | 6 | MIT | Refused by runtime | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15 | Aurora1p5 | 1 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15-6h | Aurora1p5_6h | 6 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15-ensemble | Aurora1p5Ensemble | 1 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15-ensemble-6h | Aurora1p5Ensemble_6h | 6 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| corrdiff | CorrDiff (km-scale diffusion downscaling) | Not declared | Not declared | See declared licence | Not declared | Not declared | Capacity floor not declared |
| derived-ws10m | Derived 10 m wind speed | Not declared | Apache-2.0 (Earth2Studio code; no weights) | See declared licence | No account declared | Not declared | Capacity floor not declared |
| dlesym | DLESyMLatLon | 6 | Apache-2.0 | Refused by runtime | No account declared | Not declared | Capacity floor not declared |
| dlwp | DLWP | 6 | unresolved: NGC checkpoint terms | See declared licence | No account declared | Not declared | Capacity floor not declared |
| fcn | FCN | 6 | unresolved: checkpoint has no explicit weight licence | See declared licence | No account declared | Not declared | Capacity floor not declared |
| fcn3 | FCN3 | 6 | Apache-2.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 17.0 GiB free; FCN3 inference needs 17 GiB of free GPU memory (a 24 GB card or larger) on the pinned stack (earth2studio 0.19.0, torch-harmonics 0.8.1 a632ca7, torch 2.14.1 cu13). Measured on an RTX PRO 6000 96 GB, 2026-10-21, woof fetch --source earth2-fcn3 --cycle 2024-10-08T00 --hours 24, one member, batch_size 1, under a 30,000 MiB card lease: card memory peak 16,552 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.969 GiB, max_memory_reserved 15.512 GiB (earth2-run.json). 17 GiB is that measured peak rounded up. The earlier 59 GiB floor (60,212 MiB card peak, 49.3 GiB allocated) measured the runner's DISCO band patch not applying to torch-harmonics 0.8.1, so its whole expanded convolution input and the einsum's permuted copy were resident at once; woof/earth2_runner.py now contracts that layout one channel slice and latitude band at a time. |
| fengwu | FengWu | 6 | unresolved: FengWu weight terms | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| fuxi | FuXi | 6 | unresolved: FuXi weight terms | See declared licence | No account declared | earth2-pl13-rh-netcdf-v1 | Capacity floor not declared |
| fuxi-s2s | FuXiS2S | 24 | CC BY-NC-ND 4.0 | Research-only | No account declared | Not declared | Capacity floor not declared |
| gencast-mini | GenCastMini | 12 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| graphcast-operational | GraphCastOperational | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| graphcast-small | GraphCastSmall | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| healda-v2 | HealDAv2 | 6 | OpenMDW-1.1 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 40.0 GiB free; HealDA v2 needs about 36 GiB of GPU memory per analysis in bf16 and about 40 GB of host memory (earth2studio HealDAv2 badge gpu:40gb; HealDA README). |
| interpmodafno | InterpModAFNO | 1 | NVIDIA Community Model License | See declared licence | No account declared | Not declared | Capacity floor not declared |
| pangu | Pangu6 | 6 | CC BY-NC-SA 4.0 | Research-only | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| sfno | SFNO | 6 | Apache-2.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| stormcast | StormCast | 1 | Apache-2.0 | See declared licence | No account declared | earth2-stormcast-hrrr-netcdf-v1 | Capacity floor not declared |
| stormcast-conus | StormCastCONUS | 1 | OpenMDW-1.1 | See declared licence | No account declared | earth2-stormcast-conus-hrrr-netcdf-v1 | Capacity floor not declared |
| ucast | UCast | 12 | Apache-2.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| weathernext-cyclones | WeatherNext2Cyclones | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| weathernext-cyclones-mini | WeatherNext2CyclonesMini | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| weathernext2 | WeatherNext 2 | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, gpuwm fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). |
| weathernext2-mini | WeatherNext 2 Mini | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 4.0 GiB free; WeatherNext 2 Mini (1 degree) needs 4 GiB of free GPU memory in float32 with the Hub kernels, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, gpuwm fetch --source earth2 --model weathernext2-mini --cycle 2026-12-08T00 --hours 6 --member 0 through the managed Earth-2 environment: card memory peak 3,370 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 2.385 GiB, max_memory_reserved 2.598 GiB (earth2-run.json); 4 GiB is that peak rounded up. On an RTX 5070 Ti 16 GB, 2 members to 24 h, torch peaked at 2.425 GiB allocated. |
| weathernext2-model2 | WeatherNext 2 (training run 2) | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, gpuwm fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). This checkpoint has the weathernext2 architecture and file sizes; the floor was measured on weathernext2. |
| weathernext2-model3 | WeatherNext 2 (training run 3) | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, gpuwm fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). This checkpoint has the weathernext2 architecture and file sizes; the floor was measured on weathernext2. |
| weathernext2-model4 | WeatherNext 2 (training run 4) | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, gpuwm fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). This checkpoint has the weathernext2 architecture and file sizes; the floor was measured on weathernext2. |
| windgust | Wind Gust AFNO | 1 | NVIDIA Community Model License | Explicit --accept-licence required | Not declared | Not declared | Capacity floor not declared |
<!-- earth2-models:end -->

Regenerate and check this table from the repository root:

```sh
python3 tools/earth2_models_doc.py
python3 tools/earth2_models_doc.py --check
```

Restricted diagnostic weights remain off by default. The existing spelling
`--accept-licence "NVIDIA Community Model License"` enables the licence gate
for `earth2 --diagnose windgust` and both `earth2-diagnose` forms. Acceptance
does not waive upstream production restrictions or bypass missing channels,
account requirements or other runtime refusals. The default export recipe uses
`--diagnose derived-ws10m`, which needs Apache-2.0 code and no weights.

## HealDA v2 observation-only analysis

`earth2-healda-v2` (model row `healda-v2`) runs NVIDIA's HealDA v2 data
assimilation model. It gives a global 0.25 degree analysis at the cycle,
built from observations alone. There is no background forecast. The
observations come from the NOAA-NASA Joint Archive (NNJA, keyless), in the
window from 45 h before the cycle to 3 h after it. They are conventional
PrepBUFR (satellite winds excluded), GPS radio occultation, satellite winds
and the sensors' radiances.

```sh
woof fetch --source earth2-healda-v2 --cycle 2026-01-15T00 --hours 0
```

The row is an analysis only. It takes `--hours 0` and refuses any forecast
lead. It writes one lead-0 member-0 frame in the `earth2-pl13-q-netcdf-v1`
layout, so WRF and hex read it as an initial state. The lateral boundaries
come from another source. The receipt records the observation count per
stream, and a cycle with no observations at all is refused.

The row needs a CUDA 13 driver (recipe `cu13`) and about 40 GiB of free GPU
memory, or a Mac with 128 GB of unified memory (see below). The managed environment adds HealDA and earth2grid from the git
revisions Earth2Studio pins, plus cuDF, CuPy and earth2bufr. The weights are
OpenMDW-1.1 at revision `e6a7ed5e`, and HealDA and earth2grid are Apache-2.0.
HealDA also writes 10 hPa, SST, sea ice, surface pressure, dew point, skin
temperature, soil and snow channels. The profile does not read them; the
companion donor supplies those fields, as it does for the forecast rows.

To start WRF from the analysis, name it as the initial source of a
`gfs-pressure` run. The boundaries still come from GFS:

```toml
[fetch]
source = "gfs-pressure"
initial_source = "earth2-healda-v2"
```

Measured on an RTX A6000 (CUDA 13), cycle 2026-01-15T00:

- The fetch, cropped to 25..50 N, 110..70 W, took 300 s: 24 s model load,
  140 s reading observations and 76 s inference. Peak GPU memory was
  33.8 GiB allocated (38.5 GiB reserved).
- The streams held 7.9 M PrepBUFR, 18.2 M GPS RO, 22.3 M satellite-wind,
  18.5 M ATMS, 1.3 M AMSU-A, 11.5 M MHS, 5.2 M IASI and 11.7 M CrIS
  observations. AMSU-B and AIRS held none.
- Against ERA5 on that crop, the analysis RMSE was 0.77 K for 2 m
  temperature, 41 Pa for mean sea-level pressure, 0.69 and 0.72 m/s for
  the 10 m winds, 0.70 K at 850 hPa and 0.40 K at 500 hPa, 28.8 m2/s2 for
  500 hPa geopotential and 1.5 m/s for 250 hPa u.
- A 24 h WRF run (300 x 200 points at 9 km, CONUS) from the analysis
  passed the forecast validity check, with no non-finite values. Against
  the same run started from GFS, the 2 m temperature differed by 1.95 K
  RMS at the start and 1.07 K at 24 h. The surface pressure differed by
  48 Pa and 25 Pa.
- A 24 h hex global run (`global-120km`, 40,962 cells, MPAS convection-permitting
  suite) from the analysis completed all 144 steps. Every field in the
  24 h history was finite: surface pressure 523 to 1046 hPa, 2 m
  temperature 226 to 311 K.

### Compiled kernels are kept between runs

HealDA compiles its network on first use. On CUDA, woof keeps the result
beside the weights, in `<weight cache>/compiled/<key>`, so later runs start
faster. torch's own default is the temporary folder, which a reboot or a new
container empties. The network and its kernels are the same.

On a busy, shared RTX A6000 (2026-11-05T00, all 8 frames), the network took
226 and 227 s from two empty caches, and 53 s in a new process with a
filled one. Once warm it takes 12 to 18 s in the same process.

HealDA's output is not bit-identical from one process to the next, with or
without a kept cache: its Triton attention tunes itself in every process,
and torch's compiler tunes when the cache is empty. Three runs of the
unchanged network differed by at most 9.5e-3 of a channel's standard
deviation (rmse), with correlations of at least 0.99995.

- Size: about 85 MB per key. A new torch, Triton, CUDA, driver, GPU model,
  Python, HealDA or weights version starts a new key, and old ones are not
  deleted. Delete `compiled/` at any time; `key.json` says what each folder
  is for.
- `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` and `TRITON_HOME` still win
  when you set them. With the first one set, woof changes nothing.
- If the folder cannot be written, its disk has less than 1 GiB free, or
  the driver version cannot be read (`/proc/driver/nvidia/version`),
  torch's default is used. The runner log
  and the receipt (`kernels.compile_cache`) say so.
- Two runs can share the folder. Metal does not use it.

### On Metal or another host without CUDA 13

On a Mac, HealDA runs natively on the Metal GPU through torch MPS. The
runner chooses CUDA when there is a CUDA device, then Metal. On Metal it
installs `woof/healda_torch.py`, which has pure-torch forms of HealDA's
CUDA-only parts: the Triton ragged pixel cross-attention, the compiled
`flex_attention` disk attention, Triton observation featurization and the
fused FiLM MLP. TransformerEngine, cuDF and CuPy are not needed on macOS.
The observations stay in pandas. bf16 autocast stays on, as it is on CUDA.
`WOOF_HEALDA_KERNELS=torch` uses the torch forms on CUDA too. The default,
`auto`, keeps the upstream kernels on CUDA.

The environment is built by hand. `woof setup --with-earth2` builds the
CUDA one. With uv on macOS:

```sh
uv venv --python 3.12.15 healda-env
P=healda-env/bin/python
uv pip install --python $P torch==2.14.1 torchvision
uv pip install --python $P setuptools setuptools-scm wheel packaging ninja hatchling Cython
uv pip install --python $P 'earth2studio==1.0.0' 'torch==2.14.1' --no-build-isolation
uv pip install --python $P 'earth2grid @ git+https://github.com/NVlabs/earth2grid.git@11dcf1b0787a7eb6a8497a3a5a5e1fdcc31232d3' \
  'torch==2.14.1' --no-build-isolation --no-cache
uv pip install --python $P 'healda @ git+https://github.com/NVlabs/HealDA.git@300366c9576ed1f29ef28f7f357e7a0ac27b6b73' \
  'earth2bufr>=0.1.1' 'torch==2.14.1' --no-build-isolation
export WOOF_EARTH2_PYTHON=$PWD/healda-env/bin/python
```

`--no-build-isolation` builds earth2grid's extension against the torch
already installed. Then the fetch is the same as on CUDA:

```sh
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 \
  woof fetch --source earth2-healda-v2 --cycle 2026-01-15T00 --hours 0
```

A full analysis needs about 75 GiB of Metal driver memory (34 GiB live)
and 37 GiB of host memory at once. On Metal, admission therefore checks
the unified memory (`hw.memsize`) against 112 GiB, so it needs a 128 GB
Mac with little else running. The receipt records the Metal driver's
allocation in place of the CUDA peak. The watermark variables above keep
the MPS cache from growing past 80 % of memory.

Measured on an Apple M3 Max with 128 GB, cycle 2026-01-15T00: model load
37 s and the analysis 949 s, against 137 s on an RTX A6000. The Metal
analysis was compared with the upstream CUDA analysis (Triton and
compiled flex kernels) of the same case, over all 104 channels of the
721 x 1440 grid. The tolerance is rmse/std of at most 2.5e-2 per channel
and correlation of at least 0.9998, with no non-finite values:

| | Median rmse/std | Largest rmse/std | Lowest correlation |
|---|---|---|---|
| Metal (MPS) vs CUDA upstream | 2.4e-3 | 1.6e-2 (w50) | 0.99988 |
| CUDA with torch forms vs CUDA upstream | 2.1e-3 | 1.5e-2 (w50) | 0.99989 |

The Metal and CUDA analyses differed by 0.019 K RMS for 2 m temperature,
1.6 Pa for mean sea-level pressure, 0.015 K at 850 hPa and 1.9 m2/s2 for
500 hPa geopotential. That is 15 to 47 times smaller than the analysis's
own error against ERA5. Most of the difference comes from bf16
arithmetic order. The CUDA run with the torch forms differs from upstream
by nearly the same amount.

Reuse remains the fallback when a Mac lacks the memory or the
environment: copy the whole fetch directory made on a CUDA host, then
name it.

```sh
woof fetch --source earth2-healda-v2 --cycle 2026-01-15T00 --hours 0 \
  --out healda --reuse-fetch /path/to/copied/healda
```

The receipt records the CUDA host's absolute paths. Reuse reads them from
the copied directory instead, and still checks every byte against the
recorded SHA-256. No model runtime or GPU is opened. For `woof hex
global`, copy a global analysis (fetched without `--area`) to
`WORK_DIR/init/generation` before the run. Hex reuses it from there, and
refuses a copy that was cropped.

## AIDA (WindBorne WeatherMesh-5c) analysis

`earth2-aida` (model row `aida`) runs AIDA, WindBorne Systems' WeatherMesh-5c
data assimilation model, through Earth2Studio's `AIDA` wrapper. Unlike
HealDA v2 it starts from a background. That background is the ECMWF
open-data IFS ENS member 1 at its step 0 (Google Cloud mirror) plus the
previous day's NOAA OISST v2.1. AIDA then updates it every 3 h with the
reports within 1.5 h of each update. The output is a global 0.25 degree
(720 x 1440) analysis of z, t, u, v, q on 25 levels and 10 surface
channels, written as one lead-0 frame in the `earth2-pl13-q-netcdf-v1`
layout.

```sh
woof fetch --source earth2-aida --cycle 2026-11-05T00 --hours 0 --earth2-obs nnja
```

IFS ENS runs at 00, 06, 12 and 18 UTC, so woof picks the number of updates
that puts the background on one of those cycles. At 00, 06, 12 and 18 UTC
there are two updates and the background is valid 6 h before the cycle. At
03, 09, 15 and 21 UTC there are three and it is valid 9 h before. Any other
time, to the minute, is an off-cycle analysis (below). The receipt records
the update count, the background's source, plan and valid time, the
observation count per slot and the gap matrix below.

Weights: CC BY 4.0, by WindBorne Systems, Inc.
(<https://huggingface.co/windborne/weathermesh-5c>, revision `260377d3`).
The same revision also carries a `NOTICE.md` headed "Private preview
notice" that grants no licence, which contradicts `LICENSE.md` and the
model card. woof follows `LICENSE.md` and the model card (user decision,
2026-12-18). The runtime `weathermesh-5c` (WindBorne, git revision
`b27c3151`) and Earth2Studio's wrapper are Apache-2.0. The runtime has an
optional installer for NCEPLIBS-bufr (LGPL-3.0). woof never installs or
calls it, and reads BUFR through earth2bufr.

AIDA runs on CUDA only. Its neighbourhood attention (`tri_conatten`) is a
Triton kernel with no torch form, and its fp16 autocast is enabled only on
CUDA. On a Mac the row is refused by name before anything is fetched. Run
it on a CUDA host and copy the fetch directory (`--reuse-fetch`). The
`da-aida` extra is built only by the `cu13` recipe. It installs
weathermesh-5c from its git revision, cuDF and earth2bufr, and keeps the
recipe's torch 2.14.1 with a uv override, because weathermesh-5c declares
torch below 2.14. Earth2Studio's badge asks for a 40 GB GPU. The row's floor is
16 GiB free, the runtime's own check before loading.

### What AIDA reads, from NNJA and from WIS2

`--earth2-obs` works as it does for HealDA v2. With `wis2` the slots WIS2
covers come from WIS2 and the rest from NNJA. With `nnja+wis2` each WIS2
report NNJA lacks is added. With `wis2-only` only WIS2 is used.
`woof/obs/e2s_aida.py` lays the WIS2 frames out as the runtime's slots
expect.

| AIDA slot | NNJA | WIS2 | Note |
| --- | --- | --- | --- |
| `1bmhs` | MHS level-1b antenna temperature | none | WIS2 MHS is brightness temperature, with no per-footprint antenna correction |
| `1bamua` | AMSU-A level-1b antenna temperature | `amsua` | converted from brightness temperature by woof's fitted table |
| `atms` | ATMS TDR antenna temperature | none | WIS2 ATMS is SDR brightness temperature |
| `mtiasi` | IASI radiances, AIDA's 616 channels | none | WIS2's IASI frame is brightness temperature on HealDA v2's 32 channels |
| `gpsro` | bending angle and refractivity | `gpsro` | levels paired in profile order, confidence 100 |
| `adpupa` | raw TEMP dump | `prepbufr` | mass and wind joined per level, dew point from q |
| `windborne` | none | none | needs a WindBorne API key; left empty |
| `satwnd` | satellite winds | `satwnd` | WIS2 has no GOES or Himawari AMVs |
| `adpsfc` | raw SYNOP and ship dump | `surface` | no visibility or precipitation from WIS2 |

WIS2 aircraft, wind profiler and ASCAT reports have no AIDA slot. Neither
do the IASI and CrIS brightness temperatures. The receipt lists them as
not taken.

### Measured on pb, 2026-11-05T00, NNJA

On an RTX A6000 (CUDA 13, torch 2.14.1+cu130), AIDA's two updates took 124 s.
That was 12 s for the model load, 63 s for the IFS ENS and OISST fetch, 5 s
for the observations and 40 s for the analysis. Peak GPU memory was 11.5 GiB
allocated (13.4 GiB reserved). The slots held 2.41 M GPS-RO levels, 3.56 M
AMVs, 162 k AMSU-A footprints, 92 k surface reports and 68 k sounding levels.
NNJA had no MHS, ATMS or IASI files for the window, and the WindBorne slot
was empty. HealDA v2 on the same card took 268 s (195 s of analysis), with a
22.7 GiB peak.

The two analyses were checked against NNJA PrepBUFR reports within 1.5 h of
the cycle: sondes (types 120 and 220) at the 13 profile levels, and land
surface reports (181/187 and 281/287). Model values are bilinear at the
report, with no height correction at the surface. O-B is the IFS ENS member
1 forecast from 2026-11-04T18 at 6 h, the run AIDA's background comes from.
Mean / RMS of observation minus model:

| | n | AIDA (O-A) | HealDA v2 (O-A) | IFS ENS m1 +6 h (O-B) |
| --- | --- | --- | --- | --- |
| sonde T (K) | 2 977 | +0.23 / 1.49 | +0.32 / 1.39 | +0.30 / 1.55 |
| sonde q (g/kg) | 2 929 | +0.04 / 0.56 | +0.03 / 0.53 | +0.05 / 0.66 |
| sonde u (m/s) | 6 020 | +0.10 / 4.29 | +0.09 / 4.24 | +0.20 / 4.48 |
| sonde v (m/s) | 6 020 | +0.06 / 2.98 | +0.05 / 2.87 | +0.11 / 3.34 |
| surface T2m (K) | 39 975 | +1.27 / 2.61 | +1.47 / 2.69 | +1.77 / 3.00 |
| surface u10 (m/s) | 38 151 | +0.23 / 2.43 | +0.22 / 2.44 | +0.16 / 2.44 |
| surface v10 (m/s) | 38 151 | -0.11 / 2.03 | -0.11 / 2.00 | -0.08 / 2.02 |

The inputs differ, so this is not a like-for-like ranking:

- AIDA starts from the IFS ENS member 1 analysis at T-6 h and OISST. It
  updates twice from about 6.3 M reports within 1.5 h of T-3 h and T.
- HealDA v2 has no background. It reads about 53 M NNJA reports from T-45 h
  to T+3 h, including PrepBUFR aircraft, profiler and scatterometer reports
  that AIDA has no slot for.
- Both assimilated the sondes and surface reports used here, so O-A measures
  fit, not independent skill. AIDA reads them from the raw ADPUPA/ADPSFC
  dumps and HealDA from PrepBUFR.

Both analyses fit the sondes better than the 6 h IFS forecast, for every
variable. HealDA v2 fits the sondes slightly more closely, and AIDA fits
surface temperature slightly more closely. The large sonde u RMS comes from
a few outlying winds (up to 249 m/s) that no QC here removes. At 500 hPa the
RMS is 1.62 m/s for AIDA and 1.55 m/s for HealDA v2. The surface T2m bias
is the same sign for all three. No height correction is applied, so it
reflects station height against model orography.

With `--earth2-obs nnja+wis2` at the same cycle (WIS2 snapshot
`DSYPQ0J6H2VGWQH7TW50`), WIS2 added reports NNJA lacked:

- 355 k AMSU-A footprints;
- 444 k GPS-RO levels;
- 78 k sounding levels;
- 1.43 M AMVs;
- 211 k surface reports.

The analysis took 66 s with a 13.6 GiB peak. Against the same NNJA sondes, O-A RMS moved from
1.49 to 1.49 K for T, 2.98 to 2.96 m/s for v, and 1.62 to 1.55 m/s for u at
500 hPa. The surface fit was unchanged.

### Off-cycle analyses: any minute

`earth2-aida` and `earth2-healda-v2` take `--cycle` to the minute
(`--cycle 2026-11-05T07:40`); every other source still takes whole hours.

```sh
woof fetch --source earth2-aida --cycle 2026-11-05T07:40 --hours 0
```

AIDA off its three-hour update clock runs two updates, at T-3 h and T,
from a background valid at T-6 h. That background comes from the latest
forecast whose leads land on or bracket T-6 h:

- the field valid exactly then (an IFS ENS analysis, lead 0);
- else one lead landing on it;
- else the two bracketing leads, blended per variable: instantaneous fields
  linearly, accumulated fields as rates over their periods.

The default forecast is the same IFS ENS member 1 AIDA was trained on
(open data, 3-hourly leads to 144 h). `--da-background gfs` (NOAA GFS,
skin temperature from surface TMP and the land mask from LAND) and
`--da-background woof:<folder>` (member 0 of a woof Earth-2 forecast on
AIDA's grid) are opt-in and OUT OF AIDA'S TRAINING DISTRIBUTION; a
background missing a field is refused. `--da-background-init` and
`--da-background-leads LOW,HIGH` name the init and the bracketing leads,
for diagnostics. The SST is OISST at the background time less AIDA's
one-day lag, interpolated between the bracketing daily fields (each taken
as valid at 12 UTC), or the earlier day held when the later is not
published. On the update clock nothing changes: the model's own IFS ENS
step-0 field and prior-day OISST, bit for bit.

Each update reads the reports within 1.5 h of it (`--da-obs-half-width`
can narrow this, not widen it). Earth2Studio 1.0.0 hands an update the
hourly report files within 2 h of it, which is right at a whole hour but
at 07:40 drops the files holding the 06 and 09 UTC synoptic reports
(sondes at the 07:40 update fell from 611 levels to 0). Off the hour woof
picks the files overlapping each update's window instead, by an
in-process override; installed files are not changed.

HealDA v2 reads its eight six-hourly frames by the six-hourly archive
file each report came from, and its loaders take only analysis times on
the three-hour clock. Off it, woof runs the analysis at the nearest
three-hour time (07:40 runs at 09:00) with every report moved by the same
offset (+80 min), so each keeps its offset from T, and labels the result
T. The model's own time inputs (time of day, solar geometry) are then
those of the clock time. HealDA v2 was trained on 00/06/12/18 UTC
analyses only.

The receipt records the analysis time, the background plan (init, leads,
weights, how each variable was blended), the SST days and weights, the
observation binning (for HealDA v2 the clock time it ran at and the
shift) and `time_of_day_out_of_training`: true for HealDA v2
off 00/06/12/18 UTC and for AIDA off its three-hour clock. The analysis
frame and handoff carry the minute (`earth2-aida-20261105T0740-...`,
prep-arguments cycle `2026-11-05T07:40`), and `woof domain --cycle
2026-11-05T07:40` keeps the minute in `[fetch].cycle` beside the 07:40
`start_time`. The ERA5 donor is the hour at or before T, recorded with
its offset.

A hex region starts at the minute: `woof hex regional --source
earth2-aida --cycle 2026-11-05T07:40 --boundary-source gfs --hours 12`
(or `earth2-healda-v2`) starts the init and the forecast at 07:40. The
boundaries stay on the boundary source's own clock, from its last
boundary time at or before the start (07:00 from the 06Z GFS at lead 1;
06:00 on IFS's 3-hourly leads) through the first at or past the end
(20:00), and the boundary pool interpolates linearly in time to 07:40,
as it does between any two boundary times. `--boundary-cycle` defaults
to the boundary source's latest cycle at or before the start. `woof go`
does the same on the hex route (`[model] engine = "hex"`) from
`[fetch].initial_source = "earth2-aida"` with a whole-hour `source`,
`cycle` and `forecast_start_hour` and a `start_time` inside the hour
after them. Refused by name: a minute start with no other boundary
source, a minute `--cycle` on a source that posts whole hours, a start
lead, and `--adaptive-timestep` (it lands on boundary times counted from
the start). An Earth-2 forecast row starts at the minute from such an
analysis ([below](#forecast-rows-from-an-analysis-at-any-minute)).

WRF starts at the minute from an analysis named as
`[fetch].initial_source = "earth2-aida"` (or `earth2-healda-v2`) beside a
whole-hour boundary `source` and `cycle` (e.g. `gfs-pressure`
`2026-11-05T06`, `forecast_start_hour = 1`) and a `start_time` of
`2026-11-05T07:40`. The analysis is fetched at 07:40. The boundary series
is retimed in the preparation onto 07:40 + k x the source's own step
(which stays WRF's `interval_seconds`), as real.exe needs: each time is
the linear blend of the two source times bracketing it (here 2/3 of the
way from each hour to the next). A source field that is an accumulation
is refused. The prepared receipt's `initial_source.boundary_retime`
records the times and weight. A minute start with no separate analysis,
or fetched as posted, is refused by name. Whole-hour starts are
unchanged, bit for bit.

Gate, 2026-11-05 (pb, RTX A6000, NNJA). RMS against NNJA PrepBUFR
surface reports within 1.5 h of T (2 m temperature, K). O-B is the
IFS ENS member 1 forecast from 00 UTC, interpolated to T:

| analysis | background | O-A | O-B |
|---|---|---|---|
| AIDA 06:00 | exact (00 UTC lead 0) | 2.568 | 2.860 |
| AIDA 06:00 | 18 UTC lead 6 | 2.630 | 2.860 |
| AIDA 06:00 | 18 UTC leads 3 and 9, interpolated | 2.587 | 2.860 |
| AIDA 07:40 | 00 UTC leads 0 and 3, interpolated | 2.822 | 2.901 |
| AIDA 07:40 | GFS (opt-in) | 2.884 | 2.937 (GFS) |
| AIDA 09:00 | exact (00 UTC lead 0, three updates) | 2.569 | 2.914 |
| HealDA v2 06:00 | none | 2.626 | 2.860 |
| HealDA v2 07:40 (run at 09:00, +80 min) | none | 2.661 | 2.901 |
| HealDA v2 09:00 | none | 2.632 | 2.914 |
| HealDA v2 12:00 | none | 2.552 | 2.878 |

At 06:00 the analysis from the interpolated background differs from the
one from the 18 UTC lead 6 background by 0.37 K RMS in 2 m temperature
and 32 m in 500 hPa height; the lead 6 and exact-background analyses
differ by 0.48 K and 27 m. Known limitation: AIDA at 07:40 gains only 0.08 K over its
background, against 0.23 to 0.27 K at 07:20, 08:00 and 08:20 (same
setup) and 0.29 to 0.35 K at the whole hours. The cause is not found.
The bin fix restored the 07:40 sondes and surface reports (surface
23.8k to 27.3k); the background interpolation is not the cause (07:00
also interpolates and gains 0.28 K). HealDA v2 at 07:40 gains 0.24 K, as
at its brackets (0.23 to 0.33 K), and differs from its own 09:00 analysis by
0.54 K RMS in 2 m temperature.

### Forecast rows from an analysis at any minute

A forecast row can start from an Earth-2 analysis made at any minute.
Name the analysis as the initial-condition source:

```sh
woof fetch --source earth2-fcn3 --cycle 2026-11-05T07:40 \
  --earth2-ic-source earth2-healda-v2 --hours 24 --out fcn3-0740
woof earth2 --model fcn3 --ic-source earth2-healda-v2 \
  --cycle 2026-11-05T07:40 --hours 24 --area 10,-80,30,-60
```

The `woof earth2` regional and nest jobs run through to WRF at the minute
(below).

woof runs the analysis (an ordinary `earth2-healda-v2` or `earth2-aida`
fetch, whole globe) at T. A row that reads input history also gets one
analysis at each history time: T-6 h for the two-state rows, T-12 h for
`gencast-mini` and `ucast`. Each analysis lands in
`<out>/ic-analysis/<YYYYmmddTHHMM>/`. The forecast then steps from those
fields. An analysis at a whole hour works the same way.

`--earth2-ic-analysis DIR` (`--ic-analysis DIR` on `woof earth2`) adopts a
finished analysis folder instead of running one. The flag can be
repeated, once per history time. woof checks each folder's
`earth2-run.json` before using it:

- the model must be the analysis row named;
- the cycle must be T or one of its history times;
- the analysis must be the whole globe;
- the hash of member 0's lead-0 frame must match;
- the frame itself is opened: its latitudes must run pole to pole (or one
  row short at one pole, as AIDA's 720 do) and its longitudes all the
  way round, and it must hold every input variable the row reads.
- it must have been run with this request's observation source
  (`--earth2-obs`), direct AMVs (`--earth2-amv`) and `--da-*` options.

A forecast fetch started from adopted folders is reused (from its `--out`
or the `woof earth2` fetch cache) only with the same folders and their
receipts unchanged; the cache key holds each folder and its receipt's
sha256. Whole-hour keys are unchanged.

A noise-member batch (`--member n0333 --earth2-members n0333,n0334`, the
roster the WRF ensemble recipe binds) starts from the same analyses: every
member steps from the one analysed state, and only its noise seed differs.
The batch runs the analyses once under its lock, in
`<batch root>/ic-analysis/`, and its `earth2-batch.json` holds the
`ic_analysis` block; the batch identity holds each analysis frame's sha256,
so a batch made from other analyses is not reused. Each member's handoff
carries the minute, and member verification refuses a batch whose
analysis is not `[fetch].earth2_ic_source`, or a minute batch with no
analysis at all. `--earth2-obs`, `--earth2-amv`, `--da-background*` and
`--da-obs-half-width` set that analysis; the analysis-ensemble words
(`--da-obs-thin`, `--da-obs-deny`, `--da-obs-perturb`,
`--da-background-members`, `--seed`) are refused on a noise batch. The
`woof ensemble` recipes bind such a batch at a whole hour; at a minute
they still refuse ("source recipes need whole-hour valid times"), so a
minute batch is fetched with `woof fetch --member n<seed> --earth2-members
...` and each member run from its handoff.

Without `--earth2-ic-source`, the folder's model picks the analysis.
History times with no folder are run. Hourly IC sources (`era5`, `ifs`,
`gfs`, `hrrr`) still refuse a minute cycle, and the refusal names this
route.

The runner reads the frames through `WoofAnalysisSource`, an Earth2Studio
data source with ARCO's conventions: `(time, variable, lat, lon)`,
latitude north to south, longitude 0 to 360. Before the rollout it checks
the model's own `input_coords`: every input variable; every input time
(the cycle plus each `lead_time`, which must be an analysis woof made, so
a model whose history disagrees with the table's `input_history_hours` is
refused by name); and the grid. The source then selects the model's own
lat/lon labels itself and checks the shape, rather than leaving the subset
to Earth2Studio (whose `map_field` falls back to a nearest-label
selection). Nothing is regridded or filled:

- a 720-row model reads HealDA v2's 721 rows as an exact subset;
- 1 and 1.5 degree rows read every 4th or 6th point;
- AIDA's 720 rows have no -90 row, so they cannot feed a pole-inclusive
  grid.

`earth2-run.json` gets an `ic_analysis` block with:

- the analysis model and source;
- its folders, and each frame with its hash;
- whether each folder was adopted or run;
- `shift_minutes` for every analysis (0 when unshifted), and for HealDA v2
  off its 3-hour clock its `model_time`;
- `time_of_day_out_of_training` (true for HealDA v2 off 00/06/12/18 UTC,
  and for AIDA off its 3-hour clock), taken at the time the analysis model
  ran (`model_time` when there is one), with the valid time's own flag
  kept beside it as `valid_time_of_day_out_of_training`;
- the observation source and DA options the analyses ran with;
- the interpreter the analyses ran in (`interpreter`);
- under `--prepare-only`, that the forecast's initial state is deferred.

The analyses run in the forecast's Earth2Studio interpreter unless one of
these names another (useful when the forecast environment lacks the
analysis row's extras, such as HealDA v2's `healda` and `earth2grid`):

- `WOOF_EARTH2_ANALYSIS_PYTHON`: the analyses' interpreter, used as
  `WOOF_EARTH2_PYTHON` is;
- `WOOF_EARTH2_ANALYSIS_ENV`: a managed environment root for the analyses,
  used as `WOOF_EARTH2_ENV` is (`WOOF_EARTH2_PYTHON` is set aside for them).

The forecast itself still runs in `WOOF_EARTH2_PYTHON` (or the managed
environment).

Frames keep Earth2Studio's time axis, f8 hours since 0001-01-01, which
every prep mapping declares; whole-hour frames are byte-identical. That
double cannot hold a minute such as 07:40 exactly (it reads a few
microseconds off), so the readers take it on the whole second: the Rust
decoders (the mapped engine and `rw_netcdf`) and the Python readers
(`WoofAnalysisSource`, the diagnostic runner) all snap an offset only
within its own f64 rounding error, `4 * eps * |value| * unit seconds`.
Rebuild the bridges (`woof fetch-bridges` or the cargo builds) to get the
snap.

`--earth2-obs` and the `--da-*` options pass through to the analyses.
`--prepare-only` runs only the analyses' CPU stages, and the forecast
reads their frames when it runs with a card.

Each history analysis is a full analysis, donor included. AIDA runs on
CUDA only. The ERA5 donor of the forecast is the hour at or before T.
Noise-member batches (`--earth2-members`) still start from their hourly
analysis only.

`woof earth2` regional and nest jobs at a minute run setup, fetch, prep and
sim. The job passes the minute and the analysis to its setup stage
(`woof domain` or `cyclone-setup` with `--cycle 2026-11-05T07:40
--earth2-ic-source earth2-healda-v2`). Setup writes `[fetch].cycle =
"2026-11-05T07:40"` and `earth2_ic_source = "earth2-healda-v2"`, and the
WRF start is the cycle itself (`start_time` 07:40, lead 0). The WRF
boundary source is the forecast. Its frames are at 07:40 + k x step, so
the preparation retimes nothing and the met_em times are 07:40, 13:40,
and so on. `woof go` reads the same config: the fetch it starts names
`--earth2-ic-source`, and its handoff check (`verify_handoff`) takes the
minute only when the forecast receipt's `ic_analysis` block names that
analysis. `woof domain --source earth2-fcn3 --cycle 2026-11-05T07:40
--earth2-ic-source earth2-healda-v2 ...` writes the same config by hand.

Refused by name: a minute cycle on an Earth-2 forecast source with no
Earth-2 analysis IC (or an hourly one such as `era5`), `earth2_ic_source`
on any other source or beside `initial_source`, boundary cycle or lead
offsets on a minute cycle,
re-timing a config to or from a minute with `woof go --cycle`, and a
minute cycle in a posted member set's preparation handoff. A whole-hour
job names no IC to setup (healda-v2 or aida included), so whole-hour
configs, argv and handoffs are unchanged.

Which rows can start, from the table (`input_channels`, else `channels`;
`graphcast-operational` takes no `tp06`, per Earth2Studio 1.0.0's
`input_coords`), and why the others are refused. The admitted rows' input
variables were audited against the Earth2Studio 1.0.0 source (the module
lists each `input_coords` returns): they match for every admitted row.
`fcn3`, `sfno` and `interpmodafno` read their channel list from the
checkpoint's config at load, so for those three the match is with the
module default only; the runner's check of the loaded model's
`input_coords` refuses at run time, by name, if a checkpoint differs.

| row | earth2-healda-v2 | earth2-aida |
|---|---|---|
| fcn3, sfno, pangu, fengwu, dlwp, weathernext2, graphcast-operational | yes (history: fengwu, dlwp, weathernext2, graphcast-operational) | grid: 721 rows |
| gencast-mini, ucast, weathernext2-mini | yes, with history | grid: 181 or 121 rows |
| aurora15, aurora15-6h, aurora15-ensemble, aurora15-ensemble-6h | yes, with history | missing tcwv, sp, lcc, mcc, hcc, skt, stl1, swvl1, sic, sd |
| interpmodafno | yes | missing sp, tcwv |
| aurora | yes, with history (the row itself is refused for its weights) | yes, with history (same) |
| fcn | missing r500, r850 | missing sp, r500, r850, tcwv |
| fuxi | missing r50 ... r1000, tp06 | grid; missing r*, tp06 |
| atlas, atlas-si, graphcast-small | missing tp06 | grid; missing tp06 (and more) |
| stormcast, stormcast-conus | needs HRRR (regional HRRR state, GFS_FX conditioning) | same |
| ace2 | needs forcing (ERA5 SST, sea ice, insolation, CO2 every step) | same |
| aifs, aifs2, aifs-ens, aifs2-ens | IFS-only inputs (6 h accumulations, invariants; aifs-ens also ARCO statics at the init hour) | same |
| dlesym | grid: HEALPix, -48 h ocean history | same |
| fuxi-s2s | daily-mean states | same |

`woof.earth2_run.analysis_ic_coverage()` prints this from the table. The
named refusals are in `runtime.analysis_initial_conditions` in
`woof/authorities/earth2-models.v1.json`.

## Ensemble initial conditions from the analysis rows

`earth2-aida` and `earth2-healda-v2` make an analysis ensemble when they
are given a member list and at least one way to vary the members.
Every option is off by default. A fetch with none of them is today's
single analysis, bit for bit.

```sh
woof fetch --source earth2-aida --cycle 2026-11-05T07:40 --hours 0 \
  --member 0,1,2,3,4,5,6,7,8,9 --da-obs-thin 0.8 --da-obs-perturb 1 \
  --da-background-members --out aida-ens
woof fetch --source earth2-healda-v2 --cycle 2026-11-05T00 --hours 0 \
  --member 0,1,2,3,4,5,6,7,8,9 --da-obs-thin 0.8 --da-obs-perturb 1 --out healda-ens
```

Member 0 is the unperturbed control. It reads the fetched frames as they
are, with the background and seed of a plain fetch. The options:

- `--da-obs-thin FRACTION`: each member past 0 keeps FRACTION of the
  reports of every stratum. A stratum is the stream, the platform columns
  (class, type, satellite) and a 10 degree latitude-longitude box. A
  stratum of n reports keeps floor(FRACTION n), plus one more with
  probability frac(FRACTION n). A report is a PrepBUFR report (its
  `report` id, else station and report time): a kept sounding keeps all
  its levels. Each member keeps a different subset.
- `--da-obs-perturb SCALE`: each member past 0 adds Gaussian noise of
  standard deviation SCALE x sigma_o to each conventional temperature,
  dew point, wind component and surface pressure report. sigma_o is the
  WRFDA OBSPROC error (`var/obsproc/obserr.txt`, WRF v4.7.1, public
  domain, as ported in `woof/obs/obserr_wrfda.py`) for the report's
  platform (PrepBUFR class to SOUND, SYNOP, SHIPS, AIREP, SATOB and so
  on), variable and pressure. It is interpolated in ln p for temperature
  and linearly in p for wind and pressure. Humidity, radiances, GPS-RO
  and a sounding's level pressure are left alone; the receipt lists them.
- `--da-background-members` (AIDA only): member k starts from IFS ENS
  perturbed member k + 1 (member 0 keeps AIDA's member 1). The mapping is
  recorded. Up to 50 members. HealDA v2 has no background and refuses it.
- `--da-inflate ALPHA` (opt-in): after each member's analysis, member k
  past 0 becomes `x0 + ALPHA (x_k - x0)`, with `x0` the control (member
  0) on the same grid. This is multiplicative inflation of the analysis
  spread: perturbed observations through a deterministic background give
  a spread well below the error (t2m spread/RMSE 0.07-0.10 against sondes
  and SYNOPs). Member 0 is unchanged. The control runs first, and runs
  without being written when the member list leaves it out. It needs one
  of thin, perturb or background members; ALPHA <= 0 and ALPHA = 1 are
  refused. The ensemble identity carries `inflate` only when it is given.
- `--da-obs-deny TYPES`: drop these from every member, and also from a
  single analysis. TYPES is a comma list of streams or AIDA slots
  (`adpsfc`, `satwnd`, `1bamua`), PrepBUFR classes (`ADPUPA`), report
  types (`120`) or satellites; `stream:`, `class:`, `type:` and
  `satellite:` prefixes name the column. When every entry names a whole
  stream, HealDA v2 with `--earth2-obs nnja` does not load those streams,
  which saves host memory. The analysis is the same. The receipt then says
  `not loaded` in place of the number of dropped reports, and the stream's
  count is `null`.
- `--seed N`: the base seed. Member k draws from
  `numpy.random.SeedSequence(N).spawn(...)[k]` (its stream per operation
  and observation slot is `SeedSequence(N, spawn_key=(k, op, slot))`).
  The default is derived from the row and the cycle (sha256), so the same
  command makes the same ensemble. Draws are keyed by each report's
  identity, not its row, so the order of the fetched rows does not
  matter.

A member list without one of thin, perturb or background members is
refused, as is `--seed` without them. Forecast rows refuse every option.

The model is loaded once and called once per member (a loop: the DA
models take one set of observation frames per call and have no member
axis). Each member writes `earth2-<row>-<T>-mNNNN-f0000.nc`, the naming
the forecast rows' members use. `earth2-run.json` has an
`analysis_ensemble` block: the options (the reuse key), the base seed
and where it came from, the background mapping, the error table's
source, the execution (`loop`) and why, and per member its seed, spawn
key, noise ids (`base/k/0` thin, `base/k/1` perturb), and the reports
denied, kept and perturbed per slot.

A folder is reused only by the same ensemble request. A plain request may
take one member from a folder handed to it (`--reuse-fetch`, or hex
`--earth2-input`), never from its own `--out`.

Handoffs:

- WRF: each member has `member-NNNN/prep-arguments.json` and
  `inputs-mNNNN.txt`, and `verify_handoff` checks member N at the minute.
  The member-preparation handoff (`prep_handoff`) now takes a minute
  cycle (`YYYY-MM-DDTHH:MM`).
- Hex: the two analysis rows declare members (`m0000` control, `m0001`
  onward perturbed). `woof hex regional --members
  earth2-aida:m0000-m0009 --cycle 2026-11-05T07:40 --earth2-input
  aida-ens` runs each member from the handed folder. The folder must be
  the whole globe. Hex does not make the ensemble itself; run `woof
  fetch` first.

`tools/earth2_da_spread_skill.py DIR` scores an ensemble folder against
NNJA PrepBUFR within 1.5 h of the analysis time. It uses the report sets
of the O-A check above (land surface 2 m temperature and 10 m wind,
sondes at 13 levels and at 500 hPa). For each set it gives the RMSE of
the ensemble mean, the control's RMSE, the spread (ddof 1) and their
ratio. Run it with `$WOOF_EARTH2_PYTHON`, or pass `--obs REPORTS.parquet`.
`--gross-error K` (off by default) leaves out reports with
|O - control| > K sigma_o, sigma_o being OBSPROC's error (WRFDA
`obserr.txt`) for a sonde (FM-35) or land surface report (FM-12) at its
pressure; WRFDA's `check_max_iv` uses K = 5 on O-B. Humidity is not
checked. Each set records `gross_rejected`. Without it, sonde u reports
up to 249 m/s (bad decodes) dominate the sonde wind RMS.
`--obs-error` (off by default) adds, per set with an OBSPROC error,
`sigma_o_rms`, `spread_total` = sqrt(spread^2 + sigma_o_rms^2) and
`spread_total_over_rmse`. Against reports, RMSE^2 ~ spread^2 + sigma_o^2
for a well-spread ensemble, so this ratio, not `spread_over_rmse`, is the
one to bring near 1. Humidity gets none.
