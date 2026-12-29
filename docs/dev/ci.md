# Continuous integration (`.github/workflows/tests.yml`)

Every push to `main` and every pull request runs the jobs below. A push to
any other branch runs nothing: its pull request's run tests the branch merged
into its base (GitHub's merge ref, not the bare branch head), and a branch with
no pull request is run by hand (`workflow_dispatch`). Before this, each PR
push queued two identical runs, and their macOS jobs held up
`publish-metal.yml`'s macOS build.

The macOS jobs (native, the ten mlx legs, the metal probe and the Metal
gates) run nightly on `main` (06:17 UTC) and on every manual run unless its
`macos` input is off. A push to `main` runs the lint job only. Main takes
many merges an hour, and each merge's full run (ten Linux legs) queued behind
the pull-request runs for the account's runners: the run that got a runner was
replaced as the group's pending run by the next merge's, or held the group for
hours while its legs queued, so no run on main completed for days. The full
Linux suite runs on the schedule instead: 06:17 UTC (with the macOS jobs) and
00:17, 12:17 and 18:17 UTC (Linux only), each on the head of main when it
starts, each cron entry in a concurrency group of its own, so four full runs a
day replace one per merge and a pull request still tests its merge result.

On a pull request the macOS jobs run only when it carries the `macos-ci` label;
adding the label starts a run. The `changes` job decides this and writes its
reason to the run summary. Set the label once, when the work is finished, not
while it is still being pushed to. **A pull request that touches the
native build (`.github/ci/build_native.py`) carries the label as a rule**: runs
on a Mac of our own do not cover GitHub's build. The label does not build the
Mac wheel: a change to `publish-metal.yml`, `tools/metal_woof_project.py`,
`setup.py` or `tools/stage_wheel_bridges.py` needs a manual run of
`publish-metal.yml` with `publish` off. Until 2026-12-27 a change to the Metal files, the
environments or `.github/ci/` started them too: of the 1,070 macOS jobs asked
for in the week before, 985 were cancelled while they waited for a machine and
16 passed.

A night whose macOS tests did not finish has no result, which is not a pass. The
Linux job `macOS jobs of the last three nights`
(`.github/ci/macos_nights.py`) lists the last three nightly runs in its summary
and fails when no macOS test job finished in any of them. The build and the GPU
probe do not count.

A public repository gets only a few concurrent macOS jobs, and GitHub
offers no per-workflow runner priority. Every PR run used to take 13 of them,
for up to 4 h each, so `publish-metal.yml`'s macOS wheel build waited behind
them. An mlx leg now times out at 150 min (the longest measured leg took
81 min).

Every environment is a pixi environment from the committed `pixi.lock`,
installed with `locked: true` through `prefix-dev/setup-pixi`, with the pixi
cache on. `cpu`, `mlx` and `default` run on free-threaded CPython 3.14t with
`PYTHON_GIL=0`; only the `interpreter` job also runs the standard-CPython
twin, `cpu-gil`. The pixi version is `PIXI_VERSION` in `tests.yml` (0.85.0),
and the lock must be written by that version or one that writes the same
lock. `publish-metal.yml` pins the same version. The helper scripts are in
`.github/ci/`.

The file is named `tests.yml` and not `ci.yml` on purpose. Several tools and
tests in this tree describe the engine's own `ci.yml`
(`tools/promote_prepared_release.py`, `tools/workflow_rehearsals.py`,
`tests/test_publish_workflow_state_machine.py`). That workflow is left out of
this tree, and `tests/_woof_snapshot.py` skips those contracts while it is
absent. A `ci.yml` here would switch them on against a different workflow.
`publish.yml` and `publish-data.yml` are unchanged, because their file names
are bound to PyPI trusted publishing.

## Jobs

| job | runner | pixi env | what it runs | what a pass proves |
|---|---|---|---|---|
| `lint` | ubuntu-24.04 | `cpu` | `actionlint`; `tests/test_no_undefined_names.py` (ruff F821/F822/F823 over `woof`, `tools`, `tilestream`); `compileall` over the owned Python trees; `python -m tools.import_sweep`; a check that the test legs partition `tests/` | No undefined names, no syntax errors, and every shipped module imports (or names a declared optional extra) |
| `native (ubuntu-24.04)` | ubuntu-24.04 | `cpu` | `cargo build --release --locked --offline` in every workspace that the `build-native` pixi task names, read from `pyproject.toml` | The vendored Rust bridges build offline. Their executables and shared libraries are packed as the `native-linux` artifact |
| `cpu (ubuntu-24.04, N)` | ubuntu-24.04 | `cpu` | Legs `0`–`7`: `tests/test_*.py` split into 8 legs by a hash of each path. `hex`: `components/hex/tools/battery/cpu_files.txt`, run from `components/hex`. `stage1`: `tools/battery/run_stage1.py`, the maintained Stage 1 list. Every leg first stages the externalized Thompson tables (`qr_acr_qg_V4.dat`, `freezeH2O.dat`, left out of the `recast-woof-data` wheel) with `woof fetch-tables`, SHA-256 verified against the pins, cached under `~/.woof/tables/thompson`. Every leg uses `-m "not gpu and not bigcard and not assets"` and `pytest-xdist -n auto --dist loadfile` | The CPU tier passes on Linux, with the bridges and the Thompson tables present |
| `interpreter (ubuntu-24.04, cpu / cpu-gil)` | ubuntu-24.04 | `cpu`, `cpu-gil` | Checks that `cpu` is a CPython 3.14t build and `cpu-gil` is not, and that on 3.14t importing `woof`, `woof.cli`, `woof.backend` and `woof.hex` leaves the GIL off with `PYTHON_GIL` unset. Then runs `tests/test_free_threading.py` and the hex same-host rank-thread tests (`test_rank_processes*`, `test_samehost_*` and the thread tests named in the job) in each. No native bridges are needed | The free-threaded environment, which every other job runs, and its GIL twin both install from the lock, and woof's rank threads pass on both interpreters |
| `native (macos-15)` | macos-15 (arm64) | `mlx` | The same Rust build on macOS | The bridges build on macOS |
| `macos (macos-15, mlx env, N)` | macos-15 | `mlx` | The same legs as `cpu` | The CPU tier passes on macOS in the environment Mac users run (`WOOF_BACKEND=mlx` is set by the env) |
| `metal probe + device-free translator checks` | macos-15 | `mlx` | Checks for an Apple-silicon GPU (`mx.metal.device_info()` architecture `applegpu_*`). Without one it still runs `tools/metal_translation_census.py --translate-only --gate` (both rounding modes) and `tools/f64_soft_grade.py host` | Every CUDA kernel unit translates to MSL, and the soft-binary64 header is word-exact on the host. Whether Metal exists is reported |
| `metal gates (GPUWM_WRF_EXACT=0/1)` | macos-15 | `mlx` | Runs only if the probe found an Apple-silicon GPU: the Kessler, WSM6 and YSU WRF 4.6.1 parity files, `test_metal_launch_ordering`, `test_metal_memory_order`, `test_metal_mapped_host_memory`, and `tools/f64_soft_grade.py gpu` | The Metal backend reproduces the WRF oracles word for word |
| `macOS jobs of the last three nights` | ubuntu-24.04 | none | After the nightly macOS jobs: lists what the last three nights got | At least one macOS test job finished in the three nights, or there are not yet three such nights |
| `cuda (self-hosted, GPUWM_WRF_EXACT=0/1)` | `[self-hosted, linux, cuda]` | `default` | Opt-in. The three WRF 4.6.1 parity files in both modes. With `EXACT=0`, also the pytest members of `components/hex/tools/battery/gpu_gates.txt` (`-m "not assets"`; their `bigcard` members fit a 48 GB card) | The CUDA backend passes the parity gates and the hex GPU gates |

Each test leg uploads its junit XML (`junit-*` artifacts) and writes its
passed, failed, errors and skipped counts to the job summary. That way a leg
where every test skipped does not read as green.

### When Metal is missing

GitHub's macOS runners are virtual machines. Their Metal device, when there is
one, is an `Apple Paravirtual device` (architecture `air64_*`), not an
Apple-silicon GPU, and it does not compute the gates' words: on 2026-10-31 it
returned NaN for every YSU tendency an M3 Max matches WRF on. So the probe
counts only an `applegpu_*` architecture as a device. Without one, three
things happen. The `metal gates` jobs are
**skipped**: they show grey, never green. The probe job prints a
`Metal gates NOT RUN` warning annotation and a summary line. Only the
translator checks run, because they need no device. A skipped Metal gate is
not a pass.

## Not covered

- **The big-card tier (Tier 3).** This is the x4.163842 full-physics harnesses
  that `gpu_gates.txt` names as commands, and `-m bigcard` on cards smaller
  than its admission floor. No hosted runner has a CUDA device. The opt-in
  `cuda` job runs only the pytest members.
- **Assets (Tier 2, `asset_gates.txt`, `-m assets`).** About 6.9 GiB of
  byte-pinned files have no fetch path, so no job runs them.
- **Hex helpers whose crates this tree does not carry.** `hex_contract_hostprep`
  (gpuwm-hex `rust/host-prep`) and `libhex_history_deflate.so`
  (`rust/history-deflate`) ship prebuilt among a wheel's hex helpers and are
  not `build-native` workspaces. `components/hex/tests/test_contract_hostprep.py`
  (14 comparisons) and `test_history_deflate.py` skip with that reason on every
  runner. Set `WOOF_HEX_CONTRACT_HOSTPREP` / `WOOF_HEX_HISTORY_DEFLATE_LIB` to
  a built copy to run them.
- **The shipped kernel packs.** `test_hex_aot.py::test_shipped_pack_covers_every_declared_module_on_every_architecture`
  needs `kernel-pack-cuda{12,13}.json` staged (`woof hex fetch-assets`); a
  hosted runner has neither, so it skips there.
- **The full CUDA pytest shard** (`tools/battery/gpu_shard_files.txt`, 516
  files). It is not in the `cuda` job. Run it by hand on the CUDA host.
- **The full Metal compile census** (`tools/metal_translation_census.py`
  without `--translate-only`). Several units take more than 10 minutes each
  to compile.
- **Rust formatting.** `cargo fmt --check` is not clean across the path
  dependencies into vendored crates, so it is not enforced.
- **Windows.** No job runs on Windows.
- **Inputs the Recast WOOF tree leaves out.** A case that reads or runs a
  file `tests/_woof_left_out.txt` names (the desktop and terminal front
  ends, the release-cut tools, campaign evidence, `tools/n5s`) skips with
  the input and the rule in its reason, at collection or at run time
  (`conftest.py`, `tests/_woof_snapshot.py`). It runs in the engine's tree.
  `test_doc_anchors.py::test_a_document_that_names_its_revision_is_resolved_there`
  skips because the B4 receipt pins engine revision `fc15d9ae`, which this
  export's history does not hold.
- **Linux-only machinery on the macOS legs**, each skipped on darwin by
  name with the reason: the remote worker's node-side cases
  (`tests/test_remote_*.py`; job ownership reads `/proc` and signals through
  a pidfd, and every other platform is refused by name, which
  `test_every_door_refuses_an_unsupported_platform_with_one_sentence`
  still asserts there); the worker container's `deploy/entrypoint.sh`
  (`util-linux flock`); the hex native oracle harnesses' GNU tar unpack
  (`test_oracle_archive_publication.py`) and unlimited-stack replay
  (`test_native_physics_oracle.py`).
- **kubectl's client dry run** in `test_energy_hindcast_deploy.py` runs
  only where a cluster context is configured: it still asks a cluster for
  its API groups, and the hosted Ubuntu image ships kubectl with none.

## The opt-in CUDA runner

The `cuda` job runs only when the repository variable `WOOF_CUDA_RUNNER` is
`true` (Settings → Secrets and variables → Actions → Variables). Without the
variable it is skipped and never waits for a runner that does not exist. Pull
requests from forks never reach it, because their code would otherwise run on
the card.

To register a runner:

1. Use a Linux x86-64 host with an NVIDIA driver for CUDA 12, a card with at
   least 24 GB (48 GB for the `bigcard` members), `gcc`, and `pixi` on the
   PATH of the runner's user. pixi supplies Python, CuPy and Rust from the
   lock.
2. Go to Settings → Actions → Runners → New self-hosted runner → Linux x64,
   and follow the download and `./config.sh` steps. When asked for labels,
   add `cuda`. The runner then carries `self-hosted`, `linux`, `x64` and
   `cuda`.
3. Install the runner as a service with `sudo ./svc.sh install && sudo ./svc.sh start`.
4. Set the repository variable `WOOF_CUDA_RUNNER=true`.

The job runs its two legs one after another (`max-parallel: 1`) so they do
not share the card. On a host that also does timed work, reserve the card
with the host's own mutex before you give the runner the `cuda` label. A
timed card must be reserved, not just found idle (`gpu_gates.txt`).

## Running the jobs locally

```sh
# lint
pixi run -e cpu python -m pytest -q tests/test_no_undefined_names.py
pixi run -e cpu python -m tools.import_sweep
pixi exec --spec actionlint==1.7.12 actionlint

# natives and the Thompson tables, then one CPU leg (0..7), the hex tier, Stage 1
pixi run -e cpu python .github/ci/build_native.py build
pixi run -e cpu woof fetch-tables
GPUWM_NO_LOCAL_GPU=1 pixi run -e cpu python -m pytest -q -n auto --dist loadfile \
    -m "not gpu and not bigcard and not assets" $(python3 .github/ci/select_tests.py shard 0 8)
(cd components/hex && GPUWM_NO_LOCAL_GPU=1 pixi run -e cpu python -m pytest -q -n auto \
    -m "not gpu and not bigcard and not assets" $(python3 ../../.github/ci/select_tests.py hex))
GPUWM_NO_LOCAL_GPU=1 pixi run -e cpu python tools/battery/run_stage1.py -- -q -n auto \
    -m "not gpu and not bigcard and not assets"

# Metal (on a Mac)
pixi run -e mlx python tools/metal_translation_census.py --translate-only --gate --fresh --out /tmp/c.jsonl
GPUWM_WRF_EXACT=1 pixi run -e mlx python -m pytest -q tests/test_kessler_wrf461_parity.py
```

## Publishing metal-woof

`.github/workflows/publish-metal.yml` builds and publishes `metal-woof`, this
source built for Apple silicon. It never touches `publish.yml` or
`publish-data.yml`, which publish `recast-woof`.

- **When:** a schedule with four tries a day (04:17, 10:17, 16:17 and 22:17
  UTC; GitHub often has no macOS machine free, and gives the build up), which
  publishes the newest `metal-vX.Y.Z[.N]` tag, at most one version a day; or a manual run given a version (it publishes only
  with `publish` ticked); or a pushed tag (never fired by
  `release-metal.yml`, whose `GITHUB_TOKEN` pushes start no workflow). A
  scheduled run resolves the newest tag in a Linux job and skips cleanly,
  before a macOS machine is asked for, when that version is already on PyPI
  or PyPI received any version in the last 20 hours
  (`.github/ci/pypi_publish_due.py`, asked again before the upload). If PyPI
  does not answer, the run fails and publishes nothing. Versions are
  upstream's release plus a fork build number, for example `1.1.3.1`.
- **Every merge releases on GitHub, not PyPI:**
  `.github/workflows/release-metal.yml` runs on each push to `main`. It takes
  upstream's version from `pyproject.toml`, bumps the fork build number past
  the highest `metal-v<version>.N` tag, tags the pushed commit and creates
  the GitHub release (the merged pull requests since the previous `metal-v`
  tag, as GitHub generates them). It starts no publish: PyPI caps a project
  at 10 GB and a build takes about 90 minutes, so PyPI gets only the newest
  tag, once a day, as a wheel with no sdist. Each run releases
  every first-parent commit on `main` after the newest `metal-v` tag, oldest
  first: GitHub keeps only the newest pending run of the `release-metal`
  concurrency group, so merges that land while a release runs are caught up
  by the next run with consecutive build numbers. A commit whose message
  carries `[skip release]` is not released. To publish a particular tag, run
  `publish-metal.yml` by hand with `version` set to it and `publish` ticked,
  and pick the same tag under "Use workflow from": the run stops at any
  other branch or tag. A manual run that does not publish builds what is
  picked there, whatever version it is given.
- **Concurrency:** on the build job, scheduled and tag runs share one group.
  No build is cancelled or replaced, running or waiting. Each try takes its
  turn and, once on its macOS machine, asks PyPI again and stops early when an
  earlier try has published. A manual run has its own group per version. The
  publish job has its own non-cancelling group, so an upload under way
  finishes. A scheduled run uses this workflow file from `main` but builds
  the newest tag's source and tools.
- **Build (macos-15):** every `build-native` workspace for macOS 14+, then
  `tools/metal_woof_project.py` renames the distribution (name, version, the
  extras' self-references, and the `gpu-mlx` requirements folded into the
  base dependencies). The rename happens only in a `git archive` export
  of the committed tree, never in the checkout, so the checkout keeps
  recast-woof's manifest and pixi (which installs it as the editable
  recast-woof) keeps working. The macOS bridges are staged in the checkout
  (`tools/stage_wheel_bridges.py --platform macos-arm64`) and copied into
  the wheel's export. No sdist is built.
- **Bundle:** the programs the wheel does not carry, and the map data, are
  packed as `woof-macos-arm64-<part>-<checksum of the content>.zip`
  (`tools/metal_parts.py`): one archive for each native workspace and one for
  the maps. The programs the wheel itself carries are not in them, except
  `rw_wrfbatch` and `rw_fetch`, which some of the others look for in their own
  folder. `woof fetch-bridges` checks the wheel's own programs too, and names the
  pip line if one is missing. Each archive carries the licence texts of what is in it, and no others
  (`tools/archive_licences.py`): LICENSE, the entries of NOTICE that apply, and
  the texts of the crates linked into its programs. The wheel lists every
  archive's checksum and the release that holds it. `rw_href` is left out: it
  needs an NVIDIA card.
- **Linux and Windows:** `tools/build_bridge_bundle.py pack` puts the same three
  texts, for everything its programs link, in `assets/licences/` of a bundle. The
  wheels carry theirs in their own `licenses/` folder. This repository publishes
  no Linux or Windows bundle, so this holds for one built from it.
- **Reuse:** an archive that an earlier version's release holds is used from
  there and not attached again. That version must be on PyPI, the file must
  come from GitHub Actions, and a fresh download must have the recorded size
  and checksum and hold the same files as this build, byte for byte. In any
  doubt the version attaches its own copy. **So never delete a `metal-v`
  release or a file on one: newer versions fetch from it.** Unchanged programs
  come out the same because `build_native.py build --input-stamps` stamps them
  with the last commit that changed what they are built from, not with HEAD:
  the workspace with its Cargo.lock, the shared crates and data it reads, and
  the compiler and flags in `tools/metal_build.toml`. When `pixi.lock` gets a
  new Rust, name it there; a test says so. `woof doctor` and
  `woof fetch-bridges --list` say which release a program belongs to.
- **Smoke:** the wheel is installed into a fresh venv outside the checkout;
  it must report `metal-woof` at the tag's version, carry its bridges and
  import the MLX stack, stage the bundle from a folder, whole and one program at
  a time, its libraries must pass the check `woof go` makes at
  start-up, a packaged data table must be readable, and `woof go --help` must
  run. No forecast runs there: GitHub's macOS machines have a virtual GPU that
  computes NaN where an Apple GPU computes WRF's words.
- **Before relying on a published wheel**, on an Apple-silicon Mac and outside
  any checkout: install it in a new environment under its real four-part
  version, run `woof doctor`, then `woof go` on a small case (60 by 60 cells,
  10 minutes is enough) to its end. The faults of the wheels up to 1.2.10
  showed only there.
- **Size:** PyPI refuses a file above 104,857,600 bytes. The build fails above
  that and warns from 95 % of it (`.github/ci/wheel_under_limit.py`). The Mac
  wheel leaves out what only an NVIDIA card, a developer tool or `woof verify`
  reads (`LEFT_OUT` in `tools/metal_woof_project.py`), and carries the Rust
  programs as one archive that is unpacked on first use
  (`woof/native_archive.py`). It does not require the two NVIDIA kernel
  companions; the `verify` extra asks for `gpuwm-kernels`, for its captures.
- **Data package** (`metal-woof-data`, `tools/metal_woof_data.py`): 15 data
  sets that rarely change, 18 MB of the wheel, can live in a package of their
  own. The files stay in `woof/`, and `woof.shared_data` reads either place.
  The wheel leaves a set out, and asks for the package, only when
  `metal-woof-data/published.json` says that PyPI has the same bytes, so
  `metal-woof` can be published at any time. A set that changed later is in
  the wheel again by itself. To publish the package: raise
  `metal-woof-data/metal_woof_data/VERSION`, merge, and run
  `publish-metal-data.yml` on `main` by hand with `publish` ticked (trusted
  publishing, environment `pypi-metal-data`). Then download the wheel from
  PyPI, run `python tools/metal_woof_data.py record WHEEL`, and merge the
  changed `published.json`.
- **Publish:** PyPI trusted publishing, environment `pypi-metal`, after the
  digests are re-checked against the build's `SHA256SUMS`. A version without
  its GitHub release `metal-v<version>` is not built for publishing.
- **Attach** (`.github/ci/attach_bundle.py`): straight after the upload to PyPI,
  a Linux job adds the new archives to the release of that version, and checks
  that all the wheel names can be read without a login. Only it and the next
  job may write to the repository. It never replaces or deletes a file, so it can
  be run again on its own ("Re-run failed jobs"), within the 14 days GitHub
  keeps the build's files. If an upload broke off half way, GitHub can keep an
  empty file under the name; the job then stops, and a person has to remove it.
  A run that publishes nothing says what it would attach, without the right to
  write.
- **Attach what is missing** (`.github/ci/attach_missing.py`): every scheduled
  run reads the newest wheel on PyPI and looks for the archives it names. If the
  attach job had failed or was cancelled, it attaches them, taken from the run
  that built that very wheel, so from the version's own tag. It fails when that
  run's files have expired, when a file on the release has other bytes, and when
  an archive on an earlier release is gone. Then a newer version has to be
  published. It replaces nothing either.

`macos-arm64` is not one of recast-woof's bundle platforms
(`bridge_assets.SUPPORTED_PLATFORMS`): only a `metal-woof` wheel of
`publish-metal.yml` pins a bundle for it, and `setup.py` does not require one
(`_SELF_CONTAINED_PLATFORMS`). In a checkout on a Mac nothing is fetched. The wheel was 96.3 MB
at 1.1.3.1, under PyPI's 100 MB per-file limit.
