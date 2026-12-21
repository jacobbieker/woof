# Vertical remapping for WOOF's E3SM ocean (PPR)

E3SM's ocean can run its layers as Lagrangian ones and remap them each step
(`config_vert_advection_method = 'remap'`). E3SM does that with PPR, whose
licence keeps it out of WOOF. This add-on is a GPU port of the part E3SM
calls. **Read `LICENSE` and `NOTICE.md` before you use or pass it on.**

This branch (`addon/ppr`) shares no history with WOOF's `main`. It must not be
merged into `main`, tagged, or copied into a WOOF release.

## Use

    git clone --branch addon/ppr --single-branch https://github.com/jacobbieker/woof woof-ppr
    export WOOF_ENABLE_PPR=1
    export WOOF_PPR_DIR=$PWD/woof-ppr/optional/ppr

WOOF checks the add-on's interface version and the digest of `woof_ppr/`, and
refuses any other copy. `config_vert_remap_order` is 1 (PCM), 2 (PLM), 3 (PPM)
or 5 (PQM), and `config_remap_limiter` is `'monotonic'`, `'weno'` or `'none'`.

## Checks

    python -m pytest "$WOOF_PPR_DIR/tests"    # from a WOOF checkout

- 504 columns of 1 to 24 cells, for each order and limiter, against PPR's own
  `rmap1d`: every word equal.
- Six E3SM v3.2.0 ocean steps (split-explicit, AB2 and split-implicit) with
  E3SM's `ocn_remap_vert_state` built on PPR: every word of the kept fields
  equal.

To make the fixtures again:

    git clone https://github.com/dengwirda/PPR && git -C PPR checkout 3c2246463d5de14f492139987bd84978b84e86ea
    bash "$WOOF_PPR_DIR/oracle/build.sh" PPR build-columns
    PPR_ROOT=$PWD/PPR bash tools/e3sm_ocean_oracle/build.sh E3SM_SOURCE_ROOT build-steps
    PYTHONPATH=$PWD python "$WOOF_PPR_DIR/oracle/make_fixture.py" build-columns build-steps
