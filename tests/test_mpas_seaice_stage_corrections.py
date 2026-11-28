"""A column correction named to a stage that does not run it is refused by name.

``woof_v842_corrections`` names corrections (``column_v842.CORRECTIONS``);
each changes one routine, so each stage of the column port (run_column.F90's
oracle stages, the time step's parts, the step itself) runs only some of
them (``column_v842.CORRECTIONS_BY_STAGE``). A name the stage does not run
would change nothing there, so the stage refuses it by name. The umbrella's
corrections (correct mode, ``woof_quirk_corrections = 'all'``) are not named
and are never refused. A stage run inside another (the step's
thermodynamics, a driver's coupling preparation) is not checked again.

These are host-only checks: the refusal comes before any device work.
"""
from __future__ import annotations

import pytest

from woof.hex.coupled import hybrid_seaice
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mpas_seaice import column_bgc_v842 as cbgc
from woof.hex.mpas_seaice import column_itd_v842 as citd
from woof.hex.mpas_seaice import column_radiation_v842 as crad
from woof.hex.mpas_seaice import column_ridge_v842 as crdg
from woof.hex.mpas_seaice import column_step_v842 as cstep
from woof.hex.mpas_seaice import column_therm_v842 as ct
from woof.hex.mpas_seaice import column_v842 as cv
from woof.hex.mpas_seaice import coupling_prep_v842 as cprep
from woof.hex.mpas_seaice import ocean_mixed_layer_v842 as oml
from woof.hex.mpas_seaice import timestep_v842 as ts

KEY = "woof_v842_corrections"
UNRUN = "does not run the routines"

#: each stage's entry points, called with stand-in arguments (the refusal comes first)
ENTRIES = {
    "init": (lambda c: cv.initialize_coupler_fields({}, c, None), lambda c: cv.init_variables({}, c, None),
             lambda c: cv.init_ice_state({}, c, None), lambda c: cv.reset_coupler_fluxes({}, c, None),
             lambda c: cv.initialize({}, c)),
    "aggregate": (lambda c: cv.aggregate({}, c, None),),
    "update_state": (lambda c: cv.update_state({}, c, None, "thermodynamics", 1.0, 0.0),),
    "vertical_thermodynamics": (lambda c: ct.vertical_thermodynamics({}, c, None),),
    "itd_thermodynamics": (lambda c: citd.itd_thermodynamics({}, c, None),),
    "ridging": (lambda c: crdg.ridging({}, c, None),),
    "biogeochemistry": (lambda c: cbgc.biogeochemistry({}, c, None),),
    "prep_radiation": (lambda c: crad.prep_radiation({}, c, None),),
    "radiation": (lambda c: crad.radiation({}, c, None),),
    "init_shortwave": (lambda c: crad.init_shortwave({}, c, None),),
    "ocean_mixed_layer": (lambda c: oml.ocean_mixed_layer({}, c, 1),),
    "coupling_prep": (lambda c: cprep.coupling_prep(pools={}, n_cells_solve=1, dt=1.0, configs=c),),
    "predynamics": (lambda c: cstep.predynamics({}, c, None, ""),),
    "dynamics": (lambda c: cstep.dynamics({}, c, None),),
    "postdynamics": (lambda c: cstep.postdynamics({}, c, None, ""),),
    "column_step": (lambda c: cstep.column_step({}, c, None, ""), lambda c: cstep.run({}, c, None, 1)),
    "seaice_step_without_column": (lambda c: ts.initialize(pools={}, configs=c),
                                   lambda c: ts.advance(pools={}, configs=c, clock=None, n_steps=1)),
}
_UNRUN_CASES = [(stage, i, name) for stage, entries in ENTRIES.items() for i in range(len(entries))
                for name in sorted(set(cv.CORRECTIONS) - cv.CORRECTIONS_BY_STAGE[stage])]


def test_every_correction_belongs_to_a_stage_and_the_steps_run_them_all():
    assert set(cv.CORRECTIONS_BY_STAGE) == set(ENTRIES) | {"seaice_step"}
    for stage, names in cv.CORRECTIONS_BY_STAGE.items():
        assert names <= set(cv.CORRECTIONS), stage
    parts = set().union(*(cv.CORRECTIONS_BY_STAGE[s] for s in ENTRIES if s not in ("column_step", "predynamics",
                                                                                 "dynamics", "postdynamics")))
    # every correction but the step's own two belongs to a stage the oracle runs on its own
    assert set(cv.CORRECTIONS) - parts == {"bgc_inactive_diagnostics", "subcycle_snow_ice_tracers"}
    whole = cv.CORRECTIONS_BY_STAGE["predynamics"] | cv.CORRECTIONS_BY_STAGE["dynamics"] | \
        cv.CORRECTIONS_BY_STAGE["postdynamics"] | {"bgc_inactive_diagnostics"}
    assert whole == cv.CORRECTIONS_BY_STAGE["column_step"] == cv.CORRECTIONS_BY_STAGE["seaice_step"] == \
        set(cv.CORRECTIONS)
    assert cv.CORRECTIONS_BY_STAGE["seaice_step_without_column"] == frozenset()


@pytest.mark.parametrize("stage, entry, name", _UNRUN_CASES)
def test_a_correction_named_to_a_stage_that_does_not_run_it_is_refused(stage, entry, name):
    with pytest.raises(ConfigurationRefusal, match=UNRUN) as refusal:
        ENTRIES[stage][entry]({KEY: (name,)})
    assert refusal.value.knob == KEY and name in str(refusal.value) and stage in str(refusal.value)


@pytest.mark.parametrize("stage", sorted(cv.CORRECTIONS_BY_STAGE))
def test_the_corrections_a_stage_runs_pass_its_check(stage):
    runs = tuple(sorted(cv.CORRECTIONS_BY_STAGE[stage]))
    cv.refuse_unrun({KEY: runs}, stage)
    cv.refuse_unrun({KEY: ()}, stage)
    for name in sorted(set(cv.CORRECTIONS) - set(runs)):
        with pytest.raises(ConfigurationRefusal, match=UNRUN):
            cv.refuse_unrun({KEY: (*runs, name)}, stage)


@pytest.mark.parametrize("configs", [{"woof_quirk_corrections": "all"}, {"config_physics_mode": "correct"},
                                     {"woof_quirk_corrections": "all", KEY: ()},
                                     {"woof_quirk_corrections": "none"}, {"config_physics_mode": "exact"}])
@pytest.mark.parametrize("stage", sorted(cv.CORRECTIONS_BY_STAGE))
def test_the_umbrella_s_corrections_are_not_named_so_never_refused(stage, configs):
    cv.refuse_unrun(configs, stage)


def test_under_none_a_named_correction_is_still_checked():
    with pytest.raises(ConfigurationRefusal, match=UNRUN):
        cv.refuse_unrun({"woof_quirk_corrections": "none", KEY: ("total_chlorophyll",)}, "radiation")
    cv.refuse_unrun({"woof_quirk_corrections": "none", KEY: ("total_chlorophyll",)}, "biogeochemistry")


def test_a_stage_run_inside_another_is_not_checked_again():
    ran = []

    @cv.runs_stage("radiation")
    def shortwave(pools, configs):
        ran.append(configs[KEY])

    configs = {KEY: ("total_chlorophyll",)}
    with pytest.raises(ConfigurationRefusal, match="the radiation stage"):
        shortwave({}, configs)
    with cv.stage_context(configs, "column_step"):
        shortwave({}, configs)
    assert ran == [("total_chlorophyll",)]
    # the context is gone after it: the stage on its own is checked again
    with pytest.raises(ConfigurationRefusal, match="the radiation stage"):
        shortwave({}, configs)
    # a step that does not run the name refuses it on entry
    with pytest.raises(ConfigurationRefusal, match="the seaice_step_without_column stage"):
        with cv.stage_context(configs, "seaice_step_without_column"):
            pass


def test_the_hybrid_driver_checks_the_whole_step_once():
    """HybridSeaIce runs the coupling preparation and the flux
    re-initialisation outside the time step: they are parts of its step, so
    a correction the step runs is not refused there, and one named without
    the column package is."""
    calls = []

    @cv.runs_stage("coupling_prep")
    def prep(*, configs):
        calls.append("prep")

    class Driver:
        def __init__(self, configs):
            self.configs = configs

        @hybrid_seaice._in_seaice_step
        def window(self):
            prep(configs=self.configs)

    on = {KEY: ("total_chlorophyll",), "config_use_column_package": True}
    Driver(on).window()
    assert calls == ["prep"]
    with pytest.raises(ConfigurationRefusal, match="seaice_step_without_column"):
        Driver({**on, "config_use_column_package": False}).window()
    for method in (hybrid_seaice.HybridSeaIce.__init__, hybrid_seaice.HybridSeaIce.run_window):
        assert method.__wrapped__


def test_basis_corrections_without_the_basis_set_up_are_refused():
    configs = {"config_use_velocity_solver": True, "config_stress_divergence_scheme": "variational"}
    with pytest.raises(ConfigurationRefusal, match="basis_corrections"):
        ts.initialize(pools={}, configs=configs, basis="input", basis_corrections=("planar_metric_terms",))
    with pytest.raises(ConfigurationRefusal, match="basis_corrections"):
        ts.initialize(pools={}, configs={**configs, "config_use_velocity_solver": False},
                      basis_corrections=("planar_metric_terms",))
