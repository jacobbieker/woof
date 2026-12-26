"""km_opt=5 (SMS-3DTKE) reaches the column route: door order, host admission, suite configs.

Each test is one of the three refusals a real ``woof hex forecast --physics km_opt=5 --pbl off``
hit before its first step (aero, x1.2562, 2026-12-24).
"""
from __future__ import annotations

from dataclasses import fields, replace

import pytest

from woof.hex import arwen_les
from woof.hex.config_v841 import V841MpasColumnPhysicsConfig
from woof.hex.cuda_suite_physics_v841 import _suite_config_class
from woof.hex.errors import ConfigurationRefusal
from woof.hex.mixing_v842_les import LesDissipationV842

SMS = dict(config_les_model="sms_3dtke", config_pbl_scheme="off", config_les_surface="varying",
           config_mix_scalars=True, config_convection_scheme="off", config_cudt_seconds=None)


def _column_config(**values):
    return replace(V841MpasColumnPhysicsConfig(), **values)


def test_host_admission_describes_the_sms_launcher():
    arwen_les.validate(_column_config(**SMS))


def test_host_admission_still_refuses_sms_against_a_plain_launcher():
    with pytest.raises(ConfigurationRefusal, match="does not run SMS-3DTKE"):
        _column_config(**SMS).validate(les_dissipation=LesDissipationV842())


def test_host_admission_of_other_closures_is_unchanged():
    arwen_les.validate(_column_config())
    arwen_les.validate(_column_config(**{**SMS, "config_les_model": "3d_smagorinsky"}))


def test_a_column_suite_config_takes_the_les_launcher():
    base = _column_config(**SMS)
    cls = _suite_config_class(V841MpasColumnPhysicsConfig, "km5-test", {})
    values = {item.name: getattr(base, item.name) for item in fields(V841MpasColumnPhysicsConfig)}
    suite = cls(**values, config_physics_suite_profile="km5-test")
    arwen_les.validate(suite)
    default = V841MpasColumnPhysicsConfig()
    plain = cls(**{item.name: getattr(default, item.name) for item in fields(V841MpasColumnPhysicsConfig)},
                config_physics_suite_profile="km5-test")
    plain.validate()


def test_the_mpas_suite_route_refuses_les_and_pbl_flags_it_never_reads():
    from types import SimpleNamespace

    from woof.hex.forecast_door import suite_route_les_pbl_refusal

    assert suite_route_les_pbl_refusal(SimpleNamespace(les_model="off", pbl="ysu")) is None
    assert suite_route_les_pbl_refusal(SimpleNamespace()) is None
    both = suite_route_les_pbl_refusal(SimpleNamespace(les_model="sms_3dtke", pbl="off"))
    assert "--les-model sms_3dtke and --pbl off act" in both and "--physics-namelist" in both
    assert "--pbl off acts" in suite_route_les_pbl_refusal(SimpleNamespace(les_model="off", pbl="off"))
