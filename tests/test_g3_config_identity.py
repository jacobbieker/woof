"""The new scheme leaves inactive configuration and checkpoint bytes intact."""
from dataclasses import asdict, replace
from woof.config import RunConfig, drop_inert_g3_fields
from woof.experiment import _public_config_value
from woof.io.restart import configuration_echo


def test_inactive_g3_fields_are_absent_from_public_and_checkpoint_documents():
    cfg = RunConfig(nx=16, ny=16, nz=30, dx=12000., dy=12000., ztop=16000., dt=60., run_seconds=0.)
    assert "cugd_avedx" not in _public_config_value(cfg)
    assert "cugd_avedx" not in configuration_echo(cfg)
    value = asdict(cfg)
    from woof.config import G3_RUN_DEFAULTS
    for key in G3_RUN_DEFAULTS: value.pop(key)
    current = asdict(cfg)
    drop_inert_g3_fields(current)
    assert current == value


def test_g3_fields_bind_the_selected_scheme():
    cfg = RunConfig(nx=16, ny=16, nz=30, dx=12000., dy=12000., ztop=16000., dt=60., run_seconds=0., cu_physics=5)
    assert configuration_echo(cfg)["cugd_avedx"] == 1
    assert _public_config_value(replace(cfg, cugd_avedx=3))["cugd_avedx"] == 3


def _gf(**kw):
    return RunConfig(nx=16, ny=16, nz=30, dx=12000., dy=12000., ztop=16000., dt=60., run_seconds=0.,
                     cu_physics=3, **kw)


def test_gf_diagnostics_without_feedback_bind_their_settings():
    for document in (configuration_echo, _public_config_value):
        a, b = document(_gf(cu_diag=1)), document(_gf(cu_diag=1, convtrans_avglen_m=60.))
        assert a["cu_diag"] == 1 and a != b


def test_gf_default_and_feedback_identities_are_unchanged():
    for document in (configuration_echo, _public_config_value):
        assert not {"cu_diag", "convtrans_avglen_m"} & set(document(_gf()))
        fed = document(_gf(cu_diag=1, cu_rad_feedback=True))
        assert "cu_diag" not in fed and fed["convtrans_avglen_m"] == 30.
