"""The new scheme leaves inactive configuration and checkpoint bytes intact."""
from dataclasses import asdict, replace
from woof.config import RunConfig, drop_inert_g3_fields
from woof.experiment import _public_config_value
from woof.io.restart import configuration_echo
from conftest import requires_gpu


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


def _gf_diag(minutes):
    return RunConfig(nx=16, ny=16, nz=30, dx=12000., dy=12000., ztop=16000., dt=60., run_seconds=0.,
                     cu_physics=3, cu_diag=1, convtrans_avglen_m=minutes)


def test_gf_diagnostic_window_binds_the_identity():
    """GF with cu_diag=1 runs convtrans_prep, so the window changes its words."""
    for document in (configuration_echo, _public_config_value):
        a, b = document(_gf_diag(30.)), document(_gf_diag(60.))
        assert a["cu_diag"] == 1 and a["convtrans_avglen_m"] == 30.
        assert a != b


def test_gf_without_diagnostics_keeps_its_identity():
    cfg = replace(_gf_diag(30.), cu_diag=0)
    for document in (configuration_echo, _public_config_value):
        assert not {"cu_diag", "convtrans_avglen_m"} & set(document(cfg))


@requires_gpu
def test_the_diagnostic_window_changes_the_averaged_words():
    import cupy as cp
    from woof.core.g3 import run_g3_diag
    words = []
    for minutes in (2., 30.):
        diag = {}
        for step in range(5):
            grid = cp.full((3, 2, 2), 1e-4 * (step + 1), dtype=cp.float32)
            column = cp.zeros((2, 2), dtype=cp.float32)
            run_g3_diag(diag, cloud=grid, ice=grid, rain=column, temperature=cp.full_like(grid, 280.),
                        pressure=cp.full_like(grid, 8e4), qv=grid, qc=grid, qi=grid, fqi=1,
                        dt=60., curr_secs=60. * step, avg_minutes=minutes)
        words.append(cp.asnumpy(diag["gd_cloud_a"]))
    assert not (words[0] == words[1]).all()
