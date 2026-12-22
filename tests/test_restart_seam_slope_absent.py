"""Resuming a checkpoint that does not record diff_metrics_seam_slope."""
import pytest

from woof.config import RunConfig
from woof.io import restart

KEY = "diff_metrics_seam_slope"


def _cfg(seam, **kw):
    base = dict(nx=16, ny=16, nz=30, dx=1000., dy=1000., ztop=16000., dt=6., run_seconds=60.,
                km_opt=4, diff_opt=2, bl_pbl_physics=1, sf_sfclay_physics=1)
    return RunConfig(**{**base, **kw, KEY: seam})


def _old_echo(cfg):
    echo = dict(restart.configuration_echo(cfg))
    echo.pop(KEY, None)
    return echo


@pytest.fixture
def warned(monkeypatch):
    lines = []
    monkeypatch.setattr("woof.explain.warn", lambda line, **kw: lines.append(line))
    return lines


def test_seam_on_is_refused_with_its_own_notice(warned):
    cfg = _cfg(True)
    with pytest.raises(restart.RestartMismatchError) as refusal:
        restart._require_config_match(_old_echo(cfg), cfg, "old.npz", producer_version="1.1.7")
    assert restart.SEAM_SLOPE_ABSENT_REFUSAL in str(refusal.value)
    assert restart.CORRECT_MODE_RESTART_BREAK_NOTICE not in str(refusal.value)


@pytest.mark.parametrize("version", ["1.1.7", "1.1.6"])
def test_seam_off_is_accepted_with_one_warning(warned, version):
    cfg = _cfg(False)
    restart._require_config_match(_old_echo(cfg), cfg, "old.npz", producer_version=version)
    assert [restart.SEAM_SLOPE_ABSENT_WARNING in line for line in warned] == [True]


@pytest.mark.parametrize("version,cfg", [
    ("1.2.10", _cfg(False)),
    ("1.1.7", _cfg(False, open_x=True, open_y=True)),
    ("1.1.7", _cfg(False, km_opt=1, diff_opt=0, bl_pbl_physics=0, sf_sfclay_physics=0)),
])
def test_no_warning_when_it_cannot_matter(warned, version, cfg):
    restart._require_config_match(_old_echo(cfg), cfg, "old.npz", producer_version=version)
    assert not warned
