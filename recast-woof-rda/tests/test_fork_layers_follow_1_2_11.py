"""Fork-only observation paths carry the corrections upstream 1.2.11 made to its own."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

T0 = dt.datetime(2026, 12, 10, 12, tzinfo=dt.timezone.utc)


def _surface_file(path: Path, q: float) -> Path:
    np.savez(path, split_withheld=np.zeros(1, "i1"), epoch=np.full(1, T0.timestamp()), lat=np.full(1, 40.0),
             lon=np.full(1, 10.0), T2m_k=np.full(1, 300.0), qv2m=np.full(1, q), u10=np.ones(1), v10=np.ones(1),
             station=np.array([path.stem]))
    return path


def test_the_fork_builders_vapour_enters_as_a_mixing_ratio(tmp_path):
    from woof_rda.engines.fourdvar import runner

    files = [_surface_file(tmp_path / f"surface_dense_{n}.npz", 0.02) for n in ("wis2_x", "prepbufr_x", "madis_x")]
    got = runner._merge_point_files(files, runner.SURFACE_DENSE_KEYS, fix=runner._dense_surface_vapour)
    np.testing.assert_allclose(got["qv2m"], [0.02 / 0.98, 0.02 / 0.98, 0.02])


def test_no_station_outside_the_lower_48_is_said_in_the_receipt(tmp_path):
    from woof_rda.obs import build_cycle_obs as b

    info = b.build_surface_obs(None, tmp_path, T0, 15, 45.0, 47.0, 5.0, 8.0, source="none")
    assert info["n_train_obs"] == 0 and "radar only" in info["note"]


def test_the_occultation_height_and_vapour_share(tmp_path, monkeypatch):
    """The report is read at its geopotential height, and with the background as the model state N aloft is the whole N."""
    cp = pytest.importorskip("cupy")
    from woof_rda.engines.fourdvar import gnss_ro_gpu as G
    from woof_rda.engines.global_4dvar.global_obs_ops import geopotential_height, gpsro_refractivity_fwd

    np.savez(tmp_path / "ro_x.npz", lat=np.zeros(1), lon=np.zeros(1), z_msl=np.full(1, 8900.0),
             refractivity_n=np.full(1, 110.0), epoch=np.full(1, T0.timestamp()), profile=np.array(["a"]))
    asked = []

    def interp(geom, tree, lat, lon, z):
        asked.append(np.asarray(z))
        return SimpleNamespace(nObs=len(z), nVert=geom.nVert, c0=SimpleNamespace(get=lambda: np.zeros(len(z), int))), np.ones(len(z), bool)

    monkeypatch.setattr(G, "build_obs_interp3d", interp)
    z = np.linspace(100.0, 20000.0, 40)[None]
    bg = {"p": 1.0e5 * np.exp(-z / 7500.0), "T": 300.0 - 0.006 * z, "qv": 0.015 * np.exp(-z / 2500.0)}
    ro = G.load_gnss_ro(tmp_path / "ro_x.npz", SimpleNamespace(z_mid_np=z, nVert=40), None, T0.timestamp() - 1,
                        T0.timestamp() + 1, background=bg)
    assert asked[0][0] == pytest.approx(float(geopotential_height(8900.0, 0.0))) and asked[0][0] < 8890.0
    masked = gpsro_refractivity_fwd(bg["p"], bg["T"], bg["qv"], wet_weight=cp.asnumpy(ro.wet_cnz), mixing_ratio=True)[0]
    whole = gpsro_refractivity_fwd(bg["p"], bg["T"], bg["qv"], mixing_ratio=True)[0]
    np.testing.assert_allclose(masked + cp.asnumpy(ro.wet_fixed_cnz), whole, rtol=1e-6)
    assert (whole - masked)[0, 18] > 0.5


def test_the_cumulus_rates_of_the_transport_step_do_not_stop_the_adjoint():
    """THE BREAKAGE THIS PREVENTS: the transport step launches two kernels for the cumulus schemes, which the 4D-Var's
    physics does not run, and every regional 4D-Var stopped at its first adjoint step (Unhandled kernels)."""
    M = pytest.importorskip("woof_rda.engines.fourdvar.compiled_hrrrv5_model")
    from woof.hex.moisture_forcing_v841 import RATE_KERNELS

    model = object.__new__(M.RegionalCompiledHrrrv5Model)
    model.metrics = {"wengert_hits": 0, "host_snap_spills": 0, "hbm_snap_hits": 0, "unhandled_kernels": []}
    model._record_engine_stats(SimpleNamespace(unhandled_kernels=sorted(RATE_KERNELS)))
    assert model.metrics["unhandled_kernels"] == []
    with pytest.raises(RuntimeError, match="some_kernel_f32"):
        model._record_engine_stats(SimpleNamespace(unhandled_kernels=[*RATE_KERNELS, "some_kernel_f32"]))
