"""Convective cell growth diagnostic (woof.verify.cell_growth): synthetic fields only."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from woof.verify import cell_growth as cg
from woof.verify import cell_growth_cli as cli
from woof.verify import cell_growth_io as cio

DX = 1000.0
NZ = 30


def _column(rh_mid=50.0, t0=300.0, rh_low=85.0):
    """A conditionally unstable sounding: 6.5 K/km to 12 km then isothermal; RH rh_low below 2 km, rh_mid above."""
    z = np.linspace(50.0, 16000.0, NZ)
    t = np.where(z < 12000.0, t0 - 0.0065 * z, t0 - 0.0065 * 12000.0)
    p = np.empty(NZ)
    p[0] = 100000.0 * math.exp(-9.81 * z[0] / (287.04 * t[0]))
    for k in range(1, NZ):
        tm = 0.5 * (t[k] + t[k - 1])
        p[k] = p[k - 1] * math.exp(-9.81 * (z[k] - z[k - 1]) / (287.04 * tm))
    rh = np.where(z < 2000.0, rh_low, rh_mid)
    from woof.setup_targets import _saturation_mixing_ratio
    qv = rh / 100.0 * _saturation_mixing_ratio(t, p)
    return p, t, qv, z


def _state(ny, nx, rh_tiles, tile, shear_tiles=None):
    """Model state whose mid-level RH (and 0-6 km shear, m/s) is constant over each tile x tile block."""
    p, t, qv, z = _column()
    shape = (NZ, ny, nx)
    P, T, Z = (np.broadcast_to(a[:, None, None], shape).copy() for a in (p, t, z))
    Q = np.empty(shape)
    for i in range(ny // tile):
        for j in range(nx // tile):
            q = _column(rh_mid=rh_tiles[i][j])[2]
            Q[:, i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] = q[:, None, None]
    if shear_tiles is None:
        return cg.ModelColumns(p=P, t=T, qv=Q, z=Z)
    U = np.empty(shape)
    for i in range(ny // tile):
        for j in range(nx // tile):
            U[:, i * tile:(i + 1) * tile, j * tile:(j + 1) * tile] = (shear_tiles[i][j] * (z - z[0]) / 6000.0)[:, None, None]
    return cg.ModelColumns(p=P, t=T, qv=Q, z=Z, u=U, v=np.zeros(shape))


def _disc(ny, nx, ci, cj, radius):
    ii, jj = np.mgrid[0:ny, 0:nx]
    return (ii - ci) ** 2 + (jj - cj) ** 2 <= radius ** 2


# --------------------------------------------------------------------------- column pieces
def test_echo_top_interpolates_the_crossing_and_is_nan_without_echo():
    z = np.array([0.0, 1000.0, 2000.0, 3000.0])[:, None]
    dbz = np.array([30.0, 20.0, 12.0, 4.0])[:, None]
    assert cg.echo_top_height(dbz, z, 10.0)[0] == pytest.approx(2000.0 + 2.0 / 8.0 * 1000.0)
    assert cg.echo_top_height(np.full((4, 1), 40.0), z, 10.0)[0] == 3000.0
    assert math.isnan(cg.echo_top_height(np.full((4, 1), 0.0), z, 10.0)[0])


def test_connectivity_and_min_pixels():
    zc = np.zeros((6, 6))
    zc[1, 1] = zc[2, 2] = 40.0
    zc[4, 4] = 40.0
    four = cg.label_cells(zc, cg.CellGrowthConfig(connectivity=4, min_pixels=1))[1]
    eight = cg.label_cells(zc, cg.CellGrowthConfig(connectivity=8, min_pixels=1))[1]
    assert (four, eight) == (3, 2)
    assert cg.label_cells(zc, cg.CellGrowthConfig(connectivity=8, min_pixels=2))[1] == 1


def test_rain_rate_conversion_is_marshall_palmer():
    assert cg.rain_rate_to_dbz([1.0])[0] == pytest.approx(10 * math.log10(200.0))
    out = cg.rain_rate_to_dbz([0.0, np.nan, -3.0])
    assert np.isneginf(out[0]) and np.isnan(out[1]) and np.isnan(out[2])


def test_mu_parcel_cape_and_lcl():
    p, t, qv, z = _column()
    moist = cg.mu_parcel(p, t, qv, z)
    assert moist["start"] == 0 and moist["cape"] > 500.0
    assert 0.0 < moist["z_lcl"] - z[0] < 1500.0
    dry = cg.mu_parcel(p, t, qv * 0.2, z)
    assert dry["cape"] < moist["cape"]
    stable = cg.mu_parcel(p, np.full(NZ, 250.0) + 0.01 * z, qv * 0.1, z)
    assert stable["cape"] == 0.0


def test_environment_reads_only_the_clear_annulus():
    ny = nx = 60
    cfg = cg.CellGrowthConfig(annulus_inner_km=5.0, annulus_outer_km=12.0, predictors=("width_km", "rh_mid"))
    state = _state(ny, nx, [[40.0]], 60)
    p, t, qv70, z = _column(rh_mid=70.0)
    zc = np.zeros((ny, nx))
    cell = _disc(ny, nx, 30, 30, 3)
    zc[cell] = 45.0
    r = np.hypot(*(np.mgrid[0:ny, 0:nx] - 30.0))
    far = r > 25.0
    state.qv[:, far] = qv70[:, None]                       # outside the annulus: wetter, must not count
    zc[30, 45] = zc[30, 46] = 45.0                          # another cell inside the annulus, excluded
    state.qv[:, 30, 45:47] = 0.0
    _, cells = cg.frame_cells(zc, DX, DX, cfg, model=state)
    main = [c for c in cells if c["pixels"] == int(cell.sum())][0]
    rh40 = float(np.interp(5000.0, z, cg.relative_humidity(p, t, _column(rh_mid=40.0)[2])))
    assert main["rh_mid"] == pytest.approx(rh40, rel=1e-9)
    assert main["env_points"] > cfg.min_env_points


def test_cloud_base_updraft_width_counts_points_at_the_lcl():
    ny = nx = 40
    cfg = cg.CellGrowthConfig()
    state = _state(ny, nx, [[50.0]], 40)
    zc = np.zeros((ny, nx))
    cell = _disc(ny, nx, 20, 20, 6)
    zc[cell] = 45.0
    up = _disc(ny, nx, 20, 20, 3)
    state.w = np.where(up[None], 3.0, 0.2) * np.ones((NZ, 1, 1))
    state.qcond = np.zeros((NZ, ny, nx))
    state.qcond[5:20][:, cell] = 1e-3
    _, (c,) = cg.frame_cells(zc, DX, DX, cfg, model=state)
    assert c["updraft_width_km"] == pytest.approx(2.0 * math.sqrt(int(up.sum()) * DX * DX / math.pi) / 1e3)
    assert c["w_cb_max"] == pytest.approx(3.0)
    assert c["cloud_top_m"] == pytest.approx(state.z[19, 0, 0])
    assert c["cloud_depth_m"] == pytest.approx(state.z[19, 0, 0] - c["z_lcl"])
    assert c["width_km"] == pytest.approx(2.0 * math.sqrt(int(cell.sum()) * DX * DX / math.pi) / 1e3)


# --------------------------------------------------------------------------- tracking
def _series(masks):
    cfg = cg.CellGrowthConfig(min_pixels=1)
    labels, cells = [], []
    for m in masks:
        lab, cs = cg.frame_cells(np.where(m, 45.0, 0.0), DX, DX, cfg)
        labels.append(lab)
        cells.append(cs)
    return cg.track(labels, cells, DX, DX, 600.0, cfg), cells


def test_moving_cell_is_one_complete_track():
    ny = nx = 50
    masks = [np.zeros((ny, nx), bool)] + [_disc(ny, nx, 25, 10 + 3 * k, 4) for k in range(4)] + [np.zeros((ny, nx), bool)]
    tracks, _ = _series(masks)
    assert len(tracks) == 1 and len(tracks[0]["members"]) == 4 and tracks[0]["complete"]


def test_missing_frame_and_missing_data_make_tracks_incomplete():
    ny = nx = 40
    zc = [np.zeros((ny, nx)) for _ in range(5)]
    for k in (1, 2):
        zc[k][_disc(ny, nx, 20, 20, 4)] = 45.0
    zc[3][:] = np.nan                                      # no scan
    out = cg.diagnose(cg.Frames(zc=zc, dx=DX, dy=DX, dt_s=600.0))
    assert len(out["tracks"]) == 1 and not out["tracks"][0]["complete"]
    zc[3][:] = 0.0
    assert cg.diagnose(cg.Frames(zc=zc, dx=DX, dy=DX, dt_s=600.0))["tracks"][0]["complete"]
    zc[2][20, 25] = np.nan                                  # touches a no-data pixel
    assert not cg.diagnose(cg.Frames(zc=zc, dx=DX, dy=DX, dt_s=600.0))["tracks"][0]["complete"]


def test_jump_without_overlap_links_within_reach_only():
    ny, nx = 30, 200
    empty = np.zeros((ny, nx), bool)
    near = [empty, _disc(ny, nx, 15, 20, 2), _disc(ny, nx, 15, 30, 2), empty]   # 10 km in 600 s < 15 km reach
    far = [empty, _disc(ny, nx, 15, 20, 2), _disc(ny, nx, 15, 60, 2), empty]    # 40 km: a new cell
    assert len(_series(near)[0]) == 1
    assert len(_series(far)[0]) == 2


def test_split_and_merge_are_flagged_incomplete():
    ny = nx = 40
    empty = np.zeros((ny, nx), bool)
    whole = _disc(ny, nx, 20, 20, 6)
    halves = (_disc(ny, nx, 20, 15, 3) | _disc(ny, nx, 20, 25, 2)) & whole
    tracks, _ = _series([empty, whole, halves, empty])
    assert len(tracks) == 2 and sum(t["split"] for t in tracks) == 1
    assert [t["complete"] for t in tracks] == [not t["split"] for t in tracks]   # only the split-born track is out
    tracks, _ = _series([empty, halves, whole, empty])
    assert sum(t["merged"] for t in tracks) == 1
    assert [t["complete"] for t in tracks] == [not t["merged"] for t in tracks]  # only the absorbed track is out


# --------------------------------------------------------------------------- regression and scores
def test_mlr_recovers_coefficients_and_lmg_sums_to_r2():
    rng = np.random.default_rng(3)
    rows = [{"w": rng.uniform(2, 20), "h": rng.uniform(20, 90), "c": rng.uniform(10, 60)} for _ in range(200)]
    for r in rows:
        r["d"] = 2.0 + 0.4 * r["w"] + 0.05 * r["h"] + 0.02 * r["c"] + rng.normal(0, 0.1)
    fit = cg.fit_mlr(rows, "d", ("w", "h", "c"))
    assert fit["coef"]["w"]["b"] == pytest.approx(0.4, abs=0.01)
    assert fit["coef"]["h"]["b"] == pytest.approx(0.05, abs=0.003)
    assert fit["coef"]["w"]["p"] < 1e-10
    assert sum(fit["lmg"].values()) == pytest.approx(fit["r2"], abs=1e-12)
    assert "refused" in cg.fit_mlr(rows[:4], "d", ("w", "h", "c"))


def test_score_compares_slopes():
    def fits(bw, bh):
        f = {"n": 50, "coef": {"width_km": {"b": bw, "se": 0.1}, "rh_mid": {"b": bh, "se": 0.01}}}
        return {"width": "width_km", "all": f, "narrow": f}
    s = cg.score(fits(0.5, 0.02), fits(0.3, 0.06))
    assert s["width_depth_slope"]["diff"] == pytest.approx(0.2)
    assert s["width_depth_slope"]["z"] == pytest.approx(0.2 / math.hypot(0.1, 0.1))
    assert s["narrow_rh_sensitivity"]["ratio"] == pytest.approx(1.0 / 3.0)
    refused = cg.score(fits(0.5, 0.02), {"width": "width_km", "all": {"n": 2, "refused": "few"}, "narrow": {"n": 2, "refused": "few"}})
    assert refused["width_depth_slope"] == {"refused": "few"}


def _synthetic_run(slope_w, slope_rh, rng):
    """4x4 lattice of stationary cells living frames 1-3 of 5; echo top a linear function of measured width and the
    tile's mid-level RH."""
    tile, n = 60, 4
    ny = nx = tile * n
    rh = rng.uniform(20.0, 90.0, (n, n))
    state = _state(ny, nx, rh, tile, rng.uniform(0.0, 25.0, (n, n)))
    p, t, _, z = _column()
    zc = [np.zeros((ny, nx)) for _ in range(5)]
    eth = [np.full((ny, nx), np.nan) for _ in range(5)]
    for i in range(n):
        for j in range(n):
            radius = rng.uniform(1.5, 8.0)
            m = _disc(ny, nx, i * tile + 30, j * tile + 30, radius)
            width = 2.0 * math.sqrt(int(m.sum()) * DX * DX / math.pi) / 1e3
            rh5 = float(np.interp(5000.0, z, cg.relative_humidity(p, t, _column(rh_mid=rh[i, j])[2])))
            top = 2000.0 + 1000.0 * (slope_w * width + slope_rh * rh5)
            for k in (1, 2, 3):
                zc[k][m] = 45.0
                eth[k][m] = top - 300.0 * abs(k - 2)
    return cg.Frames(zc=zc, dx=DX, dy=DX, dt_s=600.0, eth=eth, model=[state] * 5), zc, eth


def test_diagnose_end_to_end_recovers_the_width_slope():
    rng = np.random.default_rng(7)
    frames, _, _ = _synthetic_run(0.3, 0.04, rng)
    out = cg.diagnose(frames, cg.CellGrowthConfig(narrow_km=30.0, wide_km=30.0))
    assert out["fits"]["complete_tracks"] == 16
    fit = out["fits"]["all"]
    assert fit["coef"]["width_km"]["b"] == pytest.approx(0.3, abs=1e-6)
    assert fit["coef"]["rh_mid"]["b"] == pytest.approx(0.04, abs=1e-6)
    assert abs(fit["coef"]["bwd06"]["b"]) < 1e-6 and fit["r2"] == pytest.approx(1.0)
    json.dumps(cli._clean(out))


def test_score_cli_against_radar_npz(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    model, _, _ = _synthetic_run(0.3, 0.04, rng)
    rng = np.random.default_rng(11)
    _, rzc, reth = _synthetic_run(0.2, 0.08, rng)
    model.meta = {"source": "synthetic"}
    monkeypatch.setattr(cio, "read_wrf", lambda paths, echo_top_dbz=10.0: (model, [None] * 5, None, None))
    np.savez(tmp_path / "radar.npz", zc=np.stack(rzc), eth=np.stack(reth))
    out = tmp_path / "score.json"
    argv = ["score", "w1", "w2", "--radar-npz", str(tmp_path / "radar.npz"), "--out", str(out), "--narrow-km", "30",
            "--wide-km", "30"]
    assert cli.main(["cell-growth", *argv]) == 0
    assert cli.main(["cell-growth", *argv, "--depth", "cloud"]) == 2
    np.savez(tmp_path / "noeth.npz", zc=np.stack(rzc))
    assert cli.main(["cell-growth", *argv, "--radar-eth", str(tmp_path / "noeth.npz")]) == 2
    doc = json.loads(out.read_text())
    s = doc["score"]["width_depth_slope"]
    assert s["model"] == pytest.approx(0.3, abs=1e-6) and s["radar"] == pytest.approx(0.2, abs=1e-6)
    assert doc["score"]["narrow_rh_sensitivity"]["radar"] == pytest.approx(0.08, abs=1e-6)


def test_regrid_averages_in_linear_z():
    lat_dst, lon_dst = np.meshgrid([10.0, 10.1], [20.0], indexing="ij")
    lat_src = np.array([10.0, 10.001, 10.1, 30.0])
    lon_src = np.array([20.0, 20.0, 20.0, 20.0])
    dbz = np.array([10.0, 20.0, -np.inf, 50.0])
    out = cio.regrid_mean_z(dbz, lat_src, lon_src, lat_dst, lon_dst, max_km=5.0)
    assert out[0, 0] == pytest.approx(10 * math.log10((10.0 + 100.0) / 2))
    assert np.isneginf(out[1, 0])


def test_cli_is_registered_on_woof():
    from woof.cli import build_parser
    args = build_parser().parse_args(["cell-growth", "model", "w", "--out", "o.json"])
    assert args.cell_growth_command == "model" and args.width == "updraft"
