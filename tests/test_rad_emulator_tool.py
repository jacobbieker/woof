"""tools/rad_emulator.py: a radiation call tap trains a substitute artefact the seam loads.

A synthetic hex-route call tap (woof.nn.substitute.RadiationCallTap) feeds a two-epoch NumPy training;
the artefact must load as a substitute stand-in (shortwave per unit incident flux) and score against
the tool's fixed gates.  Accuracy is not tested here: the gate numbers come from real taps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from woof.nn import launch, substitute

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rad_emulator as tool  # noqa: E402

NZ, N = 5, 40


def _tap(tmp_path, name, calls=6, seed=0):
    settings = launch.NNSettings(source=None, mode="tap", scheme="radiation", inputs=None, outputs=None, levels=None,
                                 tap=tmp_path / name, tap_every=1, tap_columns=30, tap_seed=seed,
                                 tap_target="call")
    seat = substitute.RadiationCallTap(settings, "hex")
    rng = np.random.default_rng(seed)
    for call in range(calls):
        p = np.linspace(1e5, 2e4, NZ, dtype=np.float32)[:, None] * (1 + 0.01 * rng.random((1, N), np.float32))
        t = (280 - np.arange(NZ, dtype=np.float32) * 10)[:, None] + rng.random((NZ, N), np.float32)
        fields = {"p3d": p, "t3d": t, "dz8w": np.full((NZ, N), 500.0, np.float32),
                  "qv3d": rng.random((NZ, N), np.float32) * 1e-2, "qc3d": rng.random((NZ, N), np.float32) * 1e-4,
                  "qi3d": np.zeros((NZ, N), np.float32), "qs3d": np.zeros((NZ, N), np.float32),
                  "cldfra3d": rng.random((NZ, N), np.float32)}
        surface = {"tsk": t[0] + 1, "albedo": rng.random(N, np.float32) * 0.5, "xland": np.ones(N, np.float32)}
        options = {"degrad": np.float32(np.pi / 180), "xtime": 60.0 * call, "radt": 30.0, "gmt": 6.0,
                   "declin": 0.1, "solcon": 1360.0}
        lat = np.full(N, 0.5, np.float32)
        lon = np.linspace(0, 2 * np.pi, N, endpoint=False).astype(np.float32)
        cos = seat._hex_coszen(np, lat, lon, options)
        inc = 1360.0 * np.maximum(cos, 0)
        sw = {"rthratensw": (inc * 1e-8)[None, :] * np.ones((NZ, 1), np.float32), "swdnb": inc * 0.7,
              "swupb": inc * 0.1, "swupt": inc * 0.3, "swdnt": inc}
        seat.hex_sw(fields=fields, surface=surface, lat_cell=lat, lon_cell=lon, options=options,
                    real=lambda: sw, time_seconds=60.0 * call)
        state = dict(fields, tsk=surface["tsk"], emiss=np.ones(N, np.float32), xland=surface["xland"])
        lw = {"rthratenlw": -1e-5 * np.ones((NZ, N), np.float32), "lwdnb": 300 + t[0] - 280, "lwupb": 5.67e-8 * t[0] ** 4,
              "lwupt": 240 + 0 * t[0], "lwdnt": np.zeros(N, np.float32)}
        seat.hex_lw(state=state, real=lambda: lw, time_seconds=60.0 * call)
    seat.close()
    return tmp_path / name


def test_train_score_and_load(tmp_path, capsys):
    a, b = _tap(tmp_path, "a", seed=1), _tap(tmp_path, "b", seed=2)
    for side in ("sw", "lw"):
        art = tmp_path / f"art-{side}"
        assert tool.main(["train", "--side", side, "--tap", str(a), "--artefact", str(art), "--hidden", "16,16",
                          "--epochs", "2", "--batch", "32", "--val-fraction", "0.2"]) == 0
        manifest = json.loads((art / "manifest.json").read_text())
        assert manifest["training"]["intended_mode"] == "substitute"
        names = [f["name"] for f in manifest["inputs"]]
        if side == "sw":
            assert manifest["training"]["sw_scale"] == "incident" and "solcon" not in names
        settings = launch.NNSettings(source=None, mode="substitute", scheme="radiation", inputs=None, outputs=None,
                                     levels=None, tap=None, tap_every=1, tap_columns=1, tap_seed=0, backend="numpy",
                                     model_sw=art if side == "sw" else None, model_lw=art if side == "lw" else None)
        emulator = substitute.ColumnEmulator(art, side, settings)
        assert emulator.levels == NZ and emulator.sw_scale == ("incident" if side == "sw" else None)
        report = tmp_path / f"score-{side}.json"
        assert tool.main(["score", "--side", side, "--tap", str(b), "--artefact", str(art),
                          "--json", str(report)]) == 0
        scored = json.loads(report.read_text())
        assert set(scored["gates"]) == set(tool.GATES[side]) | {"fallback_calls"}
        assert scored["regimes"]["all"]["columns"] > 0
        assert "closure" in scored["regimes"]["all"]
    capsys.readouterr()


def test_closure_of_a_consistent_column_is_zero():
    from woof.nn.manifest import FieldSpec
    inputs = [FieldSpec("p", "Pa", 2), FieldSpec("t", "K", 2), FieldSpec("dz", "m", 2), FieldSpec("qv", "kg kg-1", 2)]
    x = np.array([[9e4], [8e4], [280.0], [270.0], [500.0], [500.0], [0.0], [0.0]])
    p, t, dz = x[0:2], x[2:4], x[4:6]
    heating_t = np.array([[1e-5], [2e-5]])
    theta_rate = heating_t / (p / tool.P0) ** tool.KAPPA
    absorbed = float((tool.CP * p / (tool.RD * t) * dz * heating_t).sum())
    fluxes = {"swdnt": np.array([absorbed + 100.0]), "swupt": np.array([0.0]), "swdnb": np.array([100.0]),
              "swupb": np.array([0.0])}
    assert abs(tool.closure(x, inputs, theta_rate, fluxes, "sw")[0]) < 1e-9
    assert tool.closure(x, inputs, theta_rate, {}, "lw") is None   # no boundary fluxes recorded


def test_block_masks_keep_clear_sky_outputs_off_the_cloud_inputs():
    from woof.nn.manifest import FieldSpec
    inputs = [FieldSpec("p", "Pa", 4), FieldSpec("qc", "kg kg-1", 4), FieldSpec("cldfra", "1", 4),
              FieldSpec("tsk", "K", 1), FieldSpec("emiss", "1", 1)]
    outputs = [FieldSpec("rthratenlw", "K s-1", 4), FieldSpec("lwdnb", "W m-2", 1), FieldSpec("lwupb", "W m-2", 1),
               FieldSpec("lwdnbc", "W m-2", 1), FieldSpec("lwupt", "W m-2", 1)]
    masks, hidden = tool.block_masks(inputs, outputs, "all:6,clear:3,surface:2", depth=2, surface_layers=2)
    assert hidden == [11, 11] and [m.shape for m in masks] == [(11, 14), (11, 11), (8, 11)]
    first, last = masks[0], masks[-1]
    clear, surface = slice(6, 9), slice(9, 11)
    # The clear block sees p, tsk and emiss but no cloud input; the surface block the lowest two layers only.
    assert first[clear, 0:4].all() and first[clear, 12:14].all() and not first[clear, 4:12].any()
    assert first[surface][:, [0, 1, 4, 5, 8, 9, 12, 13]].all() and not first[surface][:, [2, 3, 6, 7, 10, 11]].any()
    # Hidden layers are block-diagonal; each output is made by its own block only.
    assert not masks[1][0:6, 6:11].any() and not masks[1][6:9, 9:11].any()
    assert last[6, clear].all() and not last[6, 0:6].any() and not last[6, surface].any()      # lwdnbc
    assert last[4, surface].all() and last[5, surface].all() and not last[4, 0:9].any()        # lwdnb, lwupb
    assert last[0:4, 0:6].all() and last[7, 0:6].all() and not last[7, 6:11].any()             # heating, lwupt


def test_stratified_sampling_over_represents_rare_strata():
    from woof.nn.manifest import FieldSpec
    inputs = [FieldSpec("cldfra", "1", 1), FieldSpec("tsk", "K", 1), FieldSpec("albedo", "1", 1),
              FieldSpec("coszen", "1", 1), FieldSpec("solcon", "W m-2", 1)]
    n = 10000
    x = np.zeros((5, n))
    x[2, : n // 50] = 0.8        # 2 % snow
    x[3], x[4] = 0.6, 1360.0
    rng = np.random.default_rng(0)
    plain = tool._sample(x, inputs, "sw", 1000, 0.0, rng)
    strat = tool._sample(x, inputs, "sw", 1000, 1.0, rng)
    assert len(set(plain)) == len(set(strat)) == 1000
    assert (x[2, plain] > 0.4).mean() < 0.06 and (x[2, strat] > 0.4).mean() > 0.15
    x[3, :100] = -0.2            # night columns never enter a shortwave sample
    assert (x[3, tool._sample(x, inputs, "sw", 9950, 0.5, rng)] > 0).all()


def test_block_training_writes_a_dense_artefact_that_honours_the_masks(tmp_path, capsys):
    a, b = _tap(tmp_path, "a", seed=1), _tap(tmp_path, "b", seed=2)
    art = tmp_path / "art-lw"
    assert tool.main(["train", "--side", "lw", "--tap", str(a), "--val-tap", str(b), "--artefact", str(art),
                      "--blocks", "all:8,clear:4,surface:4", "--depth", "2", "--surface-layers", "2", "--epochs", "2",
                      "--batch", "32", "--per-case", "120", "--stratify", "0.5", "--bias-penalty", "1",
                      "--low-layers", "1", "--low-weight", "2", "--surface-weight", "2"]) == 0
    from woof.nn.manifest import load_manifest, mlp_layers
    man = load_manifest(art)
    masks, _ = tool.block_masks(man.inputs, man.outputs, "all:8,clear:4,surface:4", 2, 2)
    for (w, _b), mask in zip(mlp_layers(man), masks):
        assert w.shape == mask.shape and not np.asarray(w)[mask == 0].any()
    assert man.training["validation_sources"] == ["b"]
    capsys.readouterr()


def test_score_applies_the_run_time_margin(tmp_path, capsys):
    a = _tap(tmp_path, "a", seed=1)
    art = tmp_path / "art-lw"
    assert tool.main(["train", "--side", "lw", "--tap", str(a), "--artefact", str(art), "--hidden", "8",
                      "--epochs", "1", "--batch", "32", "--widen", "0"]) == 0
    b = _tap(tmp_path, "b", seed=5)
    shares = []
    for margin in ("0", "1"):
        out = tmp_path / f"score-{margin}.json"
        assert tool.main(["score", "--side", "lw", "--tap", str(b), "--artefact", str(art), "--json", str(out),
                          "--margin", margin]) == 0
        report = json.loads(out.read_text())
        assert report["margin"] == float(margin)
        shares.append(report["columns_out_of_range"])
    assert shares[0] > 0 and shares[1] < shares[0]
    capsys.readouterr()


def test_merge_averages_the_members_in_one_dense_mlp(tmp_path, capsys):
    from woof.nn.manifest import load_manifest, mlp_layers
    arts = []
    for seed, tap in ((1, "a"), (2, "b")):
        t = _tap(tmp_path, tap, seed=seed)
        art = tmp_path / f"art-{tap}"
        assert tool.main(["train", "--side", "lw", "--tap", str(t), "--artefact", str(art), "--hidden", "8,6",
                          "--epochs", "1", "--batch", "32", "--seed", str(seed)]) == 0
        arts.append(art)
    out = tmp_path / "merged"
    assert tool.main(["merge", "--artefact", str(out), "--members", *map(str, arts)]) == 0
    data = tool.load([tmp_path / "a"], "lw")
    x, _y, _inputs, _mask = tool.prepare(data, "lw")

    def run(man):
        return tool.forward(mlp_layers(man), man.architecture["activation"], x, man.input_mean, man.input_std,
                            man.output_mean, man.output_std)

    mans = [load_manifest(a) for a in arts]
    merged = load_manifest(out)
    assert merged.architecture["hidden"] == [16, 12]
    want = np.mean([run(m) for m in mans], axis=0)
    np.testing.assert_allclose(run(merged), want, rtol=2e-4, atol=2e-4 * float(np.abs(want).max()))
    assert [m["artefact"] for m in merged.training["members"]] == ["art-a", "art-b"]
    assert [m["hyper"]["seed"] for m in merged.training["members"]] == [1, 2] and "hyper" not in merged.training
    capsys.readouterr()


def test_an_o3_sidecar_trains_as_an_input_and_scores_from_the_manifest(tmp_path, capsys):
    from woof.nn.manifest import load_manifest
    from woof.nn.tap import read_tap
    a = _tap(tmp_path, "a", seed=1)
    for side in ("sw", "lw"):
        shape = read_tap(a / side)["inputs"].shape
        np.save(a / f"{side}_o3.npy", np.full((shape[0], NZ, shape[2]), 4e-6, np.float32))
    art = tmp_path / "art-sw"
    assert tool.main(["train", "--side", "sw", "--tap", str(a), "--artefact", str(art), "--hidden", "8",
                      "--epochs", "1", "--batch", "32", "--extra", "o3"]) == 0
    man = load_manifest(art)
    assert man.inputs[-1].name == "o3" and man.inputs[-1].levels == NZ and man.inputs[-1].units == "1"
    from woof.nn.substitute import VOCABULARY
    assert VOCABULARY["o3"] == ("1", "3d")
    out = tmp_path / "score.json"
    assert tool.main(["score", "--side", "sw", "--tap", str(a), "--artefact", str(art), "--json", str(out)]) == 0
    capsys.readouterr()
