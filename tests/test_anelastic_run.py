"""`woof run` on the anelastic leaf, and the leaf's wall law.

Host: an [anelastic] TOML builds the leaf's settings, refuses the
compressible run's tables beside it, unknown keys, and exact mode by name.
Device: `woof run CONFIG.toml` integrates it (and resumes from its
checkpoint); an open face beside a wall or over a roof takes the log-law
stress of the compressible obstacles, and no other face does.
"""
import json
import textwrap

import numpy as np
import pytest

from conftest import requires_gpu

TOML = textwrap.dedent("""
    [anelastic]
    nx = 16
    ny = 16
    dx = 50.0
    nz = 12
    ztop = 1200.0
    dt = 1.0
    run_seconds = 20.0
    lapse_rate = 0.003
    lapse_base = 600.0
    surface_heat_flux = 0.1
    perturbation = 0.2
    sample_every_s = 10.0
    checkpoint_every_s = 10.0
    tracer_sources = [{k = 0, j = 4, i = 8, rate = 1.0}]
""")


def _write(tmp_path, text=TOML, name="anelastic.toml"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_the_table_builds_the_leafs_settings(tmp_path):
    from woof.core.anelastic import door
    path = _write(tmp_path)
    assert door.configured(path)
    cfg, settings, solid = door.load(path)
    assert cfg.nx == 16 and cfg.dy == 50.0 and len(cfg.z_w) == 13
    assert cfg.theta0[0] == 300.0 and abs(cfg.theta0[-1] - (300.0 + 0.003 * 550.0)) < 1e-9
    assert cfg.tracers == 1 and cfg.tracer_sources[0][1:4] == (0, 4, 8)
    assert solid is None and settings["run_seconds"] == 20.0
    assert not door.configured(_write(tmp_path, "[run]\nstart = 1\n", "other.toml"))


@pytest.mark.parametrize("extra, match", [
    ("[run]\nstart = 1\n", "compressible run's tables"),
    ("[physics]\nmode = \"exact\"\n", "exact mode"),
    ("[physics]\nmp_physics = 8\n", "compressible run's tables"),
])
def test_refusals(tmp_path, extra, match):
    from woof.core.anelastic import door
    from woof.core.anelastic.leaf import AnelasticRefused
    with pytest.raises(AnelasticRefused, match=match):
        door.load(_write(tmp_path, TOML + extra))


def test_unknown_and_missing_keys_refuse(tmp_path):
    from woof.core.anelastic import door
    from woof.core.anelastic.leaf import AnelasticRefused
    with pytest.raises(AnelasticRefused, match="does not read"):
        door.load(_write(tmp_path, TOML.replace("dt = 1.0", "dt = 1.0\nmagic = 2")))
    with pytest.raises(AnelasticRefused, match="needs dt"):
        door.load(_write(tmp_path, TOML.replace("dt = 1.0\n", "")))


@requires_gpu
@pytest.mark.gpu
def test_woof_run_integrates_and_resumes(tmp_path):
    from woof.cli import main
    path = _write(tmp_path)
    assert main(["run", str(path)]) == 0
    out = tmp_path / "anelastic_output"
    receipt = json.loads((out / "anelastic_receipt.json").read_text())
    assert receipt["finite"] and receipt["steps"] == 20 and len(receipt["samples"]) == 2
    assert (out / "anelastic_00000010s.npz").is_file()
    resumed = _write(tmp_path, TOML + 'restart_from = "anelastic_output/anelastic_00000010s.npz"\n'
                     + 'output_dir = "resumed"\n', "resume.toml")
    assert main(["run", str(resumed)]) == 0
    a = np.load(out / "anelastic_final.npz")
    b = np.load(tmp_path / "resumed" / "anelastic_final.npz")
    for name in ("u", "v", "w", "theta", "tracer"):
        assert np.array_equal(a[name].view(np.uint32), b[name].view(np.uint32)), name


@requires_gpu
@pytest.mark.gpu
def test_the_wall_law_acts_beside_walls_and_over_roofs_only():
    import cupy as cp
    from woof.core.anelastic.leaf import KARMAN, AnelasticConfig, AnelasticLeaf
    nz = 8
    cfg = AnelasticConfig(nx=16, ny=16, dx=10.0, dy=10.0, z_w=tuple(np.linspace(0, 80.0, nz + 1)),
                          dt=0.5, theta0=tuple(np.full(nz, 300.0)), wall_z0=0.01)
    solid = np.zeros((nz, 16, 16), bool)
    solid[:3, 6:10, 6:10] = True
    leaf = AnelasticLeaf.build(cfg, solid=solid)
    s = leaf.zeros()
    s.u[...] = 2.0
    leaf.projection.mask(s.u, s.v, s.w)
    tu, tv, tw = cp.zeros_like(s.u), cp.zeros_like(s.v), cp.zeros_like(s.w)
    leaf._wall_stress(cp, s, tu, tv, tw)
    c1 = (KARMAN / np.log(5.0 / 0.01)) ** 2 / 10.0
    # A u face in the open row just south of the block, inside its x extent,
    # one wall (the block's south face) beside it; speed 2 m/s.
    got = float(tu[1, 5, 8])
    k = c1 * 2.0
    assert abs(got / (-k / (1 + k * 0.5) * 2.0) - 1.0) < 1e-4, got
    # Over the roof (layer 3 above solid layer 2) the roof's coefficient.
    got_roof = float(tu[3, 7, 8])
    assert abs(got_roof / (-k / (1 + k * 0.5) * 2.0) - 1.0) < 1e-4
    # Far from the block nothing.
    assert float(tu[5, 1, 1]) == 0.0 and float(tu[0, 1, 1]) == 0.0
    assert float(cp.abs(cp.where(leaf.projection.open_u, 0.0, tu)).max()) == 0.0
    print("WALLLAW", got, got_roof)
