"""``woof run CONFIG.toml`` for the anelastic LES leaf.

A run config whose TOML carries an ``[anelastic]`` table runs on the
anelastic leaf (:mod:`woof.core.anelastic.leaf`) instead of the compressible
dycore.  The table is the whole run: it may not sit beside the compressible
run's own tables (``[run]``, ``[domain]``, ``[[domain]]``, ``[physics]`` other
than ``mode``), which it would silently leave unread.  ``[physics] mode =
"exact"`` and a strict (GPUWM_WRF_EXACT=1) process refuse it by name: the
leaf is woof's own equation set with no WRF words to match.

Keys (all optional unless marked):

* grid: ``nx``, ``ny`` (required), ``dx`` (required; ``dy`` defaults to it),
  ``nz`` with ``ztop`` (uniform layers) or ``z_w`` (the w-level heights);
* time: ``dt`` (required), ``run_seconds`` (required);
* base state: ``theta_surface`` (K, default 300), ``lapse_rate`` (K/m, 0)
  above ``lapse_base`` (m, 0), ``p_surface`` (Pa);
* physics: ``smagorinsky``, ``prandtl``, ``surface_heat_flux`` (K m/s),
  ``drag_coefficient``, ``viscosity``, ``wall_z0``;
* start: ``u0``, ``v0`` (m/s), ``perturbation`` (K, the random theta'
  amplitude on the lowest ``perturbation_levels`` layers, seed
  ``perturbation_seed``);
* obstacles: ``obstacle_file`` (a woof-buildings.v1 product on this grid)
  with ``obstacle_solid_fraction`` (default 0.5);
* tracers: ``tracer_sources``, a list of ``{k, j, i, rate}`` tables (one
  tracer each);
* output: ``output_dir`` (default ``anelastic_output`` beside the config),
  ``sample_every_s`` (slab profiles), ``checkpoint_every_s`` (0 = at the end
  only), ``restart_from`` (a checkpoint of this run).
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np

from woof.core.anelastic.leaf import AnelasticConfig, AnelasticLeaf, AnelasticRefused

_KEYS = frozenset((
    "nx", "ny", "dx", "dy", "nz", "ztop", "z_w", "dt", "run_seconds",
    "theta_surface", "lapse_rate", "lapse_base", "p_surface", "smagorinsky",
    "prandtl", "surface_heat_flux", "drag_coefficient", "viscosity", "wall_z0",
    "u0", "v0", "perturbation", "perturbation_levels", "perturbation_seed",
    "obstacle_file", "obstacle_solid_fraction", "tracer_sources", "output_dir",
    "sample_every_s", "checkpoint_every_s", "restart_from"))
_COMPRESSIBLE_TABLES = ("run", "domain", "time", "nesting", "devices", "tiles")


def configured(path) -> bool:
    """Whether the TOML at ``path`` selects the anelastic leaf."""
    path = Path(path)
    if not path.is_file() or path.suffix != ".toml":
        return False
    with path.open("rb") as fh:
        return "anelastic" in tomllib.load(fh)


def load(path):
    """``(AnelasticConfig, settings, solid)`` from the TOML at ``path``."""
    path = Path(path)
    with path.open("rb") as fh:
        doc = tomllib.load(fh)
    table = dict(doc["anelastic"])
    mixed = [name for name in _COMPRESSIBLE_TABLES if name in doc]
    physics = dict(doc.get("physics", {}))
    if set(physics) - {"mode"}:
        mixed.append("physics")
    if mixed:
        raise AnelasticRefused(
            f"[anelastic] is a whole run, but this config also has {mixed}: "
            "the compressible run's tables would be left unread; give the "
            "anelastic run its own config")
    if str(physics.get("mode", "")).lower() == "exact":
        raise AnelasticRefused(
            "[anelastic] (woof's own anelastic LES leaf) has no WRF reference, so "
            "exact mode (physics.mode = 'exact') refuses it; run correct mode")
    unknown = sorted(set(table) - _KEYS)
    if unknown:
        raise AnelasticRefused(f"[anelastic] does not read {unknown}")
    for name in ("nx", "ny", "dx", "dt", "run_seconds"):
        if name not in table:
            raise AnelasticRefused(f"[anelastic] needs {name}")
    if "z_w" in table:
        z_w = np.asarray(table["z_w"], float)
    else:
        if "nz" not in table or "ztop" not in table:
            raise AnelasticRefused("[anelastic] needs z_w, or nz with ztop")
        z_w = np.linspace(0.0, float(table["ztop"]), int(table["nz"]) + 1)
    zm = 0.5 * (z_w[1:] + z_w[:-1])
    base = float(table.get("lapse_base", 0.0))
    theta0 = (float(table.get("theta_surface", 300.0))
              + float(table.get("lapse_rate", 0.0)) * np.maximum(zm - base, 0.0))
    sources = tuple((n, int(s["k"]), int(s["j"]), int(s["i"]), float(s["rate"]))
                    for n, s in enumerate(table.get("tracer_sources", ())))
    kwargs = {name: table[name] for name in (
        "p_surface", "smagorinsky", "prandtl", "surface_heat_flux",
        "drag_coefficient", "viscosity", "wall_z0") if name in table}
    cfg = AnelasticConfig(
        nx=int(table["nx"]), ny=int(table["ny"]), dx=float(table["dx"]),
        dy=float(table.get("dy", table["dx"])), z_w=tuple(z_w), dt=float(table["dt"]),
        theta0=tuple(theta0), tracers=len(sources), tracer_sources=sources, **kwargs)
    solid = None
    if "obstacle_file" in table:
        solid = _solid_mask(cfg, path.parent / table["obstacle_file"],
                            float(table.get("obstacle_solid_fraction", 0.5)))
    settings = dict(
        run_seconds=float(table["run_seconds"]),
        u0=float(table.get("u0", 0.0)), v0=float(table.get("v0", 0.0)),
        perturbation=float(table.get("perturbation", 0.0)),
        perturbation_levels=int(table.get("perturbation_levels", 4)),
        perturbation_seed=int(table.get("perturbation_seed", 0)),
        output_dir=path.parent / table.get("output_dir", "anelastic_output"),
        sample_every_s=float(table.get("sample_every_s", 60.0)),
        checkpoint_every_s=float(table.get("checkpoint_every_s", 0.0)),
        restart_from=(None if "restart_from" not in table
                      else path.parent / table["restart_from"]))
    return cfg, settings, solid


def _solid_mask(cfg, product, fraction):
    """The (nz, ny, nx) solid cells of a woof-buildings.v1 product on this
    grid (woof.static.buildings)."""
    from woof.static.buildings import read_product
    morph = read_product(Path(product))
    if tuple(morph.shape) != (cfg.ny, cfg.nx):
        raise AnelasticRefused(f"the buildings product is {morph.shape}, the grid "
                               f"{(cfg.ny, cfg.nx)}")
    z_w = np.asarray(cfg.z_w)
    solid = np.zeros((z_w.size - 1, cfg.ny, cfg.nx), bool)
    for k in range(z_w.size - 1):
        solid[k] = morph.solid_fraction(z_w[k], z_w[k + 1]) >= fraction
    return solid


def run(path) -> dict:
    """Run the anelastic config at ``path``; returns (and writes) the receipt."""
    import cupy as cp
    cfg, settings, solid = load(path)
    leaf = AnelasticLeaf.build(cfg, solid=solid)
    out = Path(settings["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if settings["restart_from"] is not None:
        s = leaf.load(settings["restart_from"])
    else:
        s = leaf.zeros()
        s.u[...] = settings["u0"]
        s.v[...] = settings["v0"]
        if settings["perturbation"]:
            rng = np.random.default_rng(settings["perturbation_seed"])
            levels = settings["perturbation_levels"]
            noise = rng.uniform(-1.0, 1.0, s.theta[:levels].shape) * settings["perturbation"]
            s.theta[:levels] = cp.asarray(noise.astype(np.float32))
        if leaf.solid is not None:
            leaf.projection.mask(s.u, s.v, s.w)
    n_total = int(round((settings["run_seconds"] - s.time) / cfg.dt))
    every = max(int(round(settings["sample_every_s"] / cfg.dt)), 1)
    ck_every = (int(round(settings["checkpoint_every_s"] / cfg.dt))
                if settings["checkpoint_every_s"] else 0)
    samples = []
    done = 0
    while done < n_total:
        n = min(every, n_total - done)
        if ck_every:
            n = min(n, ck_every - (s.steps % ck_every))
        leaf.step(s, n=n)
        done += n
        if s.steps % every == 0 or done == n_total:
            th = s.theta
            wm = 0.5 * (s.w[1:] + s.w[:-1])
            samples.append(dict(
                time=s.time, theta=cp.asnumpy(th.mean(axis=(1, 2))).tolist(),
                wvar=cp.asnumpy(((wm - wm.mean(axis=(1, 2), keepdims=True)) ** 2)
                                .mean(axis=(1, 2))).tolist()))
        if ck_every and s.steps % ck_every == 0:
            leaf.save(out / f"anelastic_{int(round(s.time)):08d}s.npz", s)
    leaf.save(out / "anelastic_final.npz", s)
    finite = bool(cp.isfinite(s.u).all() and cp.isfinite(s.w).all()
                  and cp.isfinite(s.theta).all())
    receipt = dict(leaf=leaf.receipt, steps=s.steps, time=s.time, finite=finite,
                   samples=samples)
    (out / "anelastic_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


__all__ = ["configured", "load", "run"]
