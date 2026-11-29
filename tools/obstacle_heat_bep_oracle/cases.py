"""Sample inputs of the obstacle heat exchange's BEP+BEM flux oracle.

``samples()`` is deterministic: facades (kind 0, flux_wall) across both
McAdams branches (|U| either side of 4.88 m/s), warm and cool walls and the
rho cp / dt cap; roofs (kind 1, flux_flat) across stable, neutral and
unstable Richardson numbers, the 0.01 m/s wind floor, layer depths and
roughness lengths.  Columns: kind, dz, z0, ua, va, pt, ps, da, dt.
"""
import numpy as np

COLUMNS = ("dz", "z0", "ua", "va", "pt", "ps", "da", "dt")


def samples(n_wall: int = 400, n_roof: int = 400) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(20261128)

    def f32(x):
        return np.asarray(x, np.float32)

    speed = np.concatenate([rng.uniform(0.0, 12.0, n_wall - 8),
                            [0.0, 4.879, 4.88, 4.881, 4.9, 0.3048, 1e-3, 15.0]])
    angle = rng.uniform(0.0, 2 * np.pi, n_wall)
    pt = rng.uniform(270.0, 320.0, n_wall)
    wall = dict(
        dz=np.zeros(n_wall), z0=np.zeros(n_wall),
        ua=speed * np.cos(angle), va=speed * np.sin(angle), pt=pt,
        ps=pt + rng.uniform(-15.0, 15.0, n_wall),
        da=rng.uniform(0.9, 1.3, n_wall),
        dt=np.where(rng.uniform(size=n_wall) < 0.2,
                    rng.uniform(30.0, 120.0, n_wall),
                    rng.uniform(0.05, 5.0, n_wall)))
    speed = np.concatenate([rng.uniform(0.0, 10.0, n_roof - 6),
                            [0.0, 0.005, 0.01, 0.02, 3.0, 3.0]])
    angle = rng.uniform(0.0, 2 * np.pi, n_roof)
    pt = rng.uniform(270.0, 320.0, n_roof)
    delta = rng.uniform(-15.0, 15.0, n_roof)
    delta[-2:] = 0.0
    roof = dict(
        dz=rng.uniform(1.0, 20.0, n_roof),
        z0=10.0 ** rng.uniform(-3.0, -1.0, n_roof),
        ua=speed * np.cos(angle), va=speed * np.sin(angle), pt=pt,
        ps=pt + delta, da=rng.uniform(0.9, 1.3, n_roof),
        dt=np.zeros(n_roof))
    kind = np.concatenate([np.zeros(n_wall, np.int32), np.ones(n_roof, np.int32)])
    values = {name: f32(np.concatenate([wall[name], roof[name]]))
              for name in COLUMNS}
    return kind, values


def write_inputs(path) -> None:
    kind, values = samples()
    words = np.stack([values[name].view(np.int32) for name in COLUMNS], axis=1)
    with open(path, "w") as out:
        out.write(f"{kind.size}\n")
        for k, row in zip(kind, words):
            out.write(" ".join(str(int(v)) for v in (k, *row)) + "\n")


if __name__ == "__main__":
    import sys
    write_inputs(sys.argv[1])
