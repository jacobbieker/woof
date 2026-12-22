"""Shin-Hong (bl_pbl_physics = 11) source generations.

Kept free of CuPy so configuration, registry and restart code can read it
on a host without a device.
"""

#: ``wrf_461``: WRF v4.6.1 phys/module_bl_shinhong.F (sha256 99f44dbe...),
#: byte-identical in v4.7.1; kernels/shinhong.cu.  ``wrf_480``: WRF v4.8.0
#: phys/physics_mmm/bl_shinhong.F90 (MMM 550b5b49, sha256 7d258836...) with
#: phys/module_bl_shinhong.F (sha256 c7bfe363...); kernels/shinhong_480.cu.
#: ``wrf_481``: WRF v4.8.1 phys/physics_mmm/bl_shinhong.F90 (sha256
#: 3ccc0f23...) with phys/module_bl_shinhong.F (sha256 a32f17d8...), the
#: revised stratocumulus-top search; the same unit under its 4.8.1 option
#: bit (SH480_WRF481).
SHINHONG_GENERATIONS = ("wrf_481", "wrf_480", "wrf_461")
SHINHONG_DEFAULT_GENERATION = "wrf_481"
SHINHONG_SOURCES = {
    "wrf_461": {
        "kernel_module": "shinhong",
        "source_commit": "d66e442fccc04111067e29274c9f9eaccc3cef28",
        "source_sha256": "99f44dbeb5e586b96be14424b8ab27c9986ffbd81f007f41fb8528d8ea466d56",
    },
    "wrf_480": {
        "kernel_module": "shinhong_480",
        "source_commit": "06d4240ae989cc3e50af412bb472df3d9048783c",
        "physics_mmm_commit": "550b5b494758ad2756394e93cb08b5709b8feb83",
        "source_sha256": "7d2588364d95519024d4914273e6a4953f1baa393261e0035f9a7198fbc9d961",
        "wrapper_sha256": "c7bfe36353a9db6f4fd471a5ca13287efb4b92d5c12ff2797af685eb536cb5dc",
        "restart_algorithm_identity": "shinhong-wrf-v4.8.0-v1",
    },
    "wrf_481": {
        "kernel_module": "shinhong_480",
        "source_tag": "v4.8.1",
        "source_sha256": "3ccc0f2322e5d1f637ca22d97b3950a0ec9c51a86f61c47fb07ce3d996f7f936",
        "wrapper_sha256": "a32f17d8011a0d50af0145745d3a87e4b44aef967006761651758c24e6292e11",
        "restart_algorithm_identity": "shinhong-wrf-v4.8.1-v1",
    },
}


#: The generations whose scheme takes its spacing per column (4.8.x
#: bl_shinhong.F90 ``dxmeter(its:ite)``).  4.6.1/4.7.1 module_bl_shinhong.F
#: takes one ``dx, dy`` for the whole tile.
PER_COLUMN_DX_GENERATIONS = ("wrf_481", "wrf_480")


def column_spacing_refusal(cfg, dx_column, dx_m) -> str | None:
    """Why a column seam with per-cell spacings cannot run ``cfg``'s Shin-Hong.

    ``dx_column`` is the seam's per-column spacing (metres, or None) and
    ``dx_m`` its nominal one.  The 4.8 generations read each column's own
    spacing; ``wrf_461`` takes one ``dx, dy``, so on a mesh whose cells
    differ in size it would mix every cell as if it had the nominal (on a
    hex mesh the finest) spacing.  It is refused there, by name.
    """
    import numpy as np

    if int(getattr(cfg, "bl_pbl_physics", 0) or 0) != 11 or dx_column is None:
        return None
    # A configuration without the field runs 4.6.1 (physics.py's own
    # reading), so it is refused as 4.6.1 too.
    generation = getattr(cfg, "shinhong_version", "wrf_461")
    if generation in PER_COLUMN_DX_GENERATIONS:
        return None
    column = np.asarray(dx_column, dtype=np.float32)
    if np.all(column == np.float32(dx_m)):
        return None
    return (f"Shin-Hong shinhong_version = {generation!r} takes one dx, dy "
            "for every column (WRF 4.6.1 module_bl_shinhong.F), but this "
            f"mesh's cells range from {float(column.min()):.0f} m to "
            f"{float(column.max()):.0f} m, so every cell would be mixed at "
            f"{float(dx_m):.0f} m. Use shinhong_version = \"wrf_481\" (the "
            "default) or \"wrf_480\", whose scheme reads each column's own "
            "spacing")
