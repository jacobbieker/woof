//! FORK DELTA (upstream WOOF 1.2.4 sync): the `rrfs_gpu` surface on hosts without the CUDA driver crate (macOS).
//!
//! Upstream 1.2.4 builds `rrfs_upp` on every platform but `rrfs_gpu` (cudarc) and `nam_awphys_a` on Linux and
//! Windows only, so the crate stopped building on macOS. This stand-in carries the plane names and an
//! uninhabited card: `export_frame` is only ever handed `None` here, so every record that needs the card is left
//! out of the manifest by name, as upstream does for a processor-only run.

/// Column-kernel output count and plane names: the same list as `rrfs_gpu.rs` (the test below pins it).
pub const LEGACY_COUNT: usize = 35;
pub const O_COUNT: usize = LEGACY_COUNT + 2;
pub const OUT_NAMES: [&str; O_COUNT] = [
    "lftx", "best_lftx", "mucape255", "mucin255", "plpl255", "cape_0_3km", "lfc_height", "el_height",
    "effective_srh", "esp", "critical_angle", "dendritic_depth", "rh_wrt_pw", "tcolw", "tcoli", "tcolp",
    "vil", "echo_top", "refl_minus10c", "refl_1km", "refl_4km", "u_pbl", "v_pbl", "ventilation_rate",
    "tcdc_pbl", "rh_freezing", "rh_highest_freezing", "pres_cloud_base", "pres_cloud_top", "tcdc_total",
    "cpofp", "crain", "csnow", "cicep", "cfrzr", "tmp_cloud_top", "pres_lcl",
];

/// No card on this host: the type has no value, so no method body can run.
pub struct RrfsGpu {
    pub label: String,
    never: std::convert::Infallible,
}

impl RrfsGpu {
    pub fn open(_ordinal: usize) -> Result<Self, String> {
        Err("the RRFS GPU extras need the CUDA driver (Linux or Windows)".into())
    }
    pub fn column(&self, _nz: usize, _n: usize, _v3: &[f32], _vi: &[f32], _s2: &[f32]) -> Result<Vec<f32>, String> {
        match self.never {}
    }
    pub fn isobaric(&self, _nz: usize, _n: usize, _p: &[f32], _fields: &[f32], _nf: usize, _levels: &[f64])
        -> Result<Vec<f32>, String> {
        match self.never {}
    }
    #[allow(clippy::too_many_arguments)]
    pub fn absv(&self, _nx: usize, _ny: usize, _nlev: usize, _dx: f64, _u: &[f32], _v: &[f32], _mapf: &[f32],
                _fcor: &[f32]) -> Result<Vec<f32>, String> {
        match self.never {}
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn plane_names_match_the_card_module() {
        let src = include_str!("rrfs_gpu.rs");
        for name in super::OUT_NAMES {
            assert!(src.contains(&format!("\"{name}\"")), "{name} is not in rrfs_gpu.rs");
        }
        assert!(src.contains("pub const LEGACY_COUNT: usize = 35;"));
    }
}
