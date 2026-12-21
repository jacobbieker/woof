//! hex AMR C2: the `refine_patch` generator. G2 (TRiSK at round-off), G3 (base -> patch -> base
//! by lineage pop), carried rows bit-identical, named refusals, determinism.

use rw_mpas::mesh::derive::MpasMesh;
use rw_mpas::mesh::geom::{V3, unit};
use rw_mpas::mesh::hull::delaunay_rings;
use rw_mpas::mesh::refine_patch::{
    Change, Patch, PatchKind, PatchOptions, PatchRequest, PatchResult, PopSource, epoch_hash, refine_patch,
};
use rw_mpas::mesh::trisk_check::trisk_residuals;
use rw_mpas::mesh::{LloydOptions, MeshSpec, icosa, lloyd};

const R_KM: f64 = 6371.229;

/// A relaxed uniform Goldberg mesh GP(m, 0), turned off the poles, and its across-flats spacing (km).
pub fn base(m: u32) -> (MpasMesh, f64) {
    base_at(m, 2e-4)
}

pub fn base_at(m: u32, tolerance: f64) -> (MpasMesh, f64) {
    let (a, b) = (0.37f64, 0.21f64);
    let mut pts: Vec<V3> = icosa::seed(m, 0)
        .unwrap()
        .into_iter()
        .map(|p| {
            let (x, y, z) = (p[0], a.cos() * p[1] - a.sin() * p[2], a.sin() * p[1] + a.cos() * p[2]);
            unit([b.cos() * x - b.sin() * y, b.sin() * x + b.cos() * y, z]).unwrap()
        })
        .collect();
    let n = pts.len() as f64;
    let h = (4.0 * std::f64::consts::PI * R_KM * R_KM / (n * 3f64.sqrt() / 2.0)).sqrt();
    let opts = LloydOptions { tolerance, max_sweeps: 400, ..Default::default() };
    lloyd::relax(&mut pts, &MeshSpec::uniform(h), &opts).unwrap();
    let rings = delaunay_rings(&pts).unwrap();
    let density = vec![(h / h).powi(4); pts.len()];
    let mesh = MpasMesh::derive(pts, density, &rings, h * 1000.0 / 6_371_229.0).unwrap();
    (mesh, h)
}

pub fn request(h: f64, live: Vec<Patch>, change: Change, dx_min: f64, dx_max: Option<f64>) -> PatchRequest {
    PatchRequest {
        base: serde_json::json!({ "background_km": h }),
        base_geometry: 1,
        live,
        change,
        transition_cells: 32,
        dx_min_km: dx_min,
        dx_max_km: dx_max,
        base_epoch: None,
        parent_patch_id: None,
        source_look: None,
        options: PatchOptions::default(),
    }
}

pub fn patch(id: &str, kind: PatchKind, dx: f64, size: f64) -> Patch {
    Patch { id: id.into(), kind, centre_lat: 35.0, centre_lon: -40.0, size_km: size, margin_km: 0.0, dx_km: dx }
}

fn show(tag: &str, r: &PatchResult) {
    let q = &r.record.quality;
    eprintln!(
        "{tag}: cells {} band {} min dv/dc {:.4} (pre-polish {:.4}, moves {}) max angle {:.2} mean d/h {:.2e} (base {:.2e}) trisk {:.1e}/{:.1e} sweeps {} passes {} +{} -{} {:.2}s",
        r.mesh.n_cells, r.band_cells.len(), q.band_min_dv_over_dc, q.band_min_dv_over_dc_before_polish, q.polish_moves,
        q.band_max_angle_deg, q.band_mean_delta_over_h, q.baseline_mean_delta_over_h, q.trisk_antisymmetry,
        q.trisk_geostrophic, r.record.lineage.lloyd_iters, r.record.lineage.seeding_passes, r.record.lineage.inserted,
        r.record.lineage.deleted, q.seconds
    );
}

fn check_g2_and_carried(old: &MpasMesh, r: &PatchResult) {
    let t = trisk_residuals(&r.mesh);
    assert!(t.euler && t.unpaired == 0, "closure");
    assert!(t.antisymmetry < 1e-13, "antisymmetry {:e}", t.antisymmetry);
    assert!(t.geostrophic < 1e-11, "geostrophic {:e}", t.geostrophic);
    let touched: std::collections::HashSet<u32> = r.maps.touched_cells.iter().copied().collect();
    let mut carried = 0;
    for (k, &o) in r.maps.cell_from.iter().enumerate() {
        if o < 0 {
            continue;
        }
        carried += 1;
        let o = o as usize;
        for d in 0..3 {
            assert_eq!(r.mesh.cell_xyz[k][d].to_bits(), old.cell_xyz[o][d].to_bits(), "carried centre {k}");
        }
        assert_eq!(r.mesh.mesh_density[k].to_bits(), old.mesh_density[o].to_bits());
        if !touched.contains(&(k as u32)) {
            assert_eq!(r.mesh.area_cell[k].to_bits(), old.area_cell[o].to_bits(), "untouched areaCell {k}");
        }
    }
    assert!(carried > 0);
    for (e, &o) in r.maps.edge_from.iter().enumerate() {
        if o >= 0 && r.maps.touched_edges.binary_search(&(e as u32)).is_err() {
            let o = o as usize;
            assert_eq!(r.mesh.dv_edge[e].to_bits(), old.dv_edge[o].to_bits());
            let me2 = r.mesh.max_edges2;
            let n = r.mesh.n_edges_on_edge[e] as usize;
            for s in 0..n {
                assert_eq!(r.mesh.weights_on_edge[e * me2 + s].to_bits(), old.weights_on_edge[o * old.max_edges2 + s].to_bits());
            }
        }
    }
}

#[test]
fn refine_then_pop_reproduces_the_base_epoch() {
    let (old, h) = base(24);
    let p = patch("r1", PatchKind::Refine, h / 2.0, 2.0 * 1.05 * 45.7 * h / 2.0 + 2.0 * 600.0);
    let req = request(h, vec![], Change::Add(p.clone()), h / 2.0, None);
    let r = refine_patch(&old, &req, None).unwrap_or_else(|e| panic!("{e}"));
    show("refine", &r);
    check_g2_and_carried(&old, &r);
    assert!(r.mesh.n_cells > old.n_cells);
    assert_eq!(r.record.lineage.seeding, "midpoint");
    assert_eq!(r.record.epoch_before, epoch_hash(&old));
    let back = request(h, vec![p], Change::Remove("r1".into()), h / 2.0, None);
    let popped = refine_patch(&r.mesh, &back, Some(PopSource { lineage: &r.record, before: &old })).unwrap();
    assert!(popped.record.lineage.popped);
    assert_eq!(epoch_hash(&popped.mesh), epoch_hash(&old), "G3: base -> fine -> base");
    assert_eq!(popped.record.epoch_after, r.record.epoch_before);
}

#[test]
#[ignore]
fn probe_quality() {
    let (old, h) = base(24);
    let p = patch("r1", PatchKind::Refine, h / 2.0, 2.0 * 1.05 * 45.7 * h / 2.0 + 2.0 * 600.0);
    let mut req = request(h, vec![], Change::Add(p.clone()), h / 2.0, None);
    req.options.report_only = true;
    for (cap, target) in [(0.12, 0.2), (0.08, 0.2), (0.15, 0.3)] {
        req.options.polish_cap = cap;
        req.options.polish_target = target;
        let r = refine_patch(&old, &req, None).unwrap_or_else(|e| panic!("{e}"));
        show(&format!("refine cap {cap} target {target}"), &r);
        eprintln!("   goal {} {:?} {:?}", r.record.quality.polish_goal, r.record.quality.coordination, r.record.quality.gate_failures);
    }
    let q = patch("q1", PatchKind::Quiet, 2.0 * h, 2.0 * 1.05 * 45.7 * h + 2.0 * 600.0);
    let mut req = request(h, vec![], Change::Add(q), h / 2.0, Some(2.0 * h));
    req.options.report_only = true;
    let r = refine_patch(&old, &req, None).unwrap_or_else(|e| panic!("{e}"));
    show("quiet", &r);
    eprintln!("   goal {} {:?} {:?}", r.record.quality.polish_goal, r.record.quality.coordination, r.record.quality.gate_failures);
}

/// Latency (release, this machine): refine (x2) and coarsen (x2 below base) patches of about
/// 10k / 50k / 200k cells on a 655k-cell 30 km base. `cargo test --release -p rw-mpas --test
/// mesh_refine_patch latency_table -- --ignored --nocapture`.
#[test]
#[ignore]
fn latency_table() {
    let m: u32 = std::env::var("AMR_LATENCY_GP").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let t0 = std::time::Instant::now();
    let (old, h) = base_at(m, 1e-3);
    eprintln!("base GP({m}): {} cells, h {h:.2} km, {:.1}s", old.n_cells, t0.elapsed().as_secs_f64());
    let k = h / 30.0;
    for (label, kind, r_out) in [
        ("refine ~10k", PatchKind::Refine, 1100.0 * k),
        ("refine ~50k", PatchKind::Refine, 2150.0 * k),
        ("refine ~200k", PatchKind::Refine, 3900.0 * k),
        ("coarsen ~10k", PatchKind::Quiet, 1580.0 * k),
        ("coarsen ~50k", PatchKind::Quiet, 3520.0 * k),
        ("coarsen ~200k", PatchKind::Quiet, 7040.0 * k),
    ] {
        if std::env::var("AMR_LATENCY_ONLY").is_ok_and(|o| !label.contains(o.as_str())) {
            continue;
        }
        let dx = if kind == PatchKind::Refine { h / 2.0 } else { 2.0 * h };
        let p = patch("p", kind, dx, 2.0 * r_out);
        let mut req = request(h, vec![], Change::Add(p), h / 2.0, Some(2.0 * h));
        req.options.report_only = true;
        let t = std::time::Instant::now();
        match refine_patch(&old, &req, None) {
            Ok(r) => {
                let q = &r.record.quality;
                eprintln!(
                    "LATENCY\t{label}\tband_old {}\tband_new {}\tcells {}\t{:.2} s\tsweeps {}\tmin dv/dc {:.4} (pre {:.4})\tmean d/h {:.2e}\tobtuse {}\tfails {:?}",
                    r.record.lineage.band_before_count, r.band_cells.len(), r.mesh.n_cells, t.elapsed().as_secs_f64(),
                    r.record.lineage.lloyd_iters, q.band_min_dv_over_dc, q.band_min_dv_over_dc_before_polish,
                    q.band_mean_delta_over_h, q.band_obtuse_triangles, q.gate_failures
                );
            }
            Err(e) => eprintln!("LATENCY\t{label}\trefused {e}\t{:.2} s", t.elapsed().as_secs_f64()),
        }
    }
}

#[test]
fn coarsen_below_base_then_pop_reproduces_the_base_epoch() {
    let (old, h) = base(24);
    let q = patch("q1", PatchKind::Quiet, 2.0 * h, 2.0 * 1.05 * 45.7 * h + 2.0 * 600.0);
    // dx_min = h: the base's meshDensity 1.0 is already normalised to it
    let req = request(h, vec![], Change::Add(q.clone()), h, Some(2.0 * h));
    let r = refine_patch(&old, &req, None).unwrap_or_else(|e| panic!("{e}"));
    show("coarsen", &r);
    check_g2_and_carried(&old, &r);
    assert!(r.mesh.n_cells < old.n_cells);
    assert_eq!(r.record.lineage.seeding, "mis_delete");
    assert_eq!(r.record.kind, "coarsen_below_base");
    let floor = (1.0f64 / 2.0).powi(4) * (1.0 - 1e-9);
    assert!(r.mesh.mesh_density.iter().all(|&d| d >= floor && d <= 1.0 + 1e-12), "meshDensity normalised to dx_min");
    let back = request(h, vec![q], Change::Remove("q1".into()), h, Some(2.0 * h));
    let popped = refine_patch(&r.mesh, &back, Some(PopSource { lineage: &r.record, before: &old })).unwrap();
    assert!(popped.record.lineage.popped && popped.record.lineage.fresh);
    assert_eq!(popped.record.kind, "return_to_base");
    assert_eq!(epoch_hash(&popped.mesh), epoch_hash(&old), "G3: base -> coarse -> base");
    // the pop's maps carry every cell the coarsening froze
    let carried = popped.maps.cell_from.iter().filter(|&&c| c >= 0).count();
    assert_eq!(carried, old.n_cells - r.record.lineage.band_before_count);
}

#[test]
fn a_stale_lineage_regenerates_instead_of_popping() {
    let (old, h) = base(24);
    let p = patch("r1", PatchKind::Refine, h / 2.0, 2.0 * 1.05 * 45.7 * h / 2.0 + 2.0 * 600.0);
    let r = refine_patch(&old, &request(h, vec![], Change::Add(p.clone()), h / 2.0, None), None).unwrap();
    let mut stale = r.record.clone();
    stale.epoch_after = "sha256:not-this-epoch".into();
    let back = request(h, vec![p], Change::Remove("r1".into()), h / 2.0, None);
    let again = refine_patch(&r.mesh, &back, Some(PopSource { lineage: &stale, before: &old })).unwrap_or_else(|e| panic!("{e}"));
    show("stale release", &again);
    assert!(!again.record.lineage.popped);
    assert_eq!(again.record.lineage.seeding, "mis_delete");
    check_g2_and_carried(&r.mesh, &again);
}

#[test]
fn refusals_are_named() {
    let (old, h) = base(16);
    let big = 2.0 * 1.05 * 45.7 * h / 2.0 + 2.0 * 600.0;
    let mut req = request(h, vec![], Change::Add(patch("r", PatchKind::Refine, h / 2.0, big)), h / 2.0, None);
    req.transition_cells = 20;
    assert_eq!(refine_patch(&old, &req, None).err().unwrap().code, "transition_cells_below_bound");
    let req = request(h, vec![], Change::Add(patch("r", PatchKind::Refine, h / 2.0, 0.5 * big)), h / 2.0, None);
    assert_eq!(refine_patch(&old, &req, None).err().unwrap().code, "ramp_does_not_fit");
    let req = request(h, vec![], Change::Add(patch("r", PatchKind::Refine, h / 4.0, big)), h / 2.0, None);
    assert_eq!(refine_patch(&old, &req, None).err().unwrap().code, "dx_below_dx_min");
    let req = request(h, vec![], Change::Add(patch("q", PatchKind::Quiet, 2.0 * h, 2.0 * big)), h / 2.0, None);
    assert_eq!(refine_patch(&old, &req, None).err().unwrap().code, "quiet_without_dx_max");
    // a quality gate: a floor no Voronoi mesh meets
    let mut req = request(h, vec![], Change::Add(patch("r", PatchKind::Refine, h / 2.0, big)), h / 2.0, None);
    req.options.admission_floor = 0.95;
    assert_eq!(refine_patch(&old, &req, None).err().unwrap().code, "quality_dv_over_dc");
}

#[test]
fn generation_is_deterministic_across_thread_counts() {
    let (old, h) = base(16);
    let p = patch("r1", PatchKind::Refine, h / 2.0, 2.0 * 1.05 * 45.7 * h / 2.0 + 2.0 * 600.0);
    let req = request(h, vec![], Change::Add(p), h / 2.0, None);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| refine_patch(&old, &req, None).unwrap())
    };
    let (a, b, c) = (run(1), run(4), run(4));
    assert_eq!(a.record.epoch_after, b.record.epoch_after, "1 vs 4 threads");
    assert_eq!(b.record.epoch_after, c.record.epoch_after, "two runs");
    assert_eq!(a.maps, b.maps);
    assert_eq!(a.record.operator_hashes, c.record.operator_hashes);
    assert_eq!(a.record.footprint, c.record.footprint);
}
