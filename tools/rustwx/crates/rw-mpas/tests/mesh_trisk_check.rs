//! G2 TRiSK identities (hex in-run AMR, phase C1) on canonical and patch-derived meshes.

use rw_mpas::mesh::derive::{MpasMesh, Rings};
use rw_mpas::mesh::geom::{V3, unit};
use rw_mpas::mesh::hull::delaunay_rings;
use rw_mpas::mesh::icosa;
use rw_mpas::mesh::trisk_check::trisk_residuals;

const BOUND: f64 = 1e-11;

fn tilted(m: u32) -> Vec<V3> {
    let (a, b) = (0.37f64, 0.21f64);
    icosa::seed(m, 0)
        .unwrap()
        .into_iter()
        .map(|p| {
            let (x, y, z) = (p[0], a.cos() * p[1] - a.sin() * p[2], a.sin() * p[1] + a.cos() * p[2]);
            unit([b.cos() * x - b.sin() * y, b.sin() * x + b.cos() * y, z]).unwrap()
        })
        .collect()
}

fn graded_points(m: u32) -> Vec<V3> {
    let pole = unit([0.3, -0.5, 0.81]).unwrap();
    tilted(m)
        .into_iter()
        .map(|p| {
            let d = p[0] * pole[0] + p[1] * pole[1] + p[2] * pole[2];
            let s = 0.35 * (1.0 + d);
            unit([p[0] + s * pole[0], p[1] + s * pole[1], p[2] + s * pole[2]]).unwrap()
        })
        .collect()
}

fn density_of(n: usize) -> Vec<f64> {
    (0..n).map(|i| 1.0 / (1.0 + (i % 7) as f64)).collect()
}

fn derive_of(points: &[V3]) -> MpasMesh {
    let rings = delaunay_rings(points).unwrap();
    MpasMesh::derive(points.to_vec(), density_of(points.len()), &rings, 0.01).unwrap()
}

fn refine_cap_of(old: &MpasMesh, centre: V3, radius: f64) -> (Vec<u32>, Vec<V3>) {
    let points = &old.cell_xyz;
    let ring = |i: usize| &old.cells_on_cell[i * old.max_edges..i * old.max_edges + old.n_edges_on_cell[i] as usize];
    let inside = |p: V3| {
        let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() < radius
    };
    let carried: Vec<u32> = (0..points.len() as u32).filter(|&i| !inside(points[i as usize])).collect();
    let mut new_points: Vec<V3> = carried.iter().map(|&i| points[i as usize]).collect();
    for i in 0..points.len() {
        if !inside(points[i]) {
            continue;
        }
        new_points.push(points[i]);
        for &j in ring(i) {
            if (j as usize) > i && inside(points[j as usize]) {
                let (a, b) = (points[i], points[j as usize]);
                new_points.push(unit([a[0] + b[0], a[1] + b[1], a[2] + b[2]]).unwrap());
            }
        }
    }
    (carried, new_points)
}

fn patch(old: &MpasMesh, carried: &[u32], points: Vec<V3>) -> MpasMesh {
    let mut density = density_of(points.len());
    for (k, &o) in carried.iter().enumerate() {
        density[k] = old.mesh_density[o as usize];
    }
    let rings: Rings = MpasMesh::align_rings(old, carried, &delaunay_rings(&points).unwrap()).unwrap();
    MpasMesh::derive_patch(old, carried, points, density, &rings).unwrap().mesh
}

fn check(tag: &str, m: &MpasMesh) {
    let r = trisk_residuals(m);
    println!("{tag}: cells {} antisym {:.3e} unpaired {} geostrophic {:.3e} euler {}", m.n_cells, r.antisymmetry, r.unpaired, r.geostrophic, r.euler);
    assert!(r.euler, "{tag}: Euler counts");
    assert_eq!(r.unpaired, 0, "{tag}: every weight pair has its reverse");
    assert!(r.antisymmetry < BOUND, "{tag}: antisymmetry {:e}", r.antisymmetry);
    assert!(r.geostrophic < BOUND, "{tag}: geostrophic mode {:e}", r.geostrophic);
}

#[test]
fn canonical_meshes_sit_at_round_off() {
    check("uniform", &derive_of(&tilted(9)));
    check("graded", &derive_of(&graded_points(11)));
}

#[test]
fn patch_epochs_sit_at_round_off() {
    for (tag, points, centre, radius) in [
        ("uniform", tilted(9), unit([0.6, 0.2, 0.77]).unwrap(), 0.35),
        ("graded", graded_points(11), unit([0.3, -0.5, 0.81]).unwrap(), 0.2),
        ("graded-far", graded_points(11), unit([-0.4, 0.7, -0.59]).unwrap(), 0.5),
    ] {
        let old = derive_of(&points);
        let (carried, pts) = refine_cap_of(&old, centre, radius);
        check(&format!("{tag} patch"), &patch(&old, &carried, pts));
    }
}

#[test]
fn chained_patches_sit_at_round_off() {
    let first_old = derive_of(&graded_points(11));
    let (c1, p1) = refine_cap_of(&first_old, unit([0.3, -0.5, 0.81]).unwrap(), 0.2);
    let mut cur = patch(&first_old, &c1, p1);
    check("chain 1", &cur);
    for (k, (centre, radius)) in [([0.35, -0.45, 0.82], 0.15), ([-0.4, 0.7, -0.59], 0.4), ([0.6, 0.2, 0.77], 0.3)]
        .into_iter()
        .enumerate()
    {
        let (c, p) = refine_cap_of(&cur, unit(centre).unwrap(), radius);
        cur = patch(&cur, &c, p);
        check(&format!("chain {}", k + 2), &cur);
    }
}

/// Writes the small grids the Python shallow-water stepper test reads:
/// `RW_SW_FIXTURE_DIR=<dir> cargo test --test mesh_trisk_check -- --ignored write_sw_fixtures`.
#[test]
#[ignore]
fn write_sw_fixtures() {
    use rw_mpas::mesh::emit::{Provenance, write_grid};
    let dir = std::path::PathBuf::from(std::env::var("RW_SW_FIXTURE_DIR").expect("RW_SW_FIXTURE_DIR"));
    for (name, points) in [("sw_uniform642.nc", tilted(8)), ("sw_uniform2562.nc", tilted(16)), ("sw_graded642.nc", graded_points(8))] {
        let m = derive_of(&points);
        check(name, &m);
        write_grid(&m, &dir.join(name), &Provenance::default(), true).unwrap();
    }
}
