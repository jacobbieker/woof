//! Patch derivation (hex in-run AMR, phase C1): a mesh epoch whose generators
//! changed inside a patch is derived by recomputing only the rows the patch
//! touches, and it must equal, word for word, the full derivation of the same
//! generators in the same numbering.

use rw_mpas::mesh::derive::{MpasMesh, Rings};
use rw_mpas::mesh::geom::{V3, unit};
use rw_mpas::mesh::hull::delaunay_rings;
use rw_mpas::mesh::icosa;

/// FNV-1a over every field's words, in a fixed order.
fn words_hash(m: &MpasMesh) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for n in [m.n_cells, m.n_edges, m.n_vertices, m.max_edges, m.max_edges2, m.vertex_degree] {
        eat(&(n as u64).to_le_bytes());
    }
    for set in [&m.cell_xyz, &m.edge_xyz, &m.vertex_xyz] {
        for p in set.iter() {
            for c in p {
                eat(&c.to_bits().to_le_bytes());
            }
        }
    }
    for set in [&m.mesh_density, &m.weights_on_edge, &m.dc_edge, &m.dv_edge, &m.angle_edge, &m.area_cell,
                &m.area_triangle, &m.kite_areas_on_vertex] {
        for v in set.iter() {
            eat(&v.to_bits().to_le_bytes());
        }
    }
    eat(&m.nominal_min_dc.to_bits().to_le_bytes());
    for set in [&m.n_edges_on_cell, &m.cells_on_cell, &m.edges_on_cell, &m.vertices_on_cell, &m.cells_on_edge,
                &m.vertices_on_edge, &m.cells_on_vertex, &m.edges_on_vertex, &m.n_edges_on_edge,
                &m.edges_on_edge] {
        for v in set.iter() {
            eat(&v.to_le_bytes());
        }
    }
    h
}

/// A Goldberg sphere turned off the poles (an edge on a pole has no angleEdge).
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

/// A tilted Goldberg sphere pulled toward one point, so the cells have
/// unequal sizes and irregular rings (a stand-in for a variable mesh).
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

fn derive_of(points: &[V3]) -> (MpasMesh, Rings) {
    let rings = delaunay_rings(points).unwrap();
    let density = (0..points.len()).map(|i| 1.0 / (1.0 + (i % 7) as f64)).collect();
    let mesh = MpasMesh::derive(points.to_vec(), density, &rings, 0.01).unwrap();
    (mesh, rings)
}

/// The canonical derivation's words, pinned before the row functions were
/// factored out for patch derivation (rw-mpas at origin/main 5bc599fa4).
#[test]
fn canonical_derive_words_are_unchanged() {
    let (uniform, _) = derive_of(&tilted(9));
    let (graded, _) = derive_of(&graded_points(11));
    let got = (words_hash(&uniform), words_hash(&graded));
    println!("uniform {:#018x} graded {:#018x}", got.0, got.1);
    // pinned where measured: libm's trigonometry is not the same words on every platform
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    assert_eq!(got, (0x3aad0a1f00395cf7, 0x72ecb26cb68bb687));
}

fn assert_same_words(a: &MpasMesh, b: &MpasMesh, what: &str) {
    assert_eq!(words_hash(a), words_hash(b), "{what}: words differ");
}

/// Old mesh, and a patched point set: every cell within `radius` (chord) of
/// `centre` is removed and replaced by its centre plus the midpoints of the
/// removed cells' mutual edges (a doubled crystal, as midpoint insertion seeds
/// it). Carried cells first, in old order.
fn refine_cap(points: &[V3], centre: V3, radius: f64) -> (MpasMesh, Vec<u32>, Vec<V3>) {
    let (old, rings) = derive_of(points);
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
        for &j in rings.ring(i) {
            if (j as usize) > i && inside(points[j as usize]) {
                let (a, b) = (points[i], points[j as usize]);
                new_points.push(unit([a[0] + b[0], a[1] + b[1], a[2] + b[2]]).unwrap());
            }
        }
    }
    (old, carried, new_points)
}

fn density_of(n: usize) -> Vec<f64> {
    (0..n).map(|i| 1.0 / (1.0 + (i % 7) as f64)).collect()
}

fn patched(old: &MpasMesh, carried: &[u32], points: Vec<V3>) -> (rw_mpas::mesh::derive::PatchEpoch, Rings) {
    let mut density = density_of(points.len());
    for (k, &o) in carried.iter().enumerate() {
        density[k] = old.mesh_density[o as usize];
    }
    let rings = MpasMesh::align_rings(old, carried, &delaunay_rings(&points).unwrap());
    let epoch = MpasMesh::derive_patch(old, carried, points, density, &rings).unwrap();
    (epoch, rings)
}

#[test]
fn numbered_derive_in_the_canonical_numbering_is_the_canonical_derive() {
    let points = graded_points(10);
    let (mesh, rings) = derive_of(&points);
    let numbering = rw_mpas::mesh::derive::Numbering {
        edge_keys: (0..mesh.n_edges).map(|e| [mesh.cells_on_edge[2 * e] as u32, mesh.cells_on_edge[2 * e + 1] as u32]).collect(),
        vertex_keys: (0..mesh.n_vertices).map(|v| [0, 1, 2].map(|s| mesh.cells_on_vertex[3 * v + s] as u32)).collect(),
    };
    let again = MpasMesh::derive_numbered(points.clone(), mesh.mesh_density.clone(), &rings, 0.01, &numbering).unwrap();
    assert_same_words(&mesh, &again, "canonical numbering");
    let mut short = numbering.clone();
    short.edge_keys.pop();
    assert!(MpasMesh::derive_numbered(points, mesh.mesh_density.clone(), &rings, 0.01, &short).is_err());
}

#[test]
fn a_refined_patch_derives_to_the_full_derivation_word_for_word() {
    for (tag, points, centre, radius) in [
        ("uniform", tilted(9), unit([0.6, 0.2, 0.77]).unwrap(), 0.35),
        ("graded", graded_points(11), unit([0.3, -0.5, 0.81]).unwrap(), 0.2),
        ("graded-far", graded_points(11), unit([-0.4, 0.7, -0.59]).unwrap(), 0.5),
    ] {
        let (old, carried, new_points) = refine_cap(&points, centre, radius);
        let added = new_points.len() - carried.len();
        assert!(added > 2 * (old.n_cells - carried.len()), "{tag}: the cap was refined");
        let (epoch, rings) = patched(&old, &carried, new_points.clone());
        let full = MpasMesh::derive_numbered(
            new_points, epoch.mesh.mesh_density.clone(), &rings, old.nominal_min_dc, &epoch.numbering,
        )
        .unwrap();
        assert_same_words(&epoch.mesh, &full, tag);
        // carried first, in old order; only a small part recomputed
        let m = &epoch.mesh;
        assert_eq!((m.n_edges, m.n_vertices), (3 * m.n_cells - 6, 2 * m.n_cells - 4), "{tag}: closed sphere");
        assert!(epoch.edge_from.windows(2).all(|w| w[1] < 0 || w[0] < w[1]), "{tag}: carried edges in old order");
        assert!(epoch.touched_cells.len() < m.n_cells / 3, "{tag}: {} of {} cells touched", epoch.touched_cells.len(), m.n_cells);
        // every untouched carried row is the old one
        let t: std::collections::HashSet<u32> = epoch.touched_cells.iter().copied().collect();
        for k in 0..carried.len() {
            if !t.contains(&(k as u32)) {
                assert_eq!(m.area_cell[k].to_bits(), old.area_cell[carried[k] as usize].to_bits());
            }
        }
        // an unrelaxed midpoint seed need not pass the quality gates (Lloyd and
        // surgery are C2's), but the patch derivation must reach the same verdict
        // as the full derivation of the same generators
        let limits = rw_mpas::mesh::validate::Limits::default;
        let verdict = |x: &MpasMesh| rw_mpas::mesh::validate::validate(x, limits()).map(|_| ()).map_err(|e| format!("{e}"));
        let (got, want) = (verdict(m), verdict(&full));
        let canonical = MpasMesh::derive(m.cell_xyz.clone(), m.mesh_density.clone(), &rings, old.nominal_min_dc).unwrap();
        assert_eq!(got, want, "{tag}: same validation verdict");
        assert_eq!(got.is_ok(), verdict(&canonical).is_ok(), "{tag}: the canonical numbering agrees");
        println!("{tag}: validate {:?}", got.as_ref().map_err(|e| &e[..e.len().min(90)]));
        println!("{tag}: {} -> {} cells, touched {} cells / {} edges / {} vertices", old.n_cells, m.n_cells,
                 epoch.touched_cells.len(), epoch.touched_edges.len(), epoch.touched_vertices.len());
    }
}

#[test]
fn an_empty_patch_is_the_old_mesh() {
    let points = graded_points(10);
    let (old, _) = derive_of(&points);
    let carried: Vec<u32> = (0..old.n_cells as u32).collect();
    let (epoch, _) = patched(&old, &carried, points);
    assert!(epoch.touched_cells.is_empty() && epoch.touched_edges.is_empty() && epoch.touched_vertices.is_empty());
    assert_same_words(&epoch.mesh, &old, "identity patch");
}

#[test]
fn a_carried_generator_may_not_move() {
    let points = graded_points(8);
    let (old, _) = derive_of(&points);
    let carried: Vec<u32> = (0..old.n_cells as u32).collect();
    let mut moved = points.clone();
    moved[5] = unit([moved[5][0] + 1e-12, moved[5][1], moved[5][2]]).unwrap();
    let rings = delaunay_rings(&moved).unwrap();
    let err = MpasMesh::derive_patch(&old, &carried, moved, old.mesh_density.clone(), &rings).unwrap_err();
    assert!(format!("{err}").contains("moved"), "{err}");
    let out_of_order = vec![1u32, 0];
    let err = MpasMesh::derive_patch(&old, &out_of_order, points, old.mesh_density.clone(), &rings).unwrap_err();
    assert!(format!("{err}").contains("strictly increasing"), "{err}");
}
