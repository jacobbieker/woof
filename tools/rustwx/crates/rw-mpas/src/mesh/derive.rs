//! Every MPAS grid-file field, derived from cell centres and their neighbour
//! rings alone.
//!
//! The input is the primal topology in CSR form -- for each cell, the ring of
//! neighbouring cells wound counter-clockwise seen from OUTSIDE the sphere --
//! plus the cell centres as unit vectors. Measured over every ring slot of both
//! published meshes with zero violations, that ring determines `edgesOnCell`,
//! `verticesOnCell`, `cellsOnEdge`, `verticesOnEdge`, `cellsOnVertex`,
//! `edgesOnVertex`, `nEdgesOnEdge`, `edgesOnEdge` and every metric exactly.
//!
//! Edges and vertices are numbered CANONICALLY: an edge is its unordered cell
//! pair `(a, b)` with `a < b`, a vertex its sorted cell triple, both sorted
//! lexicographically. A generator invents its own numbering, so grading one
//! against a published file's numbering would mark a correct generator wrong;
//! the canonical numbering is a pure function of the cell centres and removes
//! that entirely.

use rayon::prelude::*;

use crate::error::{MpasError, MpasResult};
use crate::mesh::geom::{
    self, V3, add, arc, circumcenter, cross, dot, east_north, polygon_area, sub, tangent_at,
    tri_area, unit,
};

/// The neighbour rings, CSR. `values[offsets[i]..offsets[i+1]]` is cell `i`'s
/// ring of neighbours in counter-clockwise order seen from outside the sphere.
#[derive(Debug, Clone, Default)]
pub struct Rings {
    pub offsets: Vec<u32>,
    pub values: Vec<u32>,
}

impl Rings {
    pub fn n_cells(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
    #[inline]
    pub fn ring(&self, i: usize) -> &[u32] {
        &self.values[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
    #[inline]
    pub fn degree(&self, i: usize) -> usize {
        (self.offsets[i + 1] - self.offsets[i]) as usize
    }
}

/// A complete MPAS mesh in this crate's own 0-based numbering.
///
/// Padding slots follow the rules measured on BOTH published meshes rather than
/// a tidier invention, so a reader written against upstream MPAS sees exactly
/// what it sees there: `cellsOnCell` repeats its last valid entry,
/// `edgesOnCell` holds the maximum of its valid entries, `verticesOnCell` and
/// `edgesOnEdge` hold the 1-based zero (stored here as -1), and
/// `weightsOnEdge` padding is exactly 0.0.
#[derive(Debug, Clone)]
pub struct MpasMesh {
    pub n_cells: usize,
    pub n_edges: usize,
    pub n_vertices: usize,
    pub max_edges: usize,
    pub max_edges2: usize,
    pub vertex_degree: usize,

    pub cell_xyz: Vec<V3>,
    pub edge_xyz: Vec<V3>,
    pub vertex_xyz: Vec<V3>,

    pub mesh_density: Vec<f64>,
    pub nominal_min_dc: f64,

    pub n_edges_on_cell: Vec<i32>,
    /// `n_cells * max_edges`, 0-based, padding = repeat of last valid.
    pub cells_on_cell: Vec<i32>,
    /// `n_cells * max_edges`, 0-based, padding = max of valid.
    pub edges_on_cell: Vec<i32>,
    /// `n_cells * max_edges`, 0-based, padding = -1.
    pub vertices_on_cell: Vec<i32>,
    /// `n_edges * 2`, 0-based. Order is an orientation lock with
    /// `vertices_on_edge`; see [`MpasMesh::derive`].
    pub cells_on_edge: Vec<i32>,
    /// `n_edges * 2`, 0-based.
    pub vertices_on_edge: Vec<i32>,
    /// `n_vertices * vertex_degree`, 0-based, ascending (the canonical triple).
    pub cells_on_vertex: Vec<i32>,
    /// `n_vertices * vertex_degree`, 0-based.
    pub edges_on_vertex: Vec<i32>,
    pub n_edges_on_edge: Vec<i32>,
    /// `n_edges * max_edges2`, 0-based, padding = -1.
    pub edges_on_edge: Vec<i32>,
    /// `n_edges * max_edges2`, padding exactly 0.0.
    pub weights_on_edge: Vec<f64>,

    pub dc_edge: Vec<f64>,
    pub dv_edge: Vec<f64>,
    pub angle_edge: Vec<f64>,
    pub area_cell: Vec<f64>,
    pub area_triangle: Vec<f64>,
    /// `n_vertices * vertex_degree`; slot `i` pairs with `cells_on_vertex[v][i]`.
    pub kite_areas_on_vertex: Vec<f64>,
}

/// The published convention for `maxEdges`, carried on both released meshes.
/// A mesh whose highest coordination number exceeds it grows the dimension
/// rather than truncating a ring.
const MAX_EDGES_FLOOR: usize = 10;

/// The ids of a mesh's edges and vertices: `edge_keys[e]` is edge `e`'s cell
/// pair `[a, b]` with `a < b`, `vertex_keys[v]` vertex `v`'s ascending cell
/// triple. [`MpasMesh::derive`] numbers them canonically (both lists sorted);
/// a patched epoch numbers its carried entities first, in their old order
/// ([`MpasMesh::derive_patch`]), and [`MpasMesh::derive_numbered`] derives a
/// whole mesh in any such numbering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Numbering {
    pub edge_keys: Vec<[u32; 2]>,
    pub vertex_keys: Vec<[u32; 3]>,
}

/// Key -> id. Canonical keys are their own sorted index; any other numbering
/// carries the sorted keys beside their ids.
struct KeyIndex<const N: usize> {
    sorted: Vec<[u32; N]>,
    ids: Option<Vec<u32>>,
}

impl<const N: usize> KeyIndex<N> {
    fn canonical(sorted: &[[u32; N]]) -> Self {
        KeyIndex { sorted: sorted.to_vec(), ids: None }
    }
    fn of(keys: &[[u32; N]]) -> Self {
        let mut pairs: Vec<([u32; N], u32)> =
            keys.iter().enumerate().map(|(i, k)| (*k, i as u32)).collect();
        pairs.par_sort_unstable();
        let (sorted, ids) = pairs.into_iter().unzip();
        KeyIndex { sorted, ids: Some(ids) }
    }
    #[inline]
    fn id(&self, key: &[u32; N]) -> Option<usize> {
        let at = self.sorted.binary_search(key).ok()?;
        Some(match &self.ids {
            None => at,
            Some(ids) => ids[at] as usize,
        })
    }
}

/// The rows of a patched epoch: where every new row came from, and which rows
/// were recomputed rather than carried.
#[derive(Debug, Clone)]
pub struct PatchEpoch {
    pub mesh: MpasMesh,
    pub numbering: Numbering,
    /// New id -> old id, or -1 for an entity the patch created.
    pub cell_from: Vec<i32>,
    pub edge_from: Vec<i32>,
    pub vertex_from: Vec<i32>,
    /// Rows recomputed by the derivation arithmetic; every other row is the
    /// old row with its ids renumbered.
    pub touched_cells: Vec<u32>,
    pub touched_edges: Vec<u32>,
    pub touched_vertices: Vec<u32>,
}

// ------------------------------------------------------------------ row arithmetic
//
// One function per output row, shared by the whole-mesh derivation and the
// patch derivation, so a recomputed patch row is the same arithmetic in the
// same order as the full derivation's row.

fn cell_row(
    i: usize,
    rings: &Rings,
    max_edges: usize,
    edge_of: &(impl Fn(u32, u32) -> Option<usize> + Sync),
    vertex_of: &(impl Fn([u32; 3]) -> Option<usize> + Sync),
    coc: &mut [i32],
    eoc: &mut [i32],
    voc: &mut [i32],
) {
    let ring = rings.ring(i);
    let deg = ring.len();
    let mut max_edge_here = -1i32;
    for j in 0..deg {
        let cur = ring[j];
        let e = edge_of(i as u32, cur).expect("every ring pair was enumerated");
        let prev = ring[(j + deg - 1) % deg];
        let v = vertex_of([i as u32, prev, cur]).expect("every ring triple was enumerated");
        coc[j] = cur as i32;
        eoc[j] = e as i32;
        voc[j] = v as i32;
        max_edge_here = max_edge_here.max(e as i32);
    }
    // Padding, reproducing the published rules exactly.
    let last_neighbour = coc[deg - 1];
    for j in deg..max_edges {
        coc[j] = last_neighbour;
        eoc[j] = max_edge_here;
        voc[j] = -1;
    }
}

fn edge_connectivity_row(
    key: &[u32; 2],
    rings: &Rings,
    vertices_on_cell: &[i32],
    max_edges: usize,
    coe: &mut [i32],
    voe: &mut [i32],
) {
    let c0 = key[0] as usize;
    let c1 = key[1];
    let ring = rings.ring(c0);
    let deg = ring.len();
    let j = ring
        .iter()
        .position(|&x| x == c1)
        .expect("the canonical edge came from this ring");
    // Walking counter-clockwise around c0, the vertex formed with the
    // PREVIOUS neighbour comes before the one formed with the NEXT, and
    // the tangential direction v0 -> v1 is the normal rotated +90
    // degrees, which is what the lock demands.
    coe[0] = c0 as i32;
    coe[1] = c1 as i32;
    voe[0] = vertices_on_cell[c0 * max_edges + j];
    voe[1] = vertices_on_cell[c0 * max_edges + (j + 1) % deg];
}

/// `None` when the row is whole; the open pair `(a, b, c)` otherwise.
fn vertex_connectivity_row(
    t: &[u32; 3],
    edge_of: &(impl Fn(u32, u32) -> Option<usize> + Sync),
    cov: &mut [i32],
    eov: &mut [i32],
) -> Option<(u32, u32, u32)> {
    for s in 0..3 {
        cov[s] = t[s] as i32;
    }
    let pairs = [(t[0], t[1]), (t[0], t[2]), (t[1], t[2])];
    for (s, (a, b)) in pairs.iter().enumerate() {
        match edge_of(*a, *b) {
            Some(e) => eov[s] = e as i32,
            None => return Some((*a, *b, t[2])),
        }
    }
    None
}

/// `(xyzEdge, dcEdge, dvEdge, angleEdge)`, or the failure code: 1 antipodal
/// cells, 2 edge on a pole.
fn edge_geometry_row(
    c0: usize,
    c1: usize,
    v0: usize,
    v1: usize,
    cell_xyz: &[V3],
    vertex_xyz: &[V3],
) -> Result<(V3, f64, f64, f64), u8> {
    let p0 = cell_xyz[c0];
    let p1 = cell_xyz[c1];
    // MEASURED: xyzEdge is the great-circle midpoint of the two CELL
    // CENTRES, not of the two vertices -- decided by 10 to 11 orders of
    // magnitude on both published meshes.
    let Some(m) = unit(add(p0, p1)) else {
        return Err(1);
    };
    let dc = arc(p0, p1);
    let dv = arc(vertex_xyz[v0], vertex_xyz[v1]);
    let Some(a) = edge_angle(m, p0, p1) else {
        return Err(2);
    };
    Ok((m, dc, dv, a))
}

#[allow(clippy::too_many_arguments)]
fn kite_row(
    v: usize,
    rings: &Rings,
    max_edges: usize,
    cells_on_vertex: &[i32],
    vertices_on_cell: &[i32],
    edges_on_cell: &[i32],
    cell_xyz: &[V3],
    edge_xyz: &[V3],
    vertex_xyz: &[V3],
    kav: &mut [f64],
) {
    for s in 0..3 {
        let c = cells_on_vertex[v * 3 + s] as usize;
        let deg = rings.degree(c);
        let base = c * max_edges;
        let j = (0..deg)
            .find(|&j| vertices_on_cell[base + j] == v as i32)
            .expect("the vertex triple contains this cell by construction");
        let e_before = edges_on_cell[base + (j + deg - 1) % deg] as usize;
        let e_after = edges_on_cell[base + j] as usize;
        let pv = vertex_xyz[v];
        let centre = cell_xyz[c];
        // The two halves share the (vertex, cell centre) diagonal and
        // are consistently wound, so the SUM is signed and its
        // magnitude is the kite area even when the quad is not convex.
        kav[s] = (tri_area(pv, edge_xyz[e_before], centre) + tri_area(pv, centre, edge_xyz[e_after])).abs();
    }
}

fn area_cell_row(
    i: usize,
    rings: &Rings,
    max_edges: usize,
    vertices_on_cell: &[i32],
    cells_on_vertex: &[i32],
    kite_areas_on_vertex: &[f64],
) -> f64 {
    let deg = rings.degree(i);
    let base = i * max_edges;
    let mut kite_buf: Vec<f64> = Vec::with_capacity(deg);
    for j in 0..deg {
        let v = vertices_on_cell[base + j] as usize;
        let slot = (0..3)
            .find(|&s| cells_on_vertex[v * 3 + s] == i as i32)
            .expect("the vertex triple contains this cell by construction");
        kite_buf.push(kite_areas_on_vertex[v * 3 + slot]);
    }
    nsum(&kite_buf)
}

/// The geometry a weights row reads.
struct WeightInputs<'a> {
    rings: &'a Rings,
    max_edges: usize,
    cells_on_edge: &'a [i32],
    edges_on_cell: &'a [i32],
    vertices_on_cell: &'a [i32],
    cells_on_vertex: &'a [i32],
    kite_areas_on_vertex: &'a [f64],
    area_cell: &'a [f64],
    dv_edge: &'a [f64],
    dc_edge: &'a [f64],
}

fn weights_row(e: usize, w: &WeightInputs<'_>, count: &mut i32, neighbours: &mut [i32], weights: &mut [f64]) {
    let cells_on_edge = w.cells_on_edge;
    let c0 = cells_on_edge[e * 2] as usize;
    let c1 = cells_on_edge[e * 2 + 1] as usize;
    let n0 = w.rings.degree(c0);
    let n1 = w.rings.degree(c1);
    *count = (n0 + n1) as i32 - 2;
    let mut slot = 0usize;
    for &c in &[c0, c1] {
        let n = w.rings.degree(c);
        let base = c * w.max_edges;
        let k = (0..n)
            .find(|&t| w.edges_on_cell[base + t] == e as i32)
            .expect("the edge is on both of its cells");
        let sign_c = |x: usize| -> f64 {
            if cells_on_edge[x * 2] == c as i32 {
                1.0
            } else {
                -1.0
            }
        };
        let sign_e = sign_c(e);
        // Running-kite closed form for the TRiSK/Thuburn tangential
        // reconstruction, solved to 1 ULP against both published
        // meshes. The kite is taken at VERTEX INDEX i, not i-1: the
        // off-by-one gives a 6.0e-02 error, which is large enough to
        // ruin a forecast and small enough to look like a mesh
        // difference. The l/d factors are folded into the stored
        // weight, so w = R * dvEdge[e'] / dcEdge[e].
        let mut run = 0.0f64;
        for i in 1..n {
            let er = w.edges_on_cell[base + (k + i) % n] as usize;
            let vr = w.vertices_on_cell[base + (k + i) % n] as usize;
            let kslot = (0..3)
                .find(|&s| w.cells_on_vertex[vr * 3 + s] == c as i32)
                .expect("the ring vertex belongs to this cell");
            run += w.kite_areas_on_vertex[vr * 3 + kslot];
            let wt = -sign_e * sign_c(er) * (run / w.area_cell[c] - 0.5) * w.dv_edge[er] / w.dc_edge[e];
            neighbours[slot] = er as i32;
            weights[slot] = wt;
            slot += 1;
        }
    }
    debug_assert_eq!(slot, *count as usize);
}

fn collinear_refusal(t: [u32; 3]) -> MpasError {
    MpasError::Refusal(format!(
        "cells {}, {} and {} are collinear on a great circle, so their Voronoi vertex is undefined; the dual edge through it would have no position and dvEdge no length",
        t[0], t[1], t[2]
    ))
}

fn open_vertex_refusal(v: usize, a: u32, b: u32, c: u32) -> MpasError {
    MpasError::Refusal(format!(
        "vertex {v} joins cells {a}, {b} and {c} but {a} and {b} share no edge; the dual mesh is not the dual of this primal mesh and every kite area would be taken over an open figure"
    ))
}

fn bad_edge_refusal(e: usize, c0: usize, c1: usize, code: u8) -> MpasError {
    if code == 1 {
        MpasError::Refusal(format!(
            "cells {c0} and {c1} are antipodal, so the edge between them has no midpoint; latEdge and lonEdge would be arbitrary and the wind rotation angle built on them meaningless"
        ))
    } else {
        MpasError::Refusal(format!(
            "edge {e} sits exactly on a pole, where the local east and north directions are undefined; angleEdge is the init-time wind rotation angle, so a wrong value there rotates the initial wind by an arbitrary amount at that edge"
        ))
    }
}

/// The ring checks every derivation runs first, and the mesh-wide widths.
/// Refuse a carried-id list that is not strictly increasing old ids, or
/// longer than the new epoch.
fn check_carried(old: &MpasMesh, carried: &[u32], n_cells: usize) -> MpasResult<()> {
    if carried.len() > n_cells || carried.windows(2).any(|w| w[0] >= w[1])
        || carried.last().is_some_and(|&c| c as usize >= old.n_cells)
    {
        return Err(MpasError::Refusal(format!(
            "carried cells must be strictly increasing old ids below {} and no more than the {n_cells} new cells: a carried cell out of order would flip the orientation of its carried edges",
            old.n_cells
        )));
    }
    Ok(())
}

fn check_inputs(cell_xyz: &[V3], mesh_density: &[f64], rings: &Rings) -> MpasResult<usize> {
    let n_cells = cell_xyz.len();
    if n_cells < 4 {
        return Err(MpasError::Refusal(format!(
            "a closed-sphere mesh needs at least 4 cells to have any Delaunay triangle at all; {n_cells} were given"
        )));
    }
    if rings.n_cells() != n_cells {
        return Err(MpasError::Refusal(format!(
            "{} neighbour rings for {n_cells} cell centres; the ring table and the centre table describe different meshes and every derived field would be indexed off the wrong one",
            rings.n_cells()
        )));
    }
    if mesh_density.len() != n_cells {
        return Err(MpasError::Refusal(format!(
            "{} meshDensity values for {n_cells} cells; MPAS scales its horizontal mixing by meshDensity, so a short table would apply one cell's diffusion length to another",
            mesh_density.len()
        )));
    }
    let min_deg = (0..n_cells).map(|i| rings.degree(i)).min().unwrap_or(0);
    if min_deg < 3 {
        let which = (0..n_cells).position(|i| rings.degree(i) == min_deg).unwrap_or(0);
        return Err(MpasError::Refusal(format!(
            "cell {which} has {min_deg} neighbours; a Voronoi cell with fewer than 3 has no polygon to take an area of, so areaCell and every mass budget built on it would be zero"
        )));
    }
    let max_deg = (0..n_cells).map(|i| rings.degree(i)).max().unwrap_or(0);
    Ok(max_deg.max(MAX_EDGES_FLOOR))
}

/// Canonical (sorted, deduplicated) edge and vertex keys of a ring table,
/// refusing a defective table on its first defect in cell order.
fn canonical_keys(rings: &Rings, n_cells: usize) -> MpasResult<(Vec<[u32; 2]>, Vec<[u32; 3]>)> {
    // PARALLEL (2026-10-16: no single-threaded stages; this block and
    // the loops below were 3.6 s on one thread at 2.6 M cells). The ring
    // table is screened for the defects the serial loop refuses in
    // parallel; a clean table takes the parallel path, whose keys are the
    // serial loop's keys (sorted and deduplicated either way), and a
    // defective one runs the serial loop, which refuses on the first
    // defect in cell order exactly as before.
    let defective = (0..n_cells).into_par_iter().any(|i| {
        rings.ring(i).iter().any(|&cur| {
            cur as usize >= n_cells || cur == i as u32 || !rings.ring(cur as usize).contains(&(i as u32))
        })
    });
    let (mut edge_keys, mut vertex_keys) = if !defective {
        let edge_keys: Vec<[u32; 2]> = (0..n_cells)
            .into_par_iter()
            .flat_map_iter(|i| rings.ring(i).iter().map(move |&cur| [(i as u32).min(cur), (i as u32).max(cur)]))
            .collect();
        let vertex_keys: Vec<[u32; 3]> = (0..n_cells)
            .into_par_iter()
            .flat_map_iter(|i| {
                let ring = rings.ring(i);
                let deg = ring.len();
                (0..deg).map(move |j| {
                    let mut t = [i as u32, ring[(j + deg - 1) % deg], ring[j]];
                    t.sort_unstable();
                    t
                })
            })
            .collect();
        (edge_keys, vertex_keys)
    } else {
        let mut edge_keys: Vec<[u32; 2]> = Vec::with_capacity(rings.values.len());
        let mut vertex_keys: Vec<[u32; 3]> = Vec::with_capacity(rings.values.len());
        for i in 0..n_cells {
            let ring = rings.ring(i);
            let deg = ring.len();
            for j in 0..deg {
                let cur = ring[j];
                if cur as usize >= n_cells {
                    return Err(MpasError::Refusal(format!(
                        "cell {i} ring slot {j} names cell {cur}, which is outside the {n_cells}-cell mesh; every connectivity array built from this ring would index past the end of the field arrays"
                    )));
                }
                let a = (i as u32).min(cur);
                let b = (i as u32).max(cur);
                if a == b {
                    return Err(MpasError::Refusal(format!(
                        "cell {i} lists itself as its own neighbour at ring slot {j}; that edge has zero length, so dcEdge would be 0 and the tangential weight formula divides by it"
                    )));
                }
                // The ring table has to be mutual before anything is built on
                // it. Without this the canonical enumeration produces an edge
                // whose first cell does not list its second, and every lookup
                // afterwards has to guess.
                if !rings.ring(cur as usize).contains(&(i as u32)) {
                    return Err(MpasError::Refusal(format!(
                        "cell {i} lists {cur} as a neighbour but {cur} does not list {i}: the neighbour relation is not mutual, so the edge between them would carry a flux out of one cell that never arrives in the other"
                    )));
                }
                edge_keys.push([a, b]);
                let prev = ring[(j + deg - 1) % deg];
                let mut t = [i as u32, prev, cur];
                t.sort_unstable();
                vertex_keys.push(t);
            }
        }
        (edge_keys, vertex_keys)
    };
    edge_keys.par_sort_unstable();
    edge_keys.dedup();
    vertex_keys.par_sort_unstable();
    vertex_keys.dedup();
    Ok((edge_keys, vertex_keys))
}

impl MpasMesh {
    /// Derive every field from cell centres, densities and neighbour rings.
    ///
    /// `nominal_min_dc` is a GENERATOR STAMP in unit-sphere radians, not a
    /// measured minimum: the published variable mesh stamps 25.000 km while its
    /// finest achieved `dcEdge` is 17.893 km. It is carried, not checked.
    ///
    /// Edges and vertices are numbered CANONICALLY (see the module doc).
    pub fn derive(
        cell_xyz: Vec<V3>,
        mesh_density: Vec<f64>,
        rings: &Rings,
        nominal_min_dc: f64,
    ) -> MpasResult<MpasMesh> {
        let max_edges = check_inputs(&cell_xyz, &mesh_density, rings)?;
        let (edge_keys, vertex_keys) = canonical_keys(rings, cell_xyz.len())?;
        let edge_index = KeyIndex::canonical(&edge_keys);
        let vertex_index = KeyIndex::canonical(&vertex_keys);
        Self::derive_keyed(
            cell_xyz, mesh_density, rings, nominal_min_dc, max_edges, &edge_keys, &vertex_keys, &edge_index,
            &vertex_index,
        )
    }

    /// [`MpasMesh::derive`] in a given numbering: `numbering` must hold exactly
    /// the ring table's edges and vertices (each cell pair ascending, each
    /// triple ascending), in any order. Every row is the same arithmetic as the
    /// canonical derivation's row for the same entity.
    pub fn derive_numbered(
        cell_xyz: Vec<V3>,
        mesh_density: Vec<f64>,
        rings: &Rings,
        nominal_min_dc: f64,
        numbering: &Numbering,
    ) -> MpasResult<MpasMesh> {
        let max_edges = check_inputs(&cell_xyz, &mesh_density, rings)?;
        let (edge_keys, vertex_keys) = canonical_keys(rings, cell_xyz.len())?;
        let edge_index = KeyIndex::of(&numbering.edge_keys);
        let vertex_index = KeyIndex::of(&numbering.vertex_keys);
        if edge_index.sorted != edge_keys || vertex_index.sorted != vertex_keys {
            return Err(MpasError::Refusal(format!(
                "the numbering holds {} edges and {} vertices, and they are not the ring table's {} edges and {} vertices (each listed once); a row would be derived for an entity the mesh does not have, or one it has would get no row",
                numbering.edge_keys.len(),
                numbering.vertex_keys.len(),
                edge_keys.len(),
                vertex_keys.len()
            )));
        }
        Self::derive_keyed(
            cell_xyz, mesh_density, rings, nominal_min_dc, max_edges, &numbering.edge_keys,
            &numbering.vertex_keys, &edge_index, &vertex_index,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn derive_keyed(
        cell_xyz: Vec<V3>,
        mesh_density: Vec<f64>,
        rings: &Rings,
        nominal_min_dc: f64,
        max_edges: usize,
        edge_keys: &[[u32; 2]],
        vertex_keys: &[[u32; 3]],
        edge_index: &KeyIndex<2>,
        vertex_index: &KeyIndex<3>,
    ) -> MpasResult<MpasMesh> {
        let n_cells = cell_xyz.len();
        let n_edges_on_cell: Vec<i32> = (0..n_cells).map(|i| rings.degree(i) as i32).collect();
        let max_edges2 = 2 * max_edges;
        let vertex_degree = 3usize;
        let n_edges = edge_keys.len();
        let n_vertices = vertex_keys.len();

        let edge_of = |a: u32, b: u32| -> Option<usize> { edge_index.id(&[a.min(b), a.max(b)]) };
        let vertex_of = |mut t: [u32; 3]| -> Option<usize> {
            t.sort_unstable();
            vertex_index.id(&t)
        };

        // ------------------------------------------------------ cell connectivity
        // Every loop from here to the areas is one independent row per cell,
        // edge or vertex, so each runs as a parallel loop over disjoint output
        // rows: the same arithmetic per row, the same bits on any thread count.
        // Where the serial loop could refuse, the parallel loop records the
        // failure and the lowest failing row is refused, with the serial
        // loop's own message.
        let mut cells_on_cell = vec![0i32; n_cells * max_edges];
        let mut edges_on_cell = vec![0i32; n_cells * max_edges];
        let mut vertices_on_cell = vec![-1i32; n_cells * max_edges];
        cells_on_cell
            .par_chunks_mut(max_edges)
            .zip(edges_on_cell.par_chunks_mut(max_edges))
            .zip(vertices_on_cell.par_chunks_mut(max_edges))
            .enumerate()
            .for_each(|(i, ((coc, eoc), voc))| cell_row(i, rings, max_edges, &edge_of, &vertex_of, coc, eoc, voc));

        // ------------------------------------------------------ edge connectivity
        //
        // ORIENTATION LOCK. `cellsOnEdge` order and `verticesOnEdge` order are
        // coupled: with n the tangent-projected normal c0 -> c1 and t the
        // tangent-projected v0 -> v1, (n x t) . r_edge must be positive on every
        // edge. Flip either one alone and the mesh still validates clean while
        // every tangential wind reconstruction runs backwards. This code fixes
        // c0 < c1 and then DERIVES the vertex order from the ring winding, so
        // the lock holds by construction rather than by a later check -- and the
        // check is still run, in `mesh::validate`, because nothing downstream
        // of this crate looks at it.
        let mut cells_on_edge = vec![0i32; n_edges * 2];
        let mut vertices_on_edge = vec![0i32; n_edges * 2];
        cells_on_edge
            .par_chunks_mut(2)
            .zip(vertices_on_edge.par_chunks_mut(2))
            .zip(edge_keys.par_iter())
            .for_each(|((coe, voe), key)| edge_connectivity_row(key, rings, &vertices_on_cell, max_edges, coe, voe));

        // ---------------------------------------------------- vertex connectivity
        let mut cells_on_vertex = vec![0i32; n_vertices * vertex_degree];
        let mut edges_on_vertex = vec![0i32; n_vertices * vertex_degree];
        // The three edges of the triple, in the order (ab, ac, bc). MPAS
        // derives its sign convention at run time from verticesOnEdge, so
        // this ordering is free; it is fixed here only so a mesh is
        // reproducible byte-for-byte between runs.
        let open_vertex = cells_on_vertex
            .par_chunks_mut(3)
            .zip(edges_on_vertex.par_chunks_mut(3))
            .zip(vertex_keys.par_iter())
            .enumerate()
            .map(|(v, ((cov, eov), t))| vertex_connectivity_row(t, &edge_of, cov, eov).map(|(a, b, c)| (v, a, b, c)))
            .find_first(|x| x.is_some())
            .flatten();
        if let Some((v, a, b, c)) = open_vertex {
            return Err(open_vertex_refusal(v, a, b, c));
        }

        // ------------------------------------------------------------- geometry
        let mut vertex_xyz = vec![[0.0f64; 3]; n_vertices];
        let collinear = vertex_xyz
            .par_iter_mut()
            .zip(vertex_keys.par_iter())
            .map(|(out, t)| {
                match circumcenter(cell_xyz[t[0] as usize], cell_xyz[t[1] as usize], cell_xyz[t[2] as usize]) {
                    Some(x) => {
                        *out = x;
                        None
                    }
                    None => Some(*t),
                }
            })
            .find_first(|x| x.is_some())
            .flatten();
        if let Some(t) = collinear {
            return Err(collinear_refusal(t));
        }

        let mut edge_xyz = vec![[0.0f64; 3]; n_edges];
        let mut dc_edge = vec![0.0f64; n_edges];
        let mut dv_edge = vec![0.0f64; n_edges];
        let mut angle_edge = vec![0.0f64; n_edges];
        let bad_edge = edge_xyz
            .par_iter_mut()
            .zip(dc_edge.par_iter_mut())
            .zip(dv_edge.par_iter_mut())
            .zip(angle_edge.par_iter_mut())
            .enumerate()
            .map(|(e, (((exyz, dc), dv), ang))| {
                let c0 = cells_on_edge[e * 2] as usize;
                let c1 = cells_on_edge[e * 2 + 1] as usize;
                let v0 = vertices_on_edge[e * 2] as usize;
                let v1 = vertices_on_edge[e * 2 + 1] as usize;
                match edge_geometry_row(c0, c1, v0, v1, &cell_xyz, &vertex_xyz) {
                    Ok((m, d, l, a)) => {
                        *exyz = m;
                        *dc = d;
                        *dv = l;
                        *ang = a;
                        None
                    }
                    Err(code) => Some((e, c0, c1, code)),
                }
            })
            .find_first(|x| x.is_some())
            .flatten();
        if let Some((e, c0, c1, code)) = bad_edge {
            return Err(bad_edge_refusal(e, c0, c1, code));
        }

        // ------------------------------------------------ areas and kite partition
        // MEASURED on both published files: `areaCell` is the SUM OF ITS OWN
        // KITES and `areaTriangle` is the sum of the vertex's three kites, both
        // bit-exact (max relative gap 0.000e+00). Taking the kites as the
        // primitive and summing them makes the partition exact by construction
        // rather than exact to within whatever two independent triangulations of
        // the same cell happen to agree on -- which was measured at 7.9e-11, far
        // too coarse for a mass budget that has to close over a whole forecast.
        // The independent spherical-polygon area is still computed, and
        // `mesh::validate` refuses if the two decompositions disagree.
        // Kite of cell c at vertex v: the quadrilateral (vertex, edge_before,
        // cell centre, edge_after) at the ring slot j where c meets v, as two
        // spherical triangles. Computed per VERTEX row in parallel (each row
        // is written once, by exactly the arithmetic the per-cell loop used),
        // then each cell sums its own kites in ring order, so areaCell is the
        // same sum in the same order. Slot s of kiteAreasOnVertex pairs with
        // cellsOnVertex[v][s], and cellsOnVertex is the ascending triple.
        let mut kite_areas_on_vertex = vec![0.0f64; n_vertices * vertex_degree];
        kite_areas_on_vertex.par_chunks_mut(3).enumerate().for_each(|(v, kav)| {
            kite_row(
                v, rings, max_edges, &cells_on_vertex, &vertices_on_cell, &edges_on_cell, &cell_xyz, &edge_xyz,
                &vertex_xyz, kav,
            )
        });
        let mut area_cell = vec![0.0f64; n_cells];
        area_cell.par_iter_mut().enumerate().for_each(|(i, area)| {
            *area = area_cell_row(i, rings, max_edges, &vertices_on_cell, &cells_on_vertex, &kite_areas_on_vertex)
        });
        // MEASURED: areaTriangle is the SUM OF ITS OWN THREE KITES, not the
        // spherical excess of the three cell centres. On the published
        // variable mesh those two differ by up to 3.53e-03 relative, and it
        // is not an obtuse-triangle effect.
        let area_triangle: Vec<f64> = kite_areas_on_vertex.par_chunks(3).map(|k| k[0] + k[1] + k[2]).collect();

        // -------------------------------------------- tangential stencil + weights
        let mut n_edges_on_edge = vec![0i32; n_edges];
        let mut edges_on_edge = vec![-1i32; n_edges * max_edges2];
        let mut weights_on_edge = vec![0.0f64; n_edges * max_edges2];
        let inputs = WeightInputs {
            rings,
            max_edges,
            cells_on_edge: &cells_on_edge,
            edges_on_cell: &edges_on_cell,
            vertices_on_cell: &vertices_on_cell,
            cells_on_vertex: &cells_on_vertex,
            kite_areas_on_vertex: &kite_areas_on_vertex,
            area_cell: &area_cell,
            dv_edge: &dv_edge,
            dc_edge: &dc_edge,
        };
        // Each edge owns one output row. Keep both cell walks and their sums
        // in their original order while independent edges run concurrently.
        n_edges_on_edge
            .par_iter_mut()
            .zip(edges_on_edge.par_chunks_mut(max_edges2))
            .zip(weights_on_edge.par_chunks_mut(max_edges2))
            .enumerate()
            .for_each(|(e, ((count, neighbours), weights))| weights_row(e, &inputs, count, neighbours, weights));

        Ok(MpasMesh {
            n_cells,
            n_edges,
            n_vertices,
            max_edges,
            max_edges2,
            vertex_degree,
            cell_xyz,
            edge_xyz,
            vertex_xyz,
            mesh_density,
            nominal_min_dc,
            n_edges_on_cell,
            cells_on_cell,
            edges_on_cell,
            vertices_on_cell,
            cells_on_edge,
            vertices_on_edge,
            cells_on_vertex,
            edges_on_vertex,
            n_edges_on_edge,
            edges_on_edge,
            weights_on_edge,
            dc_edge,
            dv_edge,
            angle_edge,
            area_cell,
            area_triangle,
            kite_areas_on_vertex,
        })
    }

    /// Rotate every carried cell's new ring to start where its old ring
    /// started, when that neighbour is still in it.
    ///
    /// A ring's starting slot is free (MPAS fixes none), but it orders
    /// `edgesOnCell` and the sum that makes `areaCell`, so a triangulation
    /// rebuilt from scratch would mark nearly every cell changed. `carried[k]`
    /// is the old id of new cell `k` for `k < carried.len()`; new cells follow.
    pub fn align_rings(old: &MpasMesh, carried: &[u32], rings: &Rings) -> MpasResult<Rings> {
        let n = rings.n_cells();
        check_carried(old, carried, n)?;
        let new_of_old = new_of_old(old.n_cells, carried);
        let mut values = Vec::with_capacity(rings.values.len());
        for k in 0..n {
            let ring = rings.ring(k);
            let start = if k < carried.len() {
                let first_old = old.cells_on_cell[carried[k] as usize * old.max_edges];
                let first_new = new_of_old[first_old as usize];
                ring.iter().position(|&c| first_new >= 0 && c == first_new as u32).unwrap_or(0)
            } else {
                0
            };
            values.extend(ring[start..].iter().chain(ring[..start].iter()));
        }
        Ok(Rings { offsets: rings.offsets.clone(), values })
    }

    /// A mesh epoch after a patch: the generators outside the patch are the
    /// old ones, bit for bit, and only the rows the patch touches are derived.
    ///
    /// * `carried[k]` is the old id of new cell `k` for `k < carried.len()`,
    ///   strictly increasing (carried cells keep their relative order, so every
    ///   carried edge keeps `c0 < c1` and every carried triple its order);
    ///   the patch's new cells follow.
    /// * `cell_xyz` and `mesh_density` cover every new cell; a carried cell's
    ///   centre must be its old centre's exact words.
    /// * `rings` is the new epoch's whole ring table (align it with
    ///   [`MpasMesh::align_rings`] first).
    /// * needs: `old` came from [`MpasMesh::derive`], `derive_numbered` or
    ///   `derive_patch` (its tables are not re-checked).
    ///
    /// A carried cell whose ring (in old ids, from the same starting slot) is
    /// unchanged is UNTOUCHED: its rows, and the rows of every edge and vertex
    /// whose cells are all untouched, are the old rows with ids renumbered.
    /// Every other row is recomputed by the arithmetic [`MpasMesh::derive`]
    /// uses. Carried edges and vertices are numbered first, in their old order,
    /// then the patch's new ones canonically. The result equals
    /// [`MpasMesh::derive_numbered`] on the same inputs and numbering, word for
    /// word (`tests/mesh_derive_patch.rs`).
    pub fn derive_patch(
        old: &MpasMesh,
        carried: &[u32],
        cell_xyz: Vec<V3>,
        mesh_density: Vec<f64>,
        rings: &Rings,
    ) -> MpasResult<PatchEpoch> {
        let max_edges = check_inputs(&cell_xyz, &mesh_density, rings)?;
        let n_cells = cell_xyz.len();
        let n_carried = carried.len();
        check_carried(old, carried, n_cells)?;
        if let Some(k) = (0..n_carried).find(|&k| {
            let (a, b) = (cell_xyz[k], old.cell_xyz[carried[k] as usize]);
            (0..3).any(|d| a[d].to_bits() != b[d].to_bits())
        }) {
            return Err(MpasError::Refusal(format!(
                "carried cell {k} (old {}) moved: a carried generator is the old one bit for bit, or its rows are not the old rows",
                carried[k]
            )));
        }
        // every pair is mutual and in range before anything is looked up
        let defective = (0..n_cells).into_par_iter().find_first(|&i| {
            rings.ring(i).iter().any(|&cur| {
                cur as usize >= n_cells || cur == i as u32 || !rings.ring(cur as usize).contains(&(i as u32))
            })
        });
        if let Some(i) = defective {
            return Err(MpasError::Refusal(format!(
                "cell {i}'s new ring names a cell out of range, itself, or a cell that does not name it back; the patch's ring table is not a triangulation"
            )));
        }
        let cell_new = new_of_old(old.n_cells, carried);
        let ring_old = |o: usize| &old.cells_on_cell[o * old.max_edges..o * old.max_edges + old.n_edges_on_cell[o] as usize];

        // ------------------------------------------------------ touched cells
        let touched: Vec<bool> = (0..n_cells)
            .into_par_iter()
            .map(|k| {
                if k >= n_carried {
                    return true;
                }
                let before = ring_old(carried[k] as usize);
                let now = rings.ring(k);
                before.len() != now.len()
                    || before.iter().zip(now).any(|(&o, &c)| cell_new[o as usize] != c as i64)
            })
            .collect();

        // ------------------------------------------------------ numbering
        let pair_in = |a: u32, b: u32| rings.ring(a as usize).contains(&b);
        // a triangle every corner's ring agrees on
        let triangle_in = |t: [u32; 3]| {
            (0..3).all(|s| {
                let (c, p, q) = (t[s], t[(s + 1) % 3], t[(s + 2) % 3]);
                let ring = rings.ring(c as usize);
                let deg = ring.len();
                (0..deg).any(|j| {
                    let (x, y) = (ring[j], ring[(j + 1) % deg]);
                    (x == p && y == q) || (x == q && y == p)
                })
            })
        };
        let mut edge_from: Vec<i32> = Vec::with_capacity(3 * n_cells);
        let mut edge_keys: Vec<[u32; 2]> = Vec::with_capacity(3 * n_cells);
        let mut edge_new = vec![-1i64; old.n_edges];
        for e in 0..old.n_edges {
            let (a, b) = (cell_new[old.cells_on_edge[2 * e] as usize], cell_new[old.cells_on_edge[2 * e + 1] as usize]);
            if a >= 0 && b >= 0 && pair_in(a as u32, b as u32) {
                edge_new[e] = edge_keys.len() as i64;
                edge_keys.push([a as u32, b as u32]);
                edge_from.push(e as i32);
            }
        }
        let mut vertex_from: Vec<i32> = Vec::with_capacity(2 * n_cells);
        let mut vertex_keys: Vec<[u32; 3]> = Vec::with_capacity(2 * n_cells);
        let mut vertex_new = vec![-1i64; old.n_vertices];
        for v in 0..old.n_vertices {
            let t = [0, 1, 2].map(|s| cell_new[old.cells_on_vertex[3 * v + s] as usize]);
            if t.iter().all(|&c| c >= 0) {
                let t = t.map(|c| c as u32);
                if triangle_in(t) {
                    vertex_new[v] = vertex_keys.len() as i64;
                    vertex_keys.push(t);
                    vertex_from.push(v as i32);
                }
            }
        }
        let carried_edges = KeyIndex::canonical(&{
            let mut k = edge_keys.clone();
            k.par_sort_unstable();
            k
        });
        let carried_vertices = KeyIndex::canonical(&{
            let mut k = vertex_keys.clone();
            k.par_sort_unstable();
            k
        });
        let mut fresh_edges: Vec<[u32; 2]> = Vec::new();
        let mut fresh_vertices: Vec<[u32; 3]> = Vec::new();
        for k in (0..n_cells).filter(|&k| touched[k]) {
            let ring = rings.ring(k);
            let deg = ring.len();
            for j in 0..deg {
                let key = [(k as u32).min(ring[j]), (k as u32).max(ring[j])];
                if carried_edges.id(&key).is_none() {
                    fresh_edges.push(key);
                }
                let mut t = [k as u32, ring[(j + deg - 1) % deg], ring[j]];
                t.sort_unstable();
                if carried_vertices.id(&t).is_none() {
                    fresh_vertices.push(t);
                }
            }
        }
        fresh_edges.par_sort_unstable();
        fresh_edges.dedup();
        fresh_vertices.par_sort_unstable();
        fresh_vertices.dedup();
        if let Some(t) = fresh_vertices.iter().find(|&&t| !triangle_in(t)) {
            return Err(MpasError::Refusal(format!(
                "triangle {t:?} is in one cell's ring but not in another corner's; the patch's ring table is not a triangulation"
            )));
        }
        edge_from.extend(std::iter::repeat(-1).take(fresh_edges.len()));
        edge_keys.extend(fresh_edges);
        vertex_from.extend(std::iter::repeat(-1).take(fresh_vertices.len()));
        vertex_keys.extend(fresh_vertices);
        let numbering = Numbering { edge_keys, vertex_keys };
        let edge_index = KeyIndex::of(&numbering.edge_keys);
        let vertex_index = KeyIndex::of(&numbering.vertex_keys);
        let edge_of = |a: u32, b: u32| -> Option<usize> { edge_index.id(&[a.min(b), a.max(b)]) };
        let vertex_of = |mut t: [u32; 3]| -> Option<usize> {
            t.sort_unstable();
            vertex_index.id(&t)
        };
        let n_edges = numbering.edge_keys.len();
        let n_vertices = numbering.vertex_keys.len();
        // a row is recomputed when any of its cells is touched, and always for
        // an entity the patch created (which has no old row to carry)
        let edge_touched: Vec<bool> = numbering
            .edge_keys
            .par_iter()
            .zip(edge_from.par_iter())
            .map(|(k, &from)| from < 0 || touched[k[0] as usize] || touched[k[1] as usize])
            .collect();
        let vertex_touched: Vec<bool> = numbering
            .vertex_keys
            .par_iter()
            .zip(vertex_from.par_iter())
            .map(|(t, &from)| from < 0 || t.iter().any(|&c| touched[c as usize]))
            .collect();
        // an untouched row names only carried entities; one that does not is a
        // ring table that disagrees with the old mesh about an untouched cell
        let renumber = |map: &[i64], id: i32| -> i32 { if id < 0 { -1 } else { map[id as usize] as i32 } };
        let cell_map: Vec<i64> = cell_new.clone();

        // ------------------------------------------------------ cells
        let max_edges2 = 2 * max_edges;
        let n_edges_on_cell: Vec<i32> = (0..n_cells).map(|i| rings.degree(i) as i32).collect();
        let mut cells_on_cell = vec![0i32; n_cells * max_edges];
        let mut edges_on_cell = vec![0i32; n_cells * max_edges];
        let mut vertices_on_cell = vec![-1i32; n_cells * max_edges];
        let lost = cells_on_cell
            .par_chunks_mut(max_edges)
            .zip(edges_on_cell.par_chunks_mut(max_edges))
            .zip(vertices_on_cell.par_chunks_mut(max_edges))
            .enumerate()
            .map(|(k, ((coc, eoc), voc))| {
                if touched[k] {
                    cell_row(k, rings, max_edges, &edge_of, &vertex_of, coc, eoc, voc);
                    return false;
                }
                let o = carried[k] as usize;
                let deg = old.n_edges_on_cell[o] as usize;
                let base = o * old.max_edges;
                let mut max_edge_here = -1i32;
                for j in 0..deg {
                    coc[j] = renumber(&cell_map, old.cells_on_cell[base + j]);
                    eoc[j] = renumber(&edge_new, old.edges_on_cell[base + j]);
                    voc[j] = renumber(&vertex_new, old.vertices_on_cell[base + j]);
                    max_edge_here = max_edge_here.max(eoc[j]);
                }
                for j in deg..max_edges {
                    coc[j] = coc[deg - 1];
                    eoc[j] = max_edge_here;
                    voc[j] = -1;
                }
                coc[..deg].iter().chain(&eoc[..deg]).chain(&voc[..deg]).any(|&x| x < 0)
            })
            .find_first(|&x| x);
        if lost.is_some() {
            return Err(MpasError::Refusal(
                "an untouched cell names an edge or vertex the new ring table no longer has; the ring table and the old mesh disagree outside the patch".to_string(),
            ));
        }

        // ------------------------------------------------------ edges and vertices
        let mut cells_on_edge = vec![0i32; n_edges * 2];
        let mut vertices_on_edge = vec![0i32; n_edges * 2];
        cells_on_edge
            .par_chunks_mut(2)
            .zip(vertices_on_edge.par_chunks_mut(2))
            .enumerate()
            .for_each(|(e, (coe, voe))| {
                if edge_touched[e] {
                    edge_connectivity_row(&numbering.edge_keys[e], rings, &vertices_on_cell, max_edges, coe, voe);
                } else {
                    let o = edge_from[e] as usize;
                    for s in 0..2 {
                        coe[s] = renumber(&cell_map, old.cells_on_edge[2 * o + s]);
                        voe[s] = renumber(&vertex_new, old.vertices_on_edge[2 * o + s]);
                    }
                }
            });
        let mut cells_on_vertex = vec![0i32; n_vertices * 3];
        let mut edges_on_vertex = vec![0i32; n_vertices * 3];
        let open_vertex = cells_on_vertex
            .par_chunks_mut(3)
            .zip(edges_on_vertex.par_chunks_mut(3))
            .enumerate()
            .map(|(v, (cov, eov))| {
                if vertex_touched[v] {
                    vertex_connectivity_row(&numbering.vertex_keys[v], &edge_of, cov, eov).map(|(a, b, c)| (v, a, b, c))
                } else {
                    let o = vertex_from[v] as usize;
                    for s in 0..3 {
                        cov[s] = renumber(&cell_map, old.cells_on_vertex[3 * o + s]);
                        eov[s] = renumber(&edge_new, old.edges_on_vertex[3 * o + s]);
                    }
                    None
                }
            })
            .find_first(|x| x.is_some())
            .flatten();
        if let Some((v, a, b, c)) = open_vertex {
            return Err(open_vertex_refusal(v, a, b, c));
        }

        // ------------------------------------------------------ geometry
        let mut vertex_xyz = vec![[0.0f64; 3]; n_vertices];
        let collinear = vertex_xyz
            .par_iter_mut()
            .enumerate()
            .map(|(v, out)| {
                if !vertex_touched[v] {
                    *out = old.vertex_xyz[vertex_from[v] as usize];
                    return None;
                }
                let t = numbering.vertex_keys[v];
                match circumcenter(cell_xyz[t[0] as usize], cell_xyz[t[1] as usize], cell_xyz[t[2] as usize]) {
                    Some(x) => {
                        *out = x;
                        None
                    }
                    None => Some(t),
                }
            })
            .find_first(|x| x.is_some())
            .flatten();
        if let Some(t) = collinear {
            return Err(collinear_refusal(t));
        }
        let mut edge_xyz = vec![[0.0f64; 3]; n_edges];
        let mut dc_edge = vec![0.0f64; n_edges];
        let mut dv_edge = vec![0.0f64; n_edges];
        let mut angle_edge = vec![0.0f64; n_edges];
        let bad_edge = edge_xyz
            .par_iter_mut()
            .zip(dc_edge.par_iter_mut())
            .zip(dv_edge.par_iter_mut())
            .zip(angle_edge.par_iter_mut())
            .enumerate()
            .map(|(e, (((exyz, dc), dv), ang))| {
                if !edge_touched[e] {
                    let o = edge_from[e] as usize;
                    *exyz = old.edge_xyz[o];
                    *dc = old.dc_edge[o];
                    *dv = old.dv_edge[o];
                    *ang = old.angle_edge[o];
                    return None;
                }
                let c0 = cells_on_edge[e * 2] as usize;
                let c1 = cells_on_edge[e * 2 + 1] as usize;
                let v0 = vertices_on_edge[e * 2] as usize;
                let v1 = vertices_on_edge[e * 2 + 1] as usize;
                match edge_geometry_row(c0, c1, v0, v1, &cell_xyz, &vertex_xyz) {
                    Ok((m, d, l, a)) => {
                        *exyz = m;
                        *dc = d;
                        *dv = l;
                        *ang = a;
                        None
                    }
                    Err(code) => Some((e, c0, c1, code)),
                }
            })
            .find_first(|x| x.is_some())
            .flatten();
        if let Some((e, c0, c1, code)) = bad_edge {
            return Err(bad_edge_refusal(e, c0, c1, code));
        }

        // ------------------------------------------------------ areas
        let mut kite_areas_on_vertex = vec![0.0f64; n_vertices * 3];
        kite_areas_on_vertex.par_chunks_mut(3).enumerate().for_each(|(v, kav)| {
            if vertex_touched[v] {
                kite_row(
                    v, rings, max_edges, &cells_on_vertex, &vertices_on_cell, &edges_on_cell, &cell_xyz, &edge_xyz,
                    &vertex_xyz, kav,
                );
            } else {
                let o = vertex_from[v] as usize;
                kav.copy_from_slice(&old.kite_areas_on_vertex[3 * o..3 * o + 3]);
            }
        });
        let mut area_cell = vec![0.0f64; n_cells];
        area_cell.par_iter_mut().enumerate().for_each(|(k, area)| {
            *area = if touched[k] {
                area_cell_row(k, rings, max_edges, &vertices_on_cell, &cells_on_vertex, &kite_areas_on_vertex)
            } else {
                old.area_cell[carried[k] as usize]
            }
        });
        let area_triangle: Vec<f64> = kite_areas_on_vertex
            .par_chunks(3)
            .enumerate()
            .map(|(v, k)| if vertex_touched[v] { k[0] + k[1] + k[2] } else { old.area_triangle[vertex_from[v] as usize] })
            .collect();

        // ------------------------------------------------------ weights
        let mut n_edges_on_edge = vec![0i32; n_edges];
        let mut edges_on_edge = vec![-1i32; n_edges * max_edges2];
        let mut weights_on_edge = vec![0.0f64; n_edges * max_edges2];
        let inputs = WeightInputs {
            rings,
            max_edges,
            cells_on_edge: &cells_on_edge,
            edges_on_cell: &edges_on_cell,
            vertices_on_cell: &vertices_on_cell,
            cells_on_vertex: &cells_on_vertex,
            kite_areas_on_vertex: &kite_areas_on_vertex,
            area_cell: &area_cell,
            dv_edge: &dv_edge,
            dc_edge: &dc_edge,
        };
        n_edges_on_edge
            .par_iter_mut()
            .zip(edges_on_edge.par_chunks_mut(max_edges2))
            .zip(weights_on_edge.par_chunks_mut(max_edges2))
            .enumerate()
            .for_each(|(e, ((count, neighbours), weights))| {
                if edge_touched[e] {
                    weights_row(e, &inputs, count, neighbours, weights);
                } else {
                    let o = edge_from[e] as usize;
                    let n = old.n_edges_on_edge[o] as usize;
                    *count = n as i32;
                    let base = o * old.max_edges2;
                    for s in 0..n {
                        neighbours[s] = renumber(&edge_new, old.edges_on_edge[base + s]);
                        weights[s] = old.weights_on_edge[base + s];
                    }
                }
            });

        let touched_cells = (0..n_cells as u32).filter(|&k| touched[k as usize]).collect();
        let touched_edges = (0..n_edges as u32).filter(|&e| edge_touched[e as usize]).collect();
        let touched_vertices = (0..n_vertices as u32).filter(|&v| vertex_touched[v as usize]).collect();
        let cell_from = (0..n_cells).map(|k| if k < n_carried { carried[k] as i32 } else { -1 }).collect();
        let mesh = MpasMesh {
            n_cells,
            n_edges,
            n_vertices,
            max_edges,
            max_edges2,
            vertex_degree: 3,
            cell_xyz,
            edge_xyz,
            vertex_xyz,
            mesh_density,
            nominal_min_dc: old.nominal_min_dc,
            n_edges_on_cell,
            cells_on_cell,
            edges_on_cell,
            vertices_on_cell,
            cells_on_edge,
            vertices_on_edge,
            cells_on_vertex,
            edges_on_vertex,
            n_edges_on_edge,
            edges_on_edge,
            weights_on_edge,
            dc_edge,
            dv_edge,
            angle_edge,
            area_cell,
            area_triangle,
            kite_areas_on_vertex,
        };
        Ok(PatchEpoch {
            mesh,
            numbering,
            cell_from,
            edge_from,
            vertex_from,
            touched_cells,
            touched_edges,
            touched_vertices,
        })
    }

    /// The spherical-polygon area of every cell, taken independently of the
    /// kite decomposition that produced `area_cell`. Two triangulations of the
    /// same region: if they disagree, the cell's vertex ring is not the
    /// boundary of the region its kites tile, and the mesh is not a Voronoi
    /// tessellation of its own generators.
    pub fn polygon_areas(&self) -> Vec<f64> {
        (0..self.n_cells)
            .into_par_iter()
            .map(|i| {
                let deg = self.n_edges_on_cell[i] as usize;
                let ring: Vec<V3> = (0..deg)
                    .map(|j| self.vertex_xyz[self.vertices_on_cell[i * self.max_edges + j] as usize])
                    .collect();
                polygon_area(&ring)
            })
            .collect()
    }

    /// Hexagon across-flats spacing of every cell, in metres.
    ///
    /// `sqrt(2 * areaCell / sqrt(3)) * R` -- NOT `dcEdge` and NOT
    /// `sqrt(areaCell)`. This is the metric this program's published resolution
    /// figures are quoted in; a receipt that used a different one would silently
    /// disagree with every number already on the record.
    pub fn spacing_m(&self) -> Vec<f64> {
        self.area_cell
            .par_iter()
            .map(|&a| (2.0 * a / 3f64.sqrt()).sqrt() * geom::EARTH_RADIUS_M)
            .collect()
    }
}

/// `angleEdge`: the angle of the edge normal, measured counter-clockwise from
/// local east at the edge point.
///
/// `atan2(n.north, n.east)`, with `n` the tangent-projected direction from
/// `cellsOnEdge[e][0]` to `cellsOnEdge[e][1]` at the edge location. Three
/// competing forms were ruled out by measurement -- all three sat about pi/2
/// away on average. MPAS uses this angle to rotate the initial wind into the
/// edge frame, and the port's own validator only checks `|angleEdge| <= pi`, so
/// a wrong value here is invisible downstream and rotates every initial wind.
fn edge_angle(at: V3, from: V3, to: V3) -> Option<f64> {
    let (east, north) = east_north(at)?;
    let n = tangent_at(at, sub(to, from));
    let n = unit(n)?;
    Some(dot(n, north).atan2(dot(n, east)))
}

/// Orientation of one edge: `(n x t) . r_edge`, which the mesh requires to be
/// positive on every edge. Exposed so the validator and the tests measure the
/// same quantity as the constructor.
pub fn edge_orientation(mesh: &MpasMesh, e: usize) -> f64 {
    let c0 = mesh.cells_on_edge[e * 2] as usize;
    let c1 = mesh.cells_on_edge[e * 2 + 1] as usize;
    let v0 = mesh.vertices_on_edge[e * 2] as usize;
    let v1 = mesh.vertices_on_edge[e * 2 + 1] as usize;
    let r = mesh.edge_xyz[e];
    let n = tangent_at(r, sub(mesh.cell_xyz[c1], mesh.cell_xyz[c0]));
    let t = tangent_at(r, sub(mesh.vertex_xyz[v1], mesh.vertex_xyz[v0]));
    let (n, t) = match (unit(n), unit(t)) {
        (Some(n), Some(t)) => (n, t),
        _ => return 0.0,
    };
    dot(cross(n, t), r)
}

/// Signed cosine of the angle between an edge's primal and dual great circles.
/// Zero on a perfectly orthogonal (SCVT) mesh; the published meshes read
/// 5.34e-13 and 5.07e-13.
pub fn edge_nonorthogonality(mesh: &MpasMesh, e: usize) -> f64 {
    let c0 = mesh.cells_on_edge[e * 2] as usize;
    let c1 = mesh.cells_on_edge[e * 2 + 1] as usize;
    let v0 = mesh.vertices_on_edge[e * 2] as usize;
    let v1 = mesh.vertices_on_edge[e * 2 + 1] as usize;
    let r = mesh.edge_xyz[e];
    let n = tangent_at(r, sub(mesh.cell_xyz[c1], mesh.cell_xyz[c0]));
    let t = tangent_at(r, sub(mesh.vertex_xyz[v1], mesh.vertex_xyz[v0]));
    match (unit(n), unit(t)) {
        (Some(n), Some(t)) => dot(n, t),
        _ => 1.0,
    }
}

/// Neumaier compensated sum. Plain accumulation over 160,000 cell areas loses
/// enough low bits to blur the `4*pi` sphere-closure check the emit gate rests
/// on, so every global sum in this module goes through here.
pub fn nsum(values: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for &v in values {
        let t = sum + v;
        if sum.abs() >= v.abs() {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Old cell id -> new id (-1 for a cell the patch removed).
fn new_of_old(n_old: usize, carried: &[u32]) -> Vec<i64> {
    let mut map = vec![-1i64; n_old];
    for (k, &o) in carried.iter().enumerate() {
        if (o as usize) < n_old {
            map[o as usize] = k as i64;
        }
    }
    map
}

/// Chord distance, re-exported so callers measuring point agreement do not
/// reach for an angle and hit `acos`'s 2.1e-8 rad floor.
pub use geom::chord as point_gap;
