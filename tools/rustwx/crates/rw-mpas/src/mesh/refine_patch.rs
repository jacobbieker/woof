//! In-run AMR patch generator (hex AMR C2): a density change -> a new mesh epoch.
//!
//! Needs: hex-amr-design §1.2(a), §1.3, §2, §15, §16.1; TH43e §5 (lineage field names).
//! Papers: Du, Faber and Gunzburger 1999 (SIAM Rev. 41, CVT); Ringler et al. 2010 (JCP 229, TRiSK).
//!
//! Pipeline: band = cells whose requested spacing changes + `halo_rings`; `fixed_rings` beyond are
//! frozen (carried bit for bit, rings re-derived); `context_rings` beyond those close the local
//! triangulation. Seeding per doubling: midpoint insertion (refine) or a maximal-independent-set
//! deletion (`mis_delete`, coarsen). Then band-only Lloyd, coordination repair and a fixed-topology
//! sliver polish, the spliced rings, and [`MpasMesh::derive_patch`]. A fresh lineage pops to the
//! stored epoch it replaced (G3). Every failure is a named [`PatchRefusal`]; nothing panics on input.
//!
//! Deterministic: every parallel step is an ordered collect of per-cell arithmetic; insertion,
//! deletion and polish run in a fixed serial order. Same inputs -> same words on any thread count.
//! Without `[hex_amr]` nothing here runs: the full-mesh generator is untouched.

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::MpasError;
use crate::mesh::density::{Coverage, DensityField, MeshSpec};
use crate::mesh::derive::{MpasMesh, PatchEpoch, Rings};
use crate::mesh::geom::{EARTH_RADIUS_M, V3, add, arc, chord, cross, dot, east_north, from_lat_lon, orient3d, scale, sub, unit};
use crate::mesh::hull::{Triangulation, delaunay_triangulation, repair_or_rebuild};
use crate::mesh::polish::largest_angle;
use crate::mesh::ramp::{Grading, RampField, RampOptions};
use crate::mesh::raster::PreparedRaster;
use crate::mesh::validate::{self, Limits};

/// Default ramp, cells per factor of 2 (§16.1 warn bound).
pub const TRANSITION_CELLS_DEFAULT: u32 = 32;
/// Steepest admitted ramp (§16.1 refuse bound): below this is refused.
pub const TRANSITION_CELLS_MIN: u32 = 24;
/// dv/dc admission floor (§1.3).
pub const ADMISSION_FLOOR: f64 = 0.02;
/// Schema tag of `lineage.json`.
pub const SCHEMA: &str = "woof.hex.amr_patch/1";

// ------------------------------------------------------------------ request

/// Sign of a patch: `refine` (finer than the field it sits on) or `quiet` (coarser, below base).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchKind {
    Refine,
    Quiet,
}

/// One patch: a disc of diameter `size_km` at `dx_km`, its ramp inside the disc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Patch {
    pub id: String,
    pub kind: PatchKind,
    pub centre_lat: f64,
    pub centre_lon: f64,
    pub size_km: f64,
    #[serde(default)]
    pub margin_km: f64,
    pub dx_km: f64,
}

/// The density delta of one adapt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Change {
    Add(Patch),
    Remove(String),
}

/// Generator knobs; defaults are the design's.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PatchOptions {
    pub halo_rings: usize,
    pub fixed_rings: usize,
    pub context_rings: usize,
    /// Insert a midpoint where the edge is this many target spacings long.
    pub insert_ratio: f64,
    /// Delete (MIS) where the cell is under this fraction of its target spacing.
    pub delete_ratio: f64,
    pub max_doubling_passes: usize,
    pub sweeps_per_pass: usize,
    /// Lloyd stop: band mean delta/h <= max(this, replaced band's baseline).
    pub lloyd_tolerance: f64,
    pub max_sweeps: usize,
    pub omega: f64,
    /// Polish target for the band's worst signed dv/dc and 2 cos(largest angle).
    pub polish_target: f64,
    pub polish_rounds: usize,
    /// Largest polish displacement from the relaxed position, in local spacings.
    pub polish_cap: f64,
    /// dv/dc gate on the touched edges; never below [`ADMISSION_FLOOR`].
    pub admission_floor: f64,
    /// Measure only: a failed quality gate is recorded in `quality.gate_failures`, not refused.
    pub report_only: bool,
}

impl Default for PatchOptions {
    fn default() -> Self {
        PatchOptions {
            halo_rings: 2,
            fixed_rings: 3,
            context_rings: 3,
            insert_ratio: std::f64::consts::SQRT_2,
            delete_ratio: (2.0f64 / 3.0).sqrt(),
            max_doubling_passes: 24,
            sweeps_per_pass: 12,
            lloyd_tolerance: 1e-3,
            max_sweeps: 1500,
            omega: 1.4,
            polish_target: 0.2,
            polish_rounds: 12,
            polish_cap: 0.12,
            admission_floor: ADMISSION_FLOOR,
            report_only: false,
        }
    }
}

/// One adapt's request: the base field, the patches live in the old epoch, and the change.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchRequest {
    /// The base mesh's spec (the field every patch sits on).
    pub base: serde_json::Value,
    /// 1: the spec's prepared steps; 2: geometry 2's ramp.
    #[serde(default = "one")]
    pub base_geometry: u32,
    #[serde(default)]
    pub live: Vec<Patch>,
    pub change: Change,
    #[serde(default = "default_cells")]
    pub transition_cells: u32,
    pub dx_min_km: f64,
    #[serde(default)]
    pub dx_max_km: Option<f64>,
    /// sha256 of the base epoch, when the old epoch is not the base.
    #[serde(default)]
    pub base_epoch: Option<String>,
    #[serde(default)]
    pub parent_patch_id: Option<String>,
    #[serde(default)]
    pub source_look: Option<i64>,
    #[serde(default)]
    pub options: PatchOptions,
}

fn one() -> u32 {
    1
}
fn default_cells() -> u32 {
    TRANSITION_CELLS_DEFAULT
}

/// The stored pre-adapt epoch and its lineage record, for a pop.
pub struct PopSource<'a> {
    pub lineage: &'a PatchRecord,
    pub before: &'a MpasMesh,
}

/// A patch the run does not use: the adapt is skipped and recorded.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PatchRefusal {
    pub code: &'static str,
    pub message: String,
}

impl std::fmt::Display for PatchRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "refused [{}]: {}", self.code, self.message)
    }
}

fn refuse<T>(code: &'static str, message: impl Into<String>) -> Result<T, PatchRefusal> {
    Err(PatchRefusal { code, message: message.into() })
}

fn internal(code: &'static str) -> impl Fn(MpasError) -> PatchRefusal {
    move |e| PatchRefusal { code, message: e.to_string() }
}

// ------------------------------------------------------------------ field

/// `ramp_km` of `woof.hex.refine_amr`: the sum of the ramp cells' spacings, fine end first, at
/// `cells` per doubling, at least one doubling.
pub fn ramp_km(dx_from_km: f64, dx_to_km: f64, cells: u32) -> f64 {
    let (fine, coarse) = if dx_from_km <= dx_to_km { (dx_from_km, dx_to_km) } else { (dx_to_km, dx_from_km) };
    let doublings = (coarse / fine).log2().max(1.0);
    let n = (cells as f64 * doublings).ceil() as i32;
    let growth = 2f64.powf(1.0 / cells as f64);
    fine * (growth.powi(n) - 1.0) / (growth - 1.0)
}

#[derive(Debug, Clone)]
struct Cone {
    kind: PatchKind,
    centre: V3,
    r_in: f64,
    r_out: f64,
    dx_m: f64,
    from_m: f64,
}

impl Cone {
    #[inline]
    fn apply(&self, h: f64, p: V3) -> f64 {
        let d = arc(self.centre, p);
        if d >= self.r_out {
            return h;
        }
        let c = if d <= self.r_in {
            self.dx_m
        } else {
            self.dx_m + (self.from_m - self.dx_m) * (d - self.r_in) / (self.r_out - self.r_in)
        };
        match self.kind {
            PatchKind::Refine => h.min(c),
            PatchKind::Quiet => h.max(c),
        }
    }
}

/// The run's field: the base, then each live patch in order (refine = min, quiet = max), with
/// `meshDensity = (dx_min / h)^4`.
pub struct AmrField {
    base: Grading,
    cones: Vec<Cone>,
    dx_min_m: f64,
}

impl AmrField {
    /// The run's `dx_min` (m), the `meshDensity` normaliser.
    pub fn dx_min_m(&self) -> f64 {
        self.dx_min_m
    }
}

impl DensityField for AmrField {
    fn density(&self, p: V3) -> f64 {
        (self.dx_min_m / self.spacing_m(p)).powi(4)
    }
    fn spacing_m(&self, p: V3) -> f64 {
        self.cones.iter().fold(self.base.spacing_m(p), |h, c| c.apply(h, p))
    }
    fn variation_probes(&self, budget: usize, out: &mut Vec<V3>) -> Coverage {
        for c in &self.cones {
            let (e, n) = east_north(c.centre).unwrap_or(([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
            for k in 0..64 {
                let t = k as f64 * std::f64::consts::TAU / 64.0;
                let dir = add(scale(e, t.cos()), scale(n, t.sin()));
                for r in [c.r_in, 0.5 * (c.r_in + c.r_out), c.r_out] {
                    if let Some(p) = unit(add(scale(c.centre, r.cos()), scale(dir, r.sin()))) {
                        out.push(p);
                    }
                }
            }
        }
        self.base.variation_probes(budget, out)
    }
    fn certified_peak_per_cell(&self) -> f64 {
        self.base.certified_peak_per_cell()
    }
    fn exact_quadrature_rasters(&self) -> Vec<std::sync::Arc<PreparedRaster>> {
        self.base.exact_quadrature_rasters()
    }
}

fn base_spec(req: &PatchRequest) -> Result<MeshSpec, PatchRefusal> {
    let text = serde_json::to_string(&req.base).map_err(|e| PatchRefusal { code: "input", message: e.to_string() })?;
    let spec = MeshSpec::from_json(&text).map_err(internal("input"))?;
    spec.check().map_err(internal("input"))?;
    if !matches!(req.base_geometry, 1 | 2) {
        return refuse("input", format!("base_geometry {} is not 1 or 2", req.base_geometry));
    }
    Ok(spec)
}

fn grading(spec: &MeshSpec, geometry: u32) -> Grading {
    if geometry == 2 && !spec.regions.is_empty() {
        Grading::Ramp(RampField::from_spec_with(spec, RampOptions::default()))
    } else {
        Grading::Steps(spec.prepared())
    }
}

fn cone_of(p: &Patch, base: &Grading, cells: u32) -> Result<(Cone, f64, f64), PatchRefusal> {
    if !(p.size_km > 0.0 && p.dx_km > 0.0 && p.size_km.is_finite() && p.dx_km.is_finite()) {
        return refuse("input", format!("patch {} needs a positive size_km and dx_km", p.id));
    }
    if !(p.margin_km >= 0.0 && p.margin_km.is_finite()) {
        return refuse("input", format!("patch {} margin_km must be finite and >= 0, got {}", p.id, p.margin_km));
    }
    let centre = from_lat_lon(p.centre_lat.to_radians(), p.centre_lon.to_radians());
    let from_km = base.spacing_m(centre) / 1000.0;
    let ramp = ramp_km(p.dx_km, from_km, cells);
    if ramp >= 0.5 * p.size_km {
        return refuse(
            "ramp_does_not_fit",
            format!(
                "patch {}: the {ramp:.0} km ramp from {:.3} km to {:.3} km at transition_cells {cells} does not fit inside a {:.0} km patch (needs size_km > {:.0})",
                p.id, p.dx_km, from_km, p.size_km, 2.0 * ramp
            ),
        );
    }
    let r_out = 0.5 * p.size_km * 1000.0 / EARTH_RADIUS_M;
    let r_in = r_out - ramp * 1000.0 / EARTH_RADIUS_M;
    Ok((Cone { kind: p.kind, centre, r_in, r_out, dx_m: p.dx_km * 1000.0, from_m: from_km * 1000.0 }, ramp, from_km))
}

fn field_of(spec: &MeshSpec, geometry: u32, patches: &[Patch], cells: u32, dx_min_km: f64) -> Result<AmrField, PatchRefusal> {
    let base = grading(spec, geometry);
    let cones = patches.iter().map(|p| cone_of(p, &base, cells).map(|c| c.0)).collect::<Result<Vec<_>, _>>()?;
    Ok(AmrField { base, cones, dx_min_m: dx_min_km * 1000.0 })
}

// ------------------------------------------------------------------ hashes

fn h_dims(h: &mut Sha256, tag: &str, n: usize) {
    h.update((tag.len() as u64).to_le_bytes());
    h.update(tag.as_bytes());
    h.update((n as u64).to_le_bytes());
}
fn h_f64(h: &mut Sha256, tag: &str, v: &[f64]) {
    h_dims(h, tag, v.len());
    for x in v {
        h.update(x.to_bits().to_le_bytes());
    }
}
fn h_v3(h: &mut Sha256, tag: &str, v: &[V3]) {
    h_dims(h, tag, v.len() * 3);
    for p in v {
        for x in p {
            h.update(x.to_bits().to_le_bytes());
        }
    }
}
fn h_i32(h: &mut Sha256, tag: &str, v: &[i32]) {
    h_dims(h, tag, v.len());
    for x in v {
        h.update(x.to_le_bytes());
    }
}
fn hex(h: Sha256) -> String {
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Canonical epoch hash, `sha256:<hex>`. Each array is fed as (name length u64, name, element
/// count u64, elements little-endian; f64 as IEEE bits, ids 0-based i32), in this order:
/// dims `[nCells, nEdges, nVertices, maxEdges, maxEdges2, vertexDegree]` (u64), `xyzCell`,
/// `xyzEdge`, `xyzVertex` (x,y,z per entity), `meshDensity`, `nominalMinDc`, `dcEdge`, `dvEdge`,
/// `angleEdge`, `areaCell`, `areaTriangle`, `kiteAreasOnVertex`, `weightsOnEdge`, then
/// `nEdgesOnCell`, `cellsOnCell`, `edgesOnCell`, `verticesOnCell`, `cellsOnEdge`,
/// `verticesOnEdge`, `cellsOnVertex`, `edgesOnVertex`, `nEdgesOnEdge`, `edgesOnEdge`.
/// Unit sphere, padding slots as stored. Order-sensitive: it names one numbering of one mesh.
pub fn epoch_hash(m: &MpasMesh) -> String {
    let mut h = Sha256::new();
    h.update(b"woof.hex.amr.epoch/1");
    h_dims(&mut h, "dims", 6);
    for n in [m.n_cells, m.n_edges, m.n_vertices, m.max_edges, m.max_edges2, m.vertex_degree] {
        h.update((n as u64).to_le_bytes());
    }
    h_v3(&mut h, "xyzCell", &m.cell_xyz);
    h_v3(&mut h, "xyzEdge", &m.edge_xyz);
    h_v3(&mut h, "xyzVertex", &m.vertex_xyz);
    h_f64(&mut h, "meshDensity", &m.mesh_density);
    h_f64(&mut h, "nominalMinDc", &[m.nominal_min_dc]);
    for (t, v) in [
        ("dcEdge", &m.dc_edge),
        ("dvEdge", &m.dv_edge),
        ("angleEdge", &m.angle_edge),
        ("areaCell", &m.area_cell),
        ("areaTriangle", &m.area_triangle),
        ("kiteAreasOnVertex", &m.kite_areas_on_vertex),
        ("weightsOnEdge", &m.weights_on_edge),
    ] {
        h_f64(&mut h, t, v);
    }
    for (t, v) in [
        ("nEdgesOnCell", &m.n_edges_on_cell),
        ("cellsOnCell", &m.cells_on_cell),
        ("edgesOnCell", &m.edges_on_cell),
        ("verticesOnCell", &m.vertices_on_cell),
        ("cellsOnEdge", &m.cells_on_edge),
        ("verticesOnEdge", &m.vertices_on_edge),
        ("cellsOnVertex", &m.cells_on_vertex),
        ("edgesOnVertex", &m.edges_on_vertex),
        ("nEdgesOnEdge", &m.n_edges_on_edge),
        ("edgesOnEdge", &m.edges_on_edge),
    ] {
        h_i32(&mut h, t, v);
    }
    format!("sha256:{}", hex(h))
}

/// Operator hashes (`sha256:<hex>`, same framing as [`epoch_hash`]):
/// * `W`: `weightsOnEdge` (nEdges x maxEdges2, padding 0.0 as stored).
/// * `Wt`: the transpose of W as CSR over target edges e' ascending: `Wt.offsets` (i32, nEdges+1),
///   `Wt.rows` (source e ascending per row), `Wt.values` (W[e][e'] bits); built from
///   `nEdgesOnEdge`, `edgesOnEdge`, `weightsOnEdge`.
/// * `dual`: `areaTriangle`, `kiteAreasOnVertex`, `cellsOnVertex`, `edgesOnVertex`, `dvEdge`.
/// * `trisk`: `nEdgesOnEdge`, `edgesOnEdge`, `weightsOnEdge`, `dcEdge`, `dvEdge`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorHashes {
    #[serde(rename = "W")]
    pub w: String,
    #[serde(rename = "Wt")]
    pub wt: String,
    pub dual: String,
    pub trisk: String,
}

pub fn operator_hashes(m: &MpasMesh) -> OperatorHashes {
    let fin = |f: &dyn Fn(&mut Sha256), tag: &[u8]| {
        let mut h = Sha256::new();
        h.update(tag);
        f(&mut h);
        format!("sha256:{}", hex(h))
    };
    let w = fin(&|h| h_f64(h, "weightsOnEdge", &m.weights_on_edge), b"woof.hex.amr.W/1");
    let me2 = m.max_edges2;
    let mut cols: Vec<Vec<(i32, f64)>> = vec![Vec::new(); m.n_edges];
    for e in 0..m.n_edges {
        for s in 0..m.n_edges_on_edge[e] as usize {
            let f = m.edges_on_edge[e * me2 + s] as usize;
            cols[f].push((e as i32, m.weights_on_edge[e * me2 + s]));
        }
    }
    let mut offsets = Vec::with_capacity(m.n_edges + 1);
    let (mut rows, mut values) = (Vec::new(), Vec::new());
    offsets.push(0i32);
    for c in cols.iter_mut() {
        c.sort_by(|a, b| a.0.cmp(&b.0));
        for &(e, v) in c.iter() {
            rows.push(e);
            values.push(v);
        }
        offsets.push(rows.len() as i32);
    }
    let wt = fin(
        &|h| {
            h_i32(h, "Wt.offsets", &offsets);
            h_i32(h, "Wt.rows", &rows);
            h_f64(h, "Wt.values", &values);
        },
        b"woof.hex.amr.Wt/1",
    );
    let dual = fin(
        &|h| {
            h_f64(h, "areaTriangle", &m.area_triangle);
            h_f64(h, "kiteAreasOnVertex", &m.kite_areas_on_vertex);
            h_i32(h, "cellsOnVertex", &m.cells_on_vertex);
            h_i32(h, "edgesOnVertex", &m.edges_on_vertex);
            h_f64(h, "dvEdge", &m.dv_edge);
        },
        b"woof.hex.amr.dual/1",
    );
    let trisk = fin(
        &|h| {
            h_i32(h, "nEdgesOnEdge", &m.n_edges_on_edge);
            h_i32(h, "edgesOnEdge", &m.edges_on_edge);
            h_f64(h, "weightsOnEdge", &m.weights_on_edge);
            h_f64(h, "dcEdge", &m.dc_edge);
            h_f64(h, "dvEdge", &m.dv_edge);
        },
        b"woof.hex.amr.trisk/1",
    );
    OperatorHashes { w, wt, dual, trisk }
}

fn ids_hash(tag: &str, v: &[i32]) -> String {
    let mut h = Sha256::new();
    h_i32(&mut h, tag, v);
    format!("sha256:{}", hex(h))
}
fn f64_hash(tag: &str, v: &[f64]) -> String {
    let mut h = Sha256::new();
    h_f64(&mut h, tag, v);
    format!("sha256:{}", hex(h))
}
fn v3_hash(tag: &str, v: &[V3]) -> String {
    let mut h = Sha256::new();
    h_v3(&mut h, tag, v);
    format!("sha256:{}", hex(h))
}

/// sha256 of the C1 maps, in file order: cell_from, edge_from, vertex_from, touched_cells,
/// touched_edges, touched_vertices (i32 framing as [`epoch_hash`]), then the epoch hash string.
pub fn artefact_hash(maps: &PatchMaps, epoch: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"woof.hex.amr.patch_artefact/1");
    for (t, v) in maps.named() {
        h_i32(&mut h, t, &v);
    }
    h.update(epoch.as_bytes());
    format!("sha256:{}", hex(h))
}

// ------------------------------------------------------------------ result

/// The C1 maps: new id -> old id (-1 created) and the recomputed rows (new ids, ascending).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchMaps {
    pub cell_from: Vec<i32>,
    pub edge_from: Vec<i32>,
    pub vertex_from: Vec<i32>,
    pub touched_cells: Vec<u32>,
    pub touched_edges: Vec<u32>,
    pub touched_vertices: Vec<u32>,
}

impl PatchMaps {
    fn of(e: &PatchEpoch) -> PatchMaps {
        PatchMaps {
            cell_from: e.cell_from.clone(),
            edge_from: e.edge_from.clone(),
            vertex_from: e.vertex_from.clone(),
            touched_cells: e.touched_cells.clone(),
            touched_edges: e.touched_edges.clone(),
            touched_vertices: e.touched_vertices.clone(),
        }
    }
    /// The six maps as (file stem, i32 words), in file order.
    pub fn named(&self) -> [(&'static str, Vec<i32>); 6] {
        let u = |v: &[u32]| v.iter().map(|&x| x as i32).collect::<Vec<i32>>();
        [
            ("cell_from", self.cell_from.clone()),
            ("edge_from", self.edge_from.clone()),
            ("vertex_from", self.vertex_from.clone()),
            ("touched_cells", u(&self.touched_cells)),
            ("touched_edges", u(&self.touched_edges)),
            ("touched_vertices", u(&self.touched_vertices)),
        ]
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lineage {
    pub fresh: bool,
    pub popped: bool,
    /// `midpoint` or `mis_delete` (for a pop: the seeding the stale path would have used).
    pub seeding: String,
    pub doublings: u32,
    pub lloyd_iters: usize,
    /// sha256 of the frozen ring's generators (old ids ascending, xyz bits).
    pub frozen_ring: String,
    /// sha256 of the band's pre-adapt generators (old ids ascending, xyz bits).
    pub band_before: String,
    pub band_before_count: usize,
    pub seeding_passes: usize,
    pub inserted: usize,
    pub deleted: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HashCount {
    pub hash: String,
    pub count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Footprint {
    pub centre_lat: f64,
    pub centre_lon: f64,
    pub size_km: f64,
    pub margin_km: f64,
    pub dx_km: f64,
    pub dx_from_km: f64,
    pub transition_cells: u32,
    pub ramp_km: f64,
    /// New-epoch ids of the regenerated cells (`cell_from == -1`), ascending.
    pub band_cells: HashCount,
    /// New-epoch ids of the cells inside the patch disc, ascending.
    pub area_cells: HashCount,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DensityRecord {
    /// `amr_cone/1`: base field, then each live patch (refine = min, quiet = max) of a cone flat
    /// at dx_km to r_in and linear in spacing to dx_from_km at size_km/2.
    pub kind: String,
    pub params: serde_json::Value,
    /// sha256 of `band_values.f64`: the new field's spacing (m) at each band cell, band order.
    pub band_values: String,
}

/// Quality of the generated band (what the §1.3 gates read).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PatchQuality {
    pub band_min_dv_over_dc: f64,
    pub band_min_dv_over_dc_before_polish: f64,
    pub band_max_angle_deg: f64,
    pub band_obtuse_triangles: usize,
    pub band_mean_delta_over_h: f64,
    pub band_max_delta_over_h: f64,
    pub baseline_mean_delta_over_h: f64,
    pub mesh_min_dv_over_dc: f64,
    pub trisk_antisymmetry: f64,
    pub trisk_geostrophic: f64,
    pub euler: bool,
    pub coordination: Vec<(usize, usize)>,
    pub polish_moves: usize,
    /// The polish ladder goal reached (local quality floor aimed at; 0 when none held).
    pub polish_goal: f64,
    pub seconds: f64,
    /// Gates that failed under `report_only` (empty on every admitted patch).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gate_failures: Vec<String>,
}

/// One adapt's record: the TH43e §5 lineage/footprint/density/epoch fields C2 fills.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchRecord {
    pub schema: String,
    pub patch_id: String,
    pub parent_patch_id: Option<String>,
    /// `refine`, `release`, `coarsen_below_base`, `return_to_base`.
    pub kind: String,
    pub epoch_before: String,
    pub epoch_after: String,
    pub base_epoch: Option<String>,
    pub patch_artefact: String,
    pub operator_hashes: OperatorHashes,
    pub lineage: Lineage,
    pub footprint: Footprint,
    pub density: DensityRecord,
    pub source_look: Option<i64>,
    pub numerics: serde_json::Value,
    pub quality: PatchQuality,
    pub state_hash_pre: Option<String>,
    pub state_hash_post: Option<String>,
}

pub struct PatchResult {
    pub mesh: MpasMesh,
    pub maps: PatchMaps,
    pub record: PatchRecord,
    /// New field spacing (m) per band cell, `footprint.band_cells` order.
    pub band_values: Vec<f64>,
    pub band_cells: Vec<i32>,
    pub area_cells: Vec<i32>,
}

// ------------------------------------------------------------------ topology helpers

fn old_rings(m: &MpasMesh) -> Rings {
    let mut offsets = Vec::with_capacity(m.n_cells + 1);
    let mut values = Vec::with_capacity(m.n_cells * 6);
    offsets.push(0u32);
    for c in 0..m.n_cells {
        let n = m.n_edges_on_cell[c] as usize;
        values.extend(m.cells_on_cell[c * m.max_edges..c * m.max_edges + n].iter().map(|&x| x as u32));
        offsets.push(values.len() as u32);
    }
    Rings { offsets, values }
}

/// BFS ring depth from `seed` (0 for seeds), `usize::MAX` beyond `max_depth`.
fn depths(rings: &Rings, seed: &[bool], max_depth: usize) -> Vec<usize> {
    let mut d = vec![usize::MAX; seed.len()];
    let mut frontier: Vec<usize> = (0..seed.len()).filter(|&i| seed[i]).collect();
    for &i in &frontier {
        d[i] = 0;
    }
    for depth in 1..=max_depth {
        let mut next = Vec::new();
        for &c in &frontier {
            for &n in rings.ring(c) {
                if d[n as usize] == usize::MAX {
                    d[n as usize] = depth;
                    next.push(n as usize);
                }
            }
        }
        next.sort_unstable();
        frontier = next;
    }
    d
}

/// Circumcentre of a counter-clockwise (seen from outside) triangle, unoriented-safe.
#[inline]
fn occ(a: V3, b: V3, c: V3) -> Option<V3> {
    unit(cross(sub(b, a), sub(c, a)))
}

/// Signed dv/dc of the edge from cell `i` to its ring slot `k`: negative when the pair is not
/// locally Delaunay.
fn edge_q(p: &[V3], rings: &Rings, i: usize, k: usize) -> f64 {
    let ring = rings.ring(i);
    let deg = ring.len();
    let j = ring[k] as usize;
    let a = ring[(k + deg - 1) % deg] as usize;
    let b = ring[(k + 1) % deg] as usize;
    let (Some(u), Some(v), Some(n)) = (occ(p[i], p[a], p[j]), occ(p[i], p[j], p[b]), unit(cross(p[i], p[j]))) else {
        return f64::NEG_INFINITY;
    };
    let dc = chord(p[i], p[j]);
    if !(dc > 0.0) {
        return f64::NEG_INFINITY;
    }
    dot(sub(v, u), n) / dc
}

fn slot_of(rings: &Rings, i: usize, j: u32) -> Option<usize> {
    rings.ring(i).iter().position(|&x| x == j)
}

/// The worst of (signed dv/dc of every star and link edge, 2 cos(largest angle) of every star
/// triangle) around cell `i`.
fn local_quality(p: &[V3], rings: &Rings, i: usize) -> f64 {
    let ring = rings.ring(i);
    let deg = ring.len();
    let mut worst = f64::INFINITY;
    for k in 0..deg {
        worst = worst.min(edge_q(p, rings, i, k));
        let (a, b) = (ring[(k + deg - 1) % deg] as usize, ring[k] as usize);
        worst = worst.min(2.0 * largest_angle(p[i], p[a], p[b]).cos());
        if let Some(s) = slot_of(rings, a, b as u32) {
            worst = worst.min(edge_q(p, rings, a, s));
        }
    }
    worst
}

fn local_spacing(p: &[V3], rings: &Rings, i: usize) -> f64 {
    let ring = rings.ring(i);
    ring.iter().map(|&j| arc(p[i], p[j as usize])).sum::<f64>() / ring.len().max(1) as f64
}

fn voronoi_h(p: &[V3], rings: &Rings, i: usize) -> f64 {
    let ring = rings.ring(i);
    let deg = ring.len();
    let mut area = 0.0;
    let verts: Vec<V3> = (0..deg)
        .filter_map(|k| occ(p[i], p[ring[(k + deg - 1) % deg] as usize], p[ring[k] as usize]))
        .collect();
    for k in 0..verts.len() {
        area += crate::mesh::geom::tri_area(p[i], verts[k], verts[(k + 1) % verts.len()]);
    }
    (2.0 * area.abs() / 3f64.sqrt()).sqrt()
}

// ------------------------------------------------------------------ local working set

struct Local {
    pts: Vec<V3>,
    /// old id, or -1 for a generator the patch created
    label: Vec<i64>,
    moving: Vec<bool>,
    tri: Triangulation,
    rings: Rings,
}

impl Local {
    fn rebuild(&mut self) -> Result<(), PatchRefusal> {
        self.tri = delaunay_triangulation(&self.pts).map_err(internal("triangulation"))?;
        self.rings = self.tri.rings().map_err(internal("triangulation"))?;
        Ok(())
    }
    fn repair(&mut self) -> Result<(), PatchRefusal> {
        repair_or_rebuild(&self.pts, &mut self.tri).map_err(internal("triangulation"))?;
        self.rings = self.tri.rings().map_err(internal("triangulation"))?;
        Ok(())
    }
    fn moving_ids(&self) -> Vec<usize> {
        (0..self.pts.len()).filter(|&i| self.moving[i]).collect()
    }
    /// Lloyd sweeps on the moving generators; returns (sweeps, final mean, final max delta/h).
    fn lloyd<F: DensityField + Sync>(&mut self, field: &F, sweeps: usize, target: f64, omega: f64) -> Result<(usize, f64, f64), PatchRefusal> {
        self.lloyd_holding(field, sweeps, target, omega, None)
    }
    /// [`Local::lloyd`] with `hold[i]` generators measured but not moved.
    fn lloyd_holding<F: DensityField + Sync>(
        &mut self,
        field: &F,
        sweeps: usize,
        target: f64,
        omega: f64,
        hold: Option<&[bool]>,
    ) -> Result<(usize, f64, f64), PatchRefusal> {
        let ids = self.moving_ids();
        let mut last = (0usize, f64::INFINITY, f64::INFINITY);
        for s in 1..=sweeps {
            let step: Vec<(V3, f64)> =
                ids.par_iter().map(|&i| crate::mesh::lloyd::cell_step(&self.pts, &self.rings, field, i)).collect();
            let mean = step.iter().map(|x| x.1).sum::<f64>() / step.len().max(1) as f64;
            let worst = step.iter().map(|x| x.1).fold(0.0f64, f64::max);
            last = (s - 1, mean, worst);
            if mean <= target {
                return Ok(last);
            }
            for (&i, (c, _)) in ids.iter().zip(step.iter()) {
                if hold.is_some_and(|h| h[i]) {
                    continue;
                }
                let p = self.pts[i];
                self.pts[i] = if omega == 1.0 { *c } else { unit(add(p, scale(sub(*c, p), omega))).unwrap_or(*c) };
            }
            self.repair()?;
            last.0 = s;
        }
        let step: Vec<f64> = ids.par_iter().map(|&i| crate::mesh::lloyd::cell_step(&self.pts, &self.rings, field, i).1).collect();
        let mean = step.iter().sum::<f64>() / step.len().max(1) as f64;
        Ok((last.0, mean, step.iter().copied().fold(0.0f64, f64::max)))
    }
    fn keep(&mut self, drop: &[bool]) {
        let mut k = 0;
        for i in 0..self.pts.len() {
            if !drop[i] {
                self.pts[k] = self.pts[i];
                self.label[k] = self.label[i];
                self.moving[k] = self.moving[i];
                k += 1;
            }
        }
        self.pts.truncate(k);
        self.label.truncate(k);
        self.moving.truncate(k);
    }
}

/// One midpoint-insertion pass: every band edge longer than `ratio` target spacings at its
/// midpoint, both ends moving, in (cell, ring slot) order.
fn insert_pass<F: DensityField + Sync>(l: &Local, field: &F, ratio: f64) -> Vec<V3> {
    let ids = l.moving_ids();
    let found: Vec<Vec<V3>> = ids
        .par_iter()
        .map(|&i| {
            let mut out = Vec::new();
            for &j in l.rings.ring(i) {
                let j = j as usize;
                if j <= i || !l.moving[j] {
                    continue;
                }
                if let Some(m) = unit(add(l.pts[i], l.pts[j])) {
                    if arc(l.pts[i], l.pts[j]) * EARTH_RADIUS_M > ratio * field.spacing_m(m) {
                        out.push(m);
                    }
                }
            }
            out
        })
        .collect();
    found.into_iter().flatten().collect()
}

/// One `mis_delete` pass: a maximal independent set of the moving cells under `ratio` of their
/// target spacing whose whole ring is moving, chosen greedily in (ratio by `total_cmp`, local id)
/// order.
fn mis_pass<F: DensityField + Sync>(l: &Local, field: &F, ratio: f64) -> Vec<bool> {
    let ids = l.moving_ids();
    let mut cand: Vec<(f64, usize)> = ids
        .par_iter()
        .filter_map(|&i| {
            if l.rings.ring(i).iter().any(|&j| !l.moving[j as usize]) {
                return None;
            }
            let r = voronoi_h(&l.pts, &l.rings, i) * EARTH_RADIUS_M / field.spacing_m(l.pts[i]);
            (r < ratio).then_some((r, i))
        })
        .collect();
    cand.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut drop = vec![false; l.pts.len()];
    let mut blocked = vec![false; l.pts.len()];
    for (_, i) in cand {
        if blocked[i] {
            continue;
        }
        drop[i] = true;
        blocked[i] = true;
        for &j in l.rings.ring(i) {
            blocked[j as usize] = true;
        }
    }
    drop
}

/// Band cells under `MIN_COORDINATION` or over 8 neighbours.
fn coordination_defects(l: &Local) -> Vec<usize> {
    l.moving_ids().into_iter().filter(|&i| !(5..=8).contains(&l.rings.degree(i))).collect()
}

/// Fixed-topology sliver polish: pattern search on each bad site's generators to raise
/// [`local_quality`] toward `target`, each generator held within `cap` local spacings of where the
/// relaxation left it. Serial, fixed order. Returns accepted moves.
fn polish(l: &mut Local, opts: &PatchOptions, goal: f64, cap: f64, moved: &mut [bool]) -> Result<usize, PatchRefusal> {
    let anchor = l.pts.clone();
    let mut moves = 0usize;
    for _round in 0..opts.polish_rounds {
        let ids = l.moving_ids();
        let mut sites: Vec<usize> = ids
            .par_iter()
            .filter(|&&i| local_quality(&l.pts, &l.rings, i) < goal)
            .copied()
            .collect();
        // a bad site's whole ring may move, not only the site itself
        let mut more = Vec::new();
        for &i in &sites {
            for &j in l.rings.ring(i) {
                if l.moving[j as usize] {
                    more.push(j as usize);
                }
            }
        }
        sites.extend(more);
        sites.sort_unstable();
        sites.dedup();
        if sites.is_empty() {
            break;
        }
        let mut round_moves = 0usize;
        for &i in &sites {
            let h = local_spacing(&l.pts, &l.rings, i);
            let Some((e1, e2)) = basis(l.pts[i]) else { continue };
            // the worst quality this generator's move can reach: its own star and every neighbour's
            let judge = |p: &[V3]| -> f64 {
                let mut q = local_quality(p, &l.rings, i);
                for &j in l.rings.ring(i) {
                    q = q.min(local_quality(p, &l.rings, j as usize));
                }
                q
            };
            let mut best = judge(&l.pts);
            if best >= goal {
                continue;
            }
            'steps: for step in [0.08, 0.04, 0.02, 0.01, 0.005] {
                loop {
                    if best >= goal {
                        break 'steps;
                    }
                    let here = l.pts[i];
                    let mut improved = None;
                    for k in 0..8 {
                        let t = k as f64 * std::f64::consts::FRAC_PI_4;
                        let d = add(scale(e1, t.cos()), scale(e2, t.sin()));
                        let Some(trial) = unit(add(here, scale(d, step * h))) else { continue };
                        if arc(trial, anchor[i]) > cap * h {
                            continue;
                        }
                        l.pts[i] = trial;
                        let q = judge(&l.pts);
                        l.pts[i] = here;
                        if q > best + 1e-12 && improved.map_or(true, |(bq, _)| q > bq) {
                            improved = Some((q, trial));
                        }
                    }
                    match improved {
                        Some((q, trial)) => {
                            l.pts[i] = trial;
                            best = q;
                            moved[i] = true;
                            round_moves += 1;
                        }
                        None => break,
                    }
                }
            }
        }
        moves += round_moves;
        l.repair()?;
        if round_moves == 0 {
            break;
        }
    }
    Ok(moves)
}

/// Polish at the highest goal of `[polish_target, 0.15, 0.1, 0.05, 0.02]` (those <= polish_target)
/// whose band stays centroidal (mean delta/h <= `target`) and clears the admission floor. A deeper
/// Lloyd (to target/4, never a refusal) first buys headroom. Per goal, up to four rounds of: polish
/// (cap widening x1, x1.5, x2, x2.5), and if sites stay under the floor, delete one generator of each
/// (an independent set of band cells whose ring is all band, worst first), then re-centre the band with
/// the polished generators held. Restores the relaxed band if no goal holds.
/// Returns (moves, goal reached or 0, extra Lloyd sweeps, generators deleted).
fn polish_ladder<F: DensityField + Sync>(
    l: &mut Local,
    field: &F,
    opts: &PatchOptions,
    target: f64,
) -> Result<(usize, f64, usize, usize), PatchRefusal> {
    let quality = |l: &Local| -> Vec<(f64, usize)> {
        l.moving_ids().par_iter().map(|&i| (local_quality(&l.pts, &l.rings, i), i)).collect()
    };
    let band_q = |l: &Local| quality(l).iter().map(|x| x.0).fold(f64::INFINITY, f64::min);
    let (mut sweeps, _, _) = l.lloyd(field, opts.max_sweeps, 0.25 * target, opts.omega)?;
    if opts.polish_rounds == 0 || band_q(l) >= opts.polish_target {
        return Ok((0, opts.polish_target, sweeps, 0));
    }
    let saved = (l.pts.clone(), l.label.clone(), l.moving.clone(), l.tri.clone(), l.rings.clone());
    let mut goals: Vec<f64> = vec![opts.polish_target];
    goals.extend([0.15, 0.1, 0.05, 0.02].into_iter().filter(|&g| g < opts.polish_target));
    for goal in goals {
        (l.pts, l.label, l.moving, l.tri, l.rings) = (saved.0.clone(), saved.1.clone(), saved.2.clone(), saved.3.clone(), saved.4.clone());
        let mut moved = vec![false; l.pts.len()];
        let (mut moves, mut deleted, mut extra) = (0usize, 0usize, 0usize);
        for round in 0..4 {
            let cap = opts.polish_cap * [1.0, 1.5, 2.0, 2.5][round];
            moves += polish(l, opts, goal, cap, &mut moved)?;
            if band_q(l) >= goal || round == 3 {
                break;
            }
            let mut bad: Vec<(f64, usize)> = quality(l)
                .into_iter()
                .filter(|&(q, i)| q < opts.admission_floor && l.rings.ring(i).iter().all(|&j| l.moving[j as usize]))
                .collect();
            if !bad.is_empty() {
                bad.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let mut drop = vec![false; l.pts.len()];
                let mut blocked = vec![false; l.pts.len()];
                for (_, i) in bad {
                    if blocked[i] {
                        continue;
                    }
                    drop[i] = true;
                    blocked[i] = true;
                    for &j in l.rings.ring(i) {
                        blocked[j as usize] = true;
                    }
                }
                deleted += drop.iter().filter(|&&d| d).count();
                let mut k = 0;
                for i in 0..moved.len() {
                    if !drop[i] {
                        moved[k] = moved[i];
                        k += 1;
                    }
                }
                moved.truncate(k);
                l.keep(&drop);
                l.rebuild()?;
            }
            extra += l.lloyd_holding(field, 30, 0.0, 1.0, Some(&moved))?.0;
        }
        let mean = l.lloyd_holding(field, 0, 0.0, 1.0, None)?.1;
        let q = band_q(l);
        if std::env::var_os("WOOF_AMR_DEBUG").is_some() {
            eprintln!("polish goal {goal}: moves {moves} deleted {deleted} q {q:.4} mean {mean:.3e} target {target:.3e}");
        }
        if mean <= target && q >= opts.admission_floor && coordination_defects(l).is_empty() {
            sweeps += extra;
            return Ok((moves, goal, sweeps, deleted));
        }
    }
    (l.pts, l.label, l.moving, l.tri, l.rings) = saved;
    Ok((0, 0.0, sweeps, 0))
}

fn basis(p: V3) -> Option<(V3, V3)> {
    let a = if p[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let e1 = unit(cross(a, p))?;
    let e2 = unit(cross(p, e1))?;
    Some((e1, e2))
}

// ------------------------------------------------------------------ maps between two epochs

/// The C1 maps of `new` against `old`, by generator bits: for a pop, whose epoch is the stored
/// one in its own numbering. A cell is touched when it is new or its ring (old ids, same slots)
/// changed; an edge or vertex when any of its cells is touched or it is new.
pub fn maps_between(old: &MpasMesh, new: &MpasMesh) -> PatchMaps {
    let key = |p: V3| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
    let by_xyz: HashMap<[u64; 3], i32> = old.cell_xyz.iter().enumerate().map(|(i, &p)| (key(p), i as i32)).collect();
    let cell_from: Vec<i32> = new.cell_xyz.iter().map(|&p| *by_xyz.get(&key(p)).unwrap_or(&-1)).collect();
    let ring = |m: &MpasMesh, c: usize| m.cells_on_cell[c * m.max_edges..c * m.max_edges + m.n_edges_on_cell[c] as usize].to_vec();
    let touched_cell: Vec<bool> = (0..new.n_cells)
        .map(|k| {
            let o = cell_from[k];
            if o < 0 {
                return true;
            }
            let (a, b) = (ring(old, o as usize), ring(new, k));
            a.len() != b.len() || a.iter().zip(&b).any(|(&x, &y)| cell_from[y as usize] != x)
        })
        .collect();
    let mut ekey: HashMap<[i32; 2], i32> = HashMap::with_capacity(old.n_edges);
    for e in 0..old.n_edges {
        let (a, b) = (old.cells_on_edge[2 * e], old.cells_on_edge[2 * e + 1]);
        ekey.insert([a.min(b), a.max(b)], e as i32);
    }
    let mut vkey: HashMap<[i32; 3], i32> = HashMap::with_capacity(old.n_vertices);
    for v in 0..old.n_vertices {
        let mut t = [old.cells_on_vertex[3 * v], old.cells_on_vertex[3 * v + 1], old.cells_on_vertex[3 * v + 2]];
        t.sort_unstable();
        vkey.insert(t, v as i32);
    }
    let (mut edge_from, mut touched_edges) = (Vec::with_capacity(new.n_edges), Vec::new());
    for e in 0..new.n_edges {
        let (a, b) = (new.cells_on_edge[2 * e] as usize, new.cells_on_edge[2 * e + 1] as usize);
        let (oa, ob) = (cell_from[a], cell_from[b]);
        let from = if oa >= 0 && ob >= 0 { *ekey.get(&[oa.min(ob), oa.max(ob)]).unwrap_or(&-1) } else { -1 };
        edge_from.push(from);
        if from < 0 || touched_cell[a] || touched_cell[b] {
            touched_edges.push(e as u32);
        }
    }
    let (mut vertex_from, mut touched_vertices) = (Vec::with_capacity(new.n_vertices), Vec::new());
    for v in 0..new.n_vertices {
        let c = [0, 1, 2].map(|s| new.cells_on_vertex[3 * v + s] as usize);
        let mut t = c.map(|x| cell_from[x]);
        t.sort_unstable();
        let from = if t[0] >= 0 { *vkey.get(&t).unwrap_or(&-1) } else { -1 };
        vertex_from.push(from);
        if from < 0 || c.iter().any(|&x| touched_cell[x]) {
            touched_vertices.push(v as u32);
        }
    }
    PatchMaps {
        touched_cells: (0..new.n_cells).filter(|&k| touched_cell[k]).map(|k| k as u32).collect(),
        cell_from,
        edge_from,
        vertex_from,
        touched_edges,
        touched_vertices,
    }
}

// ------------------------------------------------------------------ the generator

fn record_kind(change: &Change, live: &[Patch]) -> (&'static str, PatchKind) {
    match change {
        Change::Add(p) => (if p.kind == PatchKind::Refine { "refine" } else { "coarsen_below_base" }, p.kind),
        Change::Remove(id) => {
            let k = live.iter().find(|p| &p.id == id).map_or(PatchKind::Refine, |p| p.kind);
            (if k == PatchKind::Refine { "release" } else { "return_to_base" }, k)
        }
    }
}

/// The new epoch for one density change on `old`. `pop`: the lineage record that produced `old`
/// and the epoch it replaced; when fresh, a `Remove` of that patch returns that epoch unchanged.
///
/// Args: old epoch, request, optional pop source. Returns: [`PatchResult`] or a named
/// [`PatchRefusal`] (the run skips the adapt).
pub fn refine_patch(old: &MpasMesh, req: &PatchRequest, pop: Option<PopSource<'_>>) -> Result<PatchResult, PatchRefusal> {
    let started = std::time::Instant::now();
    let opts = &req.options;
    let cells = req.transition_cells;
    if cells < TRANSITION_CELLS_MIN {
        return refuse(
            "transition_cells_below_bound",
            format!("transition_cells {cells} is under the refuse bound {TRANSITION_CELLS_MIN} cells per doubling (hex-amr-design §16.1)"),
        );
    }
    if !(req.dx_min_km > 0.0 && req.dx_min_km.is_finite()) {
        return refuse("input", "dx_min_km must be positive");
    }
    let spec = base_spec(req)?;
    let base = grading(&spec, req.base_geometry);
    let after: Vec<Patch> = match &req.change {
        Change::Add(p) => {
            if req.live.iter().any(|q| q.id == p.id) {
                return refuse("input", format!("patch {} is already live", p.id));
            }
            match p.kind {
                PatchKind::Refine if p.dx_km < req.dx_min_km * (1.0 - 1e-9) => {
                    return refuse("dx_below_dx_min", format!("patch {} dx_km {} is finer than dx_min_km {}", p.id, p.dx_km, req.dx_min_km));
                }
                PatchKind::Quiet => match req.dx_max_km {
                    None => return refuse("quiet_without_dx_max", format!("quiet patch {} needs dx_max_km", p.id)),
                    Some(m) if p.dx_km > m * (1.0 + 1e-9) => {
                        return refuse("dx_above_dx_max", format!("quiet patch {} dx_km {} is coarser than dx_max_km {m}", p.id, p.dx_km));
                    }
                    _ => {}
                },
                _ => {}
            }
            req.live.iter().cloned().chain(std::iter::once(p.clone())).collect()
        }
        Change::Remove(id) => {
            if !req.live.iter().any(|q| &q.id == id) {
                return refuse("input", format!("patch {id} is not live"));
            }
            req.live.iter().filter(|q| &q.id != id).cloned().collect()
        }
    };
    let subject = match &req.change {
        Change::Add(p) => p.clone(),
        Change::Remove(id) => req.live.iter().find(|q| &q.id == id).cloned().unwrap_or_else(|| unreachable!()),
    };
    let (_, subject_ramp, subject_from) = cone_of(&subject, &base, cells)?;
    let old_field = field_of(&spec, req.base_geometry, &req.live, cells, req.dx_min_km)?;
    let new_field = field_of(&spec, req.base_geometry, &after, cells, req.dx_min_km)?;
    let (kind_word, subject_kind) = record_kind(&req.change, &req.live);
    let epoch_before = epoch_hash(old);

    // ------------------------------------------------------------ band
    let h_old: Vec<f64> = old.cell_xyz.par_iter().map(|&p| old_field.spacing_m(p)).collect();
    let h_new: Vec<f64> = old.cell_xyz.par_iter().map(|&p| new_field.spacing_m(p)).collect();
    let changed: Vec<bool> = (0..old.n_cells).map(|i| (h_new[i] / h_old[i] - 1.0).abs() > 1e-12).collect();
    let n_changed = changed.iter().filter(|&&c| c).count();
    if n_changed == 0 {
        return refuse("empty_band", format!("patch {} changes the requested spacing at no cell centre", subject.id));
    }
    let orings = old_rings(old);
    let reach = opts.halo_rings + opts.fixed_rings + opts.context_rings;
    let depth = depths(&orings, &changed, reach);
    let in_band = |i: usize| depth[i] <= opts.halo_rings;
    let band_old: Vec<usize> = (0..old.n_cells).filter(|&i| in_band(i)).collect();
    let frozen_ring: Vec<usize> = (0..old.n_cells).filter(|&i| depth[i] > opts.halo_rings && depth[i] <= opts.halo_rings + opts.fixed_rings).collect();
    let seeding_word = {
        let finer = (0..old.n_cells).filter(|&i| changed[i] && h_new[i] < h_old[i]).count();
        if finer * 2 >= n_changed { "midpoint" } else { "mis_delete" }
    };
    let doublings = (0..old.n_cells)
        .filter(|&i| changed[i])
        .map(|i| (h_new[i] / h_old[i]).log2().abs())
        .fold(0.0f64, f64::max);
    let doublings = (doublings - 1e-9).ceil().max(0.0) as u32;
    let frozen_hash = v3_hash("frozen_ring", &frozen_ring.iter().map(|&i| old.cell_xyz[i]).collect::<Vec<_>>());
    let band_before = v3_hash("band_before", &band_old.iter().map(|&i| old.cell_xyz[i]).collect::<Vec<_>>());

    // ------------------------------------------------------------ pop
    if let (Change::Remove(id), Some(src)) = (&req.change, pop.as_ref()) {
        let fresh = &src.lineage.patch_id == id
            && matches!(src.lineage.kind.as_str(), "refine" | "coarsen_below_base")
            && src.lineage.epoch_after == epoch_before
            && epoch_hash(src.before) == src.lineage.epoch_before;
        if fresh {
            let mesh = src.before.clone();
            let maps = maps_between(old, &mesh);
            let epoch_after = src.lineage.epoch_before.clone();
            let lineage = Lineage {
                fresh: true,
                popped: true,
                seeding: seeding_word.to_string(),
                doublings,
                lloyd_iters: 0,
                frozen_ring: frozen_hash,
                band_before,
                band_before_count: band_old.len(),
                seeding_passes: 0,
                inserted: 0,
                deleted: 0,
            };
            return finish(old, mesh, maps, epoch_before, epoch_after, lineage, req, &subject, kind_word, subject_kind, subject_ramp, subject_from, &new_field, PatchQuality::default(), started);
        }
    }

    // ------------------------------------------------------------ local working set
    let local_old: Vec<usize> = (0..old.n_cells).filter(|&i| depth[i] <= reach).collect();
    let pts: Vec<V3> = local_old.iter().map(|&i| old.cell_xyz[i]).collect();
    let tri = delaunay_triangulation(&pts).map_err(internal("triangulation"))?;
    let rings = tri.rings().map_err(internal("triangulation"))?;
    let mut l = Local {
        pts,
        label: local_old.iter().map(|&i| i as i64).collect(),
        moving: local_old.iter().map(|&i| in_band(i)).collect(),
        tri,
        rings,
    };
    // the replaced band's centroidality under the field it was built for
    let baseline = {
        let r: Vec<f64> = band_old.par_iter().map(|&i| crate::mesh::lloyd::centroid_residual(&old.cell_xyz, &orings, &old_field, i)).collect();
        r.iter().sum::<f64>() / r.len().max(1) as f64
    };
    let target = baseline.max(opts.lloyd_tolerance);

    // ------------------------------------------------------------ seeding, one doubling per pass
    let (mut inserted, mut deleted, mut passes, mut sweeps) = (0usize, 0usize, 0usize, 0usize);
    for _ in 0..opts.max_doubling_passes {
        let fresh_pts = insert_pass(&l, &new_field, opts.insert_ratio);
        let drop = if fresh_pts.is_empty() { mis_pass(&l, &new_field, opts.delete_ratio) } else { vec![false; l.pts.len()] };
        let n_drop = drop.iter().filter(|&&d| d).count();
        if fresh_pts.is_empty() && n_drop == 0 {
            break;
        }
        passes += 1;
        inserted += fresh_pts.len();
        deleted += n_drop;
        if n_drop > 0 {
            l.keep(&drop);
        }
        for p in fresh_pts {
            l.pts.push(p);
            l.label.push(-1);
            l.moving.push(true);
        }
        l.rebuild()?;
        let (s, _, _) = l.lloyd(&new_field, opts.sweeps_per_pass, 0.0, opts.omega)?;
        sweeps += s;
    }

    // ------------------------------------------------------------ relax, coordination, polish
    let mut relaxed = l.lloyd(&new_field, opts.max_sweeps, target, opts.omega)?;
    sweeps += relaxed.0;
    for _ in 0..4 {
        let bad = coordination_defects(&l);
        if bad.is_empty() {
            break;
        }
        let mut drop = vec![false; l.pts.len()];
        for i in bad {
            if l.rings.degree(i) < 5 {
                drop[i] = true;
            }
        }
        if !drop.iter().any(|&d| d) {
            break;
        }
        deleted += drop.iter().filter(|&&d| d).count();
        l.keep(&drop);
        l.rebuild()?;
        relaxed = l.lloyd(&new_field, opts.max_sweeps, target, opts.omega)?;
        sweeps += relaxed.0;
    }
    if relaxed.1 > target {
        return refuse(
            "lloyd_not_converged",
            format!("band mean delta/h {:.3e} after {sweeps} sweeps, target {target:.3e} (baseline {baseline:.3e})", relaxed.1),
        );
    }
    if let Some(&i) = coordination_defects(&l).first() {
        return refuse("coordination", format!("band cell with {} neighbours after repair", l.rings.degree(i)));
    }
    let q_before = l.moving_ids().par_iter().map(|&i| local_quality(&l.pts, &l.rings, i)).reduce(|| f64::INFINITY, f64::min);
    let (polish_moves, polish_goal, deep_sweeps, polish_deleted) = polish_ladder(&mut l, &new_field, opts, target)?;
    sweeps += deep_sweeps;
    deleted += polish_deleted;

    // ------------------------------------------------------------ splice
    let keep_old = |i: usize| !in_band(i);
    let carried: Vec<u32> = (0..old.n_cells).filter(|&i| keep_old(i)).map(|i| i as u32).collect();
    let mut new_of_old = vec![-1i64; old.n_cells];
    for (k, &o) in carried.iter().enumerate() {
        new_of_old[o as usize] = k as i64;
    }
    let band_local: Vec<usize> = (0..l.pts.len()).filter(|&i| l.moving[i]).collect();
    let band_pts: Vec<V3> = band_local.iter().map(|&i| l.pts[i]).collect();
    let morton = crate::mesh::order::morton_order(&band_pts).map_err(internal("order"))?;
    let mut new_of_local = vec![-1i64; l.pts.len()];
    for (i, &lab) in l.label.iter().enumerate() {
        if !l.moving[i] {
            new_of_local[i] = new_of_old[lab as usize];
        }
    }
    for (k, &m) in morton.iter().enumerate() {
        new_of_local[band_local[m]] = (carried.len() + k) as i64;
    }
    let n_new = carried.len() + band_local.len();
    let mut xyz: Vec<V3> = carried.iter().map(|&o| old.cell_xyz[o as usize]).collect();
    xyz.extend(morton.iter().map(|&m| band_pts[m]));
    let mut density: Vec<f64> = carried.iter().map(|&o| old.mesh_density[o as usize]).collect();
    let band_values: Vec<f64> = morton.iter().map(|&m| new_field.spacing_m(band_pts[m])).collect();
    density.extend(band_values.iter().map(|&h| (new_field.dx_min_m / h).powi(4)));
    let mut local_of_new = vec![usize::MAX; n_new];
    for (i, &n) in new_of_local.iter().enumerate() {
        if n >= 0 {
            local_of_new[n as usize] = i;
        }
    }
    let spliced = |k: usize| -> bool {
        k >= carried.len() || depth[carried[k] as usize] <= opts.halo_rings + opts.fixed_rings
    };
    let mut ring_values: Vec<u32> = Vec::with_capacity(old.cells_on_cell.len());
    let mut offsets = vec![0u32];
    for k in 0..n_new {
        if spliced(k) {
            for &j in l.rings.ring(local_of_new[k]) {
                let n = new_of_local[j as usize];
                if n < 0 {
                    return refuse("seam_leaked", "a spliced cell's local ring reaches a generator outside the epoch");
                }
                ring_values.push(n as u32);
            }
        } else {
            for &j in orings.ring(carried[k] as usize) {
                let n = new_of_old[j as usize];
                if n < 0 {
                    return refuse("seam_leaked", format!("carried cell {k} outside the fixed rings borders the band"));
                }
                ring_values.push(n as u32);
            }
        }
        offsets.push(ring_values.len() as u32);
    }
    let rings = Rings { offsets, values: ring_values };
    // the outermost fixed ring must keep its old neighbours (the seam stays inside the fixed rings)
    for (k, &o) in carried.iter().enumerate() {
        if depth[o as usize] == opts.halo_rings + opts.fixed_rings {
            let mut a: Vec<i64> = orings.ring(o as usize).iter().map(|&j| new_of_old[j as usize]).collect();
            let mut b: Vec<i64> = rings.ring(k).iter().map(|&j| j as i64).collect();
            a.sort_unstable();
            b.sort_unstable();
            if a != b {
                return refuse("seam_leaked", format!("outermost frozen cell {o} changed neighbours: widen fixed_rings"));
            }
        }
    }
    certify_delaunay(&xyz, &rings, |k| spliced(k))?;
    let rings = MpasMesh::align_rings(old, &carried, &rings).map_err(internal("closure"))?;
    let epoch = MpasMesh::derive_patch(old, &carried, xyz, density, &rings).map_err(internal("closure"))?;
    let maps = PatchMaps::of(&epoch);
    let mesh = epoch.mesh;

    // ------------------------------------------------------------ gates (§1.3)
    let mut quality = gate(&mesh, carried.len(), &maps, &rings, &new_field, baseline, target, q_before, polish_moves, opts.admission_floor, opts.report_only, started)?;
    quality.polish_goal = polish_goal;
    let epoch_after = epoch_hash(&mesh);
    let lineage = Lineage {
        fresh: true,
        popped: false,
        seeding: seeding_word.to_string(),
        doublings,
        lloyd_iters: sweeps,
        frozen_ring: frozen_hash,
        band_before,
        band_before_count: band_old.len(),
        seeding_passes: passes,
        inserted,
        deleted,
    };
    finish(old, mesh, maps, epoch_before, epoch_after, lineage, req, &subject, kind_word, subject_kind, subject_ramp, subject_from, &new_field, quality, started)
}

/// Local Delaunay certificate on every edge of a spliced cell: the opposite vertex lies outside
/// the circumcircle (orient3d, double-double). With the carried rings untouched, local Delaunay
/// on every changed edge is global Delaunay.
fn certify_delaunay(xyz: &[V3], rings: &Rings, spliced: impl Fn(usize) -> bool + Sync) -> Result<(), PatchRefusal> {
    // in-circle on the sphere: for CCW (k, a, j), b inside the circumcircle iff b is on the outer
    // side of the triangle's plane; the hull orientation predicate reads that sign.
    let bad = (0..xyz.len()).into_par_iter().filter(|&k| spliced(k)).find_first(|&k| {
        let ring = rings.ring(k);
        let deg = ring.len();
        (0..deg).any(|s| {
            let (a, j, b) = (ring[(s + deg - 1) % deg] as usize, ring[s] as usize, ring[(s + 1) % deg] as usize);
            let o = orient3d(xyz[k], xyz[a], xyz[j], xyz[b]);
            let o0 = orient3d(xyz[k], xyz[a], xyz[j], [0.0, 0.0, 0.0]);
            o != 0.0 && o0 != 0.0 && (o > 0.0) != (o0 > 0.0)
        })
    });
    if let Some(k) = bad {
        return refuse("not_delaunay", format!("cell {k}'s spliced ring is not locally Delaunay (an opposite generator lies inside a circumcircle)"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gate<F: DensityField + Sync>(
    mesh: &MpasMesh,
    n_carried: usize,
    maps: &PatchMaps,
    rings: &Rings,
    field: &F,
    baseline: f64,
    target: f64,
    q_before: f64,
    polish_moves: usize,
    floor: f64,
    report_only: bool,
    started: std::time::Instant,
) -> Result<PatchQuality, PatchRefusal> {
    let floor = floor.max(ADMISSION_FLOOR);
    let band = |c: usize| c >= n_carried;
    let mut q = PatchQuality { baseline_mean_delta_over_h: baseline, band_min_dv_over_dc_before_polish: q_before, polish_moves, ..Default::default() };
    q.band_min_dv_over_dc = maps
        .touched_edges
        .iter()
        .map(|&e| mesh.dv_edge[e as usize] / mesh.dc_edge[e as usize])
        .fold(f64::INFINITY, f64::min);
    let mut worst_angle = 0.0f64;
    let mut obtuse = 0usize;
    for &v in &maps.touched_vertices {
        let v = v as usize;
        let c = [0, 1, 2].map(|s| mesh.cells_on_vertex[3 * v + s] as usize);
        if c.iter().any(|&x| band(x)) {
            let a = largest_angle(mesh.cell_xyz[c[0]], mesh.cell_xyz[c[1]], mesh.cell_xyz[c[2]]);
            worst_angle = worst_angle.max(a);
            if a > std::f64::consts::FRAC_PI_2 {
                obtuse += 1;
            }
        }
    }
    q.band_max_angle_deg = worst_angle.to_degrees();
    q.band_obtuse_triangles = obtuse;
    let r: Vec<f64> = (n_carried..mesh.n_cells)
        .into_par_iter()
        .map(|c| crate::mesh::lloyd::centroid_residual(&mesh.cell_xyz, rings, field, c))
        .collect();
    q.band_mean_delta_over_h = r.iter().sum::<f64>() / r.len().max(1) as f64;
    q.band_max_delta_over_h = r.iter().copied().fold(0.0f64, f64::max);
    let mut hist: std::collections::BTreeMap<usize, usize> = Default::default();
    for c in n_carried..mesh.n_cells {
        *hist.entry(mesh.n_edges_on_cell[c] as usize).or_default() += 1;
    }
    q.coordination = hist.into_iter().collect();
    let t = crate::mesh::trisk_check::trisk_residuals(mesh);
    q.trisk_antisymmetry = t.antisymmetry;
    q.trisk_geostrophic = t.geostrophic;
    q.euler = t.euler;
    q.seconds = started.elapsed().as_secs_f64();
    let mut fails: Vec<PatchRefusal> = Vec::new();
    if q.band_min_dv_over_dc < floor {
        fails.push(PatchRefusal { code: "quality_dv_over_dc", message: format!("band min dv/dc {:.4} under the {floor} admission floor", q.band_min_dv_over_dc) });
    }
    if obtuse > 0 {
        fails.push(PatchRefusal { code: "quality_obtuse", message: format!("{obtuse} obtuse Delaunay triangle(s) in the patch (worst {:.2} deg)", q.band_max_angle_deg) });
    }
    if q.band_mean_delta_over_h > target * (1.0 + 1e-9) {
        fails.push(PatchRefusal {
            code: "quality_centroidality",
            message: format!("band mean delta/h {:.3e} over max(replaced baseline {baseline:.3e}, tolerance) = {target:.3e}", q.band_mean_delta_over_h),
        });
    }
    if !t.euler || t.unpaired > 0 {
        fails.push(PatchRefusal { code: "quality_closure", message: format!("Euler counts {} / unpaired TRiSK pairs {}", t.euler, t.unpaired) });
    }
    if let Some(f) = fails.first() {
        if !report_only {
            return Err(f.clone());
        }
        q.gate_failures = fails.iter().map(|f| f.to_string()).collect();
    }
    match validate::validate(mesh, Limits::default()) {
        Ok(report) => q.mesh_min_dv_over_dc = report.min_dv_over_dc,
        Err(e) if report_only => q.gate_failures.push(format!("refused [quality_validate]: {e}")),
        Err(e) => return refuse("quality_validate", e.to_string()),
    }
    Ok(q)
}

#[allow(clippy::too_many_arguments)]
fn finish(
    old: &MpasMesh,
    mesh: MpasMesh,
    maps: PatchMaps,
    epoch_before: String,
    epoch_after: String,
    lineage: Lineage,
    req: &PatchRequest,
    subject: &Patch,
    kind_word: &str,
    subject_kind: PatchKind,
    ramp: f64,
    from_km: f64,
    field: &AmrField,
    mut quality: PatchQuality,
    started: std::time::Instant,
) -> Result<PatchResult, PatchRefusal> {
    let _ = old;
    let band_cells: Vec<i32> = (0..mesh.n_cells).filter(|&k| maps.cell_from[k] < 0).map(|k| k as i32).collect();
    let band_values: Vec<f64> = band_cells.iter().map(|&k| field.spacing_m(mesh.cell_xyz[k as usize])).collect();
    let centre = from_lat_lon(subject.centre_lat.to_radians(), subject.centre_lon.to_radians());
    let r_out = 0.5 * subject.size_km * 1000.0 / EARTH_RADIUS_M;
    let area_cells: Vec<i32> = (0..mesh.n_cells).filter(|&k| arc(centre, mesh.cell_xyz[k]) < r_out).map(|k| k as i32).collect();
    let base_epoch = req.base_epoch.clone().or_else(|| req.live.is_empty().then(|| epoch_before.clone()));
    let patch_artefact = artefact_hash(&maps, &epoch_after);
    if quality.seconds == 0.0 {
        quality.seconds = started.elapsed().as_secs_f64();
    }
    let record = PatchRecord {
        schema: SCHEMA.to_string(),
        patch_id: subject.id.clone(),
        parent_patch_id: req.parent_patch_id.clone(),
        kind: kind_word.to_string(),
        epoch_before,
        epoch_after,
        base_epoch,
        patch_artefact,
        operator_hashes: operator_hashes(&mesh),
        lineage,
        footprint: Footprint {
            centre_lat: subject.centre_lat,
            centre_lon: subject.centre_lon,
            size_km: subject.size_km,
            margin_km: subject.margin_km,
            dx_km: subject.dx_km,
            dx_from_km: from_km,
            transition_cells: req.transition_cells,
            ramp_km: ramp,
            band_cells: HashCount { hash: ids_hash("band_cells", &band_cells), count: band_cells.len() },
            area_cells: HashCount { hash: ids_hash("area_cells", &area_cells), count: area_cells.len() },
        },
        density: DensityRecord {
            kind: "amr_cone/1".to_string(),
            params: serde_json::json!({
                "base": req.base,
                "base_geometry": req.base_geometry,
                "live_after": match &req.change {
                    Change::Add(p) => req.live.iter().chain(std::iter::once(p)).collect::<Vec<_>>(),
                    Change::Remove(id) => req.live.iter().filter(|q| &q.id != id).collect::<Vec<_>>(),
                },
                "change": req.change,
                "subject_kind": subject_kind,
                "transition_cells": req.transition_cells,
                "dx_min_km": req.dx_min_km,
                "dx_max_km": req.dx_max_km,
                "mesh_density": "(dx_min / h)^4",
            }),
            band_values: f64_hash("band_values", &band_values),
        },
        source_look: req.source_look,
        numerics: serde_json::json!({
            "determinism": "deterministic",
            "generator": concat!("rw-mpas ", env!("CARGO_PKG_VERSION"), " refine_patch"),
            "options": req.options,
        }),
        quality,
        state_hash_pre: None,
        state_hash_post: None,
    };
    Ok(PatchResult { mesh, maps, record, band_values, band_cells, area_cells })
}
