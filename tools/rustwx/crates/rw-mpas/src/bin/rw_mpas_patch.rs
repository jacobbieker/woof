//! `rw_mpas_patch`: the patch artefact of an in-run mesh refinement (hex AMR C1).
//!
//! usage: rw_mpas_patch --old OLD.grid.nc --carried CARRIED.i32 --points POINTS.f64
//!            --density DENSITY.f64 --out DIR [--clobber]
//!
//! Raw little-endian inputs: CARRIED is the old id of new cell k for k < len
//! (strictly increasing; the patch's new cells follow); POINTS is n_new x 3
//! f64 (a carried cell's point is its old centre's words); DENSITY is n_new f64.
//! The new rings are the Delaunay triangulation of POINTS, aligned to the old
//! rings, then `MpasMesh::derive_patch`.
//!
//! DIR gets `grid.nc` (the new epoch, the ordinary MPAS grid file) and raw
//! little-endian int32 files: `cell_from.i32`, `edge_from.i32`,
//! `vertex_from.i32` (new id -> old id, -1 fresh) and `touched_cells.i32`,
//! `touched_edges.i32`, `touched_vertices.i32` (new ids, ascending).
//!
//! GENERATE (hex AMR C2): the patch from a density change, `mesh::refine_patch`.
//!
//! usage: rw_mpas_patch --generate REQUEST.json --old OLD.grid.nc --out DIR
//!            [--pop-lineage LINEAGE.json --pop-epoch BEFORE.grid.nc] [--clobber]
//!
//! REQUEST is a `refine_patch::PatchRequest` (base spec, live patches, change,
//! transition_cells, dx_min_km, dx_max_km, options). `--pop-*` give the record
//! that made OLD and the epoch it replaced: a fresh `remove` of that patch
//! returns that epoch. DIR gets `grid.nc`, the six maps above, `lineage.json`
//! (the record), `band_cells.i32`, `area_cells.i32` and `band_values.f64`.
//! A refused patch writes `refusal.json` ({code, message}) and exits 3.
//!
//! REBASE (hex AMR C4): a run's epoch 0 from an ordinary generated grid.
//!
//! usage: rw_mpas_patch --rebase GRID.nc --dx-min-km X --out GRID0.nc [--clobber]
//!
//! The same mesh with `nominalMinDc` = X and `meshDensity` = (X / h)^4, the
//! normalisation every epoch of the run shares, so a carried cell and a patch's
//! cells mean their spacing by the same number. X may not exceed the grid's own.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rw_mpas::mesh::derive::MpasMesh;
use rw_mpas::mesh::emit::{nominal_min_dc_from_m, write_grid};
use rw_mpas::mesh::geom::{EARTH_RADIUS_M, V3};
use rw_mpas::mesh::hull::delaunay_rings;
use rw_mpas::mesh::Provenance;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--generate") {
        return generate(&args).unwrap_or_else(|e| {
            eprintln!("rw_mpas_patch: {e}");
            ExitCode::from(2)
        });
    }
    let run = if args.iter().any(|a| a == "--rebase") { rebase(&args) } else { run() };
    match run {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rw_mpas_patch: {e}");
            ExitCode::from(2)
        }
    }
}

fn raw<const N: usize>(path: &str) -> Result<Vec<[u8; N]>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() % N != 0 {
        return Err(format!("{path}: {} bytes is not a whole number of {N}-byte words", b.len()));
    }
    Ok(b.chunks_exact(N).map(|c| c.try_into().unwrap()).collect())
}

fn put_i32(dir: &Path, name: &str, v: impl Iterator<Item = i32>) -> Result<(), String> {
    let bytes: Vec<u8> = v.flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join(name), bytes).map_err(|e| format!("{name}: {e}"))
}

/// The old epoch from its grid file (zero-based ids, the writer's inverse).
fn read_mesh(path: &str) -> Result<MpasMesh, String> {
    let file = netcrust::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    if file.attribute("sphere_radius").and_then(|a| a.as_f64()) != Some(1.0) {
        return Err(format!("{path}: sphere_radius is not 1.0"));
    }
    let f = |n: &str| file.read_f64(n).map_err(|e| format!("{path}: {n}: {e}"));
    let i = |n: &str, shift: i32| -> Result<Vec<i32>, String> {
        Ok(f(n)?.iter().map(|&v| v as i32 + shift).collect())
    };
    let xyz = |p: &str| -> Result<Vec<V3>, String> {
        let (x, y, z) = (f(&format!("x{p}"))?, f(&format!("y{p}"))?, f(&format!("z{p}"))?);
        Ok((0..x.len()).map(|k| [x[k], y[k], z[k]]).collect())
    };
    let cell_xyz = xyz("Cell")?;
    let edge_xyz = xyz("Edge")?;
    let vertex_xyz = xyz("Vertex")?;
    let (n_cells, n_edges, n_vertices) = (cell_xyz.len(), edge_xyz.len(), vertex_xyz.len());
    let cells_on_cell = i("cellsOnCell", -1)?;
    let weights_on_edge = f("weightsOnEdge")?;
    Ok(MpasMesh {
        n_cells,
        n_edges,
        n_vertices,
        max_edges: cells_on_cell.len() / n_cells,
        max_edges2: weights_on_edge.len() / n_edges,
        vertex_degree: 3,
        cell_xyz,
        edge_xyz,
        vertex_xyz,
        mesh_density: f("meshDensity")?,
        nominal_min_dc: f("nominalMinDc")?[0],
        n_edges_on_cell: i("nEdgesOnCell", 0)?,
        cells_on_cell,
        edges_on_cell: i("edgesOnCell", -1)?,
        vertices_on_cell: i("verticesOnCell", -1)?,
        cells_on_edge: i("cellsOnEdge", -1)?,
        vertices_on_edge: i("verticesOnEdge", -1)?,
        cells_on_vertex: i("cellsOnVertex", -1)?,
        edges_on_vertex: i("edgesOnVertex", -1)?,
        n_edges_on_edge: i("nEdgesOnEdge", 0)?,
        edges_on_edge: i("edgesOnEdge", -1)?,
        weights_on_edge,
        dc_edge: f("dcEdge")?,
        dv_edge: f("dvEdge")?,
        angle_edge: f("angleEdge")?,
        area_cell: f("areaCell")?,
        area_triangle: f("areaTriangle")?,
        kite_areas_on_vertex: f("kiteAreasOnVertex")?,
    })
}

/// An epoch stores its static at the precision the grid it replaces asked for. Without the
/// declaration a static of a generated grid's epoch falls back to binary32 coordinates, and no
/// carried cell keeps its position words.
fn epoch_provenance(old: &str) -> Result<Provenance, String> {
    let rep = rw_mpas::staticfile::coordframe::for_static_from_grid(Path::new(old)).map_err(|e| e.to_string())?;
    Ok(Provenance { static_coordinates: rep.is_binary64().then_some(rep), ..Provenance::default() })
}

fn rebase(args: &[String]) -> Result<(), String> {
    let (mut grid, mut dx_min_km, mut out, mut clobber) = (None, None, None, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |n: &str| it.next().cloned().ok_or(format!("{n} needs a value"));
        match a.as_str() {
            "--rebase" => grid = Some(value(a)?),
            "--dx-min-km" => dx_min_km = Some(value(a)?),
            "--out" => out = Some(PathBuf::from(value(a)?)),
            "--clobber" => clobber = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let (grid, out) = (grid.ok_or("--rebase needs a grid")?, out.ok_or("--out is required")?);
    let text = dx_min_km.ok_or("--dx-min-km is required")?;
    let km: f64 = text.parse().ok().filter(|v: &f64| v.is_finite() && *v > 0.0)
        .ok_or(format!("--dx-min-km must be a positive number, got {text}"))?;
    let nominal = nominal_min_dc_from_m(km * 1000.0);
    let mut mesh = read_mesh(&grid)?;
    if !(mesh.nominal_min_dc > 0.0) || nominal > mesh.nominal_min_dc * (1.0 + 1e-9) {
        return Err(format!("{grid} is stamped {:.6} km, finer than dx_min {km} km: dx_min is the finest spacing of the \
                            whole run", mesh.nominal_min_dc * EARTH_RADIUS_M / 1000.0));
    }
    let scale = (nominal / mesh.nominal_min_dc).powi(4);
    mesh.mesh_density.iter_mut().for_each(|d| *d *= scale);
    mesh.nominal_min_dc = nominal;
    let file = netcrust::File::open(&grid).map_err(|e| format!("{grid}: {e}"))?;
    let stated = |n: &str| file.attribute(n).and_then(|a| a.as_string().map(str::to_string)).unwrap_or_default();
    let provenance = Provenance {
        spec_json: stated("rw_mesh_spec_json"),
        request: format!("{}; restamped to dx_min {km} km", stated("rw_mesh_request")),
        ..epoch_provenance(&grid)?
    };
    write_grid(&mesh, &out, &provenance, clobber).map_err(|e| e.to_string())?;
    println!("epoch {}", rw_mpas::mesh::refine_patch::epoch_hash(&read_mesh(&out.to_string_lossy())?));
    Ok(())
}

fn generate(args: &[String]) -> Result<ExitCode, String> {
    use rw_mpas::mesh::refine_patch::{PatchRecord, PatchRequest, PopSource, refine_patch};
    let (mut request, mut old, mut out, mut pop_lineage, mut pop_epoch) = (None, None, None, None, None);
    let mut clobber = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |n: &str| it.next().cloned().ok_or(format!("{n} needs a value"));
        match a.as_str() {
            "--generate" => request = Some(value(a)?),
            "--old" => old = Some(value(a)?),
            "--out" => out = Some(PathBuf::from(value(a)?)),
            "--pop-lineage" => pop_lineage = Some(value(a)?),
            "--pop-epoch" => pop_epoch = Some(value(a)?),
            "--clobber" => clobber = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let request = request.ok_or("--generate is required")?;
    let text = std::fs::read_to_string(&request).map_err(|e| format!("{request}: {e}"))?;
    let req: PatchRequest = serde_json::from_str(&text).map_err(|e| format!("{request}: {e}"))?;
    let old_path = old.ok_or("--old is required")?;
    let old = read_mesh(&old_path)?;
    let provenance = epoch_provenance(&old_path)?;
    let out = out.ok_or("--out is required")?;
    let pop = match (pop_lineage, pop_epoch) {
        (Some(l), Some(e)) => {
            let t = std::fs::read_to_string(&l).map_err(|x| format!("{l}: {x}"))?;
            let rec: PatchRecord = serde_json::from_str(&t).map_err(|x| format!("{l}: {x}"))?;
            Some((rec, read_mesh(&e)?))
        }
        (None, None) => None,
        _ => return Err("--pop-lineage and --pop-epoch go together".into()),
    };
    let src = pop.as_ref().map(|(r, m)| PopSource { lineage: r, before: m });
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    // a reused DIR must not mix a refusal with an earlier epoch's artefacts (or the reverse)
    for stale in ["refusal.json", "lineage.json"] {
        let _ = std::fs::remove_file(out.join(stale));
    }
    let r = match refine_patch(&old, &req, src) {
        Ok(r) => r,
        Err(refusal) => {
            let j = serde_json::to_string_pretty(&refusal).map_err(|e| e.to_string())?;
            std::fs::write(out.join("refusal.json"), j).map_err(|e| format!("refusal.json: {e}"))?;
            eprintln!("rw_mpas_patch: {refusal}");
            return Ok(ExitCode::from(3));
        }
    };
    write_grid(&r.mesh, &out.join("grid.nc"), &provenance, clobber).map_err(|e| e.to_string())?;
    for (name, words) in r.maps.named() {
        put_i32(&out, &format!("{name}.i32"), words.into_iter())?;
    }
    put_i32(&out, "band_cells.i32", r.band_cells.iter().copied())?;
    put_i32(&out, "area_cells.i32", r.area_cells.iter().copied())?;
    let bytes: Vec<u8> = r.band_values.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(out.join("band_values.f64"), bytes).map_err(|e| format!("band_values.f64: {e}"))?;
    let j = serde_json::to_string_pretty(&r.record).map_err(|e| e.to_string())?;
    std::fs::write(out.join("lineage.json"), j).map_err(|e| format!("lineage.json: {e}"))?;
    println!("{}\t{}\t{}", r.record.epoch_after, r.mesh.n_cells, r.band_cells.len());
    Ok(ExitCode::SUCCESS)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut old, mut carried, mut points, mut density, mut out) = (None, None, None, None, None);
    let mut clobber = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |n: &str| it.next().cloned().ok_or(format!("{n} needs a value"));
        match a.as_str() {
            "--old" => old = Some(value(a)?),
            "--carried" => carried = Some(value(a)?),
            "--points" => points = Some(value(a)?),
            "--density" => density = Some(value(a)?),
            "--out" => out = Some(PathBuf::from(value(a)?)),
            "--clobber" => clobber = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let need = |o: Option<String>, n: &str| o.ok_or(format!("{n} is required"));
    let old_path = need(old, "--old")?;
    let old = read_mesh(&old_path)?;
    let provenance = epoch_provenance(&old_path)?;
    let carried: Vec<u32> = raw::<4>(&need(carried, "--carried")?)?.iter().map(|b| i32::from_le_bytes(*b) as u32).collect();
    let flat: Vec<f64> = raw::<8>(&need(points, "--points")?)?.iter().map(|b| f64::from_le_bytes(*b)).collect();
    if flat.len() % 3 != 0 {
        return Err("--points is not n x 3 f64".into());
    }
    let points: Vec<V3> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let density: Vec<f64> = raw::<8>(&need(density, "--density")?)?.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let out = out.ok_or("--out is required")?;

    let rings = delaunay_rings(&points).map_err(|e| e.to_string())?;
    let rings = MpasMesh::align_rings(&old, &carried, &rings).map_err(|e| e.to_string())?;
    let epoch = MpasMesh::derive_patch(&old, &carried, points, density, &rings).map_err(|e| e.to_string())?;

    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    write_grid(&epoch.mesh, &out.join("grid.nc"), &provenance, clobber).map_err(|e| e.to_string())?;
    put_i32(&out, "cell_from.i32", epoch.cell_from.iter().copied())?;
    put_i32(&out, "edge_from.i32", epoch.edge_from.iter().copied())?;
    put_i32(&out, "vertex_from.i32", epoch.vertex_from.iter().copied())?;
    put_i32(&out, "touched_cells.i32", epoch.touched_cells.iter().map(|&x| x as i32))?;
    put_i32(&out, "touched_edges.i32", epoch.touched_edges.iter().map(|&x| x as i32))?;
    put_i32(&out, "touched_vertices.i32", epoch.touched_vertices.iter().map(|&x| x as i32))?;
    Ok(())
}
