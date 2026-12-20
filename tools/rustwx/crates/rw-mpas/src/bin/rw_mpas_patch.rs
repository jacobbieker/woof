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

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use rw_mpas::mesh::derive::MpasMesh;
use rw_mpas::mesh::emit::write_grid;
use rw_mpas::mesh::geom::V3;
use rw_mpas::mesh::hull::delaunay_rings;
use rw_mpas::mesh::Provenance;

fn main() -> ExitCode {
    match run() {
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
    let old = read_mesh(&need(old, "--old")?)?;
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
    write_grid(&epoch.mesh, &out.join("grid.nc"), &Provenance::default(), clobber).map_err(|e| e.to_string())?;
    put_i32(&out, "cell_from.i32", epoch.cell_from.iter().copied())?;
    put_i32(&out, "edge_from.i32", epoch.edge_from.iter().copied())?;
    put_i32(&out, "vertex_from.i32", epoch.vertex_from.iter().copied())?;
    put_i32(&out, "touched_cells.i32", epoch.touched_cells.iter().map(|&x| x as i32))?;
    put_i32(&out, "touched_edges.i32", epoch.touched_edges.iter().map(|&x| x as i32))?;
    put_i32(&out, "touched_vertices.i32", epoch.touched_vertices.iter().map(|&x| x as i32))?;
    Ok(())
}
