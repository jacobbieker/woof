//! The large-scale set on terrain whose answer is known, through the program itself.
//!
//! THE BREAKAGE THIS PREVENTS (2026-12-21): "ls" was taken from terrain with every wave longer than 20 km removed,
//! whatever the size of the cell, so a 120 km cell of the plain global run kept a third of its mountains' standard
//! deviation. Here one 120 km cell stands on a steady slope with a ridge and a valley of exactly one box height on
//! top. The slope is resolved by the grid and must vanish; the wave has the same mean in every box, so all of it is
//! left: standard deviation amplitude/sqrt(2), convexity 1.5, half of the box above its mean.
use std::fs;
use std::process::Command;

const RE: f64 = 6371229.0;
const PX: usize = 1200;

#[test]
fn a_ridge_the_grid_cannot_resolve_is_kept_and_a_resolved_slope_is_not() {
    let dir = std::env::temp_dir().join(format!("ugwp-oro-ls-{}", std::process::id()));
    let topo = dir.join("topo");
    fs::create_dir_all(&topo).unwrap();
    let d = 1.0f64 / 120.0;
    fs::write(topo.join("index"), format!(
        "type = continuous\nsigned = yes\nprojection = regular_ll\ndx = {d:.10}\ndy = {d:.10}\nknown_x = 1.0\n\
         known_y = 1.0\nknown_lat = {:.10}\nknown_lon = {:.10}\nwordsize = 2\ntile_x = 1200\ntile_y = 1200\n\
         tile_z = 1\ntile_bdr = 0\nunits = \"meters MSL\"\n", -90.0 + 0.5 * d, 0.5 * d)).unwrap();
    // One 10 x 10 degree tile centred on 35 N, 255 E, the cell in its middle.
    let (lat0, lon0, side) = (35.0f64, 255.0f64, 120_000.0f64);
    let box_deg = (side / RE).to_degrees();
    let (row, col) = (((lat0 + 85.0) / 10.0) as usize * PX, ((lon0 - 5.0) / 10.0) as usize * PX);
    let mut bytes = Vec::with_capacity(PX * PX * 2);
    for j in 0..PX {
        for i in 0..PX {
            let y = (row + j) as f64 * d + 0.5 * d - 90.0 - lat0;
            let x = (col + i) as f64 * d + 0.5 * d - lon0;
            let h = 2000.0 + 300.0 * y + 100.0 * x + 400.0 * (2.0 * std::f64::consts::PI * y / box_deg).sin();
            bytes.extend_from_slice(&(h.round() as i16).to_be_bytes());
        }
    }
    fs::write(topo.join(format!("{:05}-{:05}.{:05}-{:05}", col + 1, col + PX, row + 1, row + PX)), &bytes).unwrap();
    let mut cells = 1u64.to_le_bytes().to_vec();
    for v in [lat0.to_radians(), lon0.to_radians(), side] {
        cells.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(dir.join("cells.bin"), &cells).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_rw_hex_ugwp_oro"))
        .arg("--cells").arg(dir.join("cells.bin")).arg("--topo").arg(&topo)
        .arg("--out").arg(dir.join("out.bin")).arg("--threads").arg("2").output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let out: Vec<f64> = fs::read(dir.join("out.bin")).unwrap()
        .chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64).collect();
    fs::remove_dir_all(&dir).unwrap();
    let want = 400.0 / 2f64.sqrt();
    assert!((out[0] - want).abs() < 0.02 * want, "var2dls {} m, the terrain holds {want:.1} m", out[0]);
    assert!((out[1] - 1.5).abs() < 0.05, "conls {}, a sine has 1.5", out[1]);
    assert!((out[7] - 0.5).abs() < 0.05, "ol2ls {}", out[7]);
    // The cell's own highest terrain: the slope at the ridge line a quarter box north, half a box east.
    let top = 2000.0 + 300.0 * 0.25 * box_deg + 400.0 + 100.0 * 0.5 * box_deg / lat0.to_radians().cos();
    assert!((out[20] - top).abs() < 12.0, "elvmax {} m, the box reaches {top:.0} m", out[20]);
    // The small-scale set keeps only what is shorter than 20 km: a twentieth of the same wave.
    assert!(out[10] < 0.1 * want, "var2dss {} m", out[10]);
}
