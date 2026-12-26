//! Where the statistics' box lies about its cell, on a slope that tells it.
//!
//! THE BREAKAGE THIS PREVENTS (22 Dec 2026): a box an even number of pixels wide or high began half its width less one
//! before the pixel that holds the cell, so it lay half a pixel (0.46 km) east or north of its cell. At 3 km and 35 N
//! every box is four pixels wide. The highest pixel of a box on a steady slope is its north-east corner; over cells
//! spread evenly within a pixel its mean height gives the box's mean place.
use std::fs;
use std::process::Command;

const PX: usize = 1200;

#[test]
fn a_box_lies_about_its_cell_whether_its_width_is_odd_or_even() {
    let dir = std::env::temp_dir().join(format!("ugwp-oro-place-{}", std::process::id()));
    let topo = dir.join("topo");
    fs::create_dir_all(&topo).unwrap();
    let d = 1.0f64 / 120.0;
    fs::write(topo.join("index"), format!(
        "type = continuous\nsigned = yes\nprojection = regular_ll\ndx = {d:.10}\ndy = {d:.10}\nknown_x = 1.0\n\
         known_y = 1.0\nknown_lat = {:.10}\nknown_lon = {:.10}\nwordsize = 2\ntile_x = 1200\ntile_y = 1200\n\
         tile_z = 1\ntile_bdr = 0\nunits = \"meters MSL\"\n", -90.0 + 0.5 * d, 0.5 * d)).unwrap();
    // One 10 x 10 degree tile centred on 35 N, 255 E: 10 m up for each pixel east, and as much for each pixel north.
    let (row, col) = (12 * PX, 25 * PX);
    let bytes: Vec<u8> = (0..PX * PX).flat_map(|k| (((k % PX + k / PX) * 10) as i16).to_be_bytes()).collect();
    fs::write(topo.join(format!("{:05}-{:05}.{:05}-{:05}", col + 1, col + PX, row + 1, row + PX)), &bytes).unwrap();
    // Sides that make the box 4 x 3, 5 x 4, 6 x 5 and 1 x 1 pixels at 35 N, each at 20 x 20 places within a pixel.
    let m = d.to_radians() * 6371229.0;
    for (side, nx, ny) in [(3.0 * m, 4, 3), (4.0 * m, 5, 4), (5.0 * m, 6, 5), (1.0 * m, 1, 1)] {
        let (mut lat, mut lon, mut at) = (vec![], vec![], 0.0f64);
        for j in 0..20 {
            for i in 0..20 {
                // Pixel coordinates in the tile; a pixel's centre is a whole number.
                let (x, y) = (600.0 + (i as f64 + 0.5) / 20.0, 600.0 + (j as f64 + 0.5) / 20.0);
                lat.push((-90.0 + (row as f64 + y + 0.5) * d).to_radians());
                lon.push(((col as f64 + x + 0.5) * d).to_radians());
                at += 10.0 * (x + y) / 400.0;
            }
        }
        let mut cells = 400u64.to_le_bytes().to_vec();
        for v in lat.iter().chain(&lon).chain(&vec![side; 400]) {
            cells.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join("cells.bin"), &cells).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_rw_hex_ugwp_oro"))
            .arg("--cells").arg(dir.join("cells.bin")).arg("--topo").arg(&topo)
            .arg("--out").arg(dir.join("out.bin")).arg("--threads").arg("2").output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
        let out: Vec<f64> = fs::read(dir.join("out.bin")).unwrap()
            .chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64).collect();
        let highest = out[20 * 400..21 * 400].iter().sum::<f64>() / 400.0;
        let lean = (highest - at) / 10.0 - 0.5 * (nx - 1 + ny - 1) as f64;
        assert!(lean.abs() < 0.03, "boxes of {nx} x {ny} pixels lie {lean:+.2} pixels north-east of their cells");
    }
    fs::remove_dir_all(&dir).unwrap();
}
