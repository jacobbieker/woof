//! The channel cut: the band between two parallels, all the way round the globe.
//!
//! MPAS-Limited-Area describes this region ("a channel parallel to the equator, across longitudes
//! and between two latitude points"); the cut here is written from that sentence. It is held to
//! what the band is, not to that tool's bytes.

use std::path::{Path, PathBuf};

use rw_mpas::mesh::cull::{ChannelRow, CullRegion, cull_region_marked_on};
use rw_mpas::mesh::density::MeshSpec;
use rw_mpas::mesh::emit::{Provenance, write_grid};
use rw_mpas::mesh::{GenerateRequest, LloydOptions, generate};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rw_mpas_cull_channel_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch directory");
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn read(path: &Path, name: &str) -> Vec<f64> {
    let file = netcrust::File::open(path).expect("open");
    file.read_f64(name).unwrap_or_else(|e| panic!("no {name}: {e}"))
}

#[test]
fn a_channel_is_a_closed_band_with_seven_rings_on_both_sides() {
    let request = GenerateRequest {
        spec: MeshSpec::uniform(240.0),
        target_cells: Some(10242),
        lloyd: LloydOptions { tolerance: 3e-3, max_sweeps: 200, ..Default::default() },
        sizing_samples: 20_000,
        ..Default::default()
    };
    let out = generate(&request, |_| {}).unwrap_or_else(|e| panic!("generate refused: {e}"));
    let global = scratch("global.grid.nc");
    write_grid(&out.mesh, &global, &Provenance::default(), true).expect("write the global grid");

    let (south, north) = (-20.0f64, 25.0f64);
    let cut = scratch("channel.nc");
    let region = CullRegion::Channel(ChannelRow::new([south, north]));
    let receipt = cull_region_marked_on(&global, &region, &cut, None, None, None).expect("the channel");
    assert_eq!(receipt.euler_v_minus_e_plus_f, 0, "a ring round the globe has V - E + F = 0");
    assert!(receipt.mark.ring_cell_counts.iter().all(|&n| n > 0));

    let lat = read(&cut, "latCell");
    let lon = read(&cut, "lonCell");
    let area = read(&cut, "areaCell");
    let ring = read(&cut, "bdyMaskCell");
    // A 240 km cell is 2.2 degrees across, and a walked boundary strays under one cell.
    let slack = 2.5f64;
    let whole: f64 = read(&global, "areaCell").iter().sum();
    let unit = whole / (4.0 * std::f64::consts::PI);
    for c in 0..lat.len() {
        let d = lat[c].to_degrees();
        if ring[c] == 0.0 {
            assert!(d > south - slack && d < north + slack, "cell {c} at {d} is kept as interior");
        } else {
            assert!(d < south + slack || d > north - slack, "cell {c} at {d} is a boundary ring");
        }
    }
    // Nothing of the band is missing: every parent cell well inside it was kept as interior.
    let expected = read(&global, "latCell")
        .iter()
        .filter(|l| l.to_degrees() > south + slack && l.to_degrees() < north - slack)
        .count();
    let kept = (0..lat.len())
        .filter(|&c| ring[c] == 0.0 && lat[c].to_degrees() > south + slack && lat[c].to_degrees() < north - slack)
        .count();
    assert_eq!(kept, expected);
    // Every 10 degrees of longitude holds interior cells: the band closes.
    for sector in 0..36 {
        assert!((0..lat.len()).any(|c| {
            ring[c] == 0.0 && (lon[c].to_degrees().rem_euclid(360.0) / 10.0) as usize == sector
        }));
    }
    // The interior's area is the band's, 2 pi R^2 (sin n - sin s), to within one cell (2.2 of
    // the band's 45 degrees) a side.
    let interior: f64 = (0..lat.len()).filter(|&c| ring[c] == 0.0).map(|c| area[c]).sum();
    let band = 2.0 * std::f64::consts::PI * (north.to_radians().sin() - south.to_radians().sin()) * unit;
    assert!((interior / band - 1.0).abs() < 0.10, "interior {interior:e} against {band:e}");
}

#[test]
fn a_channel_row_is_read_by_its_kind_and_refused_without_two_parallels() {
    let row = CullRegion::from_json(r#"{"kind": "channel", "lat_deg": [23.4, -23.4]}"#).expect("row");
    assert!(matches!(row, CullRegion::Channel(_)));
    assert_eq!(
        serde_json::to_string(&row).unwrap(),
        r#"{"kind":"channel","lat_deg":[23.4,-23.4]}"#
    );
    let cap = CullRegion::from_json(r#"{"kind": "cap", "center_deg": [40, -100], "radius_km": 500}"#);
    assert!(matches!(cap, Ok(CullRegion::Shape(_))));
    assert!(CullRegion::from_json(r#"{"kind": "channel", "lat_deg": [1, 2], "lon_deg": [3, 4]}"#).is_err());
    for lat_deg in [[-90.0, 10.0], [10.0, 90.0], [5.0, 5.0], [f64::NAN, 5.0]] {
        let region = CullRegion::Channel(ChannelRow::new(lat_deg));
        let refusal = region.boundary().expect_err("no two parallels");
        assert!(format!("{refusal}").contains("cap row"), "{refusal}");
    }
}
