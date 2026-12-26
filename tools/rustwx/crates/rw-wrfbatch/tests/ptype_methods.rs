//! The selectable precipitation-type algorithms and the Cobb snowfall window,
//! through the production importer and the ensemble binary.
use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
use rusty_weather::render_all::StoreFieldSource;
use rustwx_core::{CanonicalField, FieldSelector};
use rw_wrfbatch::wrf_process::{spawn_process_paths, WrfProcessMessage, WrfProcessOptions};
use std::path::{Path, PathBuf};

mod support;
use support::Scratch;

const NX: usize = 12;
const NY: usize = 10;
const NZ: usize = 6;

/// One column kind: the temperature profile (K, bottom-up), T2, and the
/// hydrometeors at every level.
struct Case {
    temperature: [f64; NZ],
    t2: f32,
    qrain: f32,
    qsnow: f32,
    qgraup: f32,
    w: f32,
}

const COLD: Case = Case { temperature: [268., 266., 264., 261., 257., 250.], t2: 268., qrain: 0., qsnow: 2e-4, qgraup: 0., w: 0.3 };
const WARM: Case = Case { temperature: [288., 284., 280., 276., 270., 262.], t2: 288., qrain: 3e-4, qsnow: 0., qgraup: 0., w: 0.3 };
// Sub-freezing surface under a warm nose, rain falling: freezing rain.
const NOSE: Case = Case { temperature: [271., 277., 278., 270., 262., 255.], t2: 271., qrain: 3e-4, qsnow: 0., qgraup: 0., w: 0.1 };

fn fixture(dir: &Path, hour: usize, case: &Case, snownc: f32) -> PathBuf {
    let mut s = Schema::new(NcFormat::Offset64);
    let t = s.def_dim("Time", 0, true).unwrap();
    let strlen = s.def_dim("DateStrLen", 19, false).unwrap();
    let z = s.def_dim("bottom_top", NZ, false).unwrap();
    let y = s.def_dim("south_north", NY, false).unwrap();
    let x = s.def_dim("west_east", NX, false).unwrap();
    let zs = s.def_dim("bottom_top_stag", NZ + 1, false).unwrap();
    for name in ["START_DATE", "SIMULATION_START_DATE"] {
        s.put_global_attr(name, AttrValue::Text("2026-01-01_00:00:00".into())).unwrap();
    }
    s.put_global_attr("MAP_PROJ", AttrValue::Ints(vec![6])).unwrap();
    s.put_global_attr("GRID_ID", AttrValue::Ints(vec![1])).unwrap();
    s.put_global_attr("DX", AttrValue::Floats(vec![16000.])).unwrap();
    let times = s.def_var("Times", NcType::Char, &[t, strlen]).unwrap();
    let mut arrays = Vec::new();
    let mut add = |name: &str, dims: &[usize], values: Vec<f32>, units: &str| {
        let id = s.def_var(name, NcType::Float, dims).unwrap();
        s.put_var_attr(id, "units", AttrValue::Text(units.into())).unwrap();
        arrays.push((id, values));
    };
    for (name, value, units) in [
        ("HGT", 0., "m"), ("PBLH", 500., "m"), ("T2", case.t2, "K"), ("PSFC", 100000., "Pa"),
        ("U10", 5., "m/s"), ("V10", 0., "m/s"), ("TSK", case.t2, "K"),
        ("SNOWNC", snownc, "mm"), ("GRAUPELNC", 0., "mm"), ("SNOWH", 0., "m"),
    ] {
        add(name, &[t, y, x], vec![value; NX * NY], units);
    }
    add("XLAT", &[t, y, x], (0..NY).flat_map(|j| vec![42. + j as f32 * 0.2; NX]).collect(), "degree_north");
    add("XLONG", &[t, y, x], (0..NY).flat_map(|_| (0..NX).map(|i| -116. + i as f32 * 0.2)).collect(), "degree_east");
    let pressure: Vec<f64> = (0..NZ).map(|k| 99000. * (-(150. + 700. * k as f64) / 8000.).exp()).collect();
    add(
        "T",
        &[t, z, y, x],
        (0..NZ).flat_map(|k| vec![(case.temperature[k] / (pressure[k] / 100000.).powf(0.2857142857) - 300.) as f32; NX * NY]).collect(),
        "K",
    );
    add("P", &[t, z, y, x], vec![0.; NX * NY * NZ], "Pa");
    add("PB", &[t, z, y, x], pressure.iter().flat_map(|&p| vec![p as f32; NX * NY]).collect(), "Pa");
    // Saturated with respect to ice, so the Cobb layers are cloudy.
    let qv: Vec<f32> = (0..NZ)
        .flat_map(|k| {
            let tk = case.temperature[k];
            let es = 611.21 * (22.587 * (tk - 273.16) / (tk - 273.16 + 273.86)).exp();
            vec![(1.02 * 0.622 * es / (pressure[k] - es)) as f32; NX * NY]
        })
        .collect();
    add("QVAPOR", &[t, z, y, x], qv, "kg/kg");
    for (name, value) in [("QRAIN", case.qrain), ("QSNOW", case.qsnow), ("QGRAUP", case.qgraup)] {
        add(name, &[t, z, y, x], vec![value; NX * NY * NZ], "kg/kg");
    }
    add("W", &[t, zs, y, x], vec![case.w; NX * NY * (NZ + 1)], "m/s");
    add("PH", &[t, zs, y, x], vec![0.; NX * NY * (NZ + 1)], "m2/s2");
    // Interfaces at 0, 300, 1000, 1700, ... m: mass levels at 150, 650, 1350, ...
    let faces = [0., 300., 1000., 1700., 2400., 3100., 3800.];
    add("PHB", &[t, zs, y, x], faces.iter().flat_map(|h| vec![h * 9.81; NX * NY]).collect(), "m2/s2");
    let label = format!("2026-01-01_{hour:02}:00:00");
    let path = dir.join(format!("wrfout_d01_{}", label.replace(':', "_")));
    let mut w = NcWriter::create(&path, s).unwrap();
    w.write_record(0, times, VarData::Char(label.as_bytes())).unwrap();
    for (id, v) in arrays {
        w.write_record(0, id, VarData::F32(&v)).unwrap();
    }
    w.finish().unwrap();
    path
}

fn import(path: &Path, store: &Path, method: Option<&str>, only: &[&str]) -> StoreFieldSource {
    let task = spawn_process_paths(
        vec![path.to_path_buf()],
        store.to_path_buf(),
        WrfProcessOptions {
            ptype_method: method.map(str::to_string),
            only: only.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        },
    );
    let done = loop {
        match task.rx.recv().unwrap() {
            WrfProcessMessage::Progress(_) => {}
            WrfProcessMessage::Done(r) => break r.unwrap(),
        }
    };
    StoreFieldSource::open(store, &done.model, &done.run, 6).unwrap()
}

/// (rain, freezing rain, ice pellets, snow) of the first cell.
fn flags(src: &StoreFieldSource) -> [f32; 4] {
    [
        CanonicalField::CategoricalRain,
        CanonicalField::CategoricalFreezingRain,
        CanonicalField::CategoricalIcePellets,
        CanonicalField::CategoricalSnow,
    ]
    .map(|f| src.fetch(&FieldSelector::surface(f)).expect("categorical plane").values[0])
}

#[test]
fn every_method_types_cold_warm_and_nose_columns() {
    let s = Scratch::new("ptype", "methods");
    let expected = [
        (&COLD, [0., 0., 0., 1.]),
        (&WARM, [1., 0., 0., 0.]),
    ];
    for method in ["hydrometeor", "bourgouin", "ramer", "dominant"] {
        for (case, want) in &expected {
            let dir = s.0.join(format!("{method}-{}", want.iter().sum::<f32>() as i32 + want[3] as i32));
            std::fs::create_dir_all(&dir).unwrap();
            let end = fixture(&dir, 6, case, 0.);
            let src = import(&end, &dir.join("store"), Some(method), &[]);
            assert_eq!(flags(&src), *want, "{method} cold/warm column");
        }
    }
    // The nose: freezing rain by the hydrometeor rule (rain + sub-freezing skin),
    // and by Bourgouin (the cold layer is too shallow to refreeze).
    for method in ["hydrometeor", "bourgouin"] {
        let dir = s.0.join(format!("nose-{method}"));
        std::fs::create_dir_all(&dir).unwrap();
        let end = fixture(&dir, 6, &NOSE, 0.);
        let src = import(&end, &dir.join("store"), Some(method), &[]);
        assert_eq!(flags(&src), [0., 1., 0., 0.], "{method} nose column");
    }
}

#[test]
fn the_default_is_the_hrrr_style_hydrometeor_type_and_the_heuristic_is_selectable() {
    let s = Scratch::new("ptype", "default");
    for (case, want) in [(&COLD, [0., 0., 0., 1.]), (&WARM, [1., 0., 0., 0.]), (&NOSE, [0., 1., 0., 0.])] {
        let dir = s.0.join(format!("c{}", want.iter().enumerate().map(|(i, v)| *v as usize * (i + 1)).sum::<usize>()));
        std::fs::create_dir_all(&dir).unwrap();
        let end = fixture(&dir, 6, case, 0.);
        let default = import(&end, &dir.join("a"), None, &[]);
        let named = import(&end, &dir.join("b"), Some("hydrometeor"), &[]);
        let alias = import(&end, &dir.join("c"), Some("hrrr"), &[]);
        assert_eq!(flags(&default), want, "default is hydrometeor");
        assert_eq!(flags(&default), flags(&named));
        assert_eq!(flags(&default), flags(&alias));
    }
    // The old heuristic is still reachable by name (and an empty value is the default).
    let end = fixture(&s.0, 6, &COLD, 0.);
    let old = import(&end, &s.0.join("old"), Some("heuristic"), &[]);
    assert_eq!(flags(&old), [0., 0., 0., 1.]);
}

#[test]
fn an_unknown_method_is_named_in_the_notes_not_guessed() {
    let s = Scratch::new("ptype", "unknown");
    let end = fixture(&s.0, 6, &COLD, 0.);
    let task = spawn_process_paths(
        vec![end],
        s.0.join("store"),
        WrfProcessOptions { ptype_method: Some("nonsense".into()), ..Default::default() },
    );
    let done = loop {
        match task.rx.recv().unwrap() {
            WrfProcessMessage::Progress(_) => {}
            WrfProcessMessage::Done(r) => break r.unwrap(),
        }
    };
    assert!(done.notes.iter().any(|n| n.contains("unknown precipitation-type method")), "{:?}", done.notes);
}

#[test]
fn cobb_window_is_the_liquid_equivalent_times_the_cobb_ratio() {
    let s = Scratch::new("ptype", "cobb");
    let _start = fixture(&s.0, 0, &COLD, 0.);
    let end = fixture(&s.0, 6, &COLD, 2.);
    let src = import(&end, &s.0.join("store"), None, &["snow_cobb_window", "snow_10to1_window"]);
    let cobb = src.fetch(&FieldSelector::surface(CanonicalField::SnowfallCobb)).expect("cobb window").values[0];
    let ten = src.fetch(&FieldSelector::surface(CanonicalField::Snowfall10to1)).unwrap().values[0];
    assert_eq!(ten, 20.);
    // 2 mm liquid equivalent; the cloudy ascending layers sit at -5 to -23 C, so the lift-weighted
    // ratio is between the table's extremes for that range and the depth follows.
    let ratio = f64::from(cobb) / 2.0;
    assert!((8.0..=45.0).contains(&ratio), "cobb ratio {ratio}");
    let expected = {
        let t: Vec<f64> = COLD.temperature.to_vec();
        let p: Vec<f64> = (0..NZ).map(|k| 99000. * (-(150. + 700. * k as f64) / 8000.).exp()).collect();
        let q: Vec<f64> = t
            .iter()
            .zip(&p)
            .map(|(&tk, &p)| {
                let es = 611.21 * (22.587 * (tk - 273.16) / (tk - 273.16 + 273.86)).exp();
                1.02 * 0.622 * es / (p - es)
            })
            .collect();
        let z: Vec<f64> = (0..NZ).map(|k| 0.5 * ([0., 300., 1000., 1700., 2400., 3100., 3800.][k] + [0., 300., 1000., 1700., 2400., 3100., 3800.][k + 1])).collect();
        rustwx_calc::cobb::cobb_slr_column(&t, &p, &q, &[0.3; NZ], &z) as f64
    };
    assert!((ratio - expected).abs() < 0.2, "window ratio {ratio} vs column function {expected}");
}

#[test]
fn ensemble_type_probability_draws_for_members_imported_with_a_method() {
    let s = Scratch::new("ptype", "ens");
    let cold = s.0.join("m0");
    let warm = s.0.join("m1");
    std::fs::create_dir_all(&cold).unwrap();
    std::fs::create_dir_all(&warm).unwrap();
    let a = fixture(&cold, 6, &COLD, 0.);
    let b = fixture(&warm, 6, &WARM, 0.);
    for field in ["ptype_snow", "ptype_rain", "ptype_frzr", "ptype_ip"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_rw_ensbatch"))
            .env("GPUWM_PTYPE_METHOD", "bourgouin")
            .args(["--store-root", &s.0.join("ens-store").display().to_string()])
            .args(["--out-dir", &s.0.join(format!("out-{field}")).display().to_string()])
            .args(["--member", &format!("0={}", a.display()), "--member", &format!("1={}", b.display())])
            .args(["--field", field, "--products", "prob", "--threshold", "0.5"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{field}: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        let pictures: Vec<_> = walk(&s.0.join(format!("out-{field}")));
        assert!(!pictures.is_empty(), "{field}: no probability picture");
    }
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    if let Ok(read) = std::fs::read_dir(dir) {
        for entry in read.flatten() {
            let path = entry.path();
            if path.is_dir() {
                found.extend(walk(&path));
            } else if path.extension().is_some_and(|e| e == "png") {
                found.push(path);
            }
        }
    }
    found
}
