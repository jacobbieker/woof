//! Compare `rustwx_calc::ptype` Ramer and Bourgouin with the UPP Fortran on
//! random soundings.  Run through `tests/upp_gate/run.sh` (needs gfortran and
//! network); ignored otherwise.
use rustwx_calc::ptype_upp::{bourgouin, ramer, Column};
use std::fmt::Write as _;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn f32q(v: f64) -> f64 {
    v as f32 as f64
}

#[test]
#[ignore]
fn ptype_matches_upp_fortran() {
    let exe = std::env::var("UPP_GATE_EXE").expect("UPP_GATE_EXE");
    let dir = std::path::PathBuf::from(std::env::var("UPP_GATE_DIR").expect("UPP_GATE_DIR"));
    let (n, nl) = (4000usize, 28usize);
    let mut rng = Lcg(20261215);
    let mut text = String::new();
    writeln!(text, "{n} {nl}").unwrap();
    // The Bourgouin draws: r1 and r2 per cell, the file order the driver expects.
    let draws: Vec<f64> = (0..2 * n).map(|_| f32q(rng.next())).collect();
    for d in &draws {
        writeln!(text, "{d:.9}").unwrap();
    }
    let mut cols = Vec::new();
    for _ in 0..n {
        let t_sfc = 255.0 + 20.0 * rng.next();
        let lapse = 0.003 + 0.005 * rng.next();
        let nose_z = 500.0 + 2500.0 * rng.next();
        let nose_amp = if rng.next() < 0.9 { 18.0 * rng.next() } else { 0.0 };
        let nose_w = 300.0 + 1200.0 * rng.next();
        let rh = 0.55 + 0.45 * rng.next();
        let z: Vec<f64> = (0..nl).map(|k| f32q(20.0 + 22.0 * (k as f64).powf(1.9) + 5.0 * k as f64)).collect();
        let t: Vec<f64> = z
            .iter()
            .map(|&z| f32q(t_sfc - lapse * z + nose_amp * (-((z - nose_z) / nose_w).powi(2)).exp()))
            .collect();
        let psfc = f32q(95000.0 + 8000.0 * rng.next());
        let p: Vec<f64> = z.iter().map(|&z| f32q(psfc * (-z / 8200.0).exp())).collect();
        let q: Vec<f64> = t
            .iter()
            .zip(&p)
            .map(|(&t, &p)| {
                let es = 611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp();
                f32q((rh * 0.622 * es / (p - 0.378 * es)).max(1e-7))
            })
            .collect();
        cols.push((t, p, q, z, psfc));
    }
    for (t, p, q, z, psfc) in &cols {
        let c = Column { t, p, q, z, psfc: *psfc };
        let (zi, pi) = c.interfaces();
        writeln!(text, "{psfc:.9}").unwrap();
        for v in [t.as_slice(), q.as_slice(), p.as_slice(), pi.as_slice(), zi.as_slice()] {
            writeln!(text, "{}", v.iter().map(|x| format!("{x:.9e}")).collect::<Vec<_>>().join(" ")).unwrap();
        }
    }
    let input = dir.join("columns.txt");
    let output = dir.join("fortran.txt");
    std::fs::write(&input, text).unwrap();
    assert!(std::process::Command::new(&exe).arg(&input).arg(&output).status().unwrap().success());
    let fortran: Vec<(u8, u8)> = std::fs::read_to_string(&output)
        .unwrap()
        .lines()
        .map(|l| {
            let mut it = l.split_whitespace().map(|v| v.parse::<u8>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
        })
        .collect();
    assert_eq!(fortran.len(), n);
    let (mut ramer_bad, mut bourg_bad) = (0usize, 0usize);
    let mut kinds = std::collections::BTreeMap::new();
    for (i, (t, p, q, z, psfc)) in cols.iter().enumerate() {
        let c = Column { t, p, q, z, psfc: *psfc };
        let r = ramer(&c);
        // Bourgouin draws are the two the Fortran reads: draw i and draw n + i.
        let b = bourgouin_with_draws(&c, draws[i], draws[n + i]);
        *kinds.entry((fortran[i].0, fortran[i].1)).or_insert(0usize) += 1;
        if r != fortran[i].0 {
            ramer_bad += 1;
        }
        if b != fortran[i].1 {
            bourg_bad += 1;
        }
    }
    println!("cells {n}: ramer mismatches {ramer_bad}, bourgouin mismatches {bourg_bad}");
    println!("fortran (ramer, bourgouin) code counts: {kinds:?}");
    assert!(ramer_bad * 200 <= n, "ramer: {ramer_bad} of {n} differ from UPP");
    assert!(bourg_bad * 200 <= n, "bourgouin: {bourg_bad} of {n} differ from UPP");
    let _ = bourgouin; // the public entry point is exercised by the unit tests
}

fn bourgouin_with_draws(c: &Column, r1: f64, r2: f64) -> u8 {
    rustwx_calc::ptype_upp::bourgouin_draws(c, r1, r2)
}
