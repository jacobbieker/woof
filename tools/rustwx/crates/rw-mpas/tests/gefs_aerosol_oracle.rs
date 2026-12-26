//! rw-mpas's GEFS-Aerosols smoke, dust and unspc_fine columns (scalars::combine_gefs_aerosols, interpolate,
//! interpolate_species) against the fork's own lines: ufs-community/MPAS-Model 85a3243e (pull request 320)
//! mpas_init_atm_cases.F cases 7 and 9, compiled unchanged with the fork's gfortran flags by
//! tests/gefs_aerosol_oracle (make REF=<checkout>). Set MPAS_GEFS_AEROSOL_ORACLE to the built `oracle`;
//! without it the comparison is skipped and only the refusal is checked.
use rw_mpas::rrfs_init::scalars::{self, AerosolInputs, COUNT, INPUT_COUNT, UNSF};
use std::io::Write;

const TAG: f32 = 200100.0;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    /// A mixing ratio: mostly positive, some negative, exact zeros and negative zeros.
    fn q(&mut self) -> f32 {
        let u = self.next();
        if u < 0.08 {
            -0.0
        } else if u < 0.16 {
            0.0
        } else if u < 0.3 {
            -1.0e-8 * self.next()
        } else {
            1.0e-9 + 2.0e-7 * self.next() * self.next()
        }
    }
}

struct Case {
    nc: usize,
    nf: usize,
    nz: usize,
    levels: Vec<f32>,
    height: Vec<Vec<f32>>,
    grid: Vec<Vec<f32>>,
    /// SMKF, DSTF, DSTC, then scalars::GEFS_INPUTS; None is a field the file does not carry.
    fields: Vec<Option<Vec<Vec<f32>>>>,
}

fn case(seed: u64, present: &[bool; 14]) -> Case {
    let mut r = Rng(seed);
    let (nc, nf, nz) = (96, 11, 14);
    let mut levels = vec![TAG];
    levels.extend([100000.0, 92500.0, 85000.0, 70000.0, 50000.0, 30000.0, 20000.0, 10000.0, 5000.0, 1000.0]);
    let mut height = Vec::new();
    let mut grid = Vec::new();
    for c in 0..nc {
        let terrain = 1800.0 * r.next();
        let mut column = vec![terrain];
        let mut z = -300.0 + 200.0 * r.next();
        for _ in 1..nf {
            z += 400.0 + 2500.0 * r.next();
            column.push(z);
        }
        if c % 7 == 3 {
            column.swap(2, 3); // a first guess whose heights are not monotonic
        }
        height.push(column);
        // Some columns start below the first guess's first height (the lbc copies the level above there).
        let mut g = vec![terrain - if c % 3 == 0 { 250.0 * r.next() } else { 0.0 }];
        for k in 0..nz {
            let top = g[k] + 150.0 + 2600.0 * r.next() * (k as f32 + 1.0) / nz as f32;
            g.push(top);
        }
        grid.push(g);
    }
    let fields = present
        .iter()
        .map(|&on| on.then(|| (0..nc).map(|_| (0..nf).map(|_| r.q()).collect()).collect()))
        .collect();
    Case { nc, nf, nz, levels, height, grid, fields }
}

fn rust(case: &Case, lbc: bool, smoke: bool, dust: bool, anthro: bool) -> Vec<Vec<f32>> {
    let mut fg: Vec<Vec<Vec<f32>>> = (0..INPUT_COUNT).map(|_| Vec::new()).collect();
    let slots: Vec<usize> = [12, 13, 14].into_iter().chain(COUNT..INPUT_COUNT).collect();
    for (slot, field) in slots.iter().zip(&case.fields) {
        if let Some(values) = field {
            fg[*slot] = values.clone();
        }
    }
    scalars::combine_gefs_aerosols(&mut fg, case.nc, case.nf, smoke, dust).unwrap();
    let mut out = scalars::interpolate(&fg, &case.levels, &case.height, &case.grid, lbc, smoke, dust).unwrap();
    let mut unspc = vec![0.0; case.nc * case.nz];
    if anthro {
        scalars::interpolate_species(&fg[UNSF], &mut unspc, &case.levels, &case.height, &case.grid, lbc, true).unwrap();
    }
    vec![std::mem::take(&mut out[12]), std::mem::take(&mut out[13]), std::mem::take(&mut out[14]), unspc]
}

fn fortran(oracle: &str, case: &Case, lbc: bool, smoke: bool, dust: bool, anthro: bool) -> Vec<Vec<f32>> {
    let dir = std::env::temp_dir().join(format!("gefs-aerosol-oracle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, output) = (dir.join("in.bin"), dir.join("out.bin"));
    let mut bytes = Vec::new();
    for v in [case.nc, case.nf, case.nz, lbc as usize, smoke as usize, dust as usize, anthro as usize] {
        bytes.extend((v as i32).to_le_bytes());
    }
    let put = |bytes: &mut Vec<u8>, columns: &[Vec<f32>]| {
        for column in columns {
            for v in column {
                bytes.extend(v.to_le_bytes());
            }
        }
    };
    for v in &case.levels {
        bytes.extend(v.to_le_bytes());
    }
    put(&mut bytes, &case.height);
    put(&mut bytes, &case.grid);
    let zero = vec![vec![0.0f32; case.nf]; case.nc];
    let field = |i: usize| case.fields[i].as_ref().unwrap_or(&zero);
    // The order driver.F90 allocates them in: smoke, sulphate, om_ho, om_hi, bc_ho, bc_hi; dust_fine, dust_coarse,
    // dust1..dust5; unspc_fine.
    if smoke {
        for i in [0, 3, 4, 5, 6, 7] {
            put(&mut bytes, field(i));
        }
    }
    if dust {
        for i in [1, 2, 8, 9, 10, 11, 12] {
            put(&mut bytes, field(i));
        }
    }
    if anthro {
        put(&mut bytes, field(13));
    }
    std::fs::File::create(&input).unwrap().write_all(&bytes).unwrap();
    let status = std::process::Command::new(oracle).arg(&input).arg(&output).status().unwrap();
    assert!(status.success());
    let words = std::fs::read(&output).unwrap();
    let value = |s: usize, k: usize, c: usize| {
        let at = 4 * (s + 4 * (k + case.nz * c));
        f32::from_le_bytes(words[at..at + 4].try_into().unwrap())
    };
    (0..4).map(|s| (0..case.nc).flat_map(|c| (0..case.nz).map(move |k| (c, k))).map(|(c, k)| value(s, k, c)).collect()).collect()
}

#[test]
fn gefs_aerosol_columns_match_the_fork_word_for_word() {
    let Some(oracle) = std::env::var_os("MPAS_GEFS_AEROSOL_ORACLE") else {
        eprintln!("MPAS_GEFS_AEROSOL_ORACLE unset: comparison skipped");
        return;
    };
    let oracle = oracle.to_str().unwrap().to_string();
    let all = [true; 14];
    let mut only_parts = all;
    only_parts[0] = false; // no SMKF: GEFS-Aerosols carries sulphate, OM and BC only
    only_parts[1] = false;
    only_parts[2] = false; // no DSTF/DSTC
    let mut some_absent = all;
    some_absent[5] = false; // no OMHI
    some_absent[13] = false; // no UNSF
    let mut compared = 0usize;
    for (seed, present) in [(11u64, all), (23, only_parts), (37, some_absent)] {
        let case = case(seed, &present);
        for lbc in [false, true] {
            for (smoke, dust, anthro) in [(true, true, true), (true, false, false), (false, true, false), (true, true, false)] {
                let ours = rust(&case, lbc, smoke, dust, anthro);
                let theirs = fortran(&oracle, &case, lbc, smoke, dust, anthro);
                let active = [smoke, dust, dust, anthro];
                for s in 0..4 {
                    if !active[s] {
                        continue;
                    }
                    for (i, (a, b)) in ours[s].iter().zip(&theirs[s]).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(),
                                   "seed {seed} lbc {lbc} species {s} cell {} level {}: {a:e} vs fork {b:e}",
                                   i / case.nz, i % case.nz);
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 75_000, "{compared}");
    eprintln!("{compared} words equal");
}

#[test]
fn gefs_dust_without_its_bins_is_refused() {
    let mut present = [true; 14];
    present[10] = false; // no DUST3
    let case = case(5, &present);
    let mut fg: Vec<Vec<Vec<f32>>> = (0..INPUT_COUNT).map(|_| Vec::new()).collect();
    for (i, field) in case.fields.iter().enumerate().skip(3) {
        if let Some(values) = field {
            fg[COUNT + i - 3] = values.clone();
        }
    }
    let error = scalars::combine_gefs_aerosols(&mut fg, case.nc, case.nf, true, true).unwrap_err().to_string();
    assert!(error.contains("DUST3"), "{error}");
    // Without dust the bins are not needed.
    scalars::combine_gefs_aerosols(&mut fg, case.nc, case.nf, true, false).unwrap();
}

#[test]
fn rrfs_a_source_reads_no_gefs_field() {
    for name in scalars::GEFS_INPUTS {
        assert_eq!(scalars::input_index_for(name, AerosolInputs::RrfsA), None, "{name}");
        assert!(scalars::input_index_for(name, AerosolInputs::GefsAerosols).unwrap() >= COUNT);
    }
    assert_eq!(scalars::input_index_for("SMKF", AerosolInputs::RrfsA), Some(12));
}
