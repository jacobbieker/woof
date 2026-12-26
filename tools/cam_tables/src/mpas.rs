//! MPAS-A v8.4.2 CAM table reads, `rw_mpas_cam_tables_*` ABI 1.
//!
//! Raw words exactly as mpas_atmphys_camrad_init.F reads them: radabs_initialize
//! (CAM_ABS_DATA.DBL, :343-359), aer_optics_initialize (CAM_AEROPT_DATA.DBL,
//! :611-646) and oznini (OZONE_PLEV/LAT/DAT.TBL, :780-824, list-directed REAL).
//! No initialization arithmetic: pin stays in hPa, OPAC tables stay unmixed.
//! The five MPAS-Data c57dbc7 files are byte-identical to WRF v4.6.1 run/ tables
//! (public domain, woof/data/cam3/README.md) and are checked against those pins.
use super::{records, verified_file};
use std::{
    ffi::{c_char, CStr},
    path::Path,
};

const ABI: u32 = 1;
const LATS: usize = 64;
const NSPINT: usize = 19;
const IRH: usize = 8;
const ABS_NAMES: [&str; 7] = [
    "ah2onw", "eh2onw", "ah2ow", "cn_ah2ow", "cn_eh2ow", "ln_ah2ow", "ln_eh2ow",
];
const AER_NAMES: [&str; 25] = [
    "rh_opac", "ksul_opac", "wsul_opac", "gsul_opac", "kssam_opac", "wssam_opac", "gssam_opac",
    "ksscm_opac", "wsscm_opac", "gsscm_opac", "kcphil_opac", "wcphil_opac", "gcphil_opac", "kcb",
    "wcb", "gcb", "kdst", "wdst", "gdst", "kbg", "wbg", "gbg", "kvolc", "wvolc", "gvolc",
];
/// MPAS filename, then the WRF run/ filename carrying the same pinned bytes.
const FILES: [(&str, &str); 5] = [
    ("CAM_ABS_DATA.DBL", "CAM_ABS_DATA"),
    ("CAM_AEROPT_DATA.DBL", "CAM_AEROPT_DATA"),
    ("OZONE_PLEV.TBL", "ozone_plev.formatted"),
    ("OZONE_LAT.TBL", "ozone_lat.formatted"),
    ("OZONE_DAT.TBL", "ozone.formatted"),
];

enum Data {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

struct Table {
    name: [u8; 32],
    extent: Vec<u64>,
    data: Data,
}

pub struct MpasCamTables {
    tables: Vec<Table>,
}

#[repr(C)]
pub struct MpasCamView {
    name: [c_char; 32],
    kind: u32,
    rank: u32,
    lower: [i32; 5],
    extent: [u64; 5],
    stride: [u64; 5],
    count: u64,
    data: *const std::ffi::c_void,
}

fn table(name: &str, extent: &[usize], data: Data) -> Table {
    let mut n = [0u8; 32];
    n[..name.len()].copy_from_slice(name.as_bytes());
    Table { name: n, extent: extent.iter().map(|&e| e as u64).collect(), data }
}

fn pinned(root: &Path, index: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (mpas, wrf) = FILES[index];
    let path = root.join(mpas);
    if path.exists() {
        verified_file(&path, wrf).map_err(|e| format!("{mpas}: {e}").into())
    } else {
        verified_file(&root.join(wrf), wrf)
            .map_err(|e| format!("{mpas} (or WRF {wrf}) in {}: {e}", root.display()).into())
    }
}

/// `read(unit,*) x` into default REAL, one record per read (oznini :791,803,819).
fn list_directed(bytes: &[u8], count: usize, file: &str) -> Result<Vec<f32>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| format!("{file}: not text"))?;
    let mut lines = text.lines();
    let mut out = Vec::with_capacity(count);
    for record in 0..count {
        let line = lines
            .next()
            .ok_or_else(|| format!("{file}: end of file at record {}", record + 1))?;
        let word = line
            .split(|c: char| c == ',' || c == '/' || c.is_ascii_whitespace())
            .find(|w| !w.is_empty())
            .ok_or_else(|| format!("{file}: record {} has no value", record + 1))?;
        let value: f32 = word
            .replace(['D', 'd'], "e")
            .parse()
            .map_err(|_| format!("{file}: record {} is not a REAL: {word}", record + 1))?;
        out.push(value);
    }
    Ok(out)
}

impl MpasCamTables {
    pub fn load(root: &Path, levels: usize, months: usize) -> Result<Self, Box<dyn std::error::Error>> {
        if levels == 0 || months == 0 {
            return Err("nOznLevels and nMonths must be positive".into());
        }
        let mut tables = Vec::new();
        let abs = records(&pinned(root, 0)?, &[10 * 10 * 25 * 21 * 7; 7])?;
        for (name, words) in ABS_NAMES.iter().zip(abs) {
            tables.push(table(name, &[10, 10, 25, 21, 7], Data::F64(words)));
        }
        let mut lengths = vec![NSPINT, IRH];
        lengths.extend([IRH * NSPINT; 12]);
        lengths.extend([NSPINT; 3]);
        lengths.extend([4 * NSPINT; 3]);
        lengths.extend([NSPINT; 6]);
        let mut aer = records(&pinned(root, 1)?, &lengths)?;
        aer.remove(0); // dummy(nspint)
        for (i, (name, words)) in AER_NAMES.iter().zip(aer).enumerate() {
            let extent: &[usize] = match i {
                0 => &[IRH],
                1..=12 => &[IRH, NSPINT],
                16..=18 => &[4, NSPINT],
                _ => &[NSPINT],
            };
            tables.push(table(name, extent, Data::F64(words)));
        }
        let pin = list_directed(&pinned(root, 2)?, levels, FILES[2].0)?;
        tables.push(table("pin", &[levels], Data::F32(pin)));
        let lat = list_directed(&pinned(root, 3)?, LATS, FILES[3].0)?;
        tables.push(table("lat_ozone", &[LATS], Data::F32(lat)));
        let oz = list_directed(&pinned(root, 4)?, levels * LATS * months, FILES[4].0)?;
        tables.push(table("ozmixin", &[1, levels, LATS, months], Data::F32(oz)));
        Ok(Self { tables })
    }
}

fn write_error(error: *mut c_char, size: usize, message: &str) {
    if error.is_null() || size == 0 {
        return;
    }
    let n = message.len().min(size - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(message.as_ptr() as *const c_char, error, n);
        *error.add(n) = 0;
    }
}

#[no_mangle]
pub extern "C" fn rw_mpas_cam_tables_abi() -> u32 {
    ABI
}

/// # Safety
/// `directory` is a NUL-terminated path; `error` holds `error_size` bytes or is null.
#[no_mangle]
pub unsafe extern "C" fn rw_mpas_cam_tables_open(
    directory: *const c_char,
    ozone_levels: usize,
    months: usize,
    error: *mut c_char,
    error_size: usize,
) -> *mut MpasCamTables {
    if directory.is_null() {
        write_error(error, error_size, "null CAM table directory");
        return std::ptr::null_mut();
    }
    let result = CStr::from_ptr(directory)
        .to_str()
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
        .and_then(|d| MpasCamTables::load(Path::new(d), ozone_levels, months));
    match result {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(e) => {
            write_error(error, error_size, &format!("rw-mpas CAM tables: {e}"));
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `handle` is null or from `rw_mpas_cam_tables_open` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn rw_mpas_cam_tables_count(handle: *const MpasCamTables) -> usize {
    if handle.is_null() {
        0
    } else {
        (&(*handle).tables).len()
    }
}

/// # Safety
/// `handle` as for count; `view` points to writable storage. Data borrows the handle.
#[no_mangle]
pub unsafe extern "C" fn rw_mpas_cam_tables_view(
    handle: *const MpasCamTables,
    index: usize,
    view: *mut MpasCamView,
) -> i32 {
    if handle.is_null() || view.is_null() {
        return 1;
    }
    let tables = &(*handle).tables;
    let Some(t) = tables.get(index) else { return 2 };
    let mut v = MpasCamView {
        name: [0; 32],
        kind: 0,
        rank: t.extent.len() as u32,
        lower: [0; 5],
        extent: [0; 5],
        stride: [0; 5],
        count: 0,
        data: std::ptr::null(),
    };
    for (dst, src) in v.name.iter_mut().zip(t.name) {
        *dst = src as c_char;
    }
    let mut stride = 1u64;
    for (d, &e) in t.extent.iter().enumerate() {
        v.lower[d] = 1;
        v.extent[d] = e;
        v.stride[d] = stride;
        stride *= e;
    }
    v.count = stride;
    (v.kind, v.data) = match &t.data {
        Data::F32(w) => (4, w.as_ptr() as *const _),
        Data::F64(w) => (8, w.as_ptr() as *const _),
    };
    *view = v;
    0
}

/// # Safety
/// `handle` is null or from `rw_mpas_cam_tables_open`; freed once.
#[no_mangle]
pub unsafe extern "C" fn rw_mpas_cam_tables_free(handle: *mut MpasCamTables) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn list_directed_reads_first_value_per_record() {
        let v = list_directed(b"  .1587E-05\n 0.2842 7\n1.5D2,3\n", 3, "t").unwrap();
        assert_eq!(v, vec![0.1587e-5_f32, 0.2842, 150.0]);
        assert!(list_directed(b"1\n", 2, "t").is_err());
    }
}
