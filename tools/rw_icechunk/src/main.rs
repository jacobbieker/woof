//! Native history arrays in atomic, append-only Zarr v3 snapshots.
use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream};
use icechunk::{
    Repository, Store,
    config::{S3Credentials, S3StaticCredentials},
    format::ByteRange,
    storage::{S3Options, new_local_filesystem_storage, new_s3_storage},
};
use netcdf_reader::{NcAttribute, NcFile, NcSliceInfo, NcSliceInfoElem, NcType};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use tokio::sync::RwLock;

const ABI: &str = "rw_icechunk --request REQUEST.json schema=icechunk-output.request/v1 modes=run,append,finalize progress=jsonl native-arrays=v1 names=woof.icechunk-names/v1 run-config=woof.run-config/v1";
const SOURCE_REV: &str = concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));
#[derive(Deserialize)]
struct Request {
    schema: String,
    mode: String,
    store: String,
    #[serde(default)]
    inputs: Vec<PathBuf>,
    #[serde(default = "default_chunks")]
    chunks: BTreeMap<String, usize>,
    /// ERA5-style names for a new store (woof/data/icechunk_names.json). Absent, a new
    /// store keeps the native history names.
    #[serde(default)]
    names: Option<Names>,
    /// The run's full resolved configuration (woof/io/run_config.py), stored in the root
    /// attributes so the store reproduces itself. Carries its own `digest`.
    #[serde(default)]
    run_config: Option<Value>,
}
const RUN_CONFIG_KEYS: [&str; 4] = [
    "woof_run_config",
    "woof_run_config_schema",
    "woof_run_config_digest",
    "woof_run_config_history",
];
/// The root attributes that carry the run configuration after this write: the store's own
/// when the request names none or the same (by digest); a differing one replaces it and the
/// replaced document joins `woof_run_config_history`, never silently overwritten.
/// Mirrors woof.io.run_config.merged_attrs.
fn run_config_attrs(existing: &Value, request: Option<&Value>) -> Result<serde_json::Map<String, Value>> {
    let mut out = serde_json::Map::new();
    for key in RUN_CONFIG_KEYS {
        if let Some(v) = existing.get(key) {
            out.insert(key.into(), v.clone());
        }
    }
    let Some(new) = request else { return Ok(out) };
    let digest = new
        .get("digest")
        .and_then(Value::as_str)
        .context("run_config carries no digest")?
        .to_string();
    if out.get("woof_run_config_digest").and_then(Value::as_str) == Some(digest.as_str()) {
        return Ok(out);
    }
    let mut history: Vec<Value> = out
        .get("woof_run_config_history")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(old) = out.get("woof_run_config") {
        history.push(old.clone());
    }
    out.insert("woof_run_config".into(), new.clone());
    out.insert("woof_run_config_digest".into(), json!(digest));
    out.insert(
        "woof_run_config_schema".into(),
        new.get("schema").cloned().unwrap_or(Value::Null),
    );
    if !history.is_empty() {
        out.insert("woof_run_config_history".into(), Value::Array(history));
    }
    Ok(out)
}
/// Native name -> ERA5-style name for one history layout (`wrf` or `hex`).
#[derive(Clone, Deserialize, Default)]
struct Route {
    #[serde(default)]
    dimensions: BTreeMap<String, String>,
    #[serde(default)]
    variables: BTreeMap<String, String>,
    #[serde(default)]
    conversions: BTreeMap<String, Conversion>,
    #[serde(default)]
    standard_names: BTreeMap<String, String>,
}
/// CF decoding from the native units to ERA5's; the stored values stay native.
#[derive(Clone, Deserialize)]
struct Conversion {
    scale_factor: f64,
    add_offset: f64,
    units: String,
    #[serde(default)]
    from_units: String,
}
#[derive(Deserialize)]
struct Names {
    schema: String,
    #[serde(default = "default_source_attribute")]
    source_name_attribute: String,
    #[serde(default)]
    routes: BTreeMap<String, Route>,
}
fn default_source_attribute() -> String {
    "source_name".into()
}
fn default_chunks() -> BTreeMap<String, usize> {
    [
        ("time", 1),
        ("level", 4),
        ("y", 256),
        ("x", 256),
        ("cell", 16384),
        ("other", 64),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v))
    .collect()
}
#[derive(Default, Serialize, Deserialize)]
struct State {
    times: Vec<i64>,
    digests: Vec<String>,
    arrays: BTreeMap<String, Value>,
    #[serde(default)]
    frames: Vec<Value>,
    /// The naming table's schema; absent in a store of native names (before
    /// woof.icechunk-names/v1), which keeps them on resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    names: Option<String>,
}
struct Array {
    name: String,
    dims: Vec<String>,
    /// The history file's own dimension names, which pick the chunk policy.
    native_dims: Vec<String>,
    shape: Vec<usize>,
    dtype: String,
    width: usize,
    attrs: Value,
    bytes: Vec<u8>,
}

fn cpu_seconds() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // getrusage initializes the structure only on success.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } == 0 {
            let usage = unsafe { usage.assume_init() };
            return Some(
                (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) as f64
                    + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 / 1e6,
            );
        }
    }
    None
}
fn attributes(attrs: &[NcAttribute]) -> Value {
    let mut out = serde_json::Map::new();
    for a in attrs {
        if let Some(v) = a.value.as_string() {
            out.insert(a.name.clone(), json!(v.trim_end_matches('\0')));
        } else if let Some(v) = a.value.as_f64_vec() {
            out.insert(
                a.name.clone(),
                if v.len() == 1 { json!(v[0]) } else { json!(v) },
            );
        }
    }
    Value::Object(out)
}
fn times(file: &NcFile) -> Result<Vec<i64>> {
    for name in ["Times", "xtime"] {
        if let Ok(v) = file.variable(name) {
            let raw = file.read_variable_char_bytes(name)?;
            let width = v
                .dimensions
                .last()
                .context("time strings have no width")?
                .size as usize;
            ensure!(width > 0, "empty time strings");
            return raw
                .chunks(width)
                .map(|bytes| {
                    let s = std::str::from_utf8(bytes)?.trim_matches(['\0', ' ']);
                    let s = s.replace('_', "T");
                    Ok(
                        chrono::NaiveDateTime::parse_from_str(&s, "%Y-%m-%dT%H:%M:%S")?
                            .and_utc()
                            .timestamp(),
                    )
                })
                .collect();
        }
    }
    bail!("history has neither Times nor xtime; no valid time can be assigned")
}
fn is_time(s: &str) -> bool {
    s.eq_ignore_ascii_case("time")
}
fn read_array(file: &NcFile, v: &netcdf_reader::NcVariable, frame: usize) -> Result<Array> {
    let mut start = vec![0; v.dimensions.len()];
    let mut counts: Vec<usize> = v.dimensions.iter().map(|d| d.size as usize).collect();
    let mut dims = Vec::new();
    let mut shape = Vec::new();
    for (i, d) in v.dimensions.iter().enumerate() {
        if is_time(&d.name) {
            ensure!(i == 0, "{} has non-leading time dimension", v.name);
            start[i] = frame;
            counts[i] = 1;
        } else {
            dims.push(d.name.clone());
            shape.push(d.size as usize);
        }
    }
    macro_rules! numeric {
        ($t:ty,$name:expr) => {{
            let selection = NcSliceInfo {
                selections: start
                    .iter()
                    .zip(&counts)
                    .map(|(s, n)| NcSliceInfoElem::Slice {
                        start: *s as u64,
                        end: (s + n) as u64,
                        step: 1,
                    })
                    .collect(),
            };
            let data = file.read_variable_slice::<$t>(&v.name, &selection)?;
            let bytes = data.iter().flat_map(|x| x.to_le_bytes()).collect();
            ($name.to_string(), std::mem::size_of::<$t>(), bytes)
        }};
    }
    let (dtype, width, bytes) = match v.dtype {
        NcType::Float => numeric!(f32, "float32"),
        NcType::Double => numeric!(f64, "float64"),
        NcType::Int => numeric!(i32, "int32"),
        NcType::UInt => numeric!(u32, "uint32"),
        NcType::Short => numeric!(i16, "int16"),
        NcType::UShort => numeric!(u16, "uint16"),
        NcType::Int64 => numeric!(i64, "int64"),
        NcType::UInt64 => numeric!(u64, "uint64"),
        NcType::Byte => numeric!(i8, "int8"),
        NcType::UByte => numeric!(u8, "uint8"),
        // NetCDF-4 stores NC_CHAR as a one-byte fixed-length HDF5 string,
        // which the reader types as String (WRF's `Times` in a NETCDF4 or
        // NETCDF4_CLASSIC wrfout). read_variable_char_bytes takes exactly
        // that storage and refuses a variable-length NC_STRING.
        NcType::Char | NcType::String => {
            let all = file.read_variable_char_bytes(&v.name).with_context(|| {
                format!(
                    "{} ({:?}) cannot be read as NC_CHAR bytes; refusing to omit a history field",
                    v.name, v.dtype
                )
            })?;
            let n: usize = shape.iter().product();
            let offset = if v.dimensions.first().is_some_and(|d| is_time(&d.name)) {
                frame * n
            } else {
                0
            };
            ensure!(
                offset + n <= all.len(),
                "{} holds {} bytes; frame {} needs bytes {}..{}",
                v.name,
                all.len(),
                frame,
                offset,
                offset + n
            );
            ("uint8".into(), 1, all[offset..offset + n].to_vec())
        }
        _ => bail!(
            "{} has unsupported native type {:?}; refusing to omit a history field",
            v.name,
            v.dtype
        ),
    };
    let mut attrs = attributes(&v.attributes);
    if let Some(desc) = attrs.get("description").cloned() {
        attrs
            .as_object_mut()
            .unwrap()
            .entry("long_name")
            .or_insert(desc);
    }
    let standard = match v.name.as_str() {
        "T2" | "temperature" => Some("air_temperature"),
        "theta" => Some("air_potential_temperature"),
        "PSFC" => Some("surface_air_pressure"),
        "pressure" => Some("air_pressure"),
        "HGT" | "ter" => Some("surface_altitude"),
        "TSK" => Some("surface_temperature"),
        "SST" => Some("sea_surface_temperature"),
        _ => None,
    };
    if let Some(standard) = standard {
        attrs
            .as_object_mut()
            .unwrap()
            .entry("standard_name")
            .or_insert(json!(standard));
    }
    // Native WRF metadata uses these coordinate spellings; preserve staggered coordinates.
    let (lat, lon) = if dims.iter().any(|d| d == "west_east_stag") {
        ("XLAT_U", "XLONG_U")
    } else if dims.iter().any(|d| d == "south_north_stag") {
        ("XLAT_V", "XLONG_V")
    } else {
        ("XLAT", "XLONG")
    };
    if dims.iter().any(|d| d.starts_with("south_north"))
        && v.name != lat
        && v.name != lon
        && file.variable(lat).is_ok()
        && file.variable(lon).is_ok()
    {
        attrs["coordinates"] = json!(format!("{lat} {lon}"));
        if projection(file).is_some() {
            attrs["grid_mapping"] = json!("crs");
        }
    }
    if v.name.starts_with("XLAT") {
        attrs["standard_name"] = json!("latitude");
        attrs["units"] = json!("degrees_north");
    }
    if v.name.starts_with("XLONG") {
        attrs["standard_name"] = json!("longitude");
        attrs["units"] = json!("degrees_east");
    }
    if dims.iter().any(|d| d == "nCells")
        && !["latCell", "lonCell"].contains(&v.name.as_str())
        && file.variable("latCell").is_ok()
        && file.variable("lonCell").is_ok()
    {
        attrs["coordinates"] = json!("latCell lonCell");
    }
    Ok(Array {
        name: v.name.clone(),
        native_dims: dims.clone(),
        dims,
        shape,
        dtype,
        width,
        attrs,
        bytes,
    })
}
/// Which naming route a history file takes: MPAS-style cell history is `hex`.
fn route_of(arrays: &[Array]) -> &'static str {
    if arrays
        .iter()
        .any(|a| a.native_dims.iter().any(|d| d == "nCells"))
    {
        "hex"
    } else {
        "wrf"
    }
}
/// Give one frame's native arrays their ERA5-style names (planetary-datasets'
/// convention): each renamed array records its native name in `source_name`,
/// gains a long name if it had none, a CF standard name where the table has
/// one, and the table's unit conversion as `scale_factor`/`add_offset` over its
/// unchanged native values when its units are the ones the conversion is from.
/// Two arrays of one frame the table would give one name both keep their
/// native names. Returns the colliding native names.
fn rename(arrays: &mut [Array], route: &Route, source_attribute: &str) -> Vec<String> {
    let mut wanted: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, a) in arrays.iter().enumerate() {
        let new = route.variables.get(&a.name).unwrap_or(&a.name);
        wanted.entry(new.clone()).or_default().push(i);
    }
    let mut finals: BTreeMap<String, String> = BTreeMap::new();
    let mut collided = Vec::new();
    for (new, members) in &wanted {
        for &i in members {
            let native = arrays[i].name.clone();
            if members.len() > 1 {
                if *new != native {
                    collided.push(native.clone());
                }
                finals.insert(native.clone(), native);
            } else {
                finals.insert(native, new.clone());
            }
        }
    }
    for a in arrays.iter_mut() {
        let native = a.name.clone();
        let new = finals[&native].clone();
        let attrs = a
            .attrs
            .as_object_mut()
            .expect("array attributes are an object");
        if new != native {
            attrs.insert(source_attribute.into(), json!(native));
            if attrs
                .get("long_name")
                .and_then(Value::as_str)
                .is_none_or(|s| s.trim().is_empty())
            {
                attrs.insert("long_name".into(), json!(new.replace('_', " ")));
            }
            if let Some(standard) = route.standard_names.get(&native) {
                attrs.insert("standard_name".into(), json!(standard));
            }
            if let Some(c) = route.conversions.get(&native) {
                let units = attrs
                    .get("units")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                if units.is_empty() || units == c.from_units {
                    attrs.insert("scale_factor".into(), json!(c.scale_factor));
                    attrs.insert("add_offset".into(), json!(c.add_offset));
                    attrs.insert("units".into(), json!(c.units));
                }
            }
        }
        if let Some(coordinates) = attrs.get("coordinates").and_then(Value::as_str) {
            let renamed: Vec<&str> = coordinates
                .split_whitespace()
                .map(|t| finals.get(t).map(String::as_str).unwrap_or(t))
                .collect();
            attrs.insert("coordinates".into(), json!(renamed.join(" ")));
        }
        a.name = new;
        a.dims = a
            .native_dims
            .iter()
            .map(|d| route.dimensions.get(d).unwrap_or(d).clone())
            .collect();
    }
    collided
}
fn projection(file: &NcFile) -> Option<Value> {
    let a = attributes(file.global_attributes().ok()?);
    let val = |key: &str| a.get(key).cloned().unwrap_or(json!(0));
    let p = a.get("MAP_PROJ")?.as_f64()? as i32;
    let mut c = match p {
        1 => {
            json!({"grid_mapping_name":"lambert_conformal_conic","standard_parallel":[val("TRUELAT1"),val("TRUELAT2")],"longitude_of_central_meridian":val("STAND_LON"),"latitude_of_projection_origin":val("MOAD_CEN_LAT")})
        }
        2 => {
            json!({"grid_mapping_name":"polar_stereographic","straight_vertical_longitude_from_pole":val("STAND_LON"),"latitude_of_projection_origin":if a.get("TRUELAT1")?.as_f64()? < 0. {-90.}else{90.},"standard_parallel":val("TRUELAT1")})
        }
        3 => {
            json!({"grid_mapping_name":"mercator","longitude_of_projection_origin":val("STAND_LON"),"standard_parallel":val("TRUELAT1")})
        }
        6 => json!({"grid_mapping_name":"latitude_longitude"}),
        _ => return None,
    };
    c["earth_radius"] = json!(6370000.0);
    Some(c)
}
fn chunk_shape(a: &Array, policy: &BTreeMap<String, usize>) -> Vec<usize> {
    let mut c = vec![1];
    for (d, n) in a.native_dims.iter().zip(&a.shape) {
        let k = if d.starts_with("west_east") {
            "x"
        } else if d.starts_with("south_north") {
            "y"
        } else if ["nCells", "nEdges", "nVertices"].contains(&d.as_str()) {
            "cell"
        } else if d.starts_with("bottom_top") || d.starts_with("nVertLevels") {
            "level"
        } else {
            "other"
        };
        c.push((*n).min(*policy.get(k).unwrap_or(&64)).max(1));
    }
    c
}
fn metadata(a: &Array, n: usize, chunks: &[usize]) -> Value {
    let mut shape = vec![n];
    shape.extend(&a.shape);
    let mut dims = vec!["time".to_string()];
    dims.extend(a.dims.clone());
    json!({"zarr_format":3,"node_type":"array","shape":shape,"data_type":a.dtype,
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":chunks}},
        "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
        "fill_value":if a.dtype.starts_with("float") {json!("NaN")}else{json!(0)},
        "codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":true}}],
        "dimension_names":dims,"attributes":a.attrs})
}
fn chunks(a: &Array, time: usize, shape: &[usize]) -> Result<Vec<(String, Bytes)>> {
    let c = &shape[1..];
    let grid: Vec<usize> = a.shape.iter().zip(c).map(|(n, c)| n.div_ceil(*c)).collect();
    let total: usize = grid.iter().product();
    (0..total)
        .into_par_iter()
        .map(|index| {
            let mut at = vec![0; c.len()];
            let mut rem = index;
            for i in (0..c.len()).rev() {
                at[i] = rem % grid[i];
                rem /= grid[i];
            }
            let n: usize = c.iter().product();
            let mut buf = vec![0; n * a.width];
            if a.dtype == "float32" {
                for b in buf.chunks_exact_mut(4) {
                    b.copy_from_slice(&f32::NAN.to_le_bytes());
                }
            }
            if a.dtype == "float64" {
                for b in buf.chunks_exact_mut(8) {
                    b.copy_from_slice(&f64::NAN.to_le_bytes());
                }
            }
            for dst in 0..n {
                let mut rem = dst;
                let mut src = 0;
                let mut stride = 1;
                let mut inside = true;
                for i in (0..c.len()).rev() {
                    let coord = at[i] * c[i] + rem % c[i];
                    rem /= c[i];
                    inside &= coord < a.shape[i];
                    src += coord * stride;
                    stride *= a.shape[i];
                }
                if inside {
                    buf[dst * a.width..(dst + 1) * a.width]
                        .copy_from_slice(&a.bytes[src * a.width..(src + 1) * a.width]);
                }
            }
            let mut key = format!("{}/c/{time}", a.name);
            for x in at {
                key.push_str(&format!("/{x}"));
            }
            let mut encoder = zstd::stream::Encoder::new(Vec::new(), 3)?;
            encoder.include_checksum(true)?;
            encoder.write_all(&buf)?;
            Ok((key, Bytes::from(encoder.finish()?)))
        })
        .collect()
}
/// Credentials for the store alone, when it lives in another account than
/// the job's own identity: `WOOF_ICECHUNK_AWS_ACCESS_KEY_ID` and
/// `WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY` (both or neither), with an optional
/// `WOOF_ICECHUNK_AWS_SESSION_TOKEN`.  Unset, the ambient chain (instance
/// role, job role, `AWS_PROFILE`, `AWS_*`) is used as before, so the queue,
/// inputs and results keep the job's identity either way.
fn store_credentials(var: impl Fn(&str) -> Option<String>) -> Result<Option<S3Credentials>> {
    let set = |name: &str| set_var(&var, name);
    let key = set("WOOF_ICECHUNK_AWS_ACCESS_KEY_ID");
    let secret = set("WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY");
    let session_token = set("WOOF_ICECHUNK_AWS_SESSION_TOKEN");
    match (key, secret) {
        (None, None) => {
            ensure!(
                session_token.is_none(),
                "WOOF_ICECHUNK_AWS_SESSION_TOKEN needs WOOF_ICECHUNK_AWS_ACCESS_KEY_ID \
                 and WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY"
            );
            Ok(None)
        }
        (Some(access_key_id), Some(secret_access_key)) => {
            Ok(Some(S3Credentials::Static(S3StaticCredentials {
                access_key_id,
                secret_access_key,
                session_token,
                expires_after: None,
            })))
        }
        _ => bail!(
            "WOOF_ICECHUNK_AWS_ACCESS_KEY_ID and WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY \
             must be set together"
        ),
    }
}

/// A variable's value with surrounding whitespace (a secret's trailing
/// newline) removed; blank counts as unset.
fn set_var(var: &impl Fn(&str) -> Option<String>, name: &str) -> Option<String> {
    var(name)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// The store's endpoint: `WOOF_ICECHUNK_AWS_ENDPOINT_URL` for the store
/// alone, else the ambient `AWS_ENDPOINT_URL_S3` / `AWS_ENDPOINT_URL`.
fn store_endpoint(var: impl Fn(&str) -> Option<String>) -> Option<String> {
    [
        "WOOF_ICECHUNK_AWS_ENDPOINT_URL",
        "AWS_ENDPOINT_URL_S3",
        "AWS_ENDPOINT_URL",
    ]
    .into_iter()
    .find_map(|name| set_var(&var, name))
}

/// The store's region when it differs from the job's:
/// `WOOF_ICECHUNK_AWS_REGION`, else the ambient chain's.
fn store_region(var: impl Fn(&str) -> Option<String>) -> Option<String> {
    set_var(&var, "WOOF_ICECHUNK_AWS_REGION")
}

async fn repository(url: &str) -> Result<Repository> {
    let storage = if let Some(s) = url.strip_prefix("s3://") {
        let (bucket, prefix) = s
            .split_once('/')
            .context("S3 store needs s3://bucket/prefix")?;
        ensure!(
            !bucket.is_empty() && !prefix.trim_matches('/').is_empty(),
            "S3 bucket and prefix must be nonempty"
        );
        let env = |name: &str| std::env::var(name).ok();
        let endpoint = store_endpoint(env);
        let credentials = store_credentials(env)?;
        let mut opts = S3Options::default()
            .with_allow_http(endpoint.as_ref().is_some_and(|s| s.starts_with("http://")))
            .with_force_path_style(endpoint.is_some());
        if let Some(endpoint) = endpoint {
            opts = opts.with_endpoint_url(endpoint);
        }
        if let Some(region) = store_region(env) {
            opts = opts.with_region(region);
        }
        new_s3_storage(
            opts,
            bucket.into(),
            Some(prefix.trim_matches('/').into()),
            credentials,
            Vec::new(),
            Vec::new(),
            None,
        )?
    } else {
        ensure!(
            !url.contains("://") || url.starts_with("file://"),
            "store must be a local path, file:// path, or s3://bucket/prefix"
        );
        new_local_filesystem_storage(Path::new(url.strip_prefix("file://").unwrap_or(url))).await?
    };
    Ok(Repository::open_or_create(None, storage, Default::default(), None, true).await?)
}
async fn run(req: Request) -> Result<()> {
    ensure!(
        req.schema == "icechunk-output.request/v1",
        "unsupported request schema"
    );
    ensure!(
        ["run", "append", "finalize"].contains(&req.mode.as_str()),
        "unknown writer mode"
    );
    ensure!(
        req.chunks.get("time") == Some(&1) && req.chunks.values().all(|n| *n > 0),
        "chunks require time=1 and positive lengths"
    );
    // Filesystem stores do not implement conditional object updates. Serialize
    // their writers across processes, including repository creation and tags.
    let _lock = if !req.store.starts_with("s3://") {
        let root = Path::new(req.store.strip_prefix("file://").unwrap_or(&req.store));
        let parent = root
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let name = root
            .file_name()
            .context("store must name a repository directory")?
            .to_string_lossy();
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(parent.join(format!(".{name}.writer.lock")))?;
        lock.lock()?;
        Some(lock)
    } else {
        None
    };
    let repo = repository(&req.store).await?;
    let initial = Arc::new(RwLock::new(repo.writable_session("main").await?));
    let store = Store::from_session(initial).await;
    let (mut state, existing_attrs) = if store.exists("zarr.json").await? {
        let root: Value = serde_json::from_slice(&store.get("zarr.json", &ByteRange::ALL).await?)?;
        (
            serde_json::from_value(root["attributes"]["icechunk_output"].clone())
                .context("store is not a native history output repository")?,
            root["attributes"].clone(),
        )
    } else {
        (State::default(), json!({}))
    };
    let config_attrs = run_config_attrs(&existing_attrs, req.run_config.as_ref())?;
    let config_pointer = config_attrs
        .get("woof_run_config_digest")
        .and_then(Value::as_str)
        .map(|d| format!(" [woof_run_config sha256:{}]", &d[..d.len().min(12)]))
        .unwrap_or_default();
    // A new store takes the request's names; a store keeps the names it was
    // started with, so a resumed store of native names stays native.
    if state.times.is_empty() {
        state.names = req.names.as_ref().map(|n| n.schema.clone());
    }
    let names = match (&state.names, &req.names) {
        (None, _) => None,
        (Some(have), Some(n)) if *have == n.schema => Some(n),
        (Some(have), other) => bail!(
            "store names its variables by {have}; this request {}, refusing to mix names",
            other.as_ref().map_or("names none".to_string(), |n| format!(
                "names them by {}",
                n.schema
            ))
        ),
    };
    let naming = names.map_or("native", |n| n.schema.as_str()).to_string();
    // The table grows under one schema: a field this store has under its native
    // name keeps it, or its series would break in two at the resume.
    let mut routes = names.map_or_else(BTreeMap::new, |n| n.routes.clone());
    if let Some(names) = names.filter(|_| !state.times.is_empty()) {
        for route in routes.values_mut() {
            let mut kept = Vec::new();
            for native in route.variables.keys() {
                let key = format!("{native}/zarr.json");
                if store.exists(&key).await? {
                    let meta: Value =
                        serde_json::from_slice(&store.get(&key, &ByteRange::ALL).await?)?;
                    if meta["attributes"]
                        .get(&names.source_name_attribute)
                        .is_none()
                    {
                        kept.push(native.clone());
                    }
                }
            }
            route.variables.retain(|native, _| !kept.contains(native));
        }
    }
    for path in &req.inputs {
        let file = NcFile::open(path).with_context(|| format!("read {}", path.display()))?;
        let valid = times(&file)?;
        for (frame, t) in valid.into_iter().enumerate() {
            let started = Instant::now();
            let cpu_started = cpu_seconds();
            let mut arrays: Vec<Array> = file
                .variables()?
                .par_iter()
                .map(|v| read_array(&file, v, frame))
                .collect::<Result<_>>()?;
            let native_fields = arrays.len();
            if let Some(names) = names {
                let route = route_of(&arrays);
                if let Some(table) = routes.get(route) {
                    let collided = rename(&mut arrays, table, &names.source_name_attribute);
                    if !collided.is_empty() {
                        println!(
                            "{}",
                            json!({"event":"names-collided","route":route,"kept_native":collided,"path":path})
                        );
                    }
                }
            }
            ensure!(
                !arrays.iter().any(|a| a.name == "time" || a.name == "crs"),
                "native variable collides with derived time or crs coordinate"
            );
            arrays.push(Array{name:"time".into(),dims:vec![],native_dims:vec![],shape:vec![],dtype:"int64".into(),width:8,attrs:json!({"standard_name":"time","units":"seconds since 1970-01-01 00:00:00","calendar":"proleptic_gregorian"}),bytes:t.to_le_bytes().to_vec()});
            if let Some(attrs) = projection(&file) {
                arrays.push(Array {
                    name: "crs".into(),
                    dims: vec![],
                    native_dims: vec![],
                    shape: vec![],
                    dtype: "int32".into(),
                    width: 4,
                    attrs,
                    bytes: 0i32.to_le_bytes().to_vec(),
                });
            }
            arrays.sort_by(|a, b| a.name.cmp(&b.name));
            let native_attrs = attributes(file.global_attributes()?);
            let mut hash = Sha256::new();
            hash.update(serde_json::to_vec(&native_attrs)?);
            for a in &arrays {
                hash.update(serde_json::to_vec(&json!([
                    a.name, a.dims, a.shape, a.dtype, a.attrs
                ]))?);
                hash.update(&a.bytes);
            }
            let digest = format!("{:x}", hash.finalize());
            if let Some(i) = state.times.iter().position(|v| *v == t) {
                ensure!(
                    state.digests[i] == digest,
                    "time {t} is already committed with different values or metadata; refusing replacement"
                );
                println!("{}", json!({"event":"kept","time":t,"path":path}));
                continue;
            }
            ensure!(
                state.times.last().is_none_or(|last| t > *last),
                "time {t} precedes the committed tail; refusing out-of-order append"
            );
            let session = Arc::new(RwLock::new(repo.writable_session("main").await?));
            let store = Store::from_session(session.clone()).await;
            let index = state.times.len();
            // Schemas may add or omit fields at subhourly cadence. Every array grows,
            // with absent floating fields filled by NaN in the unwritten time chunk.
            for meta in state.arrays.values_mut() {
                meta["shape"][0] = json!(index + 1);
            }
            let mut prepared = Vec::new();
            for a in &arrays {
                let c = chunk_shape(a, &req.chunks);
                let meta = metadata(a, index + 1, &c);
                if let Some(old) = state.arrays.get(&a.name) {
                    for key in ["shape", "data_type", "dimension_names", "chunk_grid"] {
                        ensure!(
                            old[key] == meta[key],
                            "{} changed {key}; cannot append incompatible grid to this repository",
                            a.name
                        );
                    }
                }
                state.arrays.insert(a.name.clone(), meta);
                prepared.extend(chunks(a, index, &c)?);
            }
            for (name, meta) in &state.arrays {
                store
                    .set(
                        &format!("{name}/zarr.json"),
                        Bytes::from(serde_json::to_vec(meta)?),
                    )
                    .await?;
            }
            stream::iter(prepared.into_iter().map(|(key, bytes)| {
                let store = &store;
                async move { store.set(&key, bytes).await }
            }))
            .buffer_unordered(16)
            .try_collect::<Vec<_>>()
            .await?;
            state.times.push(t);
            state.digests.push(digest);
            state
                .frames
                .push(json!({"time":t,"global_attributes":native_attrs,
                "variables":arrays.iter().map(|a|(&a.name,&a.attrs)).collect::<BTreeMap<_,_>>() }));
            let mut attrs = native_attrs;
            attrs["Conventions"] = json!("CF-1.11");
            if let Some(schema) = &state.names {
                attrs["variable_names"] = json!(schema);
            }
            attrs["icechunk_output"] = serde_json::to_value(&state)?;
            for (key, value) in &config_attrs {
                attrs[key.as_str()] = value.clone();
            }
            store
                .set(
                    "zarr.json",
                    Bytes::from(serde_json::to_vec(
                        &json!({"zarr_format":3,"node_type":"group","attributes":attrs}),
                    )?),
                )
                .await?;
            let label = chrono::DateTime::from_timestamp(t, 0)
                .context("invalid timestamp")?
                .to_rfc3339();
            let snapshot = session
                .write()
                .await
                .commit(format!("frame {label}{config_pointer}"))
                .execute()
                .await?;
            println!(
                "{}",
                json!({"event":"committed","valid_time":label,"time":t,"snapshot":snapshot.to_string(),"fields":native_fields,"names":naming,"wall_seconds":started.elapsed().as_secs_f64(),"cpu_seconds":cpu_seconds().zip(cpu_started).map(|(end,start)|end-start),"source":path,"store":req.store})
            );
        }
    }
    if req.mode != "append" {
        ensure!(
            !state.times.is_empty(),
            "cannot finalize a store with no frames"
        );
        let snapshot = repo.lookup_branch("main").await?;
        let tag = format!("final-{snapshot}");
        if repo.lookup_tag(&tag).await.is_err() {
            repo.create_tag(&tag, &snapshot).await?;
        }
        println!(
            "{}",
            json!({"event":"finalized","snapshot":snapshot.to_string(),"tag":tag,"frames":state.times.len(),"store":req.store})
        );
    }
    Ok(())
}
#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 2 && args[1] == "--abi" {
        println!("{ABI}\n{SOURCE_REV}");
        return;
    }
    let result = async {
        ensure!(args.len() == 3 && args[1] == "--request", "usage: {ABI}");
        let req = serde_json::from_slice(&std::fs::read(&args[2])?)?;
        run(req).await
    }
    .await;
    if let Err(e) = result {
        eprintln!("rw_icechunk: {e:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: BTreeMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name: &str| map.get(name).cloned()
    }

    #[test]
    fn run_config_is_recorded_and_replaced_only_through_history() {
        let a = json!({"schema":"woof.run-config/v1","digest":"aaaa1111aaaa1111","x":1});
        let b = json!({"schema":"woof.run-config/v1","digest":"bbbb2222bbbb2222","x":2});
        let first = run_config_attrs(&json!({"unrelated": 1}), Some(&a)).unwrap();
        assert_eq!(first["woof_run_config"], a);
        assert!(!first.contains_key("woof_run_config_history"));
        assert!(!first.contains_key("unrelated"));
        let existing = Value::Object(first.clone());
        // the same digest changes nothing; no request keeps what the store holds
        assert_eq!(run_config_attrs(&existing, Some(&a)).unwrap(), first);
        assert_eq!(run_config_attrs(&existing, None).unwrap(), first);
        let second = run_config_attrs(&existing, Some(&b)).unwrap();
        assert_eq!(second["woof_run_config"], b);
        assert_eq!(second["woof_run_config_history"], json!([a]));
        assert!(run_config_attrs(&existing, Some(&json!({"x": 1}))).is_err());
    }

    #[test]
    fn store_credentials_absent_uses_ambient_chain() {
        assert!(store_credentials(vars(&[])).unwrap().is_none());
        assert!(
            store_credentials(vars(&[("WOOF_ICECHUNK_AWS_ACCESS_KEY_ID", "")]))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn store_credentials_static_pair_and_token() {
        let got = store_credentials(vars(&[
            ("WOOF_ICECHUNK_AWS_ACCESS_KEY_ID", "AKIDEXAMPLE"),
            ("WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY", "secret"),
            ("WOOF_ICECHUNK_AWS_SESSION_TOKEN", "token"),
        ]))
        .unwrap();
        match got {
            Some(S3Credentials::Static(c)) => {
                assert_eq!(c.access_key_id, "AKIDEXAMPLE");
                assert_eq!(c.secret_access_key, "secret");
                assert_eq!(c.session_token.as_deref(), Some("token"));
            }
            other => panic!("expected static credentials, got {other:?}"),
        }
    }

    #[test]
    fn store_credentials_half_a_pair_is_refused() {
        let err = store_credentials(vars(&[("WOOF_ICECHUNK_AWS_ACCESS_KEY_ID", "AKID")]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("must be set together"), "{err}");
        assert!(
            !err.contains("AKID"),
            "the key must not reach the message: {err}"
        );
    }

    #[test]
    fn store_endpoint_prefers_the_store_variable() {
        assert_eq!(
            store_endpoint(vars(&[
                ("AWS_ENDPOINT_URL_S3", "https://ambient"),
                ("WOOF_ICECHUNK_AWS_ENDPOINT_URL", "https://store"),
            ])),
            Some("https://store".into())
        );
        assert_eq!(
            store_endpoint(vars(&[("AWS_ENDPOINT_URL", "https://generic")])),
            Some("https://generic".into())
        );
        assert_eq!(store_endpoint(vars(&[])), None);
    }

    #[test]
    fn store_credentials_trim_a_secret_newline() {
        match store_credentials(vars(&[
            ("WOOF_ICECHUNK_AWS_ACCESS_KEY_ID", "AKIDEXAMPLE\n"),
            ("WOOF_ICECHUNK_AWS_SECRET_ACCESS_KEY", " secret\n"),
            ("WOOF_ICECHUNK_AWS_SESSION_TOKEN", "  "),
        ])) {
            Ok(Some(S3Credentials::Static(c))) => {
                assert_eq!(c.access_key_id, "AKIDEXAMPLE");
                assert_eq!(c.secret_access_key, "secret");
                assert_eq!(c.session_token, None);
            }
            other => panic!("expected static credentials, got {other:?}"),
        }
    }

    #[test]
    fn store_session_token_without_a_pair_is_refused() {
        let err = store_credentials(vars(&[("WOOF_ICECHUNK_AWS_SESSION_TOKEN", "tok")]))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("needs WOOF_ICECHUNK_AWS_ACCESS_KEY_ID"),
            "{err}"
        );
        assert!(!err.contains("tok\""), "{err}");
    }

    fn array(name: &str, dims: &[&str], attrs: Value) -> Array {
        let dims: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
        Array {
            name: name.into(),
            native_dims: dims.clone(),
            dims,
            shape: vec![],
            dtype: "float32".into(),
            width: 4,
            attrs,
            bytes: vec![],
        }
    }

    fn route() -> Route {
        serde_json::from_value(json!({
            "dimensions": {"south_north": "y", "west_east": "x"},
            "variables": {"T2": "2m_temperature", "HGT": "geopotential_at_surface",
                          "XLAT": "latitude", "XLONG": "longitude",
                          "A": "same", "B": "same"},
            "conversions": {"HGT": {"scale_factor": 9.80665, "add_offset": 0.0,
                                    "units": "m**2 s**-2", "from_units": "m"}},
            "standard_names": {"HGT": "surface_geopotential"}
        }))
        .unwrap()
    }

    #[test]
    fn rename_keeps_the_native_name_and_converts_units() {
        let dims = ["south_north", "west_east"];
        let mut arrays = vec![
            array(
                "T2",
                &dims,
                json!({"units": "K", "long_name": "TEMP at 2 M", "coordinates": "XLAT XLONG"}),
            ),
            array("HGT", &dims, json!({"units": "m", "long_name": ""})),
            array("XLAT", &dims, json!({})),
            array("XLONG", &dims, json!({})),
            array("QKEEP", &dims, json!({"units": "1"})),
        ];
        assert!(rename(&mut arrays, &route(), "source_name").is_empty());
        let t2 = &arrays[0];
        assert_eq!(t2.name, "2m_temperature");
        assert_eq!(t2.dims, ["y", "x"]);
        assert_eq!(t2.native_dims, ["south_north", "west_east"]);
        assert_eq!(t2.attrs["source_name"], "T2");
        assert_eq!(t2.attrs["long_name"], "TEMP at 2 M");
        assert_eq!(t2.attrs["coordinates"], "latitude longitude");
        let hgt = &arrays[1];
        assert_eq!(hgt.attrs["units"], "m**2 s**-2");
        assert_eq!(hgt.attrs["scale_factor"], 9.80665);
        assert_eq!(hgt.attrs["long_name"], "geopotential at surface");
        assert_eq!(hgt.attrs["standard_name"], "surface_geopotential");
        assert_eq!(arrays[4].name, "QKEEP");
        assert!(arrays[4].attrs.get("source_name").is_none());
    }

    #[test]
    fn rename_leaves_a_collision_native_and_a_foreign_unit_unconverted() {
        let mut arrays = vec![
            array("A", &[], json!({})),
            array("B", &[], json!({})),
            array("HGT", &[], json!({"units": "km"})),
        ];
        let collided = rename(&mut arrays, &route(), "source_name");
        assert_eq!(collided, ["A", "B"]);
        assert_eq!(
            (arrays[0].name.as_str(), arrays[1].name.as_str()),
            ("A", "B")
        );
        assert_eq!(arrays[2].attrs["units"], "km");
        assert!(arrays[2].attrs.get("scale_factor").is_none());
    }

    #[test]
    fn store_region_only_from_the_store_variable() {
        assert_eq!(
            store_region(vars(&[("WOOF_ICECHUNK_AWS_REGION", "us-west-2\n")])),
            Some("us-west-2".into())
        );
        assert_eq!(store_region(vars(&[("AWS_REGION", "us-east-1")])), None);
    }

    /// A gpuwm-hex history frame as the engine writes it: NETCDF4_CLASSIC, deflated,
    /// with MPAS's `xtime(Time, StrLen)` NC_CHAR valid time.
    fn hex_history() -> NcFile {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/hex_history_nc4_classic.nc");
        NcFile::open(&path).expect("fixture opens")
    }

    #[test]
    fn netcdf4_char_time_is_read_as_its_bytes() {
        let file = hex_history();
        let v = file.variable("xtime").expect("xtime");
        assert_eq!(v.dtype, NcType::String, "netcdf-reader types NetCDF-4 NC_CHAR as String");
        let array = read_array(&file, v, 0).expect("xtime is history, not refused");
        assert_eq!(array.dtype, "uint8");
        assert_eq!(array.dims, vec!["StrLen".to_string()]);
        assert_eq!(array.bytes, b"2026-12-05_06:00:00".to_vec());
        assert_eq!(times(&file).unwrap(), vec![1_796_450_400]);
    }

    #[test]
    fn every_netcdf4_history_variable_is_read() {
        let file = hex_history();
        for v in file.variables().unwrap() {
            let array = read_array(&file, v, 0)
                .unwrap_or_else(|e| panic!("{} refused: {e:#}", v.name));
            let n: usize = array.shape.iter().product();
            assert_eq!(array.bytes.len(), n * array.width, "{}", v.name);
        }
        let t = file.variable("temperature").unwrap();
        let temperature = read_array(&file, t, 0).unwrap();
        assert_eq!(temperature.dims, vec!["nCells".to_string(), "nVertLevels".to_string()]);
        let first = f32::from_le_bytes(temperature.bytes[..4].try_into().unwrap());
        assert_eq!(first, 280.5);
    }
}
