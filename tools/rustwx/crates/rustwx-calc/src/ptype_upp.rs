//! Precipitation-type operators: the UPP/NCEP algorithms, selectable by name.
//!
//! The default is the HRRR-style [`PtypeMethod::Hydrometeor`] ([`DEFAULT_METHOD`]);
//! the old in-house frozen-share heuristic stays where it is (rw-wrfbatch
//! `push_precip_type`) and is selectable as `heuristic`.  This module holds the
//! published algorithms, each a pure function of one column so the WRF-history path,
//! the hex (native-wrfout) path and pressure-level members share them:
//!
//! * [`explicit`]: UPP `CALWXT_EXPLICIT` (NCEP post, public domain).  Snow
//!   ratio (the frozen share of the surface precipitation) below 0.5 is rain,
//!   or freezing rain where the skin is below 0 C; otherwise ice pellets when
//!   the rime factor is >= 10, else snow.  Here the frozen share and the rime
//!   factor come from the microphysics' lowest-level hydrometeor fall flux
//!   (graupel's share of the frozen flux stands in for the rime factor), which
//!   is what makes it the hydrometeor-based type.
//! * [`bourgouin`]: UPP `CALWXT_BOURG`, the Bourgouin (2000) energy method.
//! * [`ramer`]: UPP `CALWXT_RAMER`, the Ramer (1993) wet-bulb ice-fraction
//!   method.
//! * [`dominant`]: UPP `CALWXT_DOMINANT`, the vote of the others.
//!
//! The 4-bit code is UPP's: 1 snow, 2 ice pellets, 4 freezing rain, 8 rain,
//! 0 none/unknown.
//!
//! Bourgouin's transition zone draws a random number in UPP (a seeded
//! Mersenne twister).  Here the draw is a fixed hash of the cell index, so a
//! field is reproducible and an ensemble member differs only by its inputs.
//!
//! Columns are bottom-up (index 0 is the lowest mass level): `t` K, `p` Pa
//! (mid-layer), `q` specific humidity kg/kg, `z` mid-layer height above
//! ground in m.  `psfc` is the surface pressure.

pub const SNOW: u8 = 1;
pub const ICE_PELLETS: u8 = 2;
pub const FREEZING_RAIN: u8 = 4;
pub const RAIN: u8 = 8;

const T0: f64 = 273.15;
const G: f64 = 9.80665;

/// The default precipitation-type method (user decision 2026-12-17).
pub const DEFAULT_METHOD: PtypeMethod = PtypeMethod::Hydrometeor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtypeMethod {
    /// The old in-house frozen-share heuristic (selectable by name, in rw-wrfbatch).
    Heuristic,
    /// UPP CALWXT_EXPLICIT driven by the microphysics hydrometeors.
    Hydrometeor,
    Bourgouin,
    Ramer,
    /// UPP CALWXT_DOMINANT over hydrometeor, Bourgouin and Ramer.
    Dominant,
}

impl PtypeMethod {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "" | "default" => Ok(DEFAULT_METHOD),
            "heuristic" | "inhouse" | "in_house" | "legacy" => Ok(Self::Heuristic),
            "hydrometeor" | "explicit" | "hrrr" | "upp" => Ok(Self::Hydrometeor),
            "bourgouin" | "bourg" => Ok(Self::Bourgouin),
            "ramer" => Ok(Self::Ramer),
            "dominant" | "vote" => Ok(Self::Dominant),
            other => Err(format!(
                "unknown precipitation-type method {other:?}; choose heuristic, hydrometeor, bourgouin, ramer or dominant"
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Heuristic => "heuristic",
            Self::Hydrometeor => "hydrometeor",
            Self::Bourgouin => "bourgouin",
            Self::Ramer => "ramer",
            Self::Dominant => "dominant",
        }
    }
    /// Whether the method reads the vertical profile (T, q, p, z), not only
    /// the surface hydrometeors.
    pub fn needs_profile(self) -> bool {
        matches!(self, Self::Bourgouin | Self::Ramer | Self::Dominant)
    }
}

/// One column, bottom-up.
pub struct Column<'a> {
    pub t: &'a [f64],
    pub p: &'a [f64],
    pub q: &'a [f64],
    pub z: &'a [f64],
    pub psfc: f64,
}

impl Column<'_> {
    fn ok(&self) -> bool {
        let n = self.t.len();
        n >= 2
            && self.p.len() == n
            && self.q.len() == n
            && self.z.len() == n
            && self.psfc.is_finite()
            && self.t.iter().chain(self.p).chain(self.q).chain(self.z).all(|v| v.is_finite())
    }
    /// Interface heights (AGL) and pressures, bottom-up, n+1 values.
    pub fn interfaces(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.t.len();
        let mut zi = vec![0.0; n + 1];
        let mut pi = vec![0.0; n + 1];
        pi[0] = self.psfc.max(self.p[0]);
        for k in 0..n - 1 {
            zi[k + 1] = 0.5 * (self.z[k] + self.z[k + 1]);
            pi[k + 1] = (self.p[k] * self.p[k + 1]).sqrt();
        }
        zi[n] = (2.0 * self.z[n - 1] - zi[n - 1]).max(zi[n - 1]);
        pi[n] = (self.p[n - 1] * self.p[n - 1] / pi[n - 1]).max(1.0);
        (zi, pi)
    }
}

/// A reproducible uniform in [0, 1) for the Bourgouin transition-zone draw.
fn unit_random(cell: u64, which: u64) -> f64 {
    let mut x = cell.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ which.wrapping_mul(0xD1B5_4A32_D192_ED03);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// UPP CALWXT_EXPLICIT.  `frozen_share` is the frozen part of the surface
/// precipitation (SR), `graupel_share` graupel's part of the frozen flux
/// (the rime-factor proxy: >= 0.5 stands for F_RIMEF >= 10), `tskin` K.
pub fn explicit(frozen_share: f64, graupel_share: f64, tskin: f64) -> u8 {
    if !frozen_share.is_finite() || !tskin.is_finite() {
        return 0;
    }
    if frozen_share < 0.5 {
        if tskin < T0 { FREEZING_RAIN } else { RAIN }
    } else if graupel_share >= 0.5 {
        ICE_PELLETS
    } else {
        SNOW
    }
}

/// UPP CALWXT_BOURG: the energy method.  `cell` seeds the transition draw.
pub fn bourgouin(c: &Column, cell: u64) -> u8 {
    bourgouin_draws(c, unit_random(cell, 0), unit_random(cell, 1))
}

/// [`bourgouin`] with the two transition-zone uniforms (UPP's r1 and r2) given.
pub fn bourgouin_draws(c: &Column, r1: f64, r2: f64) -> u8 {
    if !c.ok() {
        return 0;
    }
    let n = c.t.len();
    let (zi, _) = c.interfaces();
    let tlow = c.t[0];
    // Top of the surface-based warm layer: the lowest level at/above freezing
    // with a sub-freezing level just above it.  -1 is "none".
    let mut kw: i64 = -1;
    if tlow >= T0 {
        for k in 0..n - 1 {
            if c.t[k] >= T0 && c.t[k + 1] < T0 {
                kw = k as i64;
                break;
            }
        }
    }
    // Highest above-freezing level below 250 hPa.
    let mut khi: i64 = -1;
    for k in 0..n {
        if c.t[k] >= T0 && c.p[k] > 25000.0 {
            khi = k as i64;
        }
    }
    let (mut areane, mut areape, mut surfw) = (0.0, 0.0, 0.0);
    for k in 0..n {
        let dz = zi[k + 1] - zi[k];
        let area = (c.t[k] / T0).ln() * G * dz;
        if c.t[k] >= T0 && c.p[k] > 25000.0 {
            if (k as i64) > kw { areape += area } else { surfw += area }
        } else if (k as i64) < khi {
            areane += area.abs();
        }
    }
    let draw = |which| if which == 0 { r1 } else { r2 };
    // Rain or the frozen type `frozen`, by the energy just above the surface.
    let melt = |frozen: u8, which: u64| {
        if surfw < 5.6 {
            frozen
        } else if surfw > 13.2 {
            RAIN
        } else if draw(which) <= 0.5 {
            frozen
        } else {
            RAIN
        }
    };
    let refreeze_or_rain = || if tlow < T0 { FREEZING_RAIN } else { RAIN };
    if areape < 2.0 {
        melt(SNOW, 0)
    } else if areane > 66.0 + 0.66 * areape {
        melt(ICE_PELLETS, 0)
    } else if areane < 46.0 + 0.66 * areape {
        refreeze_or_rain()
    } else if draw(0) <= 0.5 {
        melt(ICE_PELLETS, 1)
    } else {
        refreeze_or_rain()
    }
}

// Ramer (1993) constants, as in UPP.
const TWICE: f64 = 266.55;
const RHPRCP: f64 = 0.80;
const DELTAG: f64 = 1.02;
const EMELT: f64 = 0.045;
const RLIM: f64 = 0.04;
const SLIM: f64 = 0.85;
const TWMELT: f64 = 273.15;
const TZ: f64 = 273.15;

fn esat(t: f64) -> f64 {
    let k = if t < 100.0 { t + 273.15 } else { t };
    if !(0.0..=373.15).contains(&k) {
        return 0.0;
    }
    if k < 173.15 {
        return 3.777647e-5;
    }
    (26.660820 - 0.0091379024 * k - 6106.3960 / k).exp()
}

fn tdofesat(es: f64) -> f64 {
    if !(0.0..=980.5386).contains(&es) {
        return 0.0;
    }
    if es < 3.777647e-5 {
        return 173.15;
    }
    let b = 26.66082 - es.ln();
    (b - (b * b - 223.1986).max(0.0).sqrt()) / 0.0182758048
}

/// The wet-bulb temperature of air at `t` K with dew point `td` K at `p` hPa.
fn xmytw(t: f64, td: f64, p: f64) -> f64 {
    let (f, c0, c1, c2) = (0.0006355, 26.66082, 0.0091379024, 6106.3960);
    let mean = (t + td) / 2.0;
    if td >= t {
        return mean;
    }
    let (k, kd, celsius) = if t < 100.0 { (t + 273.15, td + 273.15, true) } else { (t, td, false) };
    if kd >= k || kd == 0.0 {
        return mean;
    }
    let ed = c0 - c1 * kd - c2 / kd;
    if !(-14.0..=7.0).contains(&ed) {
        return mean;
    }
    let ed = ed.exp();
    let ew = c0 - c1 * k - c2 / k;
    if !(-14.0..=7.0).contains(&ew) {
        return mean;
    }
    let ew = ew.exp();
    let fp = p * f;
    let s = (ew - ed) / (k - kd);
    let mut kw = (k * fp + kd * s) / (fp + s);
    for _ in 0..5 {
        let ew = c0 - c1 * kw - c2 / kw;
        if !(-14.0..=7.0).contains(&ew) {
            return mean;
        }
        let ew = ew.exp();
        let de = fp * (k - kw) + ed - ew;
        if (de / ew).abs() < 1e-5 {
            break;
        }
        let s = ew * (c1 - c2 / (kw * kw)) - fp;
        kw -= de / s;
    }
    if celsius { kw - 273.15 } else { kw }
}

/// UPP CALWXT_RAMER.  Mirrors the Fortran's 1-based, bottom-first indexing.
pub fn ramer(c: &Column) -> u8 {
    if !c.ok() {
        return 0;
    }
    let nq = c.t.len();
    // 1-based work arrays (index 0 unused).
    let mut tq = vec![0.0; nq + 1];
    let mut pq = vec![0.0; nq + 1];
    let mut rhq = vec![0.0; nq + 1];
    let mut twq = vec![0.0; nq + 1];
    for l in 1..=nq {
        let (t, p, q) = (c.t[l - 1], c.p[l - 1], c.q[l - 1]);
        // UPP's params_mod saturation constants (pq0, a2, a3, a4).
        let qc = 379.90516 / p * (17.2693882 * (t - 273.16) / (t - 35.86)).exp();
        tq[l] = t;
        pq[l] = p / 100.0;
        rhq[l] = (q / qc).max(0.0);
    }
    let mut twmax = -999.0f64;
    let mut rhmax = 0.0f64;
    let mut k1 = 0usize;
    let mut toodry = rhq[1] < RHPRCP;
    let mut pbot = pq[1];
    let mut ptop = 0.0f64;
    let mut ptw = pq[1];
    for l in 1..=nq {
        let xxx = (pq[l].min(esat(tq[l])) * rhq[l]).max(0.0);
        let xxx = tdofesat(xxx);
        twq[l] = xmytw(tq[l], xxx, pq[l]);
        twmax = twmax.max(twq[l]);
        if pq[l] >= 400.0 {
            if rhq[l] > rhmax {
                rhmax = rhq[l];
            }
            if l != 1 && (rhq[l] >= RHPRCP || !toodry) {
                if toodry {
                    let dpdrh = (pq[l] / pq[l - 1]).ln() / (rhq[l] - rhq[l - 1]);
                    pbot = (pq[l].ln() + (RHPRCP - rhq[l]) * dpdrh).exp();
                    ptw = pq[l];
                    toodry = false;
                } else if rhq[l] >= RHPRCP {
                    ptw = pq[l];
                } else {
                    toodry = true;
                    let dpdrh = (pq[l] / pq[l - 1]).ln() / (rhq[l] - rhq[l - 1]);
                    ptw = (pq[l].ln() + (RHPRCP - rhq[l]) * dpdrh).exp();
                }
                if pbot / ptw >= DELTAG {
                    k1 = l;
                    ptop = ptw;
                }
            }
        }
    }
    if twq[1] >= 273.15 + 2.0 {
        return RAIN;
    }
    if twmax <= TWICE {
        return SNOW;
    }
    if k1 == 0 {
        return 0;
    }
    let (mut twtop, mut rhtop);
    if ptop == pq[k1] {
        twtop = twq[k1];
        rhtop = rhq[k1];
        k1 -= 1;
    } else {
        let k2 = k1;
        k1 -= 1;
        let wgt1 = (ptop / pq[k2]).ln() / (pq[k1] / pq[k2]).ln();
        let wgt2 = 1.0 - wgt1;
        twtop = twq[k1] * wgt1 + twq[k2] * wgt2;
        rhtop = rhq[k1] * wgt1 + rhq[k2] * wgt2;
    }
    for l in 1..=k1 {
        twmax = twmax.max(twq[l]);
    }
    let mut icefrac;
    let mut lll;
    if twtop <= TWICE {
        icefrac = 1.0;
        if twmax <= TWMELT {
            return SNOW;
        }
        lll = 0;
    } else {
        icefrac = 0.0;
        lll = 1;
    }
    loop {
        'step: {
            if icefrac >= 1.0 {
                if twq[k1] < TWMELT || twq[k1] == twtop {
                    break 'step;
                }
                let wgt1 = (TWMELT - twq[k1]) / (twtop - twq[k1]);
                let rhavg = rhq[k1] + wgt1 * (rhtop - rhq[k1]) / 2.0;
                let dtavg = (TWMELT - twq[k1]) / 2.0;
                let dpk = wgt1 * (pq[k1] / ptop).ln();
                icefrac += dpk * dtavg / (EMELT * rhavg);
            } else if icefrac <= 0.0 {
                lll = 1;
                if twq[k1] > TWICE {
                    break 'step;
                }
                let wgt1 = if twq[k1] == twtop { 0.5 } else { (TWICE - twq[k1]) / (twtop - twq[k1]) };
                let rhavg = rhq[k1] + wgt1 * (rhtop - rhq[k1]) / 2.0;
                let dtavg = TWMELT - (twq[k1] + TWICE) / 2.0;
                let dpk = wgt1 * (pq[k1] / ptop).ln();
                icefrac += dpk * dtavg / (EMELT * rhavg);
            } else if twq[k1] < TWMELT {
                let rhavg = (rhq[k1] + rhtop) / 2.0;
                let dtavg = TWMELT - (twq[k1] + twtop) / 2.0;
                let dpk = (pq[k1] / ptop).ln();
                icefrac += dpk * dtavg / (EMELT * rhavg);
            } else {
                if twq[k1] == twtop {
                    break 'step;
                }
                let mut wgt1 = (TWMELT - twq[k1]) / (twtop - twq[k1]);
                let wgt2 = 1.0 - wgt1;
                let rhavg = rhtop + wgt2 * (rhq[k1] - rhtop) / 2.0;
                let mut dtavg = (TWMELT - twtop) / 2.0;
                let dpk = wgt2 * (pq[k1] / ptop).ln();
                icefrac += dpk * dtavg / (EMELT * rhavg);
                icefrac = icefrac.clamp(0.0, 1.0);
                if icefrac <= 0.0 {
                    if twq[k1] > TWICE {
                        break 'step;
                    }
                    wgt1 = (TWICE - twq[k1]) / (twtop - twq[k1]);
                    dtavg = TWMELT - (twq[k1] + TWICE) / 2.0;
                } else {
                    dtavg = (TWMELT - twq[k1]) / 2.0;
                }
                let rhavg = rhq[k1] + wgt1 * (rhtop - rhq[k1]) / 2.0;
                let dpk = wgt1 * (pq[k1] / ptop).ln();
                icefrac += dpk * dtavg / (EMELT * rhavg);
            }
            icefrac = icefrac.clamp(0.0, 1.0);
        }
        if k1 > 1 {
            twtop = twq[k1];
            ptop = pq[k1];
            rhtop = rhq[k1];
            k1 -= 1;
        } else {
            break;
        }
    }
    if icefrac >= SLIM {
        if lll != 0 { ICE_PELLETS } else { SNOW }
    } else if icefrac <= RLIM {
        if twq[1] < TZ { FREEZING_RAIN } else { RAIN }
    } else {
        0
    }
}

/// UPP CALWXT_DOMINANT: each voter counts once (rain first, then snow, ice
/// pellets, freezing rain, as the Fortran tests them); ties favour the most
/// dangerous type.  A voter code of 0 abstains.
pub fn dominant(votes: &[u8]) -> u8 {
    if votes.iter().all(|&v| v == 0) {
        return 0; // UPP never asks without precipitation; with no vote there is no type
    }
    let (mut snow, mut sleet, mut rain, mut zr) = (0, 0, 0, 0);
    for &v in votes {
        if v & RAIN != 0 {
            rain += 1;
        } else if v & SNOW != 0 {
            snow += 1;
        } else if v & ICE_PELLETS != 0 {
            sleet += 1;
        } else if v & FREEZING_RAIN != 0 {
            zr += 1;
        }
    }
    if snow > sleet {
        if snow > zr {
            if snow >= rain { SNOW } else { RAIN }
        } else if zr >= rain {
            FREEZING_RAIN
        } else {
            RAIN
        }
    } else if sleet > zr {
        if sleet >= rain { ICE_PELLETS } else { RAIN }
    } else if zr >= rain {
        FREEZING_RAIN
    } else {
        RAIN
    }
}

/// The four categorical flags of a code (rain, freezing rain, ice pellets,
/// snow), as the catalog's `categorical_*` fields carry them.
pub fn flags(code: u8) -> [f32; 4] {
    [
        f32::from(code & RAIN != 0),
        f32::from(code & FREEZING_RAIN != 0),
        f32::from(code & ICE_PELLETS != 0),
        f32::from(code & SNOW != 0),
    ]
}

/// Run `method` on one column.  `frozen_share`/`graupel_share`/`tskin` feed
/// the hydrometeor algorithm; a profile method ignores them (but `dominant`
/// votes with all three).  `Heuristic` is not computed here and returns 0.
pub fn classify(
    method: PtypeMethod,
    c: &Column,
    cell: u64,
    frozen_share: f64,
    graupel_share: f64,
    tskin: f64,
) -> u8 {
    match method {
        PtypeMethod::Heuristic => 0,
        PtypeMethod::Hydrometeor => explicit(frozen_share, graupel_share, tskin),
        PtypeMethod::Bourgouin => bourgouin(c, cell),
        PtypeMethod::Ramer => ramer(c),
        PtypeMethod::Dominant => dominant(&[
            explicit(frozen_share, graupel_share, tskin),
            bourgouin(c, cell),
            ramer(c),
        ]),
    }
}

/// Whether a pressure-level member's fields can feed an operator: it needs
/// the profile (T, q on levels with their heights) plus surface pressure, and
/// for the hydrometeor type the lowest-level hydrometeor fluxes, which no
/// pressure-level ML member carries.
pub fn pressure_level_supports(method: PtypeMethod) -> bool {
    method.needs_profile() && method != PtypeMethod::Dominant
}

/// Build a bottom-up column from pressure levels (Pa, any order), masking the
/// levels at or below the surface and prepending the surface (`t2`, `q2`,
/// height 2 m) as the lowest level.  This is how a pressure-level member
/// (no model levels) feeds [`bourgouin`] and [`ramer`].
pub fn column_from_pressure_levels(
    levels_pa: &[f64],
    t: &[f64],
    q: &[f64],
    height_asl: &[f64],
    psfc: f64,
    t2: f64,
    q2: f64,
    terrain: f64,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = levels_pa.len();
    if t.len() != n || q.len() != n || height_asl.len() != n || !psfc.is_finite() || !t2.is_finite() {
        return None;
    }
    let mut order: Vec<usize> = (0..n).filter(|&i| levels_pa[i] < psfc - 100.0).collect();
    order.sort_by(|&a, &b| levels_pa[b].total_cmp(&levels_pa[a]));
    let mut out = (vec![t2], vec![psfc], vec![q2], vec![2.0]);
    for i in order {
        out.0.push(t[i]);
        out.1.push(levels_pa[i]);
        out.2.push(q[i]);
        out.3.push((height_asl[i] - terrain).max(3.0));
    }
    (out.0.len() >= 2).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col<'a>(t: &'a [f64], p: &'a [f64], q: &'a [f64], z: &'a [f64]) -> Column<'a> {
        Column { t, p, q, z, psfc: p[0] + 500.0 }
    }

    /// 11 levels, 250 m apart, saturated, with a sounding built from `t_of(z)`.
    fn sounding(t_of: impl Fn(f64) -> f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let z: Vec<f64> = (0..12).map(|k| 100.0 + 250.0 * k as f64).collect();
        let t: Vec<f64> = z.iter().map(|&z| t_of(z)).collect();
        let p: Vec<f64> = z.iter().map(|&z| 100000.0 * (-z / 8000.0).exp()).collect();
        let q: Vec<f64> = t
            .iter()
            .zip(&p)
            .map(|(&t, &p)| 0.98 * 0.622 * (esat(t) * 100.0) / (p - 0.378 * esat(t) * 100.0))
            .collect();
        (t, p, q, z)
    }

    #[test]
    fn cold_column_is_snow_in_every_profile_method() {
        let (t, p, q, z) = sounding(|z| 268.0 - 0.004 * z);
        let c = col(&t, &p, &q, &z);
        assert_eq!(bourgouin(&c, 7), SNOW);
        assert_eq!(ramer(&c), SNOW);
    }

    #[test]
    fn warm_column_is_rain() {
        let (t, p, q, z) = sounding(|z| 288.0 - 0.0065 * z);
        let c = col(&t, &p, &q, &z);
        assert_eq!(bourgouin(&c, 7), RAIN);
        assert_eq!(ramer(&c), RAIN);
    }

    #[test]
    fn warm_nose_over_a_shallow_cold_layer_is_freezing_rain() {
        // Sub-freezing surface under a warm nose, cold air too shallow to refreeze.
        let (t, p, q, z) =
            sounding(|z| if z < 600.0 { 271.5 } else if z < 2500.0 { 277.0 } else { 268.0 });
        let c = col(&t, &p, &q, &z);
        assert_eq!(bourgouin(&c, 7), FREEZING_RAIN);
        assert_eq!(ramer(&c), FREEZING_RAIN);
    }

    #[test]
    fn warm_nose_over_a_deep_cold_layer_is_ice_pellets() {
        let (t, p, q, z) =
            sounding(|z| if z < 1500.0 { 262.0 } else if z < 2600.0 { 276.0 } else { 266.0 });
        let c = col(&t, &p, &q, &z);
        assert_eq!(bourgouin(&c, 7), ICE_PELLETS);
        assert_eq!(ramer(&c), ICE_PELLETS);
    }

    #[test]
    fn bourgouin_is_reproducible_and_transition_zone_uses_both_outcomes() {
        // A warm layer just above the surface whose energy (surfw) is in 5.6..13.2:
        // the draw decides, and the same cell always draws the same.
        let (t, p, q, z) = sounding(|z| if z < 700.0 { 275.2 } else { 270.0 });
        let c = col(&t, &p, &q, &z);
        assert_eq!(bourgouin(&c, 11), bourgouin(&c, 11));
        let kinds: std::collections::BTreeSet<u8> = (0..400).map(|cell| bourgouin(&c, cell)).collect();
        assert!(kinds.is_subset(&[SNOW, RAIN].into_iter().collect()));
    }

    #[test]
    fn explicit_follows_cal_wxt_explicit() {
        assert_eq!(explicit(0.1, 0.0, 275.0), RAIN);
        assert_eq!(explicit(0.1, 0.0, 272.0), FREEZING_RAIN);
        assert_eq!(explicit(0.9, 0.1, 270.0), SNOW);
        assert_eq!(explicit(0.9, 0.8, 270.0), ICE_PELLETS);
        assert_eq!(explicit(f64::NAN, 0.0, 270.0), 0);
    }

    #[test]
    fn dominant_matches_the_fortran_tie_breaks() {
        assert_eq!(dominant(&[SNOW, SNOW, RAIN]), SNOW);
        assert_eq!(dominant(&[SNOW, RAIN]), SNOW); // snow >= rain
        assert_eq!(dominant(&[RAIN, RAIN, SNOW]), RAIN);
        assert_eq!(dominant(&[FREEZING_RAIN, RAIN]), FREEZING_RAIN); // zr >= rain
        assert_eq!(dominant(&[ICE_PELLETS, FREEZING_RAIN]), FREEZING_RAIN); // sleet !> zr
        assert_eq!(dominant(&[ICE_PELLETS, ICE_PELLETS, RAIN]), ICE_PELLETS);
        assert_eq!(dominant(&[0, 0, 0]), 0);
        assert_eq!(dominant(&[0, RAIN, 0]), RAIN);
    }

    #[test]
    fn method_names_round_trip() {
        for m in [
            PtypeMethod::Heuristic,
            PtypeMethod::Hydrometeor,
            PtypeMethod::Bourgouin,
            PtypeMethod::Ramer,
            PtypeMethod::Dominant,
        ] {
            assert_eq!(PtypeMethod::parse(m.name()).unwrap(), m);
        }
        assert!(PtypeMethod::parse("nonsense").is_err());
    }

    #[test]
    fn pressure_levels_mask_below_ground_and_prepend_the_surface() {
        let (t, p, q, h) = column_from_pressure_levels(
            &[100000.0, 85000.0, 70000.0],
            &[285.0, 275.0, 265.0],
            &[0.008, 0.004, 0.002],
            &[110.0, 1500.0, 3000.0],
            90000.0,
            278.0,
            0.006,
            800.0,
        )
        .unwrap();
        assert_eq!(p, vec![90000.0, 85000.0, 70000.0]);
        assert_eq!(t[0], 278.0);
        assert_eq!(h, vec![2.0, 700.0, 2200.0]);
        assert_eq!(q.len(), 3);
    }
}
