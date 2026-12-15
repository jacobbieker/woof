//! Cobb and Waldstreicher (2005) snow-to-liquid ratio, "A simple physically
//! based snowfall algorithm" (AMS 21st WAF / 17th NWP).
//!
//! Method, as published: every model layer that is cloudy (relative humidity
//! with respect to ice >= 90 %) gets a snow ratio SR(T) from its temperature,
//! and a weight `uvv * (uvv / uvv_max)^2 * dz` from its upward vertical
//! velocity, the column maximum and its thickness; the column ratio is
//! `sum(SR * weight) / sum(weight)`.  The layer with the most lift dominates,
//! and no vertical-motion threshold is needed.
//!
//! What is published and what is not: the paper gives the algorithm and a
//! worked example, but the SR(T) curve only as a figure (cubic splines through
//! Baxter 2005, Dube 2003 and Ware 2004 data), with one stated point
//! (-25 C is 10:1) and a 50:1 cap.  [`SR_TABLE`] is a reconstruction shaped
//! to that description (dendritic maximum between -12 and -18 C, rimed and
//! plate/column snow either side), NOT the operational table.  Every layer's
//! ratio goes through [`snow_ratio_of_temperature`], so replacing the table
//! changes the product without touching the algorithm.
//!
//! The paper's worked example (three 500 m layers, uvv 5/8/12 cm/s) has an
//! arithmetic slip in layer 1 (5 x (5/12)^2 x 500 is 434, not 870); the test
//! below uses the correct arithmetic and lands on 14.7:1 against the paper's
//! rounded 14:1.

/// (temperature C, snow-to-liquid ratio).  Linear between knots; clamped at
/// the ends; zero from +3 C (above which snow does not reach the ground as
/// snow, the same cut NBM applies).
pub const SR_TABLE: [(f64, f64); 17] = [
    (-40.0, 5.0),
    (-30.0, 6.0),
    (-25.0, 10.0),
    (-22.0, 18.0),
    (-20.0, 26.0),
    (-18.0, 38.0),
    (-16.0, 48.0),
    (-15.0, 50.0),
    (-14.0, 48.0),
    (-12.0, 40.0),
    (-10.0, 28.0),
    (-8.0, 18.0),
    (-6.0, 13.0),
    (-4.0, 10.0),
    (-2.0, 8.0),
    (0.0, 7.0),
    (3.0, 0.0),
];

pub fn snow_ratio_of_temperature(t_c: f64) -> f64 {
    if !t_c.is_finite() {
        return f64::NAN;
    }
    if t_c <= SR_TABLE[0].0 {
        return SR_TABLE[0].1;
    }
    for w in SR_TABLE.windows(2) {
        let ((t0, r0), (t1, r1)) = (w[0], w[1]);
        if t_c <= t1 {
            return r0 + (r1 - r0) * (t_c - t0) / (t1 - t0);
        }
    }
    0.0
}

/// Relative humidity with respect to ice (fraction) from mixing ratio kg/kg,
/// pressure Pa and temperature K.
pub fn rh_ice(qv: f64, p: f64, t: f64) -> f64 {
    let e = qv.max(0.0) * p / (0.622 + qv.max(0.0));
    let es_ice = 611.21 * (22.587 * (t - 273.16) / (t - 273.16 + 273.86)).exp();
    e / es_ice
}

/// The column ratio from layers of `(temperature C, upward velocity, thickness m)`.
/// `uvv` is any consistent upward-positive measure (the weights are relative).
/// Layers must already be the cloudy ones.  `None` when there are none.
pub fn weighted_ratio(layers: &[(f64, f64, f64)]) -> Option<f64> {
    let uvv_max = layers.iter().map(|l| l.1).fold(0.0, f64::max);
    if uvv_max <= 0.0 {
        return None;
    }
    let (mut num, mut den) = (0.0, 0.0);
    for &(t_c, uvv, dz) in layers {
        let u = uvv.max(0.0);
        let weight = u * (u / uvv_max).powi(2) * dz;
        num += snow_ratio_of_temperature(t_c) * weight;
        den += weight;
    }
    (den > 0.0).then(|| num / den)
}

/// One column's ratio, bottom-up arrays: `t` K, `p` Pa, `qv` kg/kg, `w` m/s
/// (upward positive), `z` mid-layer height AGL m.  Layers from the lowest
/// level up to 300 hPa.  No cloudy layer with ascent falls back to the
/// thickness-weighted ratio of the cloudy layers, and with no cloudy layer at
/// all to that of the whole column, so a precipitating cell is never left
/// without a ratio.
pub fn cobb_slr_column(t: &[f64], p: &[f64], qv: &[f64], w: &[f64], z: &[f64]) -> f32 {
    let n = t.len();
    if n < 2 || p.len() != n || qv.len() != n || w.len() != n || z.len() != n {
        return f32::NAN;
    }
    if t.iter().chain(p).chain(qv).chain(w).chain(z).any(|v| !v.is_finite()) {
        return f32::NAN;
    }
    let dz = |k: usize| -> f64 {
        let lo = if k == 0 { 0.0 } else { 0.5 * (z[k - 1] + z[k]) };
        let hi = if k + 1 == n { 2.0 * z[k] - lo } else { 0.5 * (z[k] + z[k + 1]) };
        (hi - lo).max(1.0)
    };
    let mut cloudy = Vec::new();
    let mut all = Vec::new();
    for k in 0..n {
        if p[k] < 30000.0 {
            break;
        }
        let rho = p[k] / (287.04 * t[k]);
        let uvv = rho * 9.80665 * w[k];
        let t_c = t[k] - 273.15;
        all.push((t_c, 1.0, dz(k)));
        if rh_ice(qv[k], p[k], t[k]) >= 0.90 {
            cloudy.push((t_c, uvv, dz(k)));
        }
    }
    if let Some(r) = weighted_ratio(&cloudy) {
        return r as f32;
    }
    let equal = |layers: &[(f64, f64, f64)]| {
        let ones: Vec<_> = layers.iter().map(|l| (l.0, 1.0, l.2)).collect();
        weighted_ratio(&ones)
    };
    equal(&cloudy).or_else(|| equal(&all)).map_or(f32::NAN, |r| r as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_anchor_and_cap() {
        assert!((snow_ratio_of_temperature(-25.0) - 10.0).abs() < 1e-9);
        let peak = (-400..=30).map(|i| snow_ratio_of_temperature(i as f64 / 10.0)).fold(0.0, f64::max);
        assert!((peak - 50.0).abs() < 1e-9, "50:1 is the published upper limit");
        assert_eq!(snow_ratio_of_temperature(4.0), 0.0);
        assert!(snow_ratio_of_temperature(f64::NAN).is_nan());
    }

    #[test]
    fn papers_three_layer_example() {
        // Layers of 500 m, uvv 5, 8, 12 cm/s, ratios 10, 45, 6 (the paper's SR(T) of its Fig. 6).
        let weights: Vec<f64> = [5.0f64, 8.0, 12.0].iter().map(|u| u * (u / 12.0).powi(2) * 500.0).collect();
        assert!((weights[1] - 1778.0).abs() < 1.0 && (weights[2] - 6000.0).abs() < 1.0);
        let sr = [10.0, 45.0, 6.0];
        let ratio: f64 = weights.iter().zip(sr).map(|(w, s)| w * s).sum::<f64>() / weights.iter().sum::<f64>();
        assert!((ratio - 14.0).abs() < 1.0, "{ratio}");
    }

    #[test]
    fn lift_in_the_growth_zone_beats_lift_elsewhere() {
        // Same two layers, the lift swapped between them.
        let at_peak = weighted_ratio(&[(-15.0, 10.0, 500.0), (-4.0, 2.0, 500.0)]).unwrap();
        let off_peak = weighted_ratio(&[(-15.0, 2.0, 500.0), (-4.0, 10.0, 500.0)]).unwrap();
        assert!(at_peak > 40.0 && off_peak < 15.0, "{at_peak} {off_peak}");
    }

    #[test]
    fn no_ascent_means_no_ratio_from_the_weights() {
        assert!(weighted_ratio(&[(-15.0, 0.0, 500.0)]).is_none());
        assert!(weighted_ratio(&[]).is_none());
    }

    #[test]
    fn column_uses_saturated_ascending_layers_only() {
        // A saturated -15 C layer rising, a dry warm layer above: ratio is the -15 C one.
        let t = [258.15, 258.15, 270.0];
        let p = [90000.0, 85000.0, 80000.0];
        let es = 611.21 * (22.587 * (258.15f64 - 273.16) / (258.15 - 273.16 + 273.86)).exp();
        let qs = 0.622 * es / (85000.0 - es);
        let q = [qs, qs, 1e-5];
        let r = cobb_slr_column(&t, &p, &q, &[0.3, 0.3, 0.3], &[500.0, 1000.0, 1500.0]);
        assert!((r - 50.0).abs() < 0.5, "{r}");
        // Dry column falls back to the whole-column ratio rather than NaN.
        let dry = cobb_slr_column(&t, &p, &[1e-6; 3], &[0.0; 3], &[500.0, 1000.0, 1500.0]);
        assert!(dry.is_finite());
        assert!(cobb_slr_column(&t, &p, &q, &[f64::NAN, 0.0, 0.0], &[500.0, 1000.0, 1500.0]).is_nan());
    }
}
