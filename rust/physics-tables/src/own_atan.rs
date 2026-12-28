//! The project's own binary64 arctangent, worked in double-double and rounded once.
//!
//! THE BREAKAGE THIS PREVENTS: C libraries round atan differently for some arguments (glibc 2.36 against 2.39), and
//! one TEMPO table word moved with it. This one gives the same word on every host.

type Dd = (f64, f64);

fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

fn quick(a: f64, b: f64) -> Dd {
    let s = a + b;
    (s, b - (s - a))
}

fn two_prod(a: f64, b: f64) -> Dd {
    let split = |x: f64| {
        let c = 134_217_729.0 * x;
        let high = c - (c - x);
        (high, x - high)
    };
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

fn add(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = quick(s, e + t);
    quick(s, e + f)
}

fn mul(a: Dd, b: Dd) -> Dd {
    let (p, e) = two_prod(a.0, b.0);
    quick(p, e + (a.0 * b.1 + a.1 * b.0))
}

fn neg(a: Dd) -> Dd {
    (-a.0, -a.1)
}

fn div(a: Dd, b: Dd) -> Dd {
    let q = a.0 / b.0;
    let r = add(a, neg(mul(b, (q, 0.0))));
    let q2 = r.0 / b.0;
    let r = add(r, neg(mul(b, (q2, 0.0))));
    add(quick(q, q2), (r.0 / b.0, 0.0))
}

fn sqrt(a: Dd) -> Dd {
    let x = a.0.sqrt();
    let r = add(a, neg(two_prod(x, x)));
    quick(x, r.0 / (2.0 * x))
}

/// atan(x), rounded to nearest from about 100 bits.
pub fn atan(x: f64) -> f64 {
    let a = x.abs();
    if x.is_nan() || a < 1.0e-9 {
        // The cubic term is below half a unit of the last place here.
        return x;
    }
    const HALF_PI: Dd = (1.570_796_326_794_896_6, 6.123_233_995_736_766e-17);
    if a > 1.0e17 {
        return HALF_PI.0.copysign(x);
    }
    let one = (1.0, 0.0);
    let mut t = if a > 1.0 { div(one, (a, 0.0)) } else { (a, 0.0) };
    // atan(t) = 2 atan(t / (1 + sqrt(1 + t^2))): three times takes t under 0.1.
    for _ in 0..3 {
        t = div(t, add(one, sqrt(add(one, mul(t, t)))));
    }
    let square = neg(mul(t, t));
    let mut sum = (0.0, 0.0);
    for k in (0..=17).rev() {
        sum = add(div(one, ((2 * k + 1) as f64, 0.0)), mul(square, sum));
    }
    let r = mul(t, sum);
    let r = (8.0 * r.0, 8.0 * r.1);
    let r = if a > 1.0 { add(HALF_PI, neg(r)) } else { r };
    r.0.copysign(x)
}
