// CMAQ's in-line photolysis for one column per thread (US EPA, MIT licence, licenses/LICENSE-CMAQ-MIT.txt):
// phot/inline/phot.F, PHOT_MOD.F (NEW_OPTICS, SLANTPATH2, SLANTPATHTOP, TWOSTREAM_S, TRIDIAGONAL), CSQY_DATA.F
// (GET_CSQY), CLOUD_OPTICS.F, PHOT_MET_DATA.F (SOLEFM3, GETZEN2), PHOTOLYSIS_ALBEDO.F (GET_ALBEDO) and
// o3totcol.f.  Binary32 where the source has REAL, binary64 where it has REAL(8); expressions keep its order.
// Cross sections, yields and cloud optics are tables, so a mechanism brings data only.
#define PI_F 3.14159265f
#define PI180 (PI_F / 180.0f)
#define REARTH 6370000.0f
#define DU_TO_CONC 2.6879E16f
#define CONC_TO_DU (1.0f / DU_TO_CONC)
#define TAU_SMALL 1.0E-36f
#define ZTOA 50.0E3f
#define CLDMIN 1.e-20f
#define LOW 1.e-06f
#define HIGH (1.0f - LOW)
#define CLDTINY (HIGH * CLDMIN)
#define LOG_SMALLEST -709.090848126508

__device__ __forceinline__ float cq_max(float a, float b) { return a > b ? a : b; }
__device__ __forceinline__ float cq_min(float a, float b) { return a < b ? a : b; }
__device__ __forceinline__ double cq_maxd(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double cq_mind(double a, double b) { return a < b ? a : b; }

// MODULO( A, P ) of gfortran.
__device__ float cq_modulo(float a, float p) {
    const float r = fmodf(a, p);
    return (r != 0.0f && (r < 0.0f) != (p < 0.0f)) ? r + p : r;
}

// SOLEFM3: equation of time (degrees), declination and the sun's distance (au).
__device__ void cq_solef(float year, float day, float *eqt, float *sindec, float *cosdec, float *dist) {
    const float delta = year - 1949.0f, leap = truncf(delta / 4.0f);
    const float jd = 2432916.5f + 365.0f * delta + leap + day + 0.5f;
    const float time = jd - 2451545.0f;
    const float l = cq_modulo(280.460f + 0.985674f * time, 360.0f);
    float g = cq_modulo(357.528f + 0.9856003f * time, 360.0f);
    g = PI180 * g;
    const float sing = glibc_sinf(g), cosg = glibc_cosf(g);
    const float sin2g = 2.0f * sing * cosg, cos2g = cosg * cosg - sing * sing;
    float lamda = cq_modulo(l + 1.915f * sing + 0.020f * sin2g, 360.0f);
    float epsilon = 23.429f - 4.0E-7f * time;
    lamda = PI180 * lamda;
    epsilon = PI180 * epsilon;
    const double num = (double)(glibc_cosf(epsilon) * glibc_sinf(lamda)), den = (double)glibc_cosf(lamda);
    float alpha = (float)atan(num / den);
    if (den < 0.0) alpha = alpha + PI_F;
    else if (num < 0.0) alpha = alpha + 2.0f * PI_F;
    alpha = (1.0f / PI180) * alpha;
    *sindec = glibc_sinf(epsilon) * glibc_sinf(lamda);
    *cosdec = sqrtf(1.0f - *sindec * *sindec);
    *eqt = l - alpha;
    if (*eqt > 350.0f) *eqt = *eqt - 360.0f;
    *dist = 1.00014f - 0.01671f * cosg - 0.00014f * cos2g;
}

// Cosine of the zenith angle and the direct surface albedo per wavelength.
extern "C" __global__ void cmaq_sky(
    const float *lat, const float *lon, const int *category, const float *fraction, const float *snow,
    const float *seaice, const float *skin, const float *classes, const float *ice, const float *ceiling,
    int nclass, int nwl, int ncol, float year, float day, float hour, float albedo_day, float albedo_hour,
    float year_frequency, float *coszen, float *albedo, float *water, float *frozen_sea) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    float eqt, sindec, cosdec, dist;
    cq_solef(year, day, &eqt, &sindec, &cosdec, &dist);
    const float sinlat = glibc_sinf(PI180 * lat[c]), coslat = glibc_cosf(PI180 * lat[c]);
    const float local = hour + lon[c] * (1.0f / 15.0f);
    const float hangle = 15.0f * (local - 12.0f) + eqt;
    const float mu = cq_min(sindec * sinlat + coslat * cosdec * glibc_cosf(PI180 * hangle), 0.999998f);
    coszen[c] = mu;
    // GET_ALBEDO.  Row v of classes: water flag, factor, seasonal, zenith and snow coefficients, spectral albedo.
    const float lst = albedo_hour + lon[c] / 15.0f;
    const float phase = year_frequency * (albedo_day + lst / 24.0f + 11.0f);
    float modulate = lat[c] >= 0.0f ? glibc_cosf(phase) : glibc_cosf(phase + PI_F), season;
    if (modulate >= 0.0f) season = 0.5f * (1.0f + sqrtf(modulate));
    else season = 0.5f * (1.0f - sqrtf(fabsf(modulate)));
    float water_fraction = 0.0f;
    for (int v = 0; v < nclass; ++v) {
        if (classes[v * (5 + nwl)] == 0.0f) continue;
        water_fraction = water_fraction + (fraction ? fraction[(long long)v * ncol + c] : (category[c] == v + 1 ? 1.0f : 0.0f));
    }
    water[c] = water_fraction;
    // Without a sea-ice field the source freezes water colder than 271.36 K.
    const float frozen = seaice ? seaice[c] : ((skin[c] < 271.36f && water_fraction >= 0.95f) ? 1.0f : 0.0f);
    frozen_sea[c] = frozen;
    const float snow_free = cq_max(1.0f - snow[c], 0.0f), ice_free = cq_max(1.0f - frozen, 0.0f);
    const float sfactor_ice = frozen * water_fraction;
    const float zfactor_ice = mu <= 0.0f ? cq_max(0.8f, 1.0f + ice[0])
                                         : cq_max(0.8f, (1.0f + ice[0]) / (1.0f + 2.0f * mu * ice[0]));
    for (int w = 0; w < nwl; ++w) {
        float land = 0.0f, sea = 0.0f;
        for (int v = 0; v < nclass; ++v) {
            const float *row = classes + v * (5 + nwl);
            const float part = fraction ? fraction[(long long)v * ncol + c] : (category[c] == v + 1 ? 1.0f : 0.0f);
            const float annual = row[1] * part * row[5 + w];
            if (annual < 1.0E-6f) continue;
            float zfactor = mu <= 0.0f ? cq_max(0.8f, 1.0f + row[3])
                                       : cq_max(0.8f, (1.0f + row[3]) / (1.0f + 2.0f * mu * row[3]));
            if (row[0] != 0.0f) {
                zfactor = zfactor * ice_free;
                sea = sea + zfactor * annual;
            } else {
                zfactor = zfactor * (1.0f / (1.0f + season * (row[2] - 1.0f)));
                land = land + zfactor * (snow_free * annual + snow[c] * (row[4] * annual));
            }
        }
        float floe = sfactor_ice * (snow_free * ice[1 + w] + snow[c] * ice[1 + nwl + w]);
        floe = zfactor_ice * floe;
        albedo[(long long)w * ncol + c] = cq_min(ceiling[w], land + sea + floe);
    }
}

// O3TOTCOL: total ozone column (DU) between the table's two dates; lat falls, lon rises with a closing column.
extern "C" __global__ void cmaq_total_ozone(
    const float *lat, const float *lon, const float *table_lat, const float *table_lon, const float *oz,
    int nlat, int nlon, int ncol, float x1, float *column) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    const float top = table_lat[0], bottom = table_lat[nlat - 1], y = lat[c], x = lon[c];
    const float ym = y > top ? top : (y < bottom ? bottom : y);
    float x2 = 0.0f, x3 = 0.0f;
    int i = 0, j = 0;
    for (; i < nlat - 1; ++i) if (ym <= table_lat[i] && ym >= table_lat[i + 1]) {
        x2 = (ym - table_lat[i + 1]) / (table_lat[i] - table_lat[i + 1]);
        break;
    }
    for (; j < nlon - 1; ++j) if (x >= table_lon[j] && x <= table_lon[j + 1]) {
        x3 = (x - table_lon[j]) / (table_lon[j + 1] - table_lon[j]);
        break;
    }
    float ozone = 0.0f, total = 0.0f;
    const float u1 = 1.0f - x1, u2 = 1.0f - x2, u3 = 1.0f - x3;
    for (int n = 0; n < 8; ++n) {  // later date first, then north before south, east before west
        const float a = n < 4 ? x1 : u1, b = (n & 2) ? u2 : x2, d = (n & 1) ? u3 : x3;
        const float value = cq_max(oz[((n < 4 ? 1 : 0) * nlat + i + ((n & 2) ? 1 : 0)) * nlon + j + ((n & 1) ? 0 : 1)], 0.0f);
        ozone = ozone + a * b * d * value;
        total = total + (value <= 0.0f ? 0.0f : a * b * d);
    }
    if (y >= top || y <= bottom) {
        const int row = y >= top ? 0 : nlat - 1;
        float pole = 0.0f;
        int count = 0;
        for (int k = 0; k < nlon; ++k) {
            const float early = oz[row * nlon + k], late = oz[(nlat + row) * nlon + k];
            if (early <= 0.0f || late <= 0.0f) continue;
            ++count;
            pole = pole + (u1 * early + x1 * late);
        }
        if (count > 0) {
            pole = pole / (float)count;
            if (total <= 0.0f) ozone = 300.0f;
            else {
                const float beyond = (y - (y >= top ? top : bottom)) * 0.1f;
                ozone = beyond * (pole / total) + (1.0f - beyond) * ozone / total;
            }
        }
    } else ozone = total <= 0.0f ? 300.0f : ozone / total;
    column[c] = ozone < 100.0f ? 100.0f : (ozone > 800.0f ? 800.0f : ozone);
}

// The tables of photolysis.py, in one float buffer: temperatures and cross sections per rate, then wavelengths.
struct CqTables {
    int nj, nt, nwl, nliq, nice, radical;
    const int *adjust;
    const float *rtemp, *xs, *qy;                                  // [rate, T], [rate, wavelength, T]
    const float *wl, *wn, *solar, *watt, *rayleigh, *strat, *mgly0, *mglyk;  // [wavelength]
    const float *liq_ext, *liq_asy, *liq_coa, *ice_ext, *ice_asy, *ice_coa, *ice_del;  // [wavelength, size]
    float liq_first, liq_rate, ice_min, ice_max, ice_rate;
};

__device__ float cq_over295(float t295, float a, float b) { return a * gfk_pow(t295, b); }

// The CH3CO yield's A1-A4 terms of acetone.
__device__ void cq_acetone(float t295, float wn, bool shortwave, float *a1, float *a2, float *a3, float *a4) {
    float aa, bb;
    if (shortwave) {
        aa = cq_over295(t295, 1.60E-19f, -2.38f);
        bb = cq_over295(t295, 0.55E-03f, -3.19f);
        *a1 = aa * gfk_exp(-bb * (wn - 33113.0f));
        return;
    }
    aa = cq_over295(t295, 1.62E-17f, -10.03f);
    bb = cq_over295(t295, 1.79E-03f, -1.364f);
    *a2 = aa * gfk_exp(-bb * (wn - 30488.0f));
    aa = cq_over295(t295, 26.29f, -6.59f);
    bb = cq_over295(t295, 5.72E-7f, -2.93f);
    const float cc = cq_over295(t295, 30006.0f, -0.064f), off = wn - cc;
    *a3 = aa * gfk_exp(-bb * (off * off));
    aa = cq_over295(t295, 1.67E-15f, -7.25f);
    bb = cq_over295(t295, 2.08E-03f, -1.16f);
    *a4 = aa * gfk_exp(-bb * (wn - 30488.0f));
}

#define DENS0 2.46E19f
// RQY_ACETONE_CH3CO and RQUANTUM_ACETONE: yields relative to 2.46E19 molecules cm-3.
__device__ float cq_rqy_acetone(float t, float dens, float wl, float wn, bool total) {
    if (!(wl >= 248.0f && wl <= 349.0f)) return 1.0f;
    const float t295 = t * (1.0f / 295.0f);
    float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    cq_acetone(t295, wn, wl <= 302.0f, &a1, &a2, &a3, &a4);
    if (!total) {
        if (wl <= 302.0f) return (1.0f + a1 * DENS0) / (1.0f + a1 * dens);
        const float here = (1.0f + a4 * dens + a3) / ((1.0f + a2 * dens + a3) * (1.0f + a4 * dens));
        const float there = ((1.0f + a2 * DENS0 + a3) * (1.0f + a4 * DENS0)) / (1.0f + a4 * DENS0 + a3);
        return here * there;
    }
    const float aa = cq_over295(t295, 0.350f, -1.28f), bb = cq_over295(t295, 0.068f, -2.65f);
    const float a0 = (aa / (1.0f - aa)) * gfk_exp(bb * (wl - 248.0f));
    const float co = 1.0f / (1.0f + a0), rest = cq_max(0.0f, 1.0f - co);
    float here, there;
    if (wl <= 302.0f) {
        here = rest / (1.0f + a1 * dens);
        there = rest / (1.0f + a1 * DENS0);
    } else {
        here = rest * (1.0f + a4 * dens + a3) / ((1.0f + a2 * dens + a3) * (1.0f + a4 * dens));
        there = rest * (1.0f + a4 * DENS0 + a3) / ((1.0f + a2 * DENS0 + a3) * (1.0f + a4 * DENS0));
    }
    return co + there > 1.0E-10f ? (co + here) / (co + there) : 1.0f;
}

// RQY_GLYOXAL (IUPAC 2013), binary64.
__device__ float cq_rqy_glyoxal(float t, float dens, float wl, float wn) {
    if (!(wl < 460.0f && wl > 250.0f)) return 1.0f;
    const double t295 = (double)(t * (1.0f / 295.0f)), off = (double)(wn - 23800.0f), d = (double)dens, d0 = 2.46e19;
    double aa = 6.48e-19 * glibc_pow(t295, -1.83), bb = 7.60e-04 * glibc_pow(t295, -0.515);
    const double a1 = aa * glibc_exp(-bb * off);
    aa = 1.128e02 * glibc_pow(t295, -1.53);
    bb = 4.61e-03 * glibc_pow(t295, -0.507);
    const double a2 = aa * glibc_exp(-bb * off);
    aa = 2.25e-16 * glibc_pow(t295, -9.18);
    bb = 7.80e-04 * glibc_pow(t295, -7.03);
    const double a3 = aa * glibc_exp(-bb * off);
    const float there = (float)((1.0 + a2 + a3 * d0) / ((1.0 + a1 * d0 + a2) * (1.0 + a3 * d0)));
    const float here = (float)((1.0 + a2 + a3 * d) / ((1.0 + a1 * d + a2) * (1.0 + a3 * d)));
    return here * there;
}

__device__ __forceinline__ float cq_unit(float q) { return cq_max(0.0f, cq_min(1.0f, q)); }

// Table value of rate j at wavelength w, linear in temperature.
__device__ __forceinline__ float cq_table(const CqTables &T, const float *a, int j, int w, int it, float y) {
    const float *v = a + (j * T.nwl + w) * T.nt;
    if (it == 0) return v[0];
    if (it >= T.nt) return v[T.nt - 1];
    return v[it - 1] + (v[it] - v[it - 1]) * y;
}

// GET_CSQY for one rate, wavelength and layer.  Codes: DEFINE_CSQY_ADJUST's.
__device__ void cq_csqy(const CqTables &T, int j, int w, float t, float dens, float *cs, float *yield) {
    const float *r = T.rtemp + j * T.nt;
    int it = 0;
    float y = 0.0f;
    if (t >= r[T.nt - 1]) it = T.nt;
    else if (t > r[0]) {
        for (it = 1; it < T.nt; ++it) if (t > r[it - 1] && t <= r[it]) break;
        y = (t - r[it - 1]) / (r[it] - r[it - 1]);
    }
    float c = cq_table(T, T.xs, j, w, it, y), q = cq_table(T, T.qy, j, w, it, y);
    const float wl = T.wl[w];
    switch (T.adjust[j]) {
    case 1: case 2:   // acetaldehyde, higher aldehydes
        if (q > 1.0E-5f) q = cq_unit(1.0f / (1.0f + (1.0f / q - 1.0f) * dens * 4.0568E-20f));
        break;
    case 3: case 4:   // methyl vinyl ketone, methacrolein
        q = cq_max(0.0f, cq_min(q * 118.4f / (5.5f + 4.6E-19f * dens), 1.0f));
        break;
    case 5:           // methyl ethyl ketone
        if (q > 0.0f) q = cq_unit(q * (0.96f + 5.66639E-03f * t) / (0.96f + 2.29874E-22f * dens * t));
        break;
    case 6:           // methyl glyoxal, IUPAC 2004
        if (wl < 500.0f && wl > 240.0f && q > 0.0f) {
            float p = 1.03547E-19f * t * dens, f = 2.5524f * t;
            if (wl <= 370.0f) { p = cq_max(400.0f, p); f = cq_max(400.0f, f); }
            q = cq_unit(q * (T.mgly0[w] + T.mglyk[w] * f) / (T.mgly0[w] + T.mglyk[w] * p));
        }
        break;
    case 7:           // acrolein
        if (dens >= 8.0E+17f) q = 153.5f * q * (4.0E-3f + 1.0f / (8.6E-2f + 1.613E-17f * dens));
        else q = 12.431f * q;
        q = cq_unit(q);
        break;
    case 8:           // formaldehyde to H2 + CO; needs the radical channel's yield
        if (T.radical >= 0 && wl > 329.0f && q > 0.0f) {
            const float beta = 1.0f / (1.0f - cq_table(T, T.qy, T.radical, w, it, y));
            float p, alpha = 1.0f / q - beta;
            if (t < 300.0f && t > 220.0f) {
                p = 1.36312E-22f * dens * t;
                alpha = alpha * (1.0f + 0.05f * (wl - 329.0f) * ((t - 80.0f) * 0.0125f));
            } else if (t <= 220.0f) {
                p = 3.0E-20f * dens;
                alpha = alpha * (1.0f + 0.0875f * (wl - 329.0f));
            } else {
                p = 4.09E-20f * dens;
                alpha = alpha * (1.0f + 0.1375f * (wl - 329.0f));
            }
            q = cq_unit(q * (beta + 3.3601E-3f * t * alpha) / (beta + p * alpha));
        }
        break;
    case 9: q = cq_unit(cq_rqy_acetone(t, dens, wl, T.wn[w], true) * q); break;
    case 10: c = c / (1.0f + 0.80E-19f * dens); break;       // the older ketone
    case 11: case 12:  // RACM2's ketone and glyoxal
        if (q > 1.0E-5f && q < 0.9999f) q = cq_unit(1.0f / (1.0f + 4.057E-20f * dens * (1.0f / q - 1.0f)));
        break;
    case 13: c = c / (1.0f + 1.67E-19f * dens); break;       // the older methyl glyoxal
    case 14:           // n-butyraldehyde
        if (q > 1.0E-5f) q = cq_unit(q * (1.81f + 4.919E-3f * t) / (1.81f + 2.000E-22f * dens * t));
        break;
    case 15:           // biacetyl
        if (q > 0.0f) q = cq_unit(q * (1.0f + 1.37662E-02f * t) / (1.0f + 5.19481E-22f * dens * t));
        break;
    case 16: q = cq_unit(cq_rqy_acetone(t, dens, wl, T.wn[w], false) * q); break;
    case 17: q = cq_unit(cq_rqy_glyoxal(t, dens, wl, T.wn[w]) * q); break;
    default: break;
    }
    *cs = c;
    *yield = q;
}

// GENERAL_EFFECTIVE_SIZE: generalized ice size, um, from temperature.
__device__ float cq_ice_size(const CqTables &T, float t) {
    static const __device__ float retab[95] = {
        5.92779f, 6.26422f, 6.61973f, 6.99539f, 7.39234f, 7.81177f, 8.25496f, 8.72323f, 9.21800f, 9.74075f, 10.2930f,
        10.8765f, 11.4929f, 12.1440f, 12.8317f, 13.5581f, 14.2319f, 15.0351f, 15.8799f, 16.7674f, 17.6986f, 18.6744f,
        19.6955f, 20.7623f, 21.8757f, 23.0364f, 24.2452f, 25.5034f, 26.8125f, 27.7895f, 28.6450f, 29.4167f, 30.1088f,
        30.7306f, 31.2943f, 31.8151f, 32.3077f, 32.7870f, 33.2657f, 33.7540f, 34.2601f, 34.7892f, 35.3442f, 35.9255f,
        36.5316f, 37.1602f, 37.8078f, 38.4720f, 39.1508f, 39.8442f, 40.5552f, 41.2912f, 42.0635f, 42.8876f, 43.7863f,
        44.7853f, 45.9170f, 47.2165f, 48.7221f, 50.4710f, 52.4980f, 54.8315f, 57.4898f, 60.4785f, 63.7898f, 65.5604f,
        71.2885f, 75.4113f, 79.7368f, 84.2351f, 88.8833f, 93.6658f, 98.5739f, 103.603f, 108.752f, 114.025f, 119.424f,
        124.954f, 130.630f, 136.457f, 142.446f, 148.608f, 154.956f, 161.503f, 168.262f, 175.248f, 182.473f, 189.952f,
        197.699f, 205.728f, 214.055f, 222.694f, 231.661f, 240.971f, 250.639f};
    int i = t <= 179.0f ? 1 : (t >= 273.0f ? 94 : (int)(t - 179.0f));
    if (i < 1) i = 1;
    const float corr = t - truncf(t), d = retab[i - 1] + (retab[i] - retab[i - 1]) * corr;
    return cq_max(cq_min(T.ice_max - LOW, 1.0315f * d), T.ice_min + LOW);
}

// RELCALC: droplet radius, um.
__device__ float cq_droplet_radius(float t, float open_water, float ice, float snow) {
    float r = 8.0f + 6.0f * cq_min(1.0f, cq_max(0.0f, 0.05f * (273.16f - t)));
    r = r + (14.0f - r) * cq_min(1.0f, snow);
    r = r + (14.0f - r) * cq_min(1.0f, cq_max(0.0f, open_water));
    return r + (14.0f - r) * cq_min(1.0f, cq_max(0.0f, ice));
}

// AGGREG_SIZE_EFFECTIVE for snow and graupel: effective diameter, um (32-point Gauss-Laguerre sums).
__device__ float cq_aggregate_size(float q, double n0, double chi) {
    static const __device__ double xk[32] = {
        0.0444893658333, 0.23452610952, 0.576884629302, 1.07244875382, 1.72240877644, 2.52833670643, 3.49221327285,
        4.61645677223, 5.90395848335, 7.3581268086, 8.98294126732, 10.783012089, 12.763745476, 14.9309117981,
        17.2932661372, 19.8536236493, 22.6357789624, 25.6201482024, 28.8739336869, 32.3333294017, 36.1132042245,
        40.1337377056, 44.5224085362, 49.2086605665, 54.3501813324, 59.8791192845, 65.9833617041, 72.6842683222,
        80.1883747906, 88.735192639, 98.8295523184, 111.751398227};
    static const __device__ double weight[32] = {
        0.114187105768, 0.266065216898, 0.418793137325, 0.572532846497, 0.727648788453, 0.884536718946, 1.04361887597,
        1.20534920595, 1.37022171969, 1.53877595906, 1.71164594592, 1.8895649683, 2.07318851235, 2.26590144444,
        2.46997418988, 2.64296709494, 2.76464437462, 3.22890542981, 2.92019361963, 4.3928479809, 4.27908673189,
        5.20480398519, 5.11436212961, 4.15561492173, 6.19851060567, 5.34795780128, 6.28339212457, 6.89198340969,
        7.92091094244, 9.20440555803, 11.1637432904, 15.3902417688};
    if (q <= 1.0E-04f) return 887.873f;
    const double lamda = chi * glibc_pow(1.0 / (double)q, 0.25);
    double sum1 = 0.0, sum2 = 0.0;
    for (int k = 0; k < 32; ++k) {
        const double a = lamda * xk[k];
        if (a < LOG_SMALLEST) continue;
        const double part = xk[k] * xk[k] * weight[k] * (n0 * glibc_exp(a));
        sum2 = sum2 + part;
        sum1 = sum1 + xk[k] * part;
    }
    return sum2 < 9.0e-307 ? 887.873f : 2.0e+4f * (float)(sum1 / sum2);
}

// One ice class: extinction and scattering, 1/m, and asymmetry factor, delta scaled.  corrected: interpolate
// between the sizes that bracket d and take the co-albedo's slope with its own sign; the source reads one size
// too small from the second interval on and adds the slope.
__device__ void cq_ice_class(const CqTables &T, int w, float d, float content, int corrected, float *ext, float *scat, float *asy) {
    const float factor = T.ice_rate * (d - T.ice_min);
    int i = (int)factor;
    float fint = cq_max(factor - (float)i, 0.0f);
    if (corrected && ++i >= T.nice) { i = T.nice - 1; fint = 1.0f; }
    i = i < 1 ? 1 : (i > T.nice - 1 ? T.nice - 1 : i);
    const int a = w * T.nice + i - 1;
    float e = T.ice_ext[a] + fint * (T.ice_ext[a + 1] - T.ice_ext[a]);
    const float slope = fint * (T.ice_coa[a + 1] - T.ice_coa[a]);
    float s = corrected ? 1.0f - T.ice_coa[a] - slope : 1.0f - T.ice_coa[a] + slope;
    float g = T.ice_asy[a] + fint * (T.ice_asy[a + 1] - T.ice_asy[a]);
    const float del = T.ice_del[a] + fint * (T.ice_del[a + 1] - T.ice_del[a]);
    float f = s > LOW ? del + 0.5f / s : HIGH;
    if (g >= 1.0f) g = g - LOW;
    if (g <= 0.0f) g = g + LOW;
    if (f > g) f = g;
    e = (1.0f - f * s) * e;
    s = s * (1.0f - f) / (1.0f - f * s);
    g = (g - f) / (1.0f - f);
    e = e * content;
    *ext = e;
    *scat = s * e;
    *asy = g;
}

struct CqWater { float liquid, ice, rain, snow, graupel, snow_size, graupel_size; };

// Cloud extinction, scattering and scattering-weighted asymmetry of one layer, 1/m.
__device__ void cq_cloud(const CqTables &T, int w, const CqWater &q, float radius, float dge, int corrected, float *ext, float *scat, float *gs) {
    float le = CLDMIN, ls = CLDTINY, lg = 0.0f, ie = CLDMIN, is = CLDTINY, ig = 0.0f, ae = CLDMIN, as = CLDTINY, ag = 0.0f;
    if (q.liquid > CLDMIN) {
        int i = (int)(radius - T.liq_first);
        if (i <= 0) i = 1;
        if (i >= T.nliq) i = T.nliq - 1;
        const float fint = cq_max(T.liq_rate * (radius - T.liq_first - (float)i), 0.0f);
        const int a = w * T.nliq + i - 1;
        le = T.liq_ext[a] + fint * (T.liq_ext[a + 1] - T.liq_ext[a]);
        const float slope = fint * (T.liq_coa[a + 1] - T.liq_coa[a]);
        float s = corrected ? 1.0f - T.liq_coa[a] - slope : 1.0f - T.liq_coa[a] + slope;
        if (s <= 0.0f) s = s + LOW;
        else if (s >= 1.0f) s = s - LOW;
        lg = T.liq_asy[a] + fint * (T.liq_asy[a + 1] - T.liq_asy[a]);
        le = le * q.liquid;
        ls = s * le;
    }
    if (q.ice > CLDMIN) cq_ice_class(T, w, dge, q.ice, corrected, &ie, &is, &ig);
    if (q.rain > CLDMIN) {
        ae = 3.0e-3f * q.rain;
        as = HIGH * 3.0e-3f * q.rain;
        ag = 0.883f * as;
    }
    const float largest = T.ice_max - LOW, smallest = T.ice_min + LOW;
    for (int k = 0; k < 2; ++k) {
        const float content = k ? q.graupel : q.snow, size = k ? q.graupel_size : q.snow_size;
        if (!(content > CLDMIN)) continue;
        const float amount = size >= T.ice_max ? content * (largest * largest) / (size * size) : content;
        float e, s, g;
        cq_ice_class(T, w, cq_max(cq_min(size, largest), smallest), amount, corrected, &e, &s, &g);
        ae = ae + e;
        as = as + s;
        ag = ag + g * s;
    }
    ag = ag / as;
    *ext = le + ie + ae;
    *scat = ls + is + as;
    *gs = lg * ls + ig * is + ag * as;
}

// Workspace, columns interleaved: binary64 for the two-stream solution, binary32 for the profiles.
#define WD(slot, i) wd[(long long)((slot) * nlevel + (i)) * stride]
#define WF(slot, i) wf[(long long)((slot) * nlevel + (i)) * stride]
enum { D_E1, D_E2, D_E3, D_E4, D_CUP, D_CDN, D_CUPTN, D_CDNTN, D_TAUSLA, D_GAM, D_Y = D_GAM + 2, D_SLOTS = D_Y + 2 };
enum { F_DENS, F_O3, F_NO2, F_DZ, F_DSDH, F_DTAU, F_OM, F_G, F_SNOW, F_GRAUPEL, F_FLUX = F_GRAUPEL + 2, F_SLOTS = F_FLUX + 2 };

// TWOSTREAM_S (Toon et al. 1989, delta Eddington) with TRIDIAGONAL.  layers from the top: the air above the
// model, then the model's nlay, the lowest one only with layers = nlay + 1; the source solves NLEVEL - 1 = nlay.  A
// model layer's actinic flux is the one at its upper face.  Returns the downward irradiance at the lowest face.
__device__ float cq_twostream(int layers, int nlay, int nlevel, int stride, double *wd, float *wf, float mu, float rsfc, int flux) {
    double tausla = 0.0, tauc = 0.0;
    for (int i = 0; i < layers; ++i) {
        const float gu = WF(F_G, i), omu = WF(F_OM, i);
        const double f = (double)(gu * gu);
        const double gi = ((double)gu - f) / (1.0 - f);
        const double omi = (1.0 - f) * (double)omu / (1.0 - (double)omu * f);
        const double taun = (1.0 - (double)omu * f) * (double)WF(F_DTAU, i);
        const double before = tausla, above = tauc;
        tausla = before + taun * (double)WF(F_DSDH, i);
        tauc = above + taun;
        double mu2 = 1.0e-18;
        if (tausla != before) {
            mu2 = (tausla - before) / (tauc - above);
            mu2 = copysign(cq_mind(fabs(mu2), 1.0e+18), mu2);
        }
        const double g = copysign(cq_mind(fabs(gi), 1.0 - 1.0e-07), gi), om = cq_mind(omi, 1.0 - 1.0e-07);
        const double gam1 = (7.0 - om * (4.0 + 3.0 * g)) * 0.25;
        const double gam2 = -(1.0 - om * (4.0 - 3.0 * g)) * 0.25;
        const double gam3 = (2.0 - 3.0 * g * (double)mu) * 0.25, gam4 = 1.0 - gam3;
        const double lam = sqrt(gam1 * gam1 - gam2 * gam2);
        const double bgam = fabs(gam2) <= 1.0e-36 ? 0.0 : (gam1 - lam) / gam2;
        const double expon = glibc_exp(cq_maxd(LOG_SMALLEST, -lam * taun));
        WD(D_E1, i) = 1.0 + bgam * expon;
        WD(D_E2, i) = 1.0 - bgam * expon;
        WD(D_E3, i) = bgam + expon;
        WD(D_E4, i) = bgam - expon;
        double divisr = lam * lam - mu2 * mu2;
        divisr = copysign(cq_maxd(1.0e-03, fabs(divisr)), divisr);
        const double up = om * ((gam1 - mu2) * gam3 + gam4 * gam2) / divisr;
        const double dn = om * ((gam1 + mu2) * gam4 + gam2 * gam3) / divisr;
        const double expon0 = glibc_exp(cq_maxd(LOG_SMALLEST, -before));
        const double expon1 = glibc_exp(cq_maxd(LOG_SMALLEST, -tausla));
        WD(D_CUP, i) = up * expon0;
        WD(D_CDN, i) = dn * expon0;
        WD(D_CUPTN, i) = up * expon1;
        WD(D_CDNTN, i) = dn * expon1;
        WD(D_TAUSLA, i) = expon1;  // only its exponential is used below
    }
    const int last = layers - 1, rows = 2 * layers;
    double bet = 1.0 / WD(D_E1, 0), y = bet * (0.0 - WD(D_CDN, 0)), superdiagonal = -WD(D_E2, 0);
    WD(D_Y, 0) = y;
    for (int row = 1; row < rows; ++row) {
        const int i = (row - 1) / 2;  // the upper of the two layers this row joins
        double a, b, d, e;
        const double e1 = WD(D_E1, i), e2 = WD(D_E2, i), e3 = WD(D_E3, i), e4 = WD(D_E4, i);
        if (row == rows - 1) {
            const double f = (double)rsfc, ssfc = (double)(rsfc * mu) * WD(D_TAUSLA, last);
            a = e1 - f * e3;
            b = e2 - f * e4;
            d = 0.0;
            e = ssfc - WD(D_CUPTN, i) + f * WD(D_CDNTN, i);
        } else {
            const double f1 = WD(D_E1, i + 1), f2 = WD(D_E2, i + 1), f3 = WD(D_E3, i + 1), f4 = WD(D_E4, i + 1);
            const double rise = WD(D_CUP, i + 1) - WD(D_CUPTN, i);
            if (row & 1) {   // the source's even rows
                a = f2 * e1 - e3 * f4;
                b = e2 * f2 - e4 * f4;
                d = f1 * f4 - f2 * f3;
                e = rise * f2 - (WD(D_CDN, i + 1) - WD(D_CDNTN, i)) * f4;
            } else {
                a = e2 * e3 - e4 * e1;
                b = e1 * f1 - e3 * f3;
                d = e3 * f4 - e1 * f2;
                e = e3 * rise + e1 * (WD(D_CDNTN, i) - WD(D_CDN, i + 1));
            }
        }
        const double gam = bet * superdiagonal;
        bet = 1.0 / (b - a * gam);
        y = bet * (e - a * y);
        WD(D_GAM, row) = gam;
        WD(D_Y, row) = y;
        superdiagonal = d;
    }
    for (int row = rows - 2; row >= 0; --row) WD(D_Y, row) = WD(D_Y, row) - WD(D_GAM, row + 1) * WD(D_Y, row + 1);
    float down = 0.0f;
    for (int i = 0; i < layers; ++i) {
        const double y1 = WD(D_Y, 2 * i), y2 = WD(D_Y, 2 * i + 1);
        const float fdr = (float)WD(D_TAUSLA, i);
        const float edn = (float)(y1 * WD(D_E3, i) + y2 * WD(D_E4, i) + WD(D_CDNTN, i));
        const float eup = (float)(y1 * WD(D_E1, i) + y2 * WD(D_E2, i) + WD(D_CUPTN, i));
        if (i < nlay) WF(flux, nlay - 1 - i) = fdr + edn * 2.0f + eup * 2.0f;
        if (i == last) down = mu * fdr + edn;
    }
    return down;
}

// PHOT's loop over columns: photolysis rates per minute, [rate, level, column], level 0 at the ground.
extern "C" __global__ void cmaq_photolysis(
    const int *sizes, const int *adjust, const float *tables, const float *scalars,
    const float *coszen, const float *albedo, const float *water, const float *seaice,
    const float *snow, const float *height, const float *total_ozone,
    const float *temperature, const float *density, const float *zmid, const float *ztop, const float *ozone,
    const float *no2, const float *cloud, const float *qc, const float *qi, const float *qr, const float *qs,
    const float *qg, const float *aerosol, const float *sub_fraction, const float *sub_cloud, const float *sub_qc,
    const float *sub_qi, const float *sub_qr, const float *sub_qg,
    int nlay, int ncol, int first, int count, int stride, int corrected, int lowest_layer, double *work, float *profile,
    float *rates, float *sub_rates, float *surface_light) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const int c = first + t, nlevel = nlay + 1;
    double *wd = work + t;
    float *wf = profile + t;
    CqTables T;
    T.nj = sizes[0]; T.nt = sizes[1]; T.nwl = sizes[2]; T.nliq = sizes[3]; T.nice = sizes[4]; T.radical = sizes[5];
    const int nj = T.nj, nwl = T.nwl, lo3 = sizes[6], lno2 = sizes[7];
    T.adjust = adjust;
    const float *p = tables;
    T.rtemp = p; p += nj * T.nt;
    T.xs = p; p += nj * nwl * T.nt;
    T.qy = p; p += nj * nwl * T.nt;
    T.wl = p; p += nwl;
    T.wn = p; p += nwl;
    T.solar = p; p += nwl;
    T.watt = p; p += nwl;
    T.rayleigh = p; p += nwl;
    T.strat = p; p += nwl;
    T.mgly0 = p; p += nwl;
    T.mglyk = p; p += nwl;
    T.liq_ext = p; p += nwl * T.nliq;
    T.liq_asy = p; p += nwl * T.nliq;
    T.liq_coa = p; p += nwl * T.nliq;
    T.ice_ext = p; p += nwl * T.nice;
    T.ice_asy = p; p += nwl * T.nice;
    T.ice_coa = p; p += nwl * T.nice;
    T.ice_del = p;
    T.liq_first = scalars[0]; T.liq_rate = scalars[1]; T.ice_min = scalars[2]; T.ice_max = scalars[3]; T.ice_rate = scalars[4];
    const float least_strat = scalars[5], cos85 = scalars[6], dens_conv = scalars[7], r_g = scalars[8];
    float eqt, sindec, cosdec, dist;
    cq_solef(scalars[9], scalars[10], &eqt, &sindec, &cosdec, &dist);
    const float rsqd = dist * dist, mu = coszen[c];

    const float part = sub_fraction ? sub_fraction[c] : 0.0f;
    const int passes = part > 0.0f ? 2 : 1;
    for (int j = 0; j < nj; ++j) for (int k = 0; k < nlay; ++k) {
        rates[((long long)j * nlay + k) * ncol + c] = 0.0f;
        if (sub_rates) sub_rates[((long long)j * nlay + k) * ncol + c] = 0.0f;
    }
    for (int w = 0; w < nwl; ++w) surface_light[(long long)w * ncol + c] = 0.0f;
    if (mu <= cos85) return;  // NEW_OPTICS leaves rates of zero

    const float sinzen = sqrtf(1.0f - mu * mu), zsfc = height[c], re = REARTH + zsfc;
#define AT(a, k) (a)[(long long)(k) * ncol + c]
    float clear = 1.0f, depth = 0.0f;
    for (int k = 0; k < nlay; ++k) {
        const float dens = AT(density, k) * dens_conv, scale = dens * 1.0E-06f;
        const float zlow = k ? AT(ztop, k - 1) : 0.0f, zup = AT(ztop, k), dz = zup - zlow;
        WF(F_DENS, k) = dens;
        WF(F_O3, k) = AT(ozone, k) * scale;
        WF(F_NO2, k) = AT(no2, k) * scale;
        WF(F_DZ, k) = dz;
        if (AT(cloud, k) > 0.0f) {
            clear = clear * (1.0f - AT(cloud, k));
            depth = depth + dz;
        }
        // SLANTPATH2, layer nlay - k from the top; the two-stream grid has one more layer above the model.
        const double rpsinz = (double)((re + zup) * sinzen), square = rpsinz * rpsinz;
        const double rj = (double)(re + zup), rjp1 = k ? (double)(re + zlow) : (double)re;
        const double gb = sqrt(cq_maxd(0.0, rj * rj - square)), ga = sqrt(cq_maxd(0.0, rjp1 * rjp1 - square));
        WF(F_DSDH, nlay - k) = fabsf((float)(gb - ga)) / dz;
    }
    {   // SLANTPATHTOP
        const float ztom = AT(ztop, nlay - 1), dhj = ZTOA - (ztom + zsfc);
        const double rpsinz = (double)((REARTH + ZTOA) * sinzen), square = rpsinz * rpsinz;
        const double rj = (double)(REARTH + ZTOA), rjp1 = (double)(re + ztom);
        const double gb = sqrt(cq_maxd(0.0, rj * rj - square)), ga = sqrt(cq_maxd(0.0, rjp1 * rjp1 - square));
        WF(F_DSDH, 0) = (float)(gb - ga) / dhj;
    }
    const bool cloudy = depth >= 1.0f && 1.0f - clear > 0.0f;
    int sub_top = 0;
    if (passes > 1) for (sub_top = nlay; sub_top > 0; --sub_top) if (AT(sub_cloud, sub_top - 1) > 0.0f) break;
    const float open_water = cq_max(1.0f - seaice[c], 0.0f) * water[c], floe = seaice[c] * water[c];
    for (int k = 0; k < nlay; ++k) {
        const float grams = 1.0E+3f * AT(density, k);
        const bool here = cloudy && AT(cloud, k) > 0.0f;
        WF(F_SNOW, k) = here && grams * AT(qs, k) > CLDMIN ? cq_aggregate_size(grams * AT(qs, k), 0.03, -1.97059682e+01) : 0.0f;
        WF(F_GRAUPEL, k) = here && grams * AT(qg, k) > CLDMIN ? cq_aggregate_size(grams * AT(qg, k), 0.005, -1.78063523e+01) : 0.0f;
        WF(F_GRAUPEL + 1, k) = k < sub_top && AT(sub_cloud, k) > 0.0f && grams * AT(sub_qg, k) > CLDMIN
                                   ? cq_aggregate_size(grams * AT(sub_qg, k), 0.005, -1.78063523e+01) : 0.0f;
    }
    const float hscale = r_g * AT(temperature, nlay - 1);
    const float denstom = WF(F_DENS, nlay - 1) * gfk_exp(-100.0f * (AT(ztop, nlay - 1) - AT(zmid, nlay - 1)) / hscale);
    const float nbar = hscale * denstom;
    float strat = DU_TO_CONC * total_ozone[c];
    const float least = least_strat * strat;
    bool enough = true;
    for (int k = nlay - 1; k >= 0; --k) {
        strat = strat - 100.0f * WF(F_O3, k) * WF(F_DZ, k);
        if (strat < least) enough = false;
    }
    strat = CONC_TO_DU * (enough ? strat : least);

    for (int w = 0; w < nwl; ++w) {
        const float solar = T.solar[w] / rsqd;
        const float top_ozone = DU_TO_CONC * strat * T.strat[w], top_ray = nbar * T.rayleigh[w];
        for (int pass = 0; pass < passes; ++pass) {
            for (int l = 1; l < nlevel; ++l) {
                const int k = nlay - l;
                const float dens = WF(F_DENS, k), dz = WF(F_DZ, k), temp = AT(temperature, k);
                float xs, unused;
                const float beta_m = T.rayleigh[w] * dens * 100.0f;
                cq_csqy(T, lo3, w, temp, dens, &xs, &unused);
                const float ao3 = xs * WF(F_O3, k) * 100.0f;
                cq_csqy(T, lno2, w, temp, dens, &xs, &unused);
                const float ano2 = xs * WF(F_NO2, k) * 100.0f;
                const long long at = ((long long)w * nlay + k) * ncol + c, block = (long long)nwl * nlay * ncol;
                const float bext = aerosol ? aerosol[at] : 0.0f, bscat = aerosol ? aerosol[block + at] : 0.0f;
                const float g_bar = aerosol ? aerosol[2 * block + at] : 0.0f;
                const float dtscat_m = cq_max(beta_m * dz, TAU_SMALL), dtscat_a = cq_max(bscat * dz, TAU_SMALL);
                const float dtabs_m = cq_max((ao3 + ano2) * dz, TAU_SMALL), dtabs_a = cq_max((bext - bscat) * dz, TAU_SMALL);
                float dt_cloud = 0.0f, dtscat_cloud = 0.0f, g_cloud = 0.0f, om_cloud = 1.0f;
                const bool sub = pass == 1 && k < sub_top;
                if (sub ? AT(sub_cloud, k) > 0.0f : cloudy && AT(cloud, k) > 0.0f) {
                    const float grams = 1.0E+3f * AT(density, k);
                    CqWater q;
                    q.liquid = grams * (sub ? AT(sub_qc, k) : AT(qc, k));
                    q.ice = grams * (sub ? AT(sub_qi, k) : AT(qi, k));
                    q.rain = grams * (sub ? AT(sub_qr, k) : AT(qr, k));
                    q.snow = sub ? 0.0f : grams * AT(qs, k);
                    q.graupel = grams * (sub ? AT(sub_qg, k) : AT(qg, k));
                    q.snow_size = WF(F_SNOW, k);
                    q.graupel_size = WF(F_GRAUPEL + (sub ? 1 : 0), k);
                    float ext, scat, gs;
                    cq_cloud(T, w, q, cq_droplet_radius(temp, open_water, floe, snow[c]), cq_ice_size(T, temp), corrected,
                             &ext, &scat, &gs);
                    const float layering = sub ? 1.0f : sqrtf(AT(cloud, k));
                    dt_cloud = ext * dz * layering;
                    dtscat_cloud = scat * dz * layering;
                    if (dt_cloud > 1.0E-6f) om_cloud = cq_max(0.000001f, cq_min(dtscat_cloud / dt_cloud, 0.99999f));
                    if (dtscat_cloud > 1.0E-6f) g_cloud = gs * dz * layering / dtscat_cloud;
                }
                const float dtscat = dtscat_m + dtscat_a + dtscat_cloud;
                const float dtabs = dtabs_m + dtabs_a + cq_max(1.0f - om_cloud, 0.0f) * dt_cloud;
                float g = (g_bar * dtscat_a + g_cloud * dtscat_cloud) / dtscat;
                if (!(g < 1.0f && g > -1.0f)) g = cq_min(0.9999f, cq_max(g, -0.9999f));
                float om = dtscat / (dtscat + dtabs);
                if (!(om <= 1.0f && om > 0.0f)) om = cq_max(om, 0.0001f);
                WF(F_DTAU, l) = dtscat + dtabs;
                WF(F_OM, l) = cq_min(0.9999f, om);
                WF(F_G, l) = g;
            }
            WF(F_OM, 0) = top_ray / (top_ray + top_ozone);
            WF(F_G, 0) = 0.05f;
            WF(F_DTAU, 0) = top_ozone + top_ray;
            const float down = cq_twostream(lowest_layer ? nlevel : nlay, nlay, nlevel, stride, wd, wf, mu, AT(albedo, w), F_FLUX + pass);
            const float light = solar * T.watt[w] * down;
            if (pass == 0) AT(surface_light, w) = light;
            else AT(surface_light, w) = cq_max(1.0f - part, 0.0f) * AT(surface_light, w) + part * light;
        }
        for (int k = 0; k < nlay; ++k) {
            const float dens = WF(F_DENS, k), temp = AT(temperature, k);
            const float flux = solar * WF(F_FLUX, k), sub_flux = passes > 1 ? solar * WF(F_FLUX + 1, k) : 0.0f;
            for (int j = 0; j < nj; ++j) {
                float xs, q;
                cq_csqy(T, j, w, temp, dens, &xs, &q);
                const long long at = ((long long)j * nlay + k) * ncol + c;
                rates[at] = rates[at] + flux * xs * q;
                if (passes > 1) sub_rates[at] = sub_rates[at] + sub_flux * xs * q;
            }
        }
    }
    for (int j = 0; j < nj; ++j) for (int k = 0; k < nlay; ++k) {
        const long long at = ((long long)j * nlay + k) * ncol + c;
        const float resolved = 60.0f * rates[at];
        rates[at] = passes > 1 ? part * (60.0f * sub_rates[at]) + cq_max(1.0f - part, 0.0f) * resolved : resolved;
    }
#undef AT
}
