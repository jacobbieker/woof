// WOOF's TUV-x port (woof/chem_tuvx.py, NCAR TUV-x v0.17.0, Apache-2.0) on the device: the per-column part
// of Tuvx.run (spherical geometry, air mass, the O2 Lyman-alpha and Schumann-Runge bands, the radiators, the
// delta-Eddington two-stream solve and the rate constants) for a batch of columns.
//
// Every expression keeps chem_tuvx.py's operation order, so the words differ from the host route's only where
// a libm differs (exp, log, cos, pow: CUDA's libdevice here, the vendor libm64 on Metal; the host route takes
// glibc's or the platform's).  Compiled with --fmad=false.  NumPy's maximum/minimum keep a NaN first argument
// (npmax/npmin below).  Arrays are C-ordered, columns first; the configuration's tables (cross sections,
// quantum yields, Chebyshev coefficients) are packed by woof/chem_tuvx_device.py.

__device__ __forceinline__ double npmax(double a, double b) { return (a >= b || a != a) ? a : b; }
__device__ __forceinline__ double npmin(double a, double b) { return (a <= b || a != a) ? a : b; }
__device__ __forceinline__ double npcopysign(double a, double b) {
    unsigned long long w = (unsigned long long)__double_as_longlong(a) & 0x7fffffffffffffffULL;
    w |= (unsigned long long)__double_as_longlong(b) & 0x8000000000000000ULL;
    return __longlong_as_double((long long)w);
}
__device__ __forceinline__ double npabs(double a) {
    return __longlong_as_double((long long)((unsigned long long)__double_as_longlong(a) & 0x7fffffffffffffffULL));
}

// The constants buffer (woof/chem_tuvx_device.py CONSTANTS, in that order).
#define C_RADIUS 0
#define C_D2R 1
#define C_LARGEST 2
#define C_SECCHI_LIM 3
#define C_KFLOOR 4
#define C_NO_BEAM 5
#define C_INV_SQRT_LARGEST 6
#define C_SQRT_LARGEST 7
#define C_ONE_M_PRECIS 8
#define C_TWO_PRECIS 9
#define C_EPS 10
#define C_SRB_COLMIN 11
#define C_LA_XSMIN 12
#define C_LA_TINY 13
#define C_LA_EXP_LIM 14
#define C_LA_LARGE_OD 15
#define C_LA_B 16
#define C_LA_C 19
#define C_LA_D 22
#define C_LA_E 25
#define C_SRB_XSLOD 28
#define C_O3_A 45
#define C_O3_X 48
#define C_O3_OM 51
#define C_O3_K 54
#define C_O3_E 55
#define C_O3_Q0 56
#define C_QY_HI 57
#define C_QY_LO 58
#define C_SRB_AC 59
// C_SRB_BC = C_SRB_AC + NPOLY * NSRB
#define NSRB 17
#define NPOLY 20
#define C_SRB_BC (C_SRB_AC + NPOLY * NSRB)

// ---------------------------------------------------------------------------------------------------------
// spherical_geometry (one thread per column): nid (ncol, nz) and dsdh (ncol, nz, nl), edges from the top.
extern "C" __global__ void tuvx_geometry(const double* z, const double* sza, const double* cst, int ncol, int nz,
                                         int* nid, double* dsdh) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    int nl = nz - 1;
    const double* zc = z + (long long)c * nz;
    double zen = sza[c];
    double zenrad = zen * cst[C_D2R];
    double re = cst[C_RADIUS] + zc[0];
    double sinrad = sin(zenrad);
    bool twilight = zen > 90.0;
    int* nidc = nid + (long long)c * nz;
    double* dc = dsdh + (long long)c * nz * nl;
    for (int i = 0; i <= nl; ++i) {
        double zdi = zc[nl - i] - zc[0];
        double rpsinz = (re + zdi) * sinrad;
        bool dark = twilight && (rpsinz < re);
        int ident = twilight ? -1 : i;
        for (int j = 1; j <= nl; ++j) {
            double zdj1 = zc[nl - (j - 1)] - zc[0];
            double zdj = zc[nl - j] - zc[0];
            bool inside = (rpsinz < (zdj1 + re)) && (rpsinz >= (zdj + re));
            if (twilight && inside) ident = j;
        }
        if (dark) ident = -1;
        double* row = dc + (long long)i * nl;
        for (int j = 1; j <= nl; ++j) {
            if (j > ident) { row[j - 1] = 0.0; continue; }
            double sm = ((j == ident) && (ident == i) && twilight) ? -1.0 : 1.0;
            double zdj1 = zc[nl - (j - 1)] - zc[0];
            double zdj = zc[nl - j] - zc[0];
            double rj = re + zdj1;
            double rjp1 = re + zdj;
            double dhj = zdj1 - zdj;
            double ga = npmax(0.0, rj * rj - rpsinz * rpsinz);
            double gb = npmax(0.0, rjp1 * rjp1 - rpsinz * rpsinz);
            double dsj = ((ident > i) && (j == ident)) ? sqrt(ga) : sqrt(ga) - sm * sqrt(gb);
            row[j - 1] = dsj / dhj;
        }
        nidc[i] = ident;
    }
}

// air_mass for the air and O2 layer columns (one thread per column): avc (ncol, nl), asc and osc (ncol, nz).
__device__ void tuvx_slant_column(const double* lay, const int* nidc, const double* dc, int nz, double* scol) {
    int nl = nz - 1;
    // aircol = [lay..., 0]: aircol[nz - 1] is the zero exo layer
    double top = dc[1 * nl + 0] * 0.0;
    scol[nz - 1] = top;
    for (int ident = 1; ident <= nl; ++ident) {
        int n = nidc[ident];
        int single = n < ident ? n : ident;
        double accum = top;
        for (int j = 1; j <= nl; ++j) {
            double d = dc[(long long)ident * nl + (j - 1)];
            double a = lay[nl - j];
            double term = (j <= single) ? a * d : 2.0 * a * d;
            if (j <= n) accum = accum + term;
        }
        scol[nz - 1 - ident] = (n < 0) ? 1.0e36 : accum;
    }
}

extern "C" __global__ void tuvx_air_mass(const double* air, const double* o2, const int* nid, const double* dsdh,
                                         int ncol, int nz, double* avc, double* asc, double* osc) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    int nl = nz - 1;
    const double* lay = air + (long long)c * nl;
    double accum = 0.0;
    for (int ident = nl; ident >= 1; --ident) {
        accum = accum + lay[ident - 1];
        avc[(long long)c * nl + ident - 1] = accum;
    }
    const int* nidc = nid + (long long)c * nz;
    const double* dc = dsdh + (long long)c * nz * nl;
    tuvx_slant_column(lay, nidc, dc, nz, asc + (long long)c * nz);
    tuvx_slant_column(o2 + (long long)c * nl, nidc, dc, nz, osc + (long long)c * nz);
}

// ---------------------------------------------------------------------------------------------------------
// la_sr_bands
__device__ double tuvx_secchi(const double* avc, const double* asc, const double* cst, int nl, int k) {
    if (k >= nl) k = nl - 1;
    return (asc[k] <= cst[C_SECCHI_LIM]) ? asc[k] / avc[k] : 2.0;
}

__device__ double tuvx_rm(double o2col, const double* cc, const double* cb, const double* cst) {
    double tau0, tau1, tau2, sigma;
    sigma = cc[0] * o2col; tau0 = (sigma < cst[C_LA_EXP_LIM]) ? exp(-sigma) : 0.0;
    sigma = cc[1] * o2col; tau1 = (sigma < cst[C_LA_EXP_LIM]) ? exp(-sigma) : 0.0;
    sigma = cc[2] * o2col; tau2 = (sigma < cst[C_LA_EXP_LIM]) ? exp(-sigma) : 0.0;
    double total = tau0 * cb[0];
    total = total + tau1 * cb[1];
    return total + tau2 * cb[2];
}

__device__ double tuvx_lyman_od(const double* osc, const double* avc, const double* asc, const double* cst, int nl,
                                int k) {
    double rm0 = tuvx_rm(osc[k], cst + C_LA_C, cst + C_LA_B, cst);
    double rm1 = tuvx_rm(osc[k + 1], cst + C_LA_C, cst + C_LA_B, cst);
    double od = log(rm1) / tuvx_secchi(avc, asc, cst, nl, k + 1) - log(rm0) / tuvx_secchi(avc, asc, cst, nl, k);
    bool good = (rm0 > cst[C_LA_TINY]) && (rm1 > 0.0);
    return good ? od : cst[C_LA_LARGE_OD];
}

__device__ double tuvx_lyman_xs(double o2col, bool top, const double* cst) {
    double rm = tuvx_rm(o2col, cst + C_LA_C, cst + C_LA_B, cst);
    double ro2 = tuvx_rm(o2col, cst + C_LA_E, cst + C_LA_D, cst);
    double ratio = ro2 / rm;
    if (top) return (rm > cst[C_LA_TINY]) ? ratio : cst[C_LA_XSMIN];
    return ((rm > cst[C_LA_TINY]) && (ro2 > cst[C_LA_TINY])) ? ratio : cst[C_LA_XSMIN];
}

__device__ double tuvx_chebyshev(const double* coefficients, int band, double x) {
    double y = (2.0 * x - (38.0 + 56.0)) / (56.0 - 38.0);
    double y2 = 2.0 * y;
    double di = 0.0, di1 = 0.0;
    for (int i = NPOLY - 1; i >= 1; --i) {
        double dtemp = di;
        di = y2 * di - di1 + coefficients[i * NSRB + band];
        di1 = dtemp;
    }
    return y * di - di1 + 0.5 * coefficients[band];
}

// schum_xs (one thread per column): xs (ncol, nz, NSRB) and the clamped O2 columns o2col1 (ncol, nz).
extern "C" __global__ void tuvx_srb_xs(const double* osc, const double* tlev, const double* cst, int ncol, int nz,
                                       double* xs, double* o2col1) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    const double* o2 = osc + (long long)c * nz;
    const double* tl = tlev + (long long)c * nz;
    double* x1 = o2col1 + (long long)c * nz;
    double* xc = xs + (long long)c * nz * NSRB;
    double colmin = cst[C_SRB_COLMIN];
    int ktop = nz, kbot = 0;
    for (int k = 1; k <= nz; ++k) {
        double col = o2[k - 1];
        double col1 = npmax(col, colmin);
        x1[k - 1] = col1;
        double* row = xc + (long long)(k - 1) * NSRB;
        for (int b = 0; b < NSRB; ++b) row[b] = cst[C_SRB_XSLOD + b];
        bool low = col < colmin;
        if (low) ktop = (k - 1 < ktop) ? k - 1 : ktop;
        double x = log(col1);
        bool above = !low && (x > 56.0);
        if (above) kbot = k;
        if (!low && !above) {
            for (int b = 0; b < NSRB; ++b) {
                double a = tuvx_chebyshev(cst + C_SRB_AC, b, x);
                double bb = tuvx_chebyshev(cst + C_SRB_BC, b, x);
                row[b] = exp(a * (tl[k - 1] - 220.0) + bb);
            }
        }
    }
    if (kbot == nz) kbot = nz - 1;
    if (kbot > 0)
        for (int k = 0; k < kbot; ++k)
            for (int b = 0; b < NSRB; ++b) xc[(long long)k * NSRB + b] = xc[(long long)kbot * NSRB + b];
    if (ktop < nz) {
        const int src = (ktop == 0) ? nz - 1 : ktop - 1;   // NumPy's xs[c, -1] when ktop is 0: the top row
        for (int k = ktop; k < nz; ++k)
            for (int b = 0; b < NSRB; ++b) xc[(long long)k * NSRB + b] = xc[(long long)src * NSRB + b];
    }
}

__device__ double tuvx_srb_od(const double* xs, const double* o2col1, const double* avc, const double* asc,
                              const double* cst, int nz, int k, int band) {
    int nl = nz - 1;
    double norm = 1.0 / (double)(nz - 1);
    double lo = xs[(long long)k * NSRB + band], hi = xs[(long long)(k + 1) * NSRB + band];
    double clo = o2col1[k], chi = o2col1[k + 1];
    bool near = npabs(1.0 - chi / clo) <= cst[C_TWO_PRECIS];
    if (near) return hi * chi * norm;
    double far = npabs((hi * chi - lo * clo) / (1.0 + log(hi / lo) / log(chi / clo)));
    return 2.0 * far / (tuvx_secchi(avc, asc, cst, nl, k) + tuvx_secchi(avc, asc, cst, nl, k + 1));
}

// ---------------------------------------------------------------------------------------------------------
// Cross sections and quantum yields: desc (ncalc, nbin, 4) = [kind, first term, terms, value offset];
// terms (nterm, 5) = [temperature offset, delta offset, ntemp, flags (1 clamp, 2 tint index), row offset].
#define K_CONST 0
#define K_TINT 1
#define K_TINT_FLOOR 2
#define K_O3QY 3
#define K_O3PQY 4

__device__ double tuvx_table(const int* desc, const int* terms, const double* vals, int calc, int nbin, int b,
                             double temp, const double* cst) {
    const int* d = desc + ((long long)calc * nbin + b) * 4;
    int kind = d[0];
    if (kind == K_CONST) return vals[d[3]];
    if (kind == K_O3QY || kind == K_O3PQY) {
        const double* a = cst + C_O3_A;
        const double* x = cst + C_O3_X;
        const double* om = cst + C_O3_OM;
        double lam = vals[d[3]];
        double kt = cst[C_O3_K] * temp;
        double q1 = 1.0;
        double q2 = exp(cst[C_O3_E] / kt);
        double qfac1 = q1 / (q1 + q2);
        double qfac2 = q2 / (q1 + q2);
        double t300 = temp / 300.0;
        double y1 = (x[0] - lam) / om[0];
        double y1sq = y1 * y1;
        double y2 = (x[1] - lam) / om[1];
        double y3 = (x[2] - lam) / om[2];
        double band = (cst[C_O3_Q0] + a[0] * qfac1 * exp(-(y1sq * y1sq))
                       + a[1] * t300 * t300 * qfac2 * exp(-(y2 * y2))
                       + a[2] * pow(t300, 1.5) * exp(-(y3 * y3)));
        double value = (lam <= 305.0) ? cst[C_QY_HI]
                     : (((328.0 < lam) && (lam <= 340.0)) ? cst[C_QY_LO]
                     : (((305.0 < lam) && (lam <= 328.0)) ? band : 0.0));
        return (kind == K_O3PQY) ? 1.0 - value : value;
    }
    double out = 0.0;
    for (int f = 0; f < d[2]; ++f) {
        const int* t = terms + (long long)(d[1] + f) * 5;
        const double* data = vals + t[0];
        const double* delta = vals + t[1];
        int m = t[2];
        const double* row = vals + t[4];
        double tadj = temp;
        if (t[3] & 1) tadj = npmin(npmax(temp, data[0]), data[m - 1]);
        int count = 0;
        if (tadj != tadj) count = m - 1;
        else for (int i = 1; i < m; ++i) count += (data[i] < tadj) ? 1 : 0;
        int exit_index = 1 + count;
        int lo_index = (t[3] & 2) ? ((m < exit_index + 1 ? m : exit_index + 1) - 2) : exit_index - 1;
        if (lo_index > m - 2) lo_index = m - 2;
        if (lo_index < 0) lo_index = 0;
        double tstar = (tadj - data[lo_index]) / delta[lo_index];
        double lo = row[lo_index], hi = row[lo_index + 1];
        out = out + lo + tstar * (hi - lo);
    }
    if (kind == K_TINT_FLOOR) out = npmax(out, 0.0);
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Radiators (one thread per (column, layer, bin)): update_state, the O2 band optical depths in place, and
// accumulate.  rad (nrad, 3) = [cross-section calculator, profile (0 air, 1 O2, 2 O3), treat as air];
// the profiles' layer columns (ncol, nl) each.  od, ssa, g (ncol, nl, nbin), surface first.
extern "C" __global__ void tuvx_radiators(const double* tlev, const double* dair, const double* do2,
                                          const double* do3, const int* rad, int nrad, int o2rad,
                                          int ila, int isrb, const double* avc, const double* asc, const double* osc,
                                          const double* srbxs, const double* o2col1, const int* desc,
                                          const int* terms, const double* vals, const double* cst, int ncol, int nz,
                                          int nbin, double* od, double* ssa, double* g) {
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int nl = nz - 1;
    long long total = (long long)ncol * nl * nbin;
    if (id >= total) return;
    int b = (int)(id % nbin);
    int k = (int)((id / nbin) % nl);
    int c = (int)(id / ((long long)nbin * nl));
    const double* tl = tlev + (long long)c * nz;
    double tmid = (tl[k] + tl[k + 1]) * 0.5;
    double dscat_accum = 0.0, dabs_accum = 0.0, asym_accum = 0.0;
    for (int r = 0; r < nrad; ++r) {
        const int* rr = rad + r * 3;
        double xs = tuvx_table(desc, terms, vals, rr[0], nbin, b, tmid, cst);
        const double* dens = (rr[1] == 0) ? dair : ((rr[1] == 1) ? do2 : do3);
        double o = dens[(long long)c * nl + k] * xs;
        if (r == o2rad) {
            if (b == ila)
                o = tuvx_lyman_od(osc + (long long)c * nz, avc + (long long)c * nl, asc + (long long)c * nz, cst,
                                  nl, k);
            else if (isrb >= 0 && b >= isrb && b < isrb + NSRB)
                o = tuvx_srb_od(srbxs + (long long)c * nz * NSRB, o2col1 + (long long)c * nz,
                                avc + (long long)c * nl, asc + (long long)c * nz, cst, nz, k, b - isrb);
        }
        double s = rr[2] ? 1.0 : 0.0;
        double gg = 0.0;
        double dscat = o * s;
        dscat_accum = dscat_accum + dscat;
        dabs_accum = dabs_accum + o * (1.0 - s);
        asym_accum = asym_accum + gg * dscat;
    }
    double kf = cst[C_KFLOOR];
    dscat_accum = npmax(dscat_accum, kf);
    dabs_accum = npmax(dabs_accum, kf);
    double o = dscat_accum + dabs_accum;
    od[id] = o;
    ssa[id] = (dscat_accum == kf) ? kf : dscat_accum / o;
    g[id] = asym_accum / dscat_accum;
}

// ---------------------------------------------------------------------------------------------------------
// Delta-Eddington (one thread per (column, bin)): the two-stream solve and core run's actinic flux,
// (fdr + fup + fdn) * esd * etf floored at zero, (ncol, nz, nbin) surface first.  The scratch holds 14 * nl + 1
// values per thread, value v of thread t at v * nthreads + t.
#define SC(v) scratch[(long long)(v) * nthreads + id]

__device__ double tuvx_slant_od(int i, int nidi, const double* drow, double* scratch, long long nthreads,
                                long long id, int nl, const double* cst) {
    // taun (top first) lives at scratch rows 0..nl-1
    if (nidi < 0) return cst[C_NO_BEAM];
    double total = 0.0;
    int single = nidi < i ? nidi : i;
    for (int j = 1; j <= nidi; ++j) {
        double d = drow[j - 1];
        double t = SC(j - 1);
        double term = (j <= single) ? t * d : 2.0 * t * d;
        total = total + term;
    }
    return total;
}

extern "C" __global__ void tuvx_delta_eddington(const double* od, const double* ssa, const double* asy,
                                                const int* nid, const double* dsdh, const double* sza,
                                                const double* albedo, const double* esd, const double* etf,
                                                const double* cst, int ncol, int nz, int nbin, double* scratch,
                                                double* actinic) {
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nthreads = (long long)ncol * nbin;
    if (id >= nthreads) return;
    int b = (int)(id % nbin);
    int c = (int)(id / nbin);
    int n = nz - 1;
    const double largest = cst[C_LARGEST];
    const double eps = cst[C_EPS];
    const int* nidc = nid + (long long)c * nz;
    const double* dc = dsdh + (long long)c * nz * n;
    double mu = cos(sza[c] * cst[C_D2R]);
    double rsfc = albedo[b];
    const double pifs = 1.0, fdn0 = 0.0, surfem = 0.0;
    // scratch rows: taun [0, n), tausla [n, 2n + 1), e1..e4 [2n + 1 + 4j ...), cup.. ; laid out below
    const int TAUN = 0, TAUSLA = n, E1 = 2 * n + 1, E2 = 3 * n + 1, E3 = 4 * n + 1, E4 = 5 * n + 1;
    const int CUP = 6 * n + 1, CDN = 7 * n + 1, CUPTN = 8 * n + 1, CDNTN = 9 * n + 1, CPR = 10 * n + 1,
              UR = 12 * n + 1;
    for (int i = 0; i < n; ++i) {
        long long at = ((long long)c * n + (n - 1 - i)) * nbin + b;      // layer i from the top
        double gg = asy[at], w = ssa[at], o = od[at];
        double f = gg * gg;
        SC(TAUN + i) = (1.0 - w * f) * o;
    }
    double tausla0 = 0.0;
    if (mu < 0.0) tausla0 = tuvx_slant_od(0, nidc[0], dc, scratch, nthreads, id, n, cst);
    SC(TAUSLA + 0) = tausla0;
    double tauc_prev = 0.0;
    for (int i = 1; i <= n; ++i) {
        long long at = ((long long)c * n + (n - i)) * nbin + b;          // layer i - 1 from the top
        double asym = asy[at], w = ssa[at];
        double f = asym * asym;
        double g = (asym - f) / (1.0 - f);
        double om = (1.0 - f) * w / (1.0 - w * f);
        double taun = SC(TAUN + i - 1);
        double tauc = tauc_prev + taun;
        double tempg = npmin(npabs(g), cst[C_ONE_M_PRECIS]);
        g = npcopysign(tempg, g);
        om = npmin(om, cst[C_ONE_M_PRECIS]);
        double ts = tuvx_slant_od(i, nidc[i], dc + (long long)i * n, scratch, nthreads, id, n, cst);
        SC(TAUSLA + i) = ts;
        double tsp = SC(TAUSLA + i - 1);
        bool reach = nidc[i] >= 0;
        bool same = ts == tsp;
        double ratio = (tauc - tauc_prev) / (ts - tsp);
        ratio = npcopysign(npmax(npabs(ratio), cst[C_INV_SQRT_LARGEST]), ratio);
        double m2 = reach ? (same ? cst[C_SQRT_LARGEST] : ratio) : cst[C_INV_SQRT_LARGEST];
        tauc_prev = tauc;
        double gam1 = (7.0 - om * (4.0 + 3.0 * g)) / 4.0;
        double gam2 = -(1.0 - om * (4.0 - 3.0 * g)) / 4.0;
        double gam3 = (2.0 - 3.0 * g * mu) / 4.0;
        double gam4 = 1.0 - gam3;
        double lam = sqrt(gam1 * gam1 - gam2 * gam2);
        double bgam = (gam2 != 0.0) ? (gam1 - lam) / gam2 : 0.0;
        double expon = exp(-(lam * taun));
        SC(E1 + i - 1) = 1.0 + bgam * expon;
        SC(E2 + i - 1) = 1.0 - bgam * expon;
        SC(E3 + i - 1) = bgam + expon;
        SC(E4 + i - 1) = bgam - expon;
        double expon0 = exp(-tsp);
        double expon1 = exp(-ts);
        double divisr = lam * lam - 1.0 / (m2 * m2);
        double temp = npmax(eps, npabs(divisr));
        divisr = npcopysign(temp, divisr);
        double up = om * pifs * ((gam1 - 1.0 / m2) * gam3 + gam4 * gam2) / divisr;
        double dn = om * pifs * ((gam1 + 1.0 / m2) * gam4 + gam2 * gam3) / divisr;
        SC(CUP + i - 1) = up * expon0;
        SC(CDN + i - 1) = dn * expon0;
        SC(CUPTN + i - 1) = up * expon1;
        SC(CDNTN + i - 1) = dn * expon1;
    }
    double ssfc = rsfc * mu * exp(-SC(TAUSLA + n)) * pifs + surfem;
    int mrows = 2 * n;
    // tridiag (linpack, Thomas): row r's a, b, c (= d) and r (= e) made as needed
    for (int r = 0; r < mrows; ++r) {
        double ra, rb, rd, re;
        if (r == 0) {
            ra = 0.0; rb = SC(E1 + 0); rd = -SC(E2 + 0); re = fdn0 - SC(CDN + 0);
        } else if (r == mrows - 1) {
            ra = SC(E1 + n - 1) - rsfc * SC(E3 + n - 1);
            rb = SC(E2 + n - 1) - rsfc * SC(E4 + n - 1);
            rd = 0.0;
            re = ssfc - SC(CUPTN + n - 1) + rsfc * SC(CDNTN + n - 1);
        } else if (r % 2 == 0) {                         // 0-based row 2i + 2
            int i = (r - 2) / 2;
            ra = SC(E2 + i) * SC(E3 + i) - SC(E4 + i) * SC(E1 + i);
            rb = SC(E1 + i) * SC(E1 + i + 1) - SC(E3 + i) * SC(E3 + i + 1);
            rd = SC(E3 + i) * SC(E4 + i + 1) - SC(E1 + i) * SC(E2 + i + 1);
            re = SC(E3 + i) * (SC(CUP + i + 1) - SC(CUPTN + i)) + SC(E1 + i) * (SC(CDNTN + i) - SC(CDN + i + 1));
        } else {                                         // 0-based row 2i + 1
            int i = (r - 1) / 2;
            ra = SC(E2 + i + 1) * SC(E1 + i) - SC(E3 + i) * SC(E4 + i + 1);
            rb = SC(E2 + i) * SC(E2 + i + 1) - SC(E4 + i) * SC(E4 + i + 1);
            rd = SC(E1 + i + 1) * SC(E4 + i + 1) - SC(E2 + i + 1) * SC(E3 + i + 1);
            re = (SC(CUP + i + 1) - SC(CUPTN + i)) * SC(E2 + i + 1) - (SC(CDN + i + 1) - SC(CDNTN + i)) * SC(E4 + i + 1);
        }
        if (r == 0) {
            SC(CPR + 0) = rd / rb;
            SC(UR + 0) = re / rb;
        } else {
            double denom = 1.0 / (rb - ra * SC(CPR + r - 1));
            SC(CPR + r) = rd * denom;
            SC(UR + r) = (re - ra * SC(UR + r - 1)) * denom;
        }
    }
    for (int r = mrows - 2; r >= 0; --r) SC(UR + r) = SC(UR + r) - SC(CPR + r) * SC(UR + r + 1);
    double fac = esd[c];
    double e = etf[b];
    double* out = actinic + (long long)c * nz * nbin + b;
    for (int lev = 0; lev <= n; ++lev) {
        double fdr = pifs * exp(-SC(TAUSLA + lev));
        double edn, eup;
        if (lev == 0) {
            edn = fdn0;
            eup = SC(UR + 0) * SC(E3 + 0) - SC(UR + 1) * SC(E4 + 0) + SC(CUP + 0);
        } else {
            int j = lev - 1, row = 2 * (lev - 1);
            edn = SC(UR + row) * SC(E3 + j) + SC(UR + row + 1) * SC(E4 + j) + SC(CDNTN + j);
            eup = SC(UR + row) * SC(E1 + j) + SC(UR + row + 1) * SC(E2 + j) + SC(CUPTN + j);
        }
        double fdn = edn / 0.5;
        double fup = eup / 0.5;
        double a = (fdr * fac + fup * fac + fdn * fac) * e;
        out[(long long)(nz - 1 - lev) * nbin] = (a < 0.0) ? 0.0 : a;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Rate constants (one thread per (column, edge)): react (nreact, 3) = [cross section, quantum yield, apply O2
// bands]; scaling (nreact); rates (nreact, ncol, nz).
extern "C" __global__ void tuvx_rates(const double* tlev, const double* actinic, const int* react, int nreact,
                                      const double* scaling, int ila, int isrb, const double* osc,
                                      const double* srbxs, const int* desc, const int* terms, const double* vals,
                                      const double* cst, int ncol, int nz, int nbin, double* rates) {
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)ncol * nz) return;
    int k = (int)(id % nz);
    int c = (int)(id / nz);
    double temp = tlev[id];
    const double* act = actinic + id * nbin;
    for (int r = 0; r < nreact; ++r) {
        const int* rr = react + r * 3;
        double total = 0.0;
        for (int b = 0; b < nbin; ++b) {
            double xs;
            if (rr[2] && b == ila)
                xs = tuvx_lyman_xs(osc[id], k == nz - 1, cst);
            else if (rr[2] && isrb >= 0 && b >= isrb && b < isrb + NSRB)
                xs = srbxs[id * NSRB + (b - isrb)];
            else
                xs = tuvx_table(desc, terms, vals, rr[0], nbin, b, temp, cst);
            double qy = tuvx_table(desc, terms, vals, rr[1], nbin, b, temp, cst);
            total = total + act[b] * (xs * qy);
        }
        rates[((long long)r * ncol + c) * nz + k] = total * scaling[r];
    }
}

// ---------------------------------------------------------------------------------------------------------
// woof.hex.chem_micm_hex.tuvx_columns and the solar zenith angle (one thread per cell): model columns
// [level, cell] (z interfaces [m], temperature, pressure, the mechanism's O3 from conc (cell-level rows of nspec
// species)) to TUV-x columns (cell first), completed above the model top with next_ layers to 120 km; sza
// degrees from cos SZA (clipped).  pc (woof/chem_tuvx_device.py PREP_CONSTANTS): BOLTZMANN, AVOGADRO,
// O2_FRACTION, the scale height, 120 km, rad2deg, then the US76 table (z, T; nus76 each).
__device__ double tuvx_interp(double x, const double* xp, const double* fp, int m) {
    // numpy's interp (default left/right): binary search, slope * (x - xp[j]) + fp[j]
    if (x != x) return x;
    if (x > xp[m - 1]) return fp[m - 1];
    if (x < xp[0]) return fp[0];
    int lo = 0, hi = m - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (x >= xp[mid]) lo = mid; else hi = mid;
    }
    int j = (x >= xp[m - 1]) ? m - 1 : lo;
    if (j == m - 1) return fp[j];
    if (xp[j] == x) return fp[j];
    double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    double r = slope * (x - xp[j]) + fp[j];
    if (r != r) {
        r = slope * (x - xp[j + 1]) + fp[j + 1];
        if (r != r && fp[j] == fp[j + 1]) r = fp[j];
    }
    return r;
}

extern "C" __global__ void tuvx_hex_columns(const double* zm, const double* t, const double* p, const double* conc,
                                            int nspec, int io3, const double* cosz, const double* pc, int nus76,
                                            int n, int nc, int next, double* edges, double* tall, double* air,
                                            double* o2, double* o3, double* sza) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    int nz = n + 1 + next, nl = nz - 1;
    double* e = edges + (long long)c * nz;
    double* te = tall + (long long)c * nz;
    double* al = air + (long long)c * nl;
    double* ol = o2 + (long long)c * nl;
    double* zl = o3 + (long long)c * nl;
    for (int k = 0; k <= n; ++k) e[k] = zm[(long long)k * nc + c] / 1000.0;
    te[0] = t[c];
    te[n] = t[(long long)(n - 1) * nc + c];
    for (int k = 1; k < n; ++k) te[k] = 0.5 * (t[(long long)(k - 1) * nc + c] + t[(long long)k * nc + c]);
    double topkm = pc[4];
    double top = e[n];
    for (int j = 0; j < next; ++j) {
        double frac = (double)(j + 1) / (double)next;
        e[n + 1 + j] = top + (topkm - top) * frac;
    }
    double airtop = 0.0;
    for (int k = 0; k < n; ++k) {
        double tk = t[(long long)k * nc + c];
        double a = p[(long long)k * nc + c] / (pc[0] * tk) * 1.0e-6;
        double dz = (e[k + 1] - e[k]) * 1.0e5;
        double oz = conc[((long long)k * nc + c) * nspec + io3] * pc[1] * 1.0e-6;
        double ad = a * dz;
        al[k] = ad;
        ol[k] = (next > 0) ? pc[2] * ad : pc[2] * a * dz;
        zl[k] = oz * dz;
        airtop = a;
    }
    if (next > 0) {
        double top_mid = 0.5 * (e[n - 1] + e[n]);
        for (int j = 0; j < next; ++j) {
            double mid = 0.5 * (e[n + j] + e[n + 1 + j]);
            double dz = (e[n + 1 + j] - e[n + j]) * 1.0e5;
            double ea = airtop * exp(-(mid - top_mid) / pc[3]);
            double y = (mid - 23.0) / 7.5;
            double ozone = 4.5e12 * exp(-(y * y)) + 5.0e11 * exp(-mid / 4.0);
            double ad = ea * dz;
            al[n + j] = ad;
            ol[n + j] = pc[2] * ad;
            zl[n + j] = ozone * dz;
            te[n + 1 + j] = tuvx_interp(e[n + 1 + j], pc + 6, pc + 6 + nus76, nus76);
        }
    }
    double x = cosz[c];
    x = npmin(npmax(x, -1.0), 1.0);
    sza[c] = acos(x) * pc[5];
}
