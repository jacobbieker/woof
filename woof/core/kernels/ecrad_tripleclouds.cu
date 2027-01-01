// SPDX-License-Identifier: Apache-2.0
// ecRad's Tripleclouds longwave and shortwave solvers in binary64: a transcription of ecRad 1.8.0
// (C) Copyright 2014- ECMWF, Apache License 2.0 (licenses/LICENSE-ecRad-Apache-2.0.txt,
// licenses/NOTICE-ECMWF-ecRad.txt): radiation_regions (calc_region_properties, gamma PDF),
// radiation_overlap (calc_overlap_matrices, alpha overlap), radiation_two_stream (calc_ref_trans_lw,
// calc_no_scattering_transmittance_lw, calc_ref_trans_sw), radiation_adding_ica_lw
// (calc_fluxes_no_scattering_lw), radiation_tripleclouds_lw/_sw and radiation_lw_derivatives
// (calc_lw_derivatives_region), for the configuration without longwave aerosol scattering and
// without delta scaling with gases.
// Every expression keeps the Fortran's operation order (gfortran -O2, x86-64, no contraction:
// compile with --fmad=false); EXP and the overlap exponent's POW are glibc's (glibc_exp, glibc_pow).
// The work is split so every g-point runs on its own thread; the Fortran's sums over g-points (and
// regions) run afterwards, one thread per column and half level, in the Fortran's order.
//
// Layouts (C order): per-column level arrays [col][lev]; optics [col][lev][g or band]; half-level
// arrays [col][half][g]; per-column surface arrays [col][g].  Fortran level jlev (1 = top) is index
// jlev - 1; half level k (1..nlev+1) is index k - 1.

#define EC_EPS 2.220446049250313e-16  // epsilon(1.0_jprb)

__device__ __forceinline__ double ec_max(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double ec_min(double a, double b) { return a < b ? a : b; }

// Column workspace: region fractions and optical-depth scalings [col][lev][3]; overlap matrices
// [col][half][3][3] (u then v); the index of the cloud top (Fortran numbering, nlev + 1 if clear).
#define RF(c, l, r) rf[((long long)(c) * nlev + (l)) * 3 + (r)]
#define ODS(c, l, r) ods[((long long)(c) * nlev + (l)) * 3 + (r)]
#define UM(c, k, i, j) um[(((long long)(c) * (nlev + 1) + (k)) * 3 + (i)) * 3 + (j)]
#define VM(c, k, i, j) vm[(((long long)(c) * (nlev + 1) + (k)) * 3 + (i)) * 3 + (j)]

// calc_region_properties (3 regions, gamma PDF) and calc_overlap_matrices (alpha overlap) for one
// column; also the column's cloud cover (1 - product of v(1,1,:)) and its cloud-top index.
extern "C" __global__ void ecrad_tc_column_prep(
    const int ncol, const int nlev, const double frac_threshold, const double decorr_scaling,
    const double* __restrict__ cloud_fraction, const double* __restrict__ frac_std,
    const double* __restrict__ overlap_param,
    double* __restrict__ rf, double* __restrict__ ods, double* __restrict__ um, double* __restrict__ vm,
    double* __restrict__ cloud_cover, int* __restrict__ cloud_top)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    const double MinGammaODScaling = 0.025, MinLowerFrac = 0.5, MaxLowerFrac = 0.9;
    const double FSDAtMinLowerFrac = 1.5, FSDAtMaxLowerFrac = 3.725;
    const double LowerFracFSDGradient = (MaxLowerFrac - MinLowerFrac) / (FSDAtMaxLowerFrac - FSDAtMinLowerFrac);
    const double LowerFracFSDIntercept = MinLowerFrac - FSDAtMinLowerFrac * LowerFracFSDGradient;
    const double one_minus_min_scaling = 1.0 - MinGammaODScaling;
    int ict = nlev + 1;
    for (int l = 0; l < nlev; ++l) {
        const double cf = cloud_fraction[(long long)c * nlev + l];
        const double fsd = frac_std[(long long)c * nlev + l];
        if (cf > 0.0 && ict > l + 1) ict = l + 1;
        if (cf < frac_threshold) {
            RF(c, l, 0) = 1.0; RF(c, l, 1) = 0.0; RF(c, l, 2) = 0.0;
            ODS(c, l, 1) = 1.0; ODS(c, l, 2) = 1.0;
        } else {
            RF(c, l, 0) = 1.0 - cf;
            const double r2 = cf * ec_max(MinLowerFrac, ec_min(MaxLowerFrac,
                                  LowerFracFSDIntercept + fsd * LowerFracFSDGradient));
            RF(c, l, 1) = r2;
            const double o2 = MinGammaODScaling + one_minus_min_scaling
                              * glibc_exp(-(fsd * (1.0 + 0.5 * fsd * (1.0 + 0.5 * fsd))));
            ODS(c, l, 1) = o2;
            const double r3 = 1.0 - RF(c, l, 0) - r2;
            RF(c, l, 2) = r3;
            ODS(c, l, 2) = (cf - r2 * o2) / r3;
        }
        ODS(c, l, 0) = 1.0;
    }
    cloud_top[c] = ict;
    double fu[3] = {1.0, 0.0, 0.0}, fl[3];
    double prod = 1.0;
    for (int k = 0; k <= nlev; ++k) {   // Fortran jlev = k + 1
        if (k == nlev) { fl[0] = 1.0; fl[1] = 0.0; fl[2] = 0.0; }
        else { fl[0] = RF(c, k, 0); fl[1] = RF(c, k, 1); fl[2] = RF(c, k, 2); }
        double op = 1.0, op_inhom = 1.0;
        if (k != 0 && k != nlev) {
            op = overlap_param[(long long)c * (nlev - 1) + (k - 1)];
            op_inhom = op >= 0.0 ? glibc_pow(op, 1.0 / decorr_scaling) : op;
        }
        // calc_alpha_overlap_matrix (nreg = 3)
        double m[3][3];
        double cf_upper = 0.0 + fu[1] + fu[2];
        double cf_lower = 0.0 + fl[1] + fl[2];
        double pcc = op * ec_max(cf_upper, cf_lower) + (1.0 - op) * (cf_upper + cf_lower - cf_upper * cf_lower);
        m[0][0] = 1.0 - pcc;
        double one_over_cf = 1.0 / ec_max(cf_lower, 1.0e-6);
        m[0][1] = (pcc - cf_upper) * fl[1] * one_over_cf;
        m[0][2] = (pcc - cf_upper) * fl[2] * one_over_cf;
        one_over_cf = 1.0 / ec_max(cf_upper, 1.0e-6);
        m[1][0] = (pcc - cf_lower) * fu[1] * one_over_cf;
        m[2][0] = (pcc - cf_lower) * fu[2] * one_over_cf;
        const double frac_both = cf_upper + cf_lower - pcc;
        cf_upper = fu[2] / ec_max(cf_upper, 1.0e-6);
        cf_lower = fl[2] / ec_max(cf_lower, 1.0e-6);
        pcc = op_inhom * ec_max(cf_upper, cf_lower) + (1.0 - op_inhom) * (cf_upper + cf_lower - cf_upper * cf_lower);
        m[1][1] = frac_both * (1.0 - pcc);
        m[1][2] = frac_both * (pcc - cf_upper);
        m[2][1] = frac_both * (pcc - cf_lower);
        m[2][2] = frac_both * (cf_upper + cf_lower - pcc);
        for (int ju = 0; ju < 3; ++ju) {
            for (int jl = 0; jl < 3; ++jl) {
                UM(c, k, ju, jl) = fl[jl] >= frac_threshold ? m[ju][jl] / fl[jl] : 0.0;
                VM(c, k, jl, ju) = fu[ju] >= frac_threshold ? m[ju][jl] / fu[ju] : 0.0;
            }
        }
        prod = prod * VM(c, k, 0, 0);
        fu[0] = fl[0]; fu[1] = fl[1]; fu[2] = fl[2];
    }
    cloud_cover[c] = 1.0 - prod;
}

// Per-thread workspace: slot s, level k (0..nlev), thread t = c * ng + g of nthreads.
#define W(s, k) ws[((long long)(s) * (nlev + 1) + (k)) * nthreads + t]

// ---------------------------------------------------------------------------------------------
// Longwave.  Slots: transmittance, reflectance, source up/down per region (regions 0..2), the
// clear-sky ones, total albedo/source per region, and the fluxes handed to the sums.
#define LT(r) (0 + (r))
#define LR(r) (3 + (r))
#define LSU(r) (6 + (r))
#define LSD(r) (9 + (r))
#define LTC 12
#define LSUC 13
#define LSDC 14
#define LTA(r) (15 + (r))
#define LTS(r) (18 + (r))
#define LFDNC 21
#define LFUPC 22
#define LUP(r) (23 + (r))
#define LDN(r) (26 + (r))
#define LFUS 29
#define LPS 30
#define EC_LW_SLOTS 31

__device__ __forceinline__ void ec_ref_trans_lw(double od, double ssa, double asym, double pt, double pb,
                                                double* R, double* T, double* su, double* sd)
{
    const double D = 1.66;
    const double factor = (D * 0.5) * ssa;
    const double gamma1 = D - factor * (1.0 + asym);
    const double gamma2 = factor * (1.0 - asym);
    const double k = sqrt(ec_max((gamma1 - gamma2) * (gamma1 + gamma2), 1.0e-12));
    if (od > 1.0e-3) {
        const double e = glibc_exp(-(k * od));
        const double e2 = e * e;
        const double rtf = 1.0 / (k + gamma1 + (k - gamma1) * e2);
        *R = gamma2 * (1.0 - e2) * rtf;
        *T = 2.0 * k * e * rtf;
        const double coeff = (pb - pt) / (od * (gamma1 + gamma2));
        const double cut = coeff + pt, cub = coeff + pb, cdt = -coeff + pt, cdb = -coeff + pb;
        *su = cut - *R * cdt - *T * cub;
        *sd = cdb - *R * cub - *T * cdt;
    } else {
        *R = gamma2 * od;
        *T = (1.0 - k * od) / (1.0 + od * (gamma1 - k));
        *su = (1.0 - *R - *T) * 0.5 * (pt + pb);
        *sd = *su;
    }
}

// One thread per (column, g-point): solver_tripleclouds_lw up to its sums.  When exact is 0 the
// longwave derivatives of a cloud-free column start from the surface upwelling spectrum (see LFUS).
extern "C" __global__ void ecrad_tc_lw_gpoint(
    const int ncol, const int nlev, const int ng, const int nband,
    const int* __restrict__ band_of_g, const int* __restrict__ cloud_top,
    const double* __restrict__ cloud_fraction, const double* __restrict__ rf, const double* __restrict__ ods,
    const double* __restrict__ um, const double* __restrict__ vm,
    const double* __restrict__ od, const double* __restrict__ od_cloud,
    const double* __restrict__ ssa_cloud, const double* __restrict__ g_cloud,
    const double* __restrict__ planck_hl, const double* __restrict__ emission, const double* __restrict__ albedo,
    const int exact, double* __restrict__ ws)
{
    const int nthreads = ncol * ng;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nthreads) return;
    const int c = t / ng, g = t - c * ng;
    const int b = band_of_g[g];
    const int ict = cloud_top[c];      // Fortran level; nlev + 1 when cloud-free
    const double D = 1.66;
#define OD(l) od[((long long)c * nlev + (l)) * ng + g]
#define PL(k) planck_hl[((long long)c * (nlev + 1) + (k)) * ng + g]
#define CLR(l) (cloud_fraction[(long long)c * nlev + (l)] <= 0.0)
    // calc_no_scattering_transmittance_lw and calc_fluxes_no_scattering_lw (clear sky)
    for (int l = 0; l < nlev; ++l) {
        const double o = OD(l), pt = PL(l), pb = PL(l + 1);
        const double tr = glibc_exp(-(D * o));
        double coeff = D * o, su, sd;
        if (o > 1.0e-3) {
            coeff = (pb - pt) / coeff;
            const double cut = coeff + pt, cub = coeff + pb, cdt = -coeff + pt, cdb = -coeff + pb;
            su = cut - tr * cub;
            sd = cdb - tr * cdt;
        } else {
            su = coeff * 0.5 * (pt + pb);
            sd = su;
        }
        W(LTC, l) = tr; W(LSUC, l) = su; W(LSDC, l) = sd;
    }
    const double em = emission[(long long)c * ng + g], al = albedo[(long long)c * ng + g];
    W(LFDNC, 0) = 0.0;
    for (int l = 0; l < nlev; ++l) W(LFDNC, l + 1) = W(LTC, l) * W(LFDNC, l) + W(LSDC, l);
    W(LFUPC, nlev) = em + al * W(LFDNC, nlev);
    for (int l = nlev - 1; l >= 0; --l) W(LFUPC, l) = W(LTC, l) * W(LFUPC, l + 1) + W(LSUC, l);

    // layer properties per region
    for (int l = 0; l < nlev; ++l) W(LT(0), l) = W(LTC, l);
    for (int l = 0; l < ict - 1 && l < nlev; ++l) { W(LT(1), l) = 1.0; W(LT(2), l) = 1.0; }
    if (ict <= nlev) { W(LT(1), ict - 1) = 1.0; W(LT(2), ict - 1) = 1.0; }
    for (int l = ict - 1; l < nlev; ++l) {
        W(LR(0), l) = 0.0;
        W(LSU(0), l) = W(LSUC, l);
        W(LSD(0), l) = W(LSDC, l);
        if (CLR(l)) {
            for (int r = 1; r < 3; ++r) { W(LR(r), l) = 0.0; W(LT(r), l) = 1.0; W(LSU(r), l) = 0.0; W(LSD(r), l) = 0.0; }
        } else {
            const double odc = od_cloud[((long long)c * nlev + l) * nband + b];
            const double ssac = ssa_cloud[((long long)c * nlev + l) * nband + b];
            const double gc = g_cloud[((long long)c * nlev + l) * nband + b];
            for (int r = 1; r < 3; ++r) {
                const double ocn = odc * ODS(c, l, r);
                const double odt = OD(l) + ocn;
                double ssat = 0.0, gt = 0.0;
                if (odt > 0.0) ssat = ssac * ocn / odt;
                if (ssat > 0.0 && odt > 0.0) gt = gc * ssac * ocn / (ssat * odt);
                double R, T, su, sd;
                ec_ref_trans_lw(odt, ssat, gt, PL(l), PL(l + 1), &R, &T, &su, &sd);
                W(LR(r), l) = R; W(LT(r), l) = T; W(LSU(r), l) = su; W(LSD(r), l) = sd;
            }
            for (int r = 0; r < 3; ++r) {
                W(LSU(r), l) = RF(c, l, r) * W(LSU(r), l);
                W(LSD(r), l) = RF(c, l, r) * W(LSD(r), l);
            }
        }
    }
    // total albedo and source, upwards from the surface to the cloud top
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k <= nlev; ++k) { W(LTA(r), k) = 0.0; W(LTS(r), k) = 0.0; }
        W(LTS(r), nlev) = RF(c, nlev - 1, r) * em;
        W(LTA(r), nlev) = al;
    }
    for (int l = nlev - 1; l >= ict - 1; --l) {
        double tab[3] = {0.0, 0.0, 0.0}, tsb[3] = {0.0, 0.0, 0.0};
        const bool clr = CLR(l);
        for (int r = 0; r < (clr ? 1 : 3); ++r) {
            const double inv = 1.0 / (1.0 - W(LTA(r), l + 1) * W(LR(r), l));
            tab[r] = W(LR(r), l) + W(LT(r), l) * W(LT(r), l) * W(LTA(r), l + 1) * inv;
            tsb[r] = W(LSU(r), l) + W(LT(r), l) * (W(LTS(r), l + 1) + W(LTA(r), l + 1) * W(LSD(r), l)) * inv;
        }
        const bool clr_above = l == 0 ? true : CLR(l - 1);
        if (clr && clr_above) {
            for (int r = 0; r < 3; ++r) { W(LTA(r), l) = tab[r]; W(LTS(r), l) = tsb[r]; }
        } else {
            for (int j1 = 0; j1 < 3; ++j1) {
                double s = 0.0;
                for (int j2 = 0; j2 < 3; ++j2) s = s + UM(c, l, j1, j2) * tsb[j2];
                W(LTS(j1), l) = s;
            }
            for (int r = 0; r < 3; ++r)
                for (int r2 = 0; r2 < 3; ++r2)
                    W(LTA(r), l) = W(LTA(r), l) + tab[r2] * VM(c, l, r2, r);
        }
    }
    // fluxes: clear-sky down to the cloud top, then the regions
    for (int k = 0; k <= nlev; ++k) {
        for (int r = 0; r < 3; ++r) { W(LUP(r), k) = 0.0; W(LDN(r), k) = 0.0; }
    }
    for (int k = 0; k < ict; ++k) W(LDN(0), k) = W(LFDNC, k);
    double fup[3], fdn[3];
    fup[0] = W(LTS(0), ict - 1) + W(LTA(0), ict - 1) * W(LFDNC, ict - 1);
    fup[1] = 0.0; fup[2] = 0.0;
    W(LUP(0), ict - 1) = fup[0];
    const double fup_at_cloud_top = fup[0];
    for (int l = ict - 2; l >= 0; --l) {
        fup[0] = W(LTC, l) * fup[0] + W(LSUC, l);
        W(LUP(0), l) = fup[0];
    }
    for (int r = 0; r < 3; ++r) fdn[r] = VM(c, ict - 1, r, 0) * W(LFDNC, ict - 1);
    for (int l = ict - 1; l < nlev; ++l) {
        const bool clr = CLR(l);
        for (int r = 0; r < (clr ? 1 : 3); ++r) {
            fdn[r] = (W(LT(r), l) * fdn[r] + W(LR(r), l) * W(LTS(r), l + 1) + W(LSD(r), l))
                     / (1.0 - W(LR(r), l) * W(LTA(r), l + 1));
            fup[r] = W(LTS(r), l + 1) + fdn[r] * W(LTA(r), l + 1);
        }
        if (clr) { fdn[1] = 0.0; fdn[2] = 0.0; fup[1] = 0.0; fup[2] = 0.0; }
        const bool clr_below = l == nlev - 1 ? true : CLR(l + 1);
        if (!(clr && clr_below)) {
            double nd[3];
            for (int j1 = 0; j1 < 3; ++j1) {
                double s = 0.0;
                for (int j2 = 0; j2 < 3; ++j2) s = s + VM(c, l + 1, j1, j2) * fdn[j2];
                nd[j1] = s;
            }
            fdn[0] = nd[0]; fdn[1] = nd[1]; fdn[2] = nd[2];
        }
        for (int r = 0; r < 3; ++r) { W(LUP(r), l + 1) = fup[r]; W(LDN(r), l + 1) = fdn[r]; }
    }
    // the upwelling spectrum calc_lw_derivatives_region starts from: ecRad passes sum(flux_up, 2) as it
    // stands after the loops, which is the top of atmosphere for a cloud-free column (the loop that
    // would end at the surface does not run); corrected, it is the surface's, as in the McICA solver.
    if (ict > nlev && !exact) W(LFUS, 0) = 0.0 + fup_at_cloud_top + 0.0 + 0.0;
    else W(LFUS, 0) = 0.0 + fup[0] + fup[1] + fup[2];
#undef OD
#undef PL
#undef CLR
}

// One thread per (column, half level): the Fortran's sums over regions then g-points.
extern "C" __global__ void ecrad_tc_lw_reduce(
    const int ncol, const int nlev, const int ng, const double* __restrict__ ws,
    double* __restrict__ up, double* __restrict__ dn, double* __restrict__ up_clear, double* __restrict__ dn_clear,
    double* __restrict__ fus_sum)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * (nlev + 1)) return;
    const int c = i / (nlev + 1), k = i - c * (nlev + 1);
    const int nthreads = ncol * ng;
    double su = 0.0, sd = 0.0, suc = 0.0, sdc = 0.0;
    for (int r = 0; r < 3; ++r)
        for (int g = 0; g < ng; ++g) {
            const int t = c * ng + g;
            su = su + W(LUP(r), k);
            sd = sd + W(LDN(r), k);
        }
    for (int g = 0; g < ng; ++g) {
        const int t = c * ng + g;
        suc = suc + W(LFUPC, k);
        sdc = sdc + W(LFDNC, k);
    }
    up[i] = su; dn[i] = sd; up_clear[i] = suc; dn_clear[i] = sdc;
    if (k == 0) {
        double s = 0.0;
        for (int g = 0; g < ng; ++g) { const int t = c * ng + g; s = s + W(LFUS, 0); }
        fus_sum[c] = s;
    }
}

// One thread per (column, g-point): calc_lw_derivatives_region (3 regions), the partial sums.
extern "C" __global__ void ecrad_tc_lw_deriv_gpoint(
    const int ncol, const int nlev, const int ng, const double* __restrict__ um,
    const double* __restrict__ fus_sum, double* __restrict__ ws)
{
    const int nthreads = ncol * ng;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nthreads) return;
    const int c = t / ng;
    double d[3] = {W(LFUS, 0) / fus_sum[c], 0.0, 0.0};
    for (int l = nlev - 1; l >= 0; --l) {
        const double b0 = d[0], b1 = d[1], b2 = d[2];
        for (int r = 0; r < 3; ++r)
            d[r] = UM(c, l + 1, r, 0) * b0 + UM(c, l + 1, r, 1) * b1 + UM(c, l + 1, r, 2) * b2;
        for (int r = 0; r < 3; ++r) d[r] = d[r] * W(LT(r), l);
        W(LPS, l) = d[0] + d[1] + d[2];
    }
}

extern "C" __global__ void ecrad_tc_lw_deriv_reduce(
    const int ncol, const int nlev, const int ng, const double* __restrict__ ws, double* __restrict__ deriv)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * (nlev + 1)) return;
    const int c = i / (nlev + 1), k = i - c * (nlev + 1);
    const int nthreads = ncol * ng;
    if (k == nlev) { deriv[i] = 1.0; return; }
    double s = 0.0;
    for (int g = 0; g < ng; ++g) { const int t = c * ng + g; s = s + W(LPS, k); }
    deriv[i] = s;
}

// ---------------------------------------------------------------------------------------------
// Shortwave.  Slots: clear-sky and cloudy (regions 1, 2) reflectance/transmittance, total albedos
// per region and clear, and the fluxes handed to the sums.
#define SRC 0
#define STC 1
#define SRDC 2
#define STDFC 3
#define STDDC 4
#define SR(r) (5 + 5 * ((r) - 1))
#define ST(r) (6 + 5 * ((r) - 1))
#define SRD(r) (7 + 5 * ((r) - 1))
#define STDF(r) (8 + 5 * ((r) - 1))
#define STDD(r) (9 + 5 * ((r) - 1))
#define STA(r) (15 + (r))
#define STAD(r) (18 + (r))
#define STAC 21
#define STADC 22
#define SUP(r) (23 + (r))
#define SDN(r) (26 + (r))
#define SDIR(r) (29 + (r))
#define SUPC 32
#define SDNC 33
#define SDIRC 34
#define EC_SW_SLOTS 35

__device__ __forceinline__ void ec_ref_trans_sw(double mu0, double od, double ssa, double asym,
                                                double* ref_diff, double* trans_diff, double* ref_dir,
                                                double* trans_dir_diff, double* trans_dir_dir)
{
    const double tdd = glibc_exp(ec_max(-ec_max(od * (1.0 / mu0), 0.0), -1000.0));
    const double factor = 0.75 * asym;
    const double gamma1 = 2.0 - ssa * (1.25 + factor);
    const double gamma2 = ssa * (0.75 - factor);
    const double gamma3 = 0.5 - mu0 * factor;
    const double gamma4 = 1.0 - gamma3;
    const double alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
    const double alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
    const double k = sqrt(ec_max((gamma1 - gamma2) * (gamma1 + gamma2), 1.0e-12));
    const double e = glibc_exp(-(k * od));
    const double k_mu0 = k * mu0;
    const double one_minus_kmu0_sqr = 1.0 - k_mu0 * k_mu0;
    const double k_gamma3 = k * gamma3;
    const double k_gamma4 = k * gamma4;
    const double e2 = e * e;
    const double k_2_e = 2.0 * k * e;
    double rtf = 1.0 / (k + gamma1 + (k - gamma1) * e2);
    const double rd = gamma2 * (1.0 - e2) * rtf;
    *ref_diff = rd;
    *trans_diff = ec_max(0.0, ec_min(k_2_e * rtf, 1.0 - rd));
    rtf = mu0 * ssa * rtf / (fabs(one_minus_kmu0_sqr) > EC_EPS ? one_minus_kmu0_sqr : EC_EPS);
    double rdir = rtf * ((1.0 - k_mu0) * (alpha2 + k_gamma3)
                         - (1.0 + k_mu0) * (alpha2 - k_gamma3) * e2
                         - k_2_e * (gamma3 - alpha2 * mu0) * tdd);
    double tdir = rtf * (k_2_e * (gamma4 + alpha1 * mu0)
                         - tdd * ((1.0 + k_mu0) * (alpha1 + k_gamma4)
                                  - (1.0 - k_mu0) * (alpha1 - k_gamma4) * e2));
    rdir = ec_max(0.0, ec_min(rdir, mu0 * (1.0 - tdd)));
    tdir = ec_max(0.0, ec_min(tdir, mu0 * (1.0 - tdd) - rdir));
    *ref_dir = rdir;
    *trans_dir_diff = tdir;
    *trans_dir_dir = tdd;
}

// One thread per (column, g-point): solver_tripleclouds_sw up to its sums (sunlit columns only).
extern "C" __global__ void ecrad_tc_sw_gpoint(
    const int ncol, const int nlev, const int ng, const int nband,
    const int* __restrict__ band_of_g, const double* __restrict__ mu0s,
    const double* __restrict__ cloud_fraction, const double* __restrict__ rf, const double* __restrict__ ods,
    const double* __restrict__ vm,
    const double* __restrict__ od, const double* __restrict__ ssa, const double* __restrict__ asym,
    const double* __restrict__ od_cloud, const double* __restrict__ ssa_cloud, const double* __restrict__ g_cloud,
    const double* __restrict__ albedo_direct, const double* __restrict__ albedo_diffuse,
    const double* __restrict__ incoming, double* __restrict__ ws)
{
    const int nthreads = ncol * ng;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nthreads) return;
    const int c = t / ng, g = t - c * ng;
    const double mu0 = mu0s[c];
    if (mu0 < 1.0e-10) return;
    const int b = band_of_g[g];
#define IX(l) (((long long)c * nlev + (l)) * ng + g)
#define IB(l) (((long long)c * nlev + (l)) * nband + b)
#define CLR(l) (cloud_fraction[(long long)c * nlev + (l)] <= 0.0)
    for (int l = 0; l < nlev; ++l) {
        double a, bb, cc, dd, ee;
        ec_ref_trans_sw(mu0, od[IX(l)], ssa[IX(l)], asym[IX(l)], &a, &bb, &cc, &dd, &ee);
        W(SRC, l) = a; W(STC, l) = bb; W(SRDC, l) = cc; W(STDFC, l) = dd; W(STDDC, l) = ee;
    }
    for (int l = 0; l < nlev; ++l) {
        if (CLR(l)) continue;
        for (int r = 1; r < 3; ++r) {
            const double o = od[IX(l)], s = ssa[IX(l)], gg = asym[IX(l)];
            const double scat_od = o * s;
            const double scat_od_cloud = od_cloud[IB(l)] * ssa_cloud[IB(l)] * ODS(c, l, r);
            const double odt = o + od_cloud[IB(l)] * ODS(c, l, r);
            const double ssat = (scat_od + scat_od_cloud) / odt;
            const double gt = (scat_od * gg + scat_od_cloud * g_cloud[IB(l)]) / (scat_od + scat_od_cloud);
            double a, bb, cc, dd, ee;
            ec_ref_trans_sw(mu0, odt, ssat, gt, &a, &bb, &cc, &dd, &ee);
            W(SR(r), l) = a; W(ST(r), l) = bb; W(SRD(r), l) = cc; W(STDF(r), l) = dd; W(STDD(r), l) = ee;
        }
    }
    for (int r = 0; r < 3; ++r)
        for (int k = 0; k <= nlev; ++k) { W(STA(r), k) = 0.0; W(STAD(r), k) = 0.0; }
    W(STA(0), nlev) = albedo_diffuse[(long long)c * ng + g];
    W(STAD(0), nlev) = mu0 * albedo_direct[(long long)c * ng + g];
    if (!CLR(nlev - 1)) {
        for (int r = 1; r < 3; ++r) { W(STA(r), nlev) = W(STA(0), nlev); W(STAD(r), nlev) = W(STAD(0), nlev); }
    }
    W(STAC, nlev) = W(STA(0), nlev);
    W(STADC, nlev) = W(STAD(0), nlev);
    for (int l = nlev - 1; l >= 0; --l) {
        double tab[3] = {0.0, 0.0, 0.0}, tabd[3] = {0.0, 0.0, 0.0};
        {
            const double inv = 1.0 / (1.0 - W(STAC, l + 1) * W(SRC, l));
            W(STAC, l) = W(SRC, l) + W(STC, l) * W(STC, l) * W(STAC, l + 1) * inv;
            W(STADC, l) = W(SRDC, l) + (W(STDDC, l) * W(STADC, l + 1) + W(STDFC, l) * W(STAC, l + 1))
                          * W(STC, l) * inv;
        }
        {
            const double inv = 1.0 / (1.0 - W(STA(0), l + 1) * W(SRC, l));
            tab[0] = W(SRC, l) + W(STC, l) * W(STC, l) * W(STA(0), l + 1) * inv;
            tabd[0] = W(SRDC, l) + (W(STDDC, l) * W(STAD(0), l + 1) + W(STDFC, l) * W(STA(0), l + 1))
                      * W(STC, l) * inv;
        }
        const bool clr = CLR(l);
        if (!clr) {
            for (int r = 1; r < 3; ++r) {
                const double inv = 1.0 / (1.0 - W(STA(r), l + 1) * W(SR(r), l));
                tab[r] = W(SR(r), l) + W(ST(r), l) * W(ST(r), l) * W(STA(r), l + 1) * inv;
                tabd[r] = W(SRD(r), l) + (W(STDD(r), l) * W(STAD(r), l + 1) + W(STDF(r), l) * W(STA(r), l + 1))
                          * W(ST(r), l) * inv;
            }
        }
        const bool clr_above = l == 0 ? true : CLR(l - 1);
        if (clr && clr_above) {
            for (int r = 0; r < 3; ++r) { W(STA(r), l) = tab[r]; W(STAD(r), l) = tabd[r]; }
        } else {
            for (int r = 0; r < 3; ++r)
                for (int r2 = 0; r2 < 3; ++r2) {
                    W(STA(r), l) = W(STA(r), l) + tab[r2] * VM(c, l, r2, r);
                    W(STAD(r), l) = W(STAD(r), l) + tabd[r2] * VM(c, l, r2, r);
                }
        }
    }
    const double inc = incoming[(long long)c * ng + g];
    double fdn[3] = {0.0, 0.0, 0.0}, fup[3], dir[3];
    for (int r = 0; r < 3; ++r) dir[r] = inc * RF(c, 0, r);
    for (int r = 0; r < 3; ++r) fup[r] = dir[r] * W(STAD(r), 0);
    double fdnc = 0.0, dirc = inc, fupc = dirc * W(STADC, 0);
    for (int r = 0; r < 3; ++r) { W(SUP(r), 0) = fup[r]; W(SDN(r), 0) = fdn[r]; W(SDIR(r), 0) = dir[r]; }
    W(SUPC, 0) = fupc; W(SDNC, 0) = fdnc; W(SDIRC, 0) = dirc;
    for (int l = 0; l < nlev; ++l) {
        fdnc = (W(STC, l) * fdnc + dirc * (W(STDDC, l) * W(STADC, l + 1) * W(SRC, l) + W(STDFC, l)))
               / (1.0 - W(SRC, l) * W(STAC, l + 1));
        dirc = W(STDDC, l) * dirc;
        fupc = dirc * W(STADC, l + 1) + fdnc * W(STAC, l + 1);
        fdn[0] = (W(STC, l) * fdn[0] + dir[0] * (W(STDDC, l) * W(STAD(0), l + 1) * W(SRC, l) + W(STDFC, l)))
                 / (1.0 - W(SRC, l) * W(STA(0), l + 1));
        dir[0] = W(STDDC, l) * dir[0];
        fup[0] = dir[0] * W(STAD(0), l + 1) + fdn[0] * W(STA(0), l + 1);
        const bool clr = CLR(l);
        if (clr) {
            for (int r = 1; r < 3; ++r) { fdn[r] = 0.0; fup[r] = 0.0; dir[r] = 0.0; }
        } else {
            for (int r = 1; r < 3; ++r) {
                fdn[r] = (W(ST(r), l) * fdn[r] + dir[r] * (W(STDD(r), l) * W(STAD(r), l + 1) * W(SR(r), l)
                                                            + W(STDF(r), l)))
                         / (1.0 - W(SR(r), l) * W(STA(r), l + 1));
                dir[r] = W(STDD(r), l) * dir[r];
                fup[r] = dir[r] * W(STAD(r), l + 1) + fdn[r] * W(STA(r), l + 1);
            }
        }
        const bool clr_below = l == nlev - 1 ? true : CLR(l + 1);
        if (!(clr && clr_below)) {
            double nd[3], ndir[3];
            for (int j1 = 0; j1 < 3; ++j1) {
                double s = 0.0, sdir = 0.0;
                for (int j2 = 0; j2 < 3; ++j2) s = s + VM(c, l + 1, j1, j2) * fdn[j2];
                for (int j2 = 0; j2 < 3; ++j2) sdir = sdir + VM(c, l + 1, j1, j2) * dir[j2];
                nd[j1] = s; ndir[j1] = sdir;
            }
            for (int r = 0; r < 3; ++r) { fdn[r] = nd[r]; dir[r] = ndir[r]; }
        }
        for (int r = 0; r < 3; ++r) { W(SUP(r), l + 1) = fup[r]; W(SDN(r), l + 1) = fdn[r]; W(SDIR(r), l + 1) = dir[r]; }
        W(SUPC, l + 1) = fupc; W(SDNC, l + 1) = fdnc; W(SDIRC, l + 1) = dirc;
    }
#undef IX
#undef IB
#undef CLR
}

extern "C" __global__ void ecrad_tc_sw_reduce(
    const int ncol, const int nlev, const int ng, const double* __restrict__ mu0s, const double* __restrict__ ws,
    double* __restrict__ up, double* __restrict__ dn, double* __restrict__ dn_direct,
    double* __restrict__ up_clear, double* __restrict__ dn_clear, double* __restrict__ dn_direct_clear)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * (nlev + 1)) return;
    const int c = i / (nlev + 1), k = i - c * (nlev + 1);
    const int nthreads = ncol * ng;
    const double mu0 = mu0s[c];
    if (mu0 < 1.0e-10) {
        up[i] = 0.0; dn[i] = 0.0; dn_direct[i] = 0.0; up_clear[i] = 0.0; dn_clear[i] = 0.0; dn_direct_clear[i] = 0.0;
        return;
    }
    double su = 0.0, sdf = 0.0, sdr = 0.0;
    for (int r = 0; r < 3; ++r)
        for (int g = 0; g < ng; ++g) {
            const int t = c * ng + g;
            su = su + W(SUP(r), k);
            sdf = sdf + W(SDN(r), k);
            sdr = sdr + W(SDIR(r), k);
        }
    up[i] = su;
    dn[i] = k == 0 ? mu0 * sdr : mu0 * sdr + sdf;
    dn_direct[i] = mu0 * sdr;
    double suc = 0.0, sdfc = 0.0, sdrc = 0.0;
    for (int g = 0; g < ng; ++g) {
        const int t = c * ng + g;
        suc = suc + W(SUPC, k);
        sdfc = sdfc + W(SDNC, k);
        sdrc = sdrc + W(SDIRC, k);
    }
    up_clear[i] = suc;
    dn_clear[i] = k == 0 ? mu0 * sdrc : mu0 * sdrc + sdfc;
    dn_direct_clear[i] = mu0 * sdrc;
}
