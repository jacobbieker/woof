// SPDX-License-Identifier: Apache-2.0
// ecRad's McICA longwave and shortwave solvers in binary64: a transcription of ecRad 1.8.0
// (C) Copyright 2014- ECMWF, Apache License 2.0 (licenses/LICENSE-ecRad-Apache-2.0.txt,
// licenses/NOTICE-ECMWF-ecRad.txt): radiation_random_numbers_mix (the IFS lagged-Fibonacci generator),
// radiation_cloud_cover (cum_cloud_cover_exp_ran), radiation_pdf_sampler (sample_from_pdf),
// radiation_cloud_generator (cloud_generator with generate_column_exp_ran, the non-vectorizable
// generator), radiation_adding_ica_lw (fast_adding_ica_lw), radiation_adding_ica_sw, radiation_mcica_lw/_sw
// and radiation_lw_derivatives (calc_lw_derivatives_ica, modify_lw_derivatives_ica), for exponential-random
// overlap without beta overlap, no longwave aerosol scattering and no delta scaling with gases.
// Composed after ecrad_tripleclouds.cu (its two-stream routines).  Every expression keeps the Fortran's
// operation order (compile with --fmad=false).  The cloud generator runs one thread per column (its random
// stream is sequential over g-points); the two-stream and adding work one thread per (column, g-point);
// the sums over g-points afterwards in the Fortran's order.

#define MC_JPQ 607
#define MC_JPP 273
#define MC_JPS 105
#define MC_NUMSPLIT 2
#define MC_LENSPLIT 167

struct McStream { int ix[MC_JPQ]; int iused; };

__device__ __forceinline__ int mc_step(unsigned int* idum)
{
    // IF (BTEST(IDUM,31)) IDUM=IBSET(ISHFT(IEOR(IDUM,87),1),0) ELSE IDUM=IBCLR(ISHFT(IDUM,1),0)
    const int set = (*idum >> 31) & 1u;
    if (set) *idum = ((*idum ^ 87u) << 1) | 1u;
    else *idum = (*idum << 1) & ~1u;
    return set;
}

__device__ void mc_uniform(McStream* s, double* px, int n)
{
    const double zrm = 1.0 / 1073741824.0;
    int filled = 0;
    for (int jj = s->iused + 1; jj <= min(MC_JPQ, n + s->iused); ++jj) {
        px[jj - s->iused - 1] = (double)s->ix[jj - 1] * zrm;
        ++filled;
    }
    s->iused += filled;
    if (filled == n) return;
    while (filled < n) {
        for (int jj = 1; jj <= MC_JPP; ++jj)
            s->ix[jj - 1] = 0x3FFFFFFF & (s->ix[jj - 1] + s->ix[jj - MC_JPP + MC_JPQ - 1]);
        for (int jk = 1; jk <= MC_NUMSPLIT; ++jk)
            for (int jj = 1 + MC_JPP + (jk - 1) * MC_LENSPLIT; jj <= min(MC_JPQ, MC_JPP + jk * MC_LENSPLIT); ++jj)
                s->ix[jj - 1] = 0x3FFFFFFF & (s->ix[jj - 1] + s->ix[jj - MC_JPP - 1]);
        s->iused = min(MC_JPQ, n - filled);
        for (int j = 0; j < s->iused; ++j) px[filled + j] = (double)s->ix[j] * zrm;
        filled += s->iused;
    }
}

__device__ void mc_init(McStream* s, int kseed, double* warmup)
{
    int v = kseed ^ 123459876;
    unsigned int idum = (unsigned int)(v < 0 ? -v : v);
    if (idum == 0u) idum = 123459876u;
    for (int jj = 0; jj < 64; ++jj) mc_step(&idum);
    for (int j = 0; j < MC_JPQ - 1; ++j) s->ix[j] = 0;
    s->ix[1] = (int)((idum & ((1u << 29) - 1u)) << 1);
    s->ix[MC_JPQ - 1] = (int)((idum >> 29) & 7u);
    for (int jbit = 1; jbit <= 29; ++jbit)
        for (int jj = 3; jj <= MC_JPQ - 1; ++jj)
            if (mc_step(&idum)) s->ix[jj - 1] |= (1 << jbit);
    s->ix[MC_JPQ - MC_JPS - 1] |= 1;
    s->iused = MC_JPQ;
    mc_uniform(s, warmup, 999);
}

// sample_from_pdf; val is (nfsd, ncdf) in C order (Fortran val(icdf, ifsd)).
__device__ __forceinline__ double mc_sample(const double* val, int ncdf, int nfsd, double fsd1,
                                            double inv_fsd_interval, double fsd, double cdf)
{
    double wcdf = cdf * (double)(ncdf - 1) + 1.0;
    const int icdf = max(1, min((int)wcdf, ncdf - 1));
    wcdf = ec_max(0.0, ec_min(wcdf - (double)icdf, 1.0));
    double wfsd = (fsd - fsd1) * inv_fsd_interval + 1.0;
    const int ifsd = max(1, min((int)wfsd, nfsd - 1));
    wfsd = ec_max(0.0, ec_min(wfsd - (double)ifsd, 1.0));
#define MV(i, f) val[(long long)((f) - 1) * ncdf + ((i) - 1)]
    return (1.0 - wcdf) * (1.0 - wfsd) * MV(icdf, ifsd)
         + (1.0 - wcdf) * wfsd * MV(icdf, ifsd + 1)
         + wcdf * (1.0 - wfsd) * MV(icdf + 1, ifsd)
         + wcdf * wfsd * MV(icdf + 1, ifsd + 1);
#undef MV
}

// cloud_generator (exponential-random overlap, the sequential generator) for one column.  Writes
// od_scaling [col][g][lev] (zero where no cloud) and the total cloud cover.  gws holds, per column,
// 7 * nlev + ng + 999 binary64 words of scratch.
extern "C" __global__ void ecrad_mcica_generator(
    const int ncol, const int nlev, const int ng, const int seed_offset, const double frac_threshold,
    const double decorr_scaling, const double* __restrict__ cloud_fraction, const double* __restrict__ overlap_param,
    const double* __restrict__ frac_std, const int* __restrict__ iseed,
    const double* __restrict__ pdf_val, const int ncdf, const int nfsd, const double fsd1, const double inv_fsd_interval,
    double* __restrict__ od_scaling, double* __restrict__ total_cover, double* __restrict__ gws)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    const double* f = cloud_fraction + (long long)c * nlev;
    const double* op = overlap_param + (long long)c * (nlev - 1);
    const double* fsd = frac_std + (long long)c * nlev;
    double* ods = od_scaling + (long long)c * ng * nlev;
    double* w = gws + (long long)c * (7 * nlev + ng + 999);
    double* cum = w; double* pcc = w + nlev; double* overhang = w + 2 * nlev; double* opi = w + 3 * nlev;
    double* rc = w + 4 * nlev; double* ri1 = w + 5 * nlev; double* ri2 = w + 6 * nlev;
    double* rand_top = w + 7 * nlev; double* warm = rand_top + ng;
    // cum_cloud_cover_exp_ran (Fortran level j is index j - 1)
    const double MaxCloudFrac = 1.0 - 2.220446049250313e-16 * 10.0;
    double cp = 1.0 - f[0];
    cum[0] = f[0];
    for (int j = 0; j < nlev - 1; ++j) {
        const double a = op[j];
        pcc[j] = a * ec_max(f[j], f[j + 1]) + (1.0 - a) * (f[j] + f[j + 1] - f[j] * f[j + 1]);
        if (f[j] >= MaxCloudFrac) cp = 0.0;
        else cp = cp * (1.0 - pcc[j]) / (1.0 - f[j]);
        cum[j + 1] = 1.0 - cp;
    }
    double tcc = cum[nlev - 1];
    for (int j = 0; j < nlev - 1; ++j) overhang[j] = cum[j + 1] - cum[j];
    for (long long k = 0; k < (long long)ng * nlev; ++k) ods[k] = 0.0;
    if (tcc < frac_threshold) { total_cover[c] = 0.0; return; }
    total_cover[c] = tcc;
    int jl = 1;
    while (f[jl - 1] <= 0.0) ++jl;
    const int ibegin = jl;
    int iend = jl;
    for (jl = jl + 1; jl <= nlev; ++jl) if (f[jl - 1] > 0.0) iend = jl;
    for (int j = 0; j < nlev - 1; ++j) opi[j] = op[j];
    for (int j = ibegin; j <= iend - 1; ++j)
        if (op[j - 1] > 0.0) opi[j - 1] = glibc_pow(op[j - 1], 1.0 / decorr_scaling);
    McStream s;
    mc_init(&s, iseed[c] + seed_offset, warm);
    mc_uniform(&s, rand_top, ng);
#define F(j) f[(j) - 1]
#define CUM(j) cum[(j) - 1]
#define PCC(j) pcc[(j) - 1]
#define OVH(j) overhang[(j) - 1]
    for (int jg = 0; jg < ng; ++jg) {
        const double trigger = rand_top[jg] * tcc;
        int jlev = ibegin;
        while (trigger > CUM(jlev) && jlev < iend) ++jlev;
        const int itrigger = jlev;
        // generate_column_exp_ran
        int n = 1, iy = 0;
        mc_uniform(&s, rc, iend + 1 - itrigger);
        for (jlev = itrigger + 1; jlev <= iend + 1; ++jlev) {
            bool fill = false;
            if (jlev <= iend) {
                ++iy;
                if (n > 0) {
                    if (rc[iy - 1] * F(jlev - 1) < F(jlev) + F(jlev - 1) - PCC(jlev - 1)) ++n;
                    else fill = true;
                } else {
                    if (rc[iy - 1] * (CUM(jlev - 1) - F(jlev - 1)) < PCC(jlev - 1) - OVH(jlev - 1) - F(jlev - 1)) n = 1;
                }
            } else {
                fill = true;
            }
            if (fill) {
                mc_uniform(&s, ri1, n);
                mc_uniform(&s, ri2, n);
                for (int jc = 2; jc <= n; ++jc)
                    if (ri2[jc - 1] < opi[jlev - n + jc - 2 - 1]) ri1[jc - 1] = ri1[jc - 2];
                for (int k = 0; k < n; ++k) {
                    const int lev = jlev - n + k;   // Fortran level
                    ods[(long long)jg * nlev + lev - 1] =
                        mc_sample(pdf_val, ncdf, nfsd, fsd1, inv_fsd_interval, fsd[lev - 1], ri1[k]);
                }
                n = 0;
            }
        }
    }
#undef F
#undef CUM
#undef PCC
#undef OVH
}

// ---------------------------------------------------------------------------------------------
// Longwave slots (per thread, nlev + 1 each)
#define MTC 0
#define MSUC 1
#define MSDC 2
#define MR 3
#define MT 4
#define MSU 5
#define MSD 6
#define MFDNC 7
#define MFUPC 8
#define MFUP 9
#define MFDN 10
#define MSRC 11
#define MPD 12
#define MPDC 13
#define EC_MCICA_LW_SLOTS 14

extern "C" __global__ void ecrad_mcica_lw_gpoint(
    const int ncol, const int nlev, const int ng, const int nband, const double frac_threshold,
    const int* __restrict__ band_of_g, const double* __restrict__ cloud_fraction,
    const double* __restrict__ od_scaling, const double* __restrict__ total_cover,
    const double* __restrict__ od, const double* __restrict__ od_cloud,
    const double* __restrict__ ssa_cloud, const double* __restrict__ g_cloud,
    const double* __restrict__ planck_hl, const double* __restrict__ emission, const double* __restrict__ albedo,
    double* __restrict__ ws)
{
    const int nthreads = ncol * ng;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nthreads) return;
    const int c = t / ng, g = t - c * ng;
    const int b = band_of_g[g];
    const double D = 1.66;
#define OD(l) od[((long long)c * nlev + (l)) * ng + g]
#define PL(k) planck_hl[((long long)c * (nlev + 1) + (k)) * ng + g]
#define CLD(l) (cloud_fraction[(long long)c * nlev + (l)] >= frac_threshold)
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
        W(MTC, l) = tr; W(MSUC, l) = su; W(MSDC, l) = sd;
    }
    const double em = emission[(long long)c * ng + g], al = albedo[(long long)c * ng + g];
    W(MFDNC, 0) = 0.0;
    for (int l = 0; l < nlev; ++l) W(MFDNC, l + 1) = W(MTC, l) * W(MFDNC, l) + W(MSDC, l);
    W(MFUPC, nlev) = em + al * W(MFDNC, nlev);
    for (int l = nlev - 1; l >= 0; --l) W(MFUPC, l) = W(MTC, l) * W(MFUPC, l + 1) + W(MSUC, l);
    const double tcc = total_cover[c];
    if (tcc >= frac_threshold) {
        int ict = nlev + 1;
        for (int l = 0; l < nlev; ++l) {
            if (CLD(l)) {
                if (ict > l + 1) ict = l + 1;
                const long long ib = ((long long)c * nlev + l) * nband + b;
                const double ocn = od_scaling[((long long)c * ng + g) * nlev + l] * od_cloud[ib];
                const double odt = OD(l) + ocn;
                double ssat = 0.0, gt = 0.0;
                if (odt > 0.0) {
                    const double scat_od = ssa_cloud[ib] * ocn;
                    ssat = scat_od / odt;
                    if (scat_od > 0.0) gt = g_cloud[ib] * ssa_cloud[ib] * ocn / scat_od;
                }
                double R, T, su, sd;
                ec_ref_trans_lw(odt, ssat, gt, PL(l), PL(l + 1), &R, &T, &su, &sd);
                W(MR, l) = R; W(MT, l) = T; W(MSU, l) = su; W(MSD, l) = sd;
            } else {
                W(MR, l) = 0.0; W(MT, l) = W(MTC, l); W(MSU, l) = W(MSUC, l); W(MSD, l) = W(MSDC, l);
            }
        }
        // fast_adding_ica_lw
        for (int k = 0; k < ict; ++k) W(MFDN, k) = W(MFDNC, k);
        W(MFUP, nlev) = al;
        W(MSRC, nlev) = em;
        for (int l = nlev - 1; l >= ict - 1; --l) {
            const double T = W(MT, l);
            if (!CLD(l)) {
                W(MFUP, l) = T * T * W(MFUP, l + 1);
                W(MSRC, l) = W(MSU, l) + T * (W(MSRC, l + 1) + W(MFUP, l + 1) * W(MSD, l));
            } else {
                W(MFDN, l + 1) = 1.0 / (1.0 - W(MFUP, l + 1) * W(MR, l));
                W(MFUP, l) = W(MR, l) + T * T * W(MFUP, l + 1) * W(MFDN, l + 1);
                W(MSRC, l) = W(MSU, l) + T * (W(MSRC, l + 1) + W(MFUP, l + 1) * W(MSD, l)) * W(MFDN, l + 1);
            }
        }
        W(MFUP, ict - 1) = W(MSRC, ict - 1) + W(MFUP, ict - 1) * W(MFDN, ict - 1);
        for (int l = ict - 2; l >= 0; --l) W(MFUP, l) = W(MT, l) * W(MFUP, l + 1) + W(MSU, l);
        for (int l = ict - 1; l < nlev; ++l) {
            if (!CLD(l)) W(MFDN, l + 1) = W(MT, l) * W(MFDN, l) + W(MSD, l);
            else W(MFDN, l + 1) = (W(MT, l) * W(MFDN, l) + W(MR, l) * W(MSRC, l + 1) + W(MSD, l)) * W(MFDN, l + 1);
            W(MFUP, l + 1) = W(MFUP, l + 1) * W(MFDN, l + 1) + W(MSRC, l + 1);
        }
    }
#undef OD
#undef PL
#undef CLD
}

// Sums over g-points per (column, half level); also the surface upwelling sums the derivatives start from.
extern "C" __global__ void ecrad_mcica_lw_reduce(
    const int ncol, const int nlev, const int ng, const double frac_threshold, const double* __restrict__ total_cover,
    const double* __restrict__ ws, double* __restrict__ up, double* __restrict__ dn,
    double* __restrict__ up_clear, double* __restrict__ dn_clear, double* __restrict__ surf_sums)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * (nlev + 1)) return;
    const int c = i / (nlev + 1), k = i - c * (nlev + 1);
    const int nthreads = ncol * ng;
    const double tcc = total_cover[c];
    double suc = 0.0, sdc = 0.0;
    for (int g = 0; g < ng; ++g) { const int t = c * ng + g; suc = suc + W(MFUPC, k); sdc = sdc + W(MFDNC, k); }
    up_clear[i] = suc; dn_clear[i] = sdc;
    if (tcc >= frac_threshold) {
        double su = 0.0, sd = 0.0;
        for (int g = 0; g < ng; ++g) { const int t = c * ng + g; su = su + W(MFUP, k); sd = sd + W(MFDN, k); }
        up[i] = tcc * su + (1.0 - tcc) * suc;
        dn[i] = tcc * sd + (1.0 - tcc) * sdc;
    } else {
        up[i] = suc; dn[i] = sdc;
    }
    if (k == 0) {
        double s = 0.0, sc = 0.0;
        for (int g = 0; g < ng; ++g) { const int t = c * ng + g; sc = sc + W(MFUPC, nlev); }
        if (tcc >= frac_threshold)
            for (int g = 0; g < ng; ++g) { const int t = c * ng + g; s = s + W(MFUP, nlev); }
        surf_sums[2 * c] = s; surf_sums[2 * c + 1] = sc;
    }
}

// calc_lw_derivatives_ica (and modify_lw_derivatives_ica): the running products per g-point.
extern "C" __global__ void ecrad_mcica_lw_deriv_gpoint(
    const int ncol, const int nlev, const int ng, const double frac_threshold, const double* __restrict__ total_cover,
    const double* __restrict__ surf_sums, double* __restrict__ ws)
{
    const int nthreads = ncol * ng;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nthreads) return;
    const int c = t / ng;
    const bool cloudy = total_cover[c] >= frac_threshold;
    double dc = W(MFUPC, nlev) / surf_sums[2 * c + 1];
    for (int l = nlev - 1; l >= 0; --l) { dc = dc * W(MTC, l); W(MPDC, l) = dc; }
    if (cloudy) {
        double d = W(MFUP, nlev) / surf_sums[2 * c];
        for (int l = nlev - 1; l >= 0; --l) { d = d * W(MT, l); W(MPD, l) = d; }
    }
}

extern "C" __global__ void ecrad_mcica_lw_deriv_reduce(
    const int ncol, const int nlev, const int ng, const double frac_threshold, const double* __restrict__ total_cover,
    const double* __restrict__ ws, double* __restrict__ deriv)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * (nlev + 1)) return;
    const int c = i / (nlev + 1), k = i - c * (nlev + 1);
    const int nthreads = ncol * ng;
    if (k == nlev) { deriv[i] = 1.0; return; }
    const double tcc = total_cover[c];
    double sc = 0.0;
    for (int g = 0; g < ng; ++g) { const int t = c * ng + g; sc = sc + W(MPDC, k); }
    if (tcc >= frac_threshold) {
        double s = 0.0;
        for (int g = 0; g < ng; ++g) { const int t = c * ng + g; s = s + W(MPD, k); }
        if (tcc < 1.0 - frac_threshold) {
            const double weight = 1.0 - tcc;
            s = (1.0 - weight) * s + weight * sc;
        }
        deriv[i] = s;
    } else {
        deriv[i] = sc;
    }
}

// ---------------------------------------------------------------------------------------------
// Shortwave slots
#define NRC 0
#define NTC 1
#define NRDC 2
#define NTDFC 3
#define NTDDC 4
#define NR 5
#define NT 6
#define NRD 7
#define NTDF 8
#define NTDD 9
#define NFUPC 10
#define NFDFC 11
#define NFDDC 12
#define NSRCC 13
#define NFUP 14
#define NFDF 15
#define NFDD 16
#define NSRC 17
#define EC_MCICA_SW_SLOTS 18

// adding_ica_sw for one g-point; slot arguments name the layer optics and the outputs.
__device__ __forceinline__ void mc_adding_sw(double* ws, int nlev, int nthreads, int t, double inc, double alb_diff,
                                             double alb_dir, double mu0, int sR, int sT, int sRD, int sTDF, int sTDD,
                                             int sUP, int sDF, int sDD, int sSRC)
{
    W(sDD, 0) = inc;
    for (int l = 0; l < nlev; ++l) W(sDD, l + 1) = W(sDD, l) * W(sTDD, l);
    W(sUP, nlev) = alb_diff;
    W(sSRC, nlev) = alb_dir * W(sDD, nlev) * mu0;
    for (int l = nlev - 1; l >= 0; --l) {
        W(sDF, l + 1) = 1.0 / (1.0 - W(sUP, l + 1) * W(sR, l));
        W(sUP, l) = W(sR, l) + W(sT, l) * W(sT, l) * W(sUP, l + 1) * W(sDF, l + 1);
        W(sSRC, l) = W(sRD, l) * W(sDD, l)
                     + W(sT, l) * (W(sSRC, l + 1) + W(sUP, l + 1) * W(sTDF, l) * W(sDD, l)) * W(sDF, l + 1);
    }
    W(sDF, 0) = 0.0;
    W(sUP, 0) = W(sSRC, 0);
    for (int l = 0; l < nlev; ++l) {
        W(sDF, l + 1) = (W(sT, l) * W(sDF, l) + W(sR, l) * W(sSRC, l + 1) + W(sTDF, l) * W(sDD, l)) * W(sDF, l + 1);
        W(sUP, l + 1) = W(sUP, l + 1) * W(sDF, l + 1) + W(sSRC, l + 1);
        W(sDD, l) = W(sDD, l) * mu0;
    }
    W(sDD, nlev) = W(sDD, nlev) * mu0;
}

extern "C" __global__ void ecrad_mcica_sw_gpoint(
    const int ncol, const int nlev, const int ng, const int nband, const double frac_threshold,
    const int* __restrict__ band_of_g, const double* __restrict__ mu0s, const double* __restrict__ cloud_fraction,
    const double* __restrict__ od_scaling, const double* __restrict__ total_cover,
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
    if (!(mu0 > 0.0)) return;
    const int b = band_of_g[g];
    for (int l = 0; l < nlev; ++l) {
        const long long ix = ((long long)c * nlev + l) * ng + g;
        double a, bb, cc, dd, ee;
        ec_ref_trans_sw(mu0, od[ix], ssa[ix], asym[ix], &a, &bb, &cc, &dd, &ee);
        W(NRC, l) = a; W(NTC, l) = bb; W(NRDC, l) = cc; W(NTDFC, l) = dd; W(NTDDC, l) = ee;
    }
    const long long is = (long long)c * ng + g;
    mc_adding_sw(ws, nlev, nthreads, t, incoming[is], albedo_diffuse[is], albedo_direct[is], mu0,
                 NRC, NTC, NRDC, NTDFC, NTDDC, NFUPC, NFDFC, NFDDC, NSRCC);
    if (total_cover[c] >= frac_threshold) {
        for (int l = 0; l < nlev; ++l) {
            if (cloud_fraction[(long long)c * nlev + l] >= frac_threshold) {
                const long long ix = ((long long)c * nlev + l) * ng + g;
                const long long ib = ((long long)c * nlev + l) * nband + b;
                const double ocn = od_scaling[((long long)c * ng + g) * nlev + l] * od_cloud[ib];
                const double odt = od[ix] + ocn;
                double ssat = 0.0, gt = 0.0;
                if (odt > 0.0) {
                    const double scat_od = ssa[ix] * od[ix] + ssa_cloud[ib] * ocn;
                    ssat = scat_od / odt;
                    if (scat_od > 0.0)
                        gt = (asym[ix] * ssa[ix] * od[ix] + g_cloud[ib] * ssa_cloud[ib] * ocn) / scat_od;
                }
                double a, bb, cc, dd, ee;
                ec_ref_trans_sw(mu0, odt, ssat, gt, &a, &bb, &cc, &dd, &ee);
                W(NR, l) = a; W(NT, l) = bb; W(NRD, l) = cc; W(NTDF, l) = dd; W(NTDD, l) = ee;
            } else {
                W(NR, l) = W(NRC, l); W(NT, l) = W(NTC, l); W(NRD, l) = W(NRDC, l);
                W(NTDF, l) = W(NTDFC, l); W(NTDD, l) = W(NTDDC, l);
            }
        }
        mc_adding_sw(ws, nlev, nthreads, t, incoming[is], albedo_diffuse[is], albedo_direct[is], mu0,
                     NR, NT, NRD, NTDF, NTDD, NFUP, NFDF, NFDD, NSRC);
    }
}

extern "C" __global__ void ecrad_mcica_sw_reduce(
    const int ncol, const int nlev, const int ng, const double frac_threshold, const double* __restrict__ mu0s,
    const double* __restrict__ total_cover, const double* __restrict__ ws,
    double* __restrict__ up, double* __restrict__ dn, double* __restrict__ dn_direct,
    double* __restrict__ up_clear, double* __restrict__ dn_clear, double* __restrict__ dn_direct_clear)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * (nlev + 1)) return;
    const int c = i / (nlev + 1), k = i - c * (nlev + 1);
    const int nthreads = ncol * ng;
    if (!(mu0s[c] > 0.0)) {
        up[i] = 0.0; dn[i] = 0.0; dn_direct[i] = 0.0; up_clear[i] = 0.0; dn_clear[i] = 0.0; dn_direct_clear[i] = 0.0;
        return;
    }
    double su = 0.0, sdf = 0.0, sdr = 0.0;
    for (int g = 0; g < ng; ++g) {
        const int t = c * ng + g;
        su = su + W(NFUPC, k); sdf = sdf + W(NFDFC, k); sdr = sdr + W(NFDDC, k);
    }
    const double uc = su, dc = sdf + sdr, drc = sdr;
    up_clear[i] = uc; dn_clear[i] = dc; dn_direct_clear[i] = drc;
    const double tcc = total_cover[c];
    if (tcc >= frac_threshold) {
        su = 0.0; sdf = 0.0; sdr = 0.0;
        for (int g = 0; g < ng; ++g) {
            const int t = c * ng + g;
            su = su + W(NFUP, k); sdf = sdf + W(NFDF, k); sdr = sdr + W(NFDD, k);
        }
        up[i] = tcc * su + (1.0 - tcc) * uc;
        dn[i] = tcc * (sdf + sdr) + (1.0 - tcc) * dc;
        dn_direct[i] = tcc * sdr + (1.0 - tcc) * drc;
    } else {
        up[i] = uc; dn[i] = dc; dn_direct[i] = drc;
    }
}
