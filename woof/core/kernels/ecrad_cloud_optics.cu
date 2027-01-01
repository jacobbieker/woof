// SPDX-License-Identifier: Apache-2.0
// ecRad's cloud optics for the IFS configuration in binary64: a transcription of ecRad 1.8.0
// (C) Copyright 2014- ECMWF, Apache License 2.0 (licenses/LICENSE-ecRad-Apache-2.0.txt,
// licenses/NOTICE-ECMWF-ecRad.txt): radiation_cloud (crop_cloud_fraction), radiation_cloud_optics
// (cloud_optics, the per-band path of use_general_cloud_optics = false), radiation_liquid_optics_socrates,
// radiation_ice_optics_fu (calc_ice_optics_fu_sw/_lw: "Fu-IFS") and radiation_delta_eddington.h
// (delta_eddington_scat_od); longwave cloud scattering on, no delta scaling with gases, not homogeneous.
// One thread per (column, level).  Every expression keeps the Fortran's operation order (--fmad=false).
// Layouts (C order): per-level inputs [col][lev]; pressure_hl [col][lev+1]; outputs [col][lev][band];
// coefficient tables [band][coeff] as the .nc files hold them (ecRad reads them transposed: coeff(jb, k)).

__device__ __forceinline__ double eco_max(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double eco_min(double a, double b) { return a < b ? a : b; }

// radiation_liquid_optics_socrates: MinEffectiveRadius = 1.2e-6 and MaxEffectiveRadius = 50.0e-6 are
// default-kind (binary32) literals in ecRad, so their binary64 values are the binary32 roundings.
#define ECO_LIQ_MIN_RE ((double)1.2e-6f)
#define ECO_LIQ_MAX_RE ((double)50.0e-6f)

__device__ __forceinline__ void eco_liq_socrates(int nb, const double* coeff, double lwp, double re_in,
                                                 double* od, double* scat_od, double* g)
{
    const double re = eco_max(ECO_LIQ_MIN_RE, eco_min(re_in, ECO_LIQ_MAX_RE));
    for (int jb = 0; jb < nb; ++jb) {
        const double* c = coeff + jb * 16;
        od[jb] = lwp * (c[0] + re * (c[1] + re * c[2])) / (1.0 + re * (c[3] + re * (c[4] + re * c[5])));
        scat_od[jb] = od[jb] * (1.0 - (c[6] + re * (c[7] + re * c[8])) / (1.0 + re * (c[9] + re * c[10])));
        g[jb] = (c[11] + re * (c[12] + re * c[13])) / (1.0 + re * (c[14] + re * c[15]));
    }
}

#define ECO_MAX_ASYM (1.0 - 10.0 * 2.220446049250313e-16)
#define ECO_ICE_MAX_RE 100.0e-6

__device__ __forceinline__ void eco_ice_fu_sw(int nb, const double* coeff, double ice_wp, double re,
                                              double* od, double* scat_od, double* g)
{
    const double de_um = eco_min(re, ECO_ICE_MAX_RE) * (1.0e6 / 0.64952);
    const double inv_de_um = 1.0 / de_um;
    const double iwp_gm_2 = ice_wp * 1000.0;
    for (int jb = 0; jb < nb; ++jb) {
        const double* c = coeff + jb * 10;
        od[jb] = iwp_gm_2 * (c[0] + c[1] * inv_de_um);
        scat_od[jb] = od[jb] * (1.0 - (c[2] + de_um * (c[3] + de_um * (c[4] + de_um * c[5]))));
        g[jb] = eco_min(c[6] + de_um * (c[7] + de_um * (c[8] + de_um * c[9])), ECO_MAX_ASYM);
    }
}

__device__ __forceinline__ void eco_ice_fu_lw(int nb, const double* coeff, double ice_wp, double re,
                                              double* od, double* scat_od, double* g)
{
    const double de_um = eco_min(re, ECO_ICE_MAX_RE) * (1.0e6 / 0.64952);
    const double inv_de_um = 1.0 / de_um;
    const double iwp_gm_2 = ice_wp * 1000.0;
    for (int jb = 0; jb < nb; ++jb) {
        const double* c = coeff + jb * 11;
        od[jb] = iwp_gm_2 * (c[0] + inv_de_um * (c[1] + inv_de_um * c[2]));
        scat_od[jb] = od[jb] - iwp_gm_2 * inv_de_um * (c[3] + de_um * (c[4] + de_um * (c[5] + de_um * c[6])));
        g[jb] = eco_min(c[7] + de_um * (c[8] + de_um * (c[9] + de_um * c[10])), ECO_MAX_ASYM);
    }
}

__device__ __forceinline__ void eco_delta_eddington_scat_od(int nb, double* od, double* scat_od, double* g)
{
    for (int jb = 0; jb < nb; ++jb) {
        const double f = g[jb] * g[jb];
        od[jb] = od[jb] - scat_od[jb] * f;
        scat_od[jb] = scat_od[jb] * (1.0 - f);
        g[jb] = g[jb] / (1.0 + g[jb]);
    }
}

#define ECO_NB_LW 16
#define ECO_NB_SW 14

// crop_cloud_fraction then cloud_optics for one (column, level).  cloud_fraction_out is the cropped
// fraction the solvers read.
extern "C" __global__ void ecrad_cloud_optics(
    const int ncol, const int nlev, const double frac_threshold, const double mixing_ratio_threshold,
    const double* __restrict__ pressure_hl, const double* __restrict__ cloud_fraction,
    const double* __restrict__ q_liq, const double* __restrict__ q_ice,
    const double* __restrict__ re_liq, const double* __restrict__ re_ice,
    const double* __restrict__ liq_lw, const double* __restrict__ liq_sw,
    const double* __restrict__ ice_lw, const double* __restrict__ ice_sw,
    double* __restrict__ cloud_fraction_out,
    double* __restrict__ od_lw, double* __restrict__ ssa_lw, double* __restrict__ g_lw,
    double* __restrict__ od_sw, double* __restrict__ ssa_sw, double* __restrict__ g_sw)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol * nlev) return;
    const int c = i / nlev, l = i - c * nlev;
    const double ql = q_liq[i], qi = q_ice[i];
    // crop_cloud_fraction (two hydrometeor types: liquid then ice)
    double cf = cloud_fraction[i];
    const double sum_mixing_ratio = 0.0 + ql + qi;
    if (cf < frac_threshold || sum_mixing_ratio < mixing_ratio_threshold) cf = 0.0;
    cloud_fraction_out[i] = cf;
    double* olw = od_lw + (long long)i * ECO_NB_LW;
    double* slw = ssa_lw + (long long)i * ECO_NB_LW;
    double* glw = g_lw + (long long)i * ECO_NB_LW;
    double* osw = od_sw + (long long)i * ECO_NB_SW;
    double* ssw = ssa_sw + (long long)i * ECO_NB_SW;
    double* gsw = g_sw + (long long)i * ECO_NB_SW;
    for (int jb = 0; jb < ECO_NB_LW; ++jb) { olw[jb] = 0.0; slw[jb] = 0.0; glw[jb] = 0.0; }
    for (int jb = 0; jb < ECO_NB_SW; ++jb) { osw[jb] = 0.0; ssw[jb] = 0.0; gsw[jb] = 0.0; }
    if (!(cf > 0.0)) return;
    const double g0 = 9.80665;   // AccelDueToGravity
    const double dp = pressure_hl[(long long)c * (nlev + 1) + l + 1] - pressure_hl[(long long)c * (nlev + 1) + l];
    const double factor = dp / (g0 * cf);
    const double lwp = factor * ql;
    const double iwp = factor * qi;
    double od_lw_liq[ECO_NB_LW], sc_lw_liq[ECO_NB_LW], g_lw_liq[ECO_NB_LW];
    double od_sw_liq[ECO_NB_SW], sc_sw_liq[ECO_NB_SW], g_sw_liq[ECO_NB_SW];
    double od_lw_ice[ECO_NB_LW], sc_lw_ice[ECO_NB_LW], g_lw_ice[ECO_NB_LW];
    double od_sw_ice[ECO_NB_SW], sc_sw_ice[ECO_NB_SW], g_sw_ice[ECO_NB_SW];
    if (lwp > 0.0) {
        eco_liq_socrates(ECO_NB_LW, liq_lw, lwp, re_liq[i], od_lw_liq, sc_lw_liq, g_lw_liq);
        eco_liq_socrates(ECO_NB_SW, liq_sw, lwp, re_liq[i], od_sw_liq, sc_sw_liq, g_sw_liq);
        eco_delta_eddington_scat_od(ECO_NB_SW, od_sw_liq, sc_sw_liq, g_sw_liq);
    } else {
        for (int jb = 0; jb < ECO_NB_LW; ++jb) { od_lw_liq[jb] = 0.0; sc_lw_liq[jb] = 0.0; g_lw_liq[jb] = 0.0; }
        for (int jb = 0; jb < ECO_NB_SW; ++jb) { od_sw_liq[jb] = 0.0; sc_sw_liq[jb] = 0.0; g_sw_liq[jb] = 0.0; }
    }
    if (iwp > 0.0) {
        eco_ice_fu_lw(ECO_NB_LW, ice_lw, iwp, re_ice[i], od_lw_ice, sc_lw_ice, g_lw_ice);
        eco_ice_fu_sw(ECO_NB_SW, ice_sw, iwp, re_ice[i], od_sw_ice, sc_sw_ice, g_sw_ice);
        eco_delta_eddington_scat_od(ECO_NB_SW, od_sw_ice, sc_sw_ice, g_sw_ice);
        eco_delta_eddington_scat_od(ECO_NB_LW, od_lw_ice, sc_lw_ice, g_lw_ice);
    } else {
        for (int jb = 0; jb < ECO_NB_LW; ++jb) { od_lw_ice[jb] = 0.0; sc_lw_ice[jb] = 0.0; g_lw_ice[jb] = 0.0; }
        for (int jb = 0; jb < ECO_NB_SW; ++jb) { od_sw_ice[jb] = 0.0; sc_sw_ice[jb] = 0.0; g_sw_ice[jb] = 0.0; }
    }
    for (int jb = 0; jb < ECO_NB_LW; ++jb) {
        olw[jb] = od_lw_liq[jb] + od_lw_ice[jb];
        if (sc_lw_liq[jb] + sc_lw_ice[jb] > 0.0)
            glw[jb] = (g_lw_liq[jb] * sc_lw_liq[jb] + g_lw_ice[jb] * sc_lw_ice[jb]) / (sc_lw_liq[jb] + sc_lw_ice[jb]);
        else
            glw[jb] = 0.0;
        slw[jb] = (sc_lw_liq[jb] + sc_lw_ice[jb]) / (od_lw_liq[jb] + od_lw_ice[jb]);
    }
    for (int jb = 0; jb < ECO_NB_SW; ++jb) {
        osw[jb] = od_sw_liq[jb] + od_sw_ice[jb];
        gsw[jb] = (g_sw_liq[jb] * sc_sw_liq[jb] + g_sw_ice[jb] * sc_sw_ice[jb]) / (sc_sw_liq[jb] + sc_sw_ice[jb]);
        ssw[jb] = (sc_sw_liq[jb] + sc_sw_ice[jb]) / (od_sw_liq[jb] + od_sw_ice[jb]);
    }
}
