// Obstacle heat exchange (woof's opt-in obstacle_heat_opt = 1, with
// obstacle_opt = 1; not WRF).  One thread per heated cell: a fluid cell
// next to solid obstacle cells, with up to five surfaces in a fixed order
// (x-, x+, y-, y+ facades, then the roof below it).  Each surface carries
// its temperature T_s (K, 0 = no surface); the flux laws are WRF BEP+BEM's
// (phys/module_sf_bep_bem.F, identical in v4.7.1 and v4.8.1):
//   facades  flux_wall (:4108-4199): McAdams hc, capped at rho cp / dt,
//            sfw = hc (theta - theta_s);
//   roofs    flux_flat (:4596-4716), its sensible part: Louis (1979)
//            stability functions, sf = ustar tstar rho cp.
// Both are positive into the surface (BEP's sign).  The coupled theta
// tendency is WRF's mu dtheta/dt / msft with dtheta/dt = -sum(sf A) /
// (cp m), m = mu |dnw| A_h / g the cell's dry mass, so mu cancels:
//   rth_t -= g / (cp |dnw| msft) * ((dz/dx) (sf_x- + sf_x+)
//                                   + (dz/dy) (sf_y- + sf_y+) + sf_roof)
// (times 1 + Rv/Rd qv for the moist theta).  The BEP transcriptions keep
// gfortran's operation order with glibc's powf/logf (gfk_pow/gfk_log from
// the glibc_flt32 prelude); every operation rounds to nearest, no
// contraction, so the default and strict builds give the same words.

#define OBH_VK 0.40f
#define OBH_G_U 9.81f
#define OBH_CP_U 1004.0f

// module_sf_bep_bem.F flux_wall, the wall (not window) sensible flux.
__device__ float obh_flux_wall(float ua, float va, float pt, float da,
                               float ptw, float dt) {
    float vett = gfk_pow(__fadd_rn(__fmul_rn(ua, ua), __fmul_rn(va, va)), .5f);
    float hc;
    if (vett < 4.88f) {
        hc = __fmul_rn(5.678f, __fadd_rn(1.09f, __fmul_rn(0.23f, __fdiv_rn(vett, 0.3048f))));
    } else {
        hc = __fmul_rn(__fmul_rn(5.678f, 0.53f), gfk_pow(__fdiv_rn(vett, 0.3048f), 0.78f));
    }
    float cap = __fdiv_rn(__fmul_rn(da, OBH_CP_U), dt);
    if (hc > cap) hc = cap;
    return __fmul_rn(hc, __fsub_rn(pt, ptw));
}

// module_sf_bep_bem.F flux_flat, its sensible flux sf only.
__device__ float obh_flux_flat(float dz, float z0, float ua, float va,
                               float pt, float ptg, float da) {
    const float b = 9.4f, cm = 7.4f, ch = 5.3f, rr = 0.74f;
    float utot = gfk_pow(__fadd_rn(__fmul_rn(ua, ua), __fmul_rn(va, va)), .5f);
    float zz = __fdiv_rn(dz, 2.f);
    utot = fmaxf(utot, 0.01f);
    float ric = __fdiv_rn(__fmul_rn(__fmul_rn(__fmul_rn(2.f, OBH_G_U), zz), __fsub_rn(pt, ptg)),
                          __fmul_rn(__fadd_rn(pt, ptg), __fmul_rn(utot, utot)));
    float aa = __fdiv_rn(OBH_VK, gfk_log(__fdiv_rn(zz, z0)));
    float fm, fh;
    if (ric > 0.f) {
        float s = __fadd_rn(1.f, __fmul_rn(__fmul_rn(0.5f, b), ric));
        fm = __fdiv_rn(1.f, __fmul_rn(s, s));
        fh = fm;
    } else {
        float c = __fmul_rn(__fmul_rn(__fmul_rn(__fmul_rn(b, cm), aa), aa),
                            gfk_pow(__fdiv_rn(zz, z0), .5f));
        fm = __fsub_rn(1.f, __fdiv_rn(__fmul_rn(b, ric),
                                      __fadd_rn(1.f, __fmul_rn(c, gfk_pow(-ric, .5f)))));
        c = __fdiv_rn(__fmul_rn(c, ch), cm);
        fh = __fsub_rn(1.f, __fdiv_rn(__fmul_rn(b, ric),
                                      __fadd_rn(1.f, __fmul_rn(c, gfk_pow(-ric, .5f)))));
    }
    float aau = __fmul_rn(__fmul_rn(aa, aa), utot);
    float fbuw = -__fmul_rn(__fmul_rn(aau, utot), fm);
    float fbpt = -__fdiv_rn(__fmul_rn(__fmul_rn(aau, __fsub_rn(pt, ptg)), fh), rr);
    float ustar = gfk_pow(-fbuw, .5f);
    float tstar = __fdiv_rn(-fbpt, ustar);
    return __fmul_rn(__fmul_rn(__fmul_rn(ustar, tstar), da), OBH_CP_U);
}

// The two flux laws on device for the Fortran oracle test: one thread per
// sample, kind 0 = flux_wall (dz, z0 unused), 1 = flux_flat (dt unused).
extern "C" __global__ void obstacle_heat_flux_probe(
    int n, const int *kind, const float *dz, const float *z0,
    const float *ua, const float *va, const float *pt, const float *ps,
    const float *da, const float *dt, float *out) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n) return;
    out[t] = kind[t] == 0
        ? obh_flux_wall(ua[t], va[t], pt[t], da[t], ps[t], dt[t])
        : obh_flux_flat(dz[t], z0[t], ua[t], va[t], pt[t], ps[t], da[t]);
}

extern "C" __global__ void obstacle_heat(
    int ncell, int nx, int ny, int thb_3d, int theta_m, float dx, float dy,
    float dt, float z0,
    const int *cell, const float *ts, const float *dzc,
    const float *thb, const float *thp, const float *qv,
    const float *p, const float *alt, const float *u, const float *v,
    const float *dnw, const float *msft, int divides_msft,
    float *rth_t, float *flux_out) {
    int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= ncell) return;
    int idx = cell[n];
    int i = idx % nx, j = (idx / nx) % ny, k = idx / (nx * ny);
    int col = j * nx + i;
    float theta = __fadd_rn(thb_3d ? thb[idx] : thb[k], thp[idx]);
    float moist = 1.0f;
    if (theta_m) {
        moist = __fadd_rn(1.0f, __fmul_rn(RVOVRD, qv[idx]));
        theta = __fdiv_rn(theta, moist);
    }
    float exner = gfk_pow(__fdiv_rn(p[idx], P0), RCP);
    float da = __fdiv_rn(1.0f, alt[idx]);
    int nxu = nx + 1;
    float ua = __fmul_rn(0.5f, __fadd_rn(u[(k * ny + j) * nxu + i], u[(k * ny + j) * nxu + i + 1]));
    float va = __fmul_rn(0.5f, __fadd_rn(v[(k * (ny + 1) + j) * nx + i], v[(k * (ny + 1) + j + 1) * nx + i]));
    float dz = dzc[n];
    float sx = 0.0f, sy = 0.0f, sr = 0.0f;
    for (int f = 0; f < 5; ++f) {
        float t_s = ts[5 * n + f];
        float s = 0.0f;
        if (t_s > 0.0f) {
            float theta_s = __fdiv_rn(t_s, exner);
            s = f < 4 ? obh_flux_wall(ua, va, theta, da, theta_s, dt)
                      : obh_flux_flat(dz, z0, ua, va, theta, theta_s, da);
        }
        if (flux_out) flux_out[5 * n + f] = s;
        if (f < 2) sx = __fadd_rn(sx, s);
        else if (f < 4) sy = __fadd_rn(sy, s);
        else sr = s;
    }
    float area = __fadd_rn(__fadd_rn(__fmul_rn(__fdiv_rn(dz, dx), sx),
                                     __fmul_rn(__fdiv_rn(dz, dy), sy)), sr);
    float scale = __fdiv_rn(G, __fmul_rn(CP, fabsf(dnw[k])));
    if (divides_msft) scale = __fdiv_rn(scale, msft[col]);
    float tend = __fmul_rn(scale, area);
    if (theta_m) tend = __fmul_rn(tend, moist);
    rth_t[idx] = __fsub_rn(rth_t[idx], tend);
}
