// E3SM v3.2.0 MPAS-Ocean: the tidal forcing of a boundary, the tidal
// potential and the topographic wave drag (RKIND 8).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
// components/mpas-ocean/src/
//   shared/mpas_ocn_tidal_forcing.F
//   shared/mpas_ocn_vel_tidal_potential.F
//   shared/mpas_ocn_vel_forcing_topographic_wave_drag.F
//   mode_forward/mpas_ocn_time_integration_{split,si,rk4}.F (the SSH with
//   the tides, the 'direct' boundary's thickness)
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// One correctly rounded binary64 operation per Fortran operation, in its
// order; x**2 is x*x, MAX(a, b) b when b > a. exp is glibc_flt64.cuh's, tanh
// cr_tanh_flt64.cuh's (CORE-MATH, glibc 2.44's own; MIT), cos and sin glibc
// 2.39's behind the opt-in WOOF_GLIBC239_TRIG64, else the correctly rounded
// ones. Layout: a(nVertLevels, nCells+1) is a[iCell*nl + k]; connectivity
// is 1-based.

typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))
#ifdef WOOF_GLIBC239_TRIG64
#define TD_COS(x) g239::g239_cos(x)
#define TD_SIN(x) g239::g239_sin(x)
#else
#define TD_COS(x) uw_cos(x)
#define TD_SIN(x) wcr_sin(x)
#endif
#define TD_PI 3.14159265358979323846
#define TD_LANE(n, i) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return

// ---- the tidal potential ----

// ocn_vel_tidal_potential_init's latitudeFunction(nCells, 3), cells 1..nCells
extern "C" __global__ void ocn_tidal_latitude_e3sm(rk *latFn, const rk *latCell, int n, int stride)
{
    TD_LANE(n, c);
    const rk lat = latCell[c], s = TD_SIN(lat), co = TD_COS(lat);
    latFn[c] = S(M(3.0, M(s, s)), 1.0);
    latFn[stride + c] = TD_SIN(M(2.0, lat));
    latFn[2 * stride + c] = M(co, co);
}

// ocn_compute_tidal_potential_forcing, cells 1..nCellsAll
extern "C" __global__ void ocn_tidal_eta_e3sm(
    rk *eta, const rk *latFn, const rk *lonCell, const rk *amplitude, const rk *frequency, const rk *love,
    const rk *nodalAmplitude, const rk *astronomical, const rk *nodalPhase, const int *type,
    const rk *daysSinceStart, const rk *forcingTimeIncrement, int nConstituents, int n, int stride, rk rampDays)
{
    TD_LANE(n, c);
    const rk t = A(M(daysSinceStart[0], 86400.0), forcingTimeIncrement[0]);
    const rk ramp = g64_tanh::cr_tanh(D(D(M(2.0, t), 86400.0), rampDays));
    rk sum = 0.0;
    for (int j = 0; j < nConstituents; ++j) {
        const rk period = D(M(2.0, TD_PI), frequency[j]);
        const rk nCycles = (rk)(int)D(t, period);
        const rk arg = A(A(M(frequency[j], S(t, M(nCycles, period))), nodalPhase[j]), astronomical[j]);
        const rk scale = M(M(M(M(ramp, amplitude[j]), nodalAmplitude[j]), love[j]), latFn[type[j] * stride + c]);
        sum = A(sum, M(scale, TD_COS(A(arg, M((rk)type[j], lonCell[c])))));
    }
    eta[c] = sum;
}

// ocn_vel_tidal_potential_tend (RK4), edges 1..nEdgesOwned
extern "C" __global__ void ocn_tidal_potential_tend_e3sm(
    rk *tend, const rk *eta, const rk *ssh, const rk *surfacePressure, const int *edgeMask, const int *cellsOnEdge,
    const rk *dcEdge, const int *maxLevelEdgeTop, int n, int nl, rk gravity, rk beta, rk rho0gInv)
{
    TD_LANE(n, e);
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    const rk load = M(beta, A(S(ssh[c2], ssh[c1]), M(rho0gInv, S(surfacePressure[c2], surfacePressure[c1]))));
    const rk grad = M(M(-gravity, D(1.0, dcEdge[e])), A(S(eta[c2], eta[c1]), load));
    for (int k = 0; k < maxLevelEdgeTop[e]; ++k)
        tend[e * nl + k] = S(tend[e * nl + k], M((rk)edgeMask[e * nl + k], grad));
}

// the barotropic mode's SSH less the tide's equilibrium and its scalar
// self-attraction and loading, cells 1..nCellsAll
extern "C" __global__ void ocn_tidal_ssh_e3sm(rk *out, const rk *ssh, const rk *eta, int n, rk beta)
{
    TD_LANE(n, c);
    out[c] = S(S(ssh[c], eta[c]), M(beta, ssh[c]));
}

// the split-implicit step's barotropic forcing with the tide's gradient,
// edges 1..n (woof_e3sm_tidal_ssh = 'once'): g*grad(eta + beta*ssh)
extern "C" __global__ void ocn_tidal_btr_forcing_e3sm(
    rk *out, const rk *forcing, const rk *eta, const rk *ssh, const int *edgeMask, const int *cellsOnEdge,
    const rk *dcEdge, int n, int nl, rk gravity, rk beta)
{
    TD_LANE(n, e);
    out[e] = forcing[e];
    if (edgeMask[e * nl] == 0) return;
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    const rk pull = S(A(eta[c2], M(beta, ssh[c2])), A(eta[c1], M(beta, ssh[c1])));
    out[e] = A(forcing[e], D(M(gravity, pull), dcEdge[e]));
}

// ---- the tidal boundary ----

// ocn_tidal_forcing_build_array, cells 1..nCellsArray(2). model: 1
// 'monochromatic' (p = amp, period, phaseLag, baseline), 2 'linear' (p =
// min, baseline, rate), else 0
extern "C" __global__ void ocn_tidal_build_e3sm(
    rk *tendency, rk *bcValue, const rk *inputMask, const rk *layerThickness, const rk *ssh, const int *minLevelCell,
    const int *maxLevelCell, const rk *daysSinceStart, const rk *p, int n, int nl, int model, int source, rk tau)
{
    TD_LANE(n, c);
    rk height = 0.0;
    if (model == 1) {
        const rk phase = S(M(D(M(2.0, TD_PI), p[1]), daysSinceStart[0]), D(M(TD_PI, p[2]), 180.0));
        height = S(M(p[0], TD_SIN(phase)), p[3]);
    } else if (model == 2) {
        const rk line = A(p[1], M(p[2], daysSinceStart[0]));
        height = line > p[0] ? line : p[0];
    }
    const rk *h = layerThickness + (size_t)c * nl;
    rk total = 0.0;
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k) total = A(total, h[k]);
    for (int k = 0; k < nl; ++k) tendency[c * nl + k] = 0.0;
    if (source)
        for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k)
            tendency[c * nl + k] = M(M(D(inputMask[c], tau), D(h[k], total)), S(height, ssh[c]));
    bcValue[c] = height;
}

// ocn_tidal_forcing_layer_thickness, cells 1..nCellsHalo(1)
extern "C" __global__ void ocn_tidal_thickness_tend_e3sm(rk *tend, const rk *tendency, const int *minLevelCell,
                                                         const int *maxLevelCell, int n, int nl)
{
    TD_LANE(n, c);
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k)
        tend[c * nl + k] = A(tend[c * nl + k], tendency[c * nl + k]);
}

// woof_e3sm_tidal_source_tracers = 'carry': the water of the thickness
// source comes and goes with its layer's tracers
extern "C" __global__ void ocn_tidal_tracer_tend_e3sm(rk *tend, const rk *tendency, const rk *tracers,
                                                      const int *minLevelCell, const int *maxLevelCell, int n, int nl,
                                                      int nt)
{
    TD_LANE(n, c);
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k)
        for (int i = 0; i < nt; ++i) {
            const size_t at = ((size_t)c * nl + k) * nt + i;
            tend[at] = A(tend[at], M(tracers[at], tendency[c * nl + k]));
        }
}

// the subcycle's SSH at a 'direct' boundary, cells 1..nCellsAll. E3SM sets
// it once a level: the same word each time, unless out is ssh itself (inPlace:
// the tidal potential on as well) and the mask a fraction. The caller says
// so: on Metal one array can be bound at two addresses
extern "C" __global__ void ocn_tidal_direct_ssh_e3sm(rk *out, const rk *ssh, const rk *inputMask, const rk *bcValue,
                                                     const int *minLevelCell, const int *maxLevelCell, int n,
                                                     int inPlace)
{
    TD_LANE(n, c);
    const int levels = maxLevelCell[c] - minLevelCell[c] + 1, times = inPlace || levels < 1 ? levels : 1;
    if (times < 1) return;
    rk level = ssh[c];
    for (int i = 0; i < times; ++i) level = A(level, M(inputMask[c], S(bcValue[c], level)));
    out[c] = level;
}

// the 'direct' boundary's thickness at the end of the step, cells 1..n
extern "C" __global__ void ocn_tidal_direct_thickness_e3sm(
    rk *layerThickness, const rk *restingThickness, const rk *inputMask, const rk *bcValue, const rk *bottomDepth,
    const int *minLevelCell, const int *maxLevelCell, int n, int nl)
{
    TD_LANE(n, c);
    if (inputMask[c] != 1.0) return;
    const rk *rest = restingThickness + (size_t)c * nl;
    rk total = 0.0;
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k) total = A(total, rest[k]);
    for (int k = minLevelCell[c] - 1; k < maxLevelCell[c]; ++k)
        layerThickness[c * nl + k] = M(M(inputMask[c], A(bcValue[c], bottomDepth[c])), D(rest[k], total));
}

// ---- the topographic wave drag ----

// ocn_vel_forcing_topographic_wave_drag_init, edges 1..nEdgesAll. scheme: 0
// 'JSL', 1 'ZAE', 2 'LGF'. column: the whole column's thickness where E3SM
// takes the top level's (woof_e3sm_wave_drag_depth = 'column')
extern "C" __global__ void ocn_wave_drag_init_e3sm(
    rk *drag, rk *normalCoeff, rk *tangentialCoeff, const rk *layerThickEdgeMean, const rk *bathyStddev,
    const rk *buoyancyN1B, const rk *buoyancyN1V, const rk *bedSlope, const rk *lonGrad, const rk *latGrad,
    const rk *angleEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int n, int nl, int scheme,
    int column, rk coeff, rk cutoffDepth, rk cutoffWidth)
{
    TD_LANE(n, e);
    const int kmax = maxLevelEdgeTop[e];
    drag[e] = 0.0;
    if (kmax <= 0) return;
    const rk omegaM2 = 1.405189e-4;
    const rk *h = layerThickEdgeMean + (size_t)e * nl;
    rk depth = h[0];
    if (column) {
        depth = 0.0;
        for (int k = minLevelEdgeBot[e] - 1; k < kmax; ++k) depth = A(depth, h[k]);
    }
    rk r;
    if (scheme == 0) {
        const rk kappa = D(TD_PI, 10000.0);
        r = D(M(M(M(coeff, kappa), M(bathyStddev[e], bathyStddev[e])), buoyancyN1B[e]), h[kmax - 1]);
    } else if (scheme == 1) {
        const rk N0 = 5.24e-3, L = 1300.0, gam = 50.0;
        const rk decay = glibc_exp(D(-depth, L));
        const rk Nb = M(N0, decay), Nbar = D(M(M(N0, L), S(1.0, decay)), depth);
        r = D(M(M(M(M(coeff, gam), M(bedSlope[e], bedSlope[e])), Nbar), Nb),
              M(M(8.0, omegaM2), M(TD_PI, TD_PI)));
    } else {
        const rk w2 = M(omegaM2, omegaM2);
        r = D(M(coeff, __dsqrt_rn(M(S(M(buoyancyN1B[e], buoyancyN1B[e]), w2),
                                    S(M(buoyancyN1V[e], buoyancyN1V[e]), w2)))),
              M(M(4.0, TD_PI), omegaM2));
        const rk s = TD_SIN(angleEdge[e]), c = TD_COS(angleEdge[e]), lon = lonGrad[e], lat = latGrad[e];
        normalCoeff[e] = S(A(M(M(lon, lon), M(c, c)), M(M(lat, lat), M(s, s))),
                           M(M(M(M(2.0, lat), lon), s), c));
        tangentialCoeff[e] = A(M(M(s, c), S(M(lon, lon), M(lat, lat))),
                               M(M(lat, lon), S(M(c, c), M(s, s))));
    }
    const rk off = D(A(g64_tanh::cr_tanh(D(S(depth, cutoffDepth), cutoffWidth)), 1.0), 2.0);
    drag[e] = M(off, r);
}

// ocn_vel_forcing_topographic_wave_drag_tend, edges 1..nEdgesOwned
extern "C" __global__ void ocn_wave_drag_tend_e3sm(
    rk *tend, rk *work, const rk *drag, const rk *normalVelocity, const rk *tangentialVelocity,
    const rk *normalCoeff, const rk *tangentialCoeff, const int *maxLevelEdgeTop, int n, int nl, int tensor)
{
    TD_LANE(n, e);
    if (maxLevelEdgeTop[e] <= 0) return;
    const size_t at = (size_t)e * nl + maxLevelEdgeTop[e] - 1;
    rk u = normalVelocity[at];
    if (tensor) u = A(M(u, normalCoeff[e]), M(tangentialVelocity[at], tangentialCoeff[e]));
    work[e] = M(drag[e], u);
    tend[at] = S(tend[at], work[e]);
}
