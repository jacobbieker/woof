// E3SM v3.2.0 MPAS-Ocean: what its RK4 step does that v8.4.2's does not (the
// rest runs on woof/hex/mpas_ocean/rk4_v842.cu).
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/mode_forward/mpas_ocn_time_integration_rk4.F
//     (ocn_time_integrator_rk4_diagnostic_update,
//      ocn_time_integrator_rk4_accumulate_update)
//   components/mpas-ocean/src/shared/mpas_ocn_diagnostics.F
//     (ocn_filter_btr_mode_tend_vel)
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// Appended to split_step.cu (its rk type, A/S/M/D, E3_LANE): the same
// conventions.

// edges 1..nEdges, every level: out = edgeMask*(u + w*tend), then times
// 1 - wettingVelocityFactor (the substep state, u the old velocity; the
// accumulated update, u the new one, out == u)
extern "C" __global__ void ocn_rk4_edges_e3sm(
    rk *out, const rk *u, const rk *tend, const int *edgeMask, const rk *wettingVelocityFactor, int nEdges, int nl,
    rk w)
{
    E3_LANE(nEdges, nl, e, k);
    const int j = e * nl + k;
    out[j] = M(M((rk)edgeMask[j], A(u[j], M(w, tend[j]))), S(1.0, wettingVelocityFactor[j]));
}

// ocn_filter_btr_mode_tend_vel, edges 1..nEdges: the thickness-weighted
// vertical mean of the velocity tendency removed. E3SM starts both sums at
// level maxLevelEdgeBot and goes on from the second level, so the top level is
// left out and (where the bottom is flat) the bottom one counted twice; fromTop
// (woof_e3sm_filter_btr_tend 'column') starts them at the top level.
extern "C" __global__ void ocn_rk4_filter_btr_tend_e3sm(
    rk *uTend, const rk *hEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop, const int *maxLevelEdgeBot,
    int nEdges, int nl, int fromTop)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    const int lo = minLevelEdgeBot[e], top = maxLevelEdgeTop[e];
    if (top < lo) return;  // no level is written
    rk *t = uTend + e * nl;
    const rk *h = hEdge + e * nl;
    const int first = fromTop ? lo : maxLevelEdgeBot[e];
    rk flux = M(h[first - 1], t[first - 1]);
    rk thick = h[first - 1];
    for (int k = lo + 1; k <= top; ++k) {
        flux = A(flux, M(h[k - 1], t[k - 1]));
        thick = A(thick, h[k - 1]);
    }
    const rk mean = D(flux, thick);
    for (int k = lo; k <= top; ++k) t[k - 1] = S(t[k - 1], mean);
}
