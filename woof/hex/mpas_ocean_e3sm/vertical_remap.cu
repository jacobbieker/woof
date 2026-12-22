// E3SM v3.2.0 MPAS-Ocean: the grids of the vertical Lagrangian remap.
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/shared/mpas_ocn_vertical_regrid.F
//     (ocn_vert_regrid: the z-star target thickness)
//   components/mpas-ocean/src/shared/mpas_ocn_vertical_remap.F
//     (ocn_remap_vert_state: the interface depths of cells and edges)
//   components/mpas-ocean/src/shared/mpas_ocn_diagnostics.F
//     (ocn_diagnostic_solve_vertVel_remap)
// The column remap itself is not here: E3SM calls an external library whose
// licence keeps it out of this repository (vertical_remap.py).
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// Appended to split_step.cu's module (its rk, A, S, M, D and e3_thread).
// Interfaces are (nl+1) per element; depths grow downwards, as E3SM has them.

// ocn_vert_regrid and the cells' interface depths before (hNow) and after
// (hNew) the remap; thickness then holds the target (0 outside the column),
// the missing cell's row included
extern "C" __global__ void ocn_remap_cells_e3sm(
    rk *thickness, rk *hNow, rk *hNew, const rk *restingThickness, const rk *bottomDepth, const int *minLevelCell,
    const int *maxLevelCell, int nCells, int nl)
{
    const int c = e3_thread();
    if (c > nCells) return;
    rk *h = thickness + c * nl;
    if (c == nCells) {
        for (int k = 0; k < nl; ++k) h[k] = 0.0;
        return;
    }
    rk *now = hNow + c * (nl + 1), *neu = hNew + c * (nl + 1);
    const int kmin = minLevelCell[c], kmax = maxLevelCell[c];
    const rk depth = bottomDepth[c];
    for (int k = 0; k <= nl; ++k) now[k] = neu[k] = depth;
    rk total = 0.0;
    for (int k = kmax; k >= kmin; --k) {
        total = A(total, h[k - 1]);
        now[k - 1] = S(now[k], h[k - 1]);
    }
    for (int k = 1; k <= nl; ++k)
        h[k - 1] = k >= kmin && k <= kmax ? D(M(restingThickness[c * nl + k - 1], total), depth) : 0.0;
    neu[kmin - 1] = now[kmin - 1];
    for (int k = kmax; k > kmin; --k) neu[k - 1] = S(neu[k], h[k - 1]);
}

// the edges' interface depths: the mean edge thickness before the remap and
// the target's own mean, up from the depth below the edge's last level in one
// of its cells
extern "C" __global__ void ocn_remap_edges_e3sm(
    rk *eNow, rk *eNew, const rk *hNow, const rk *hNew, const rk *thicknessNew, const rk *layerThickEdgeMean,
    const int *cellsOnEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop, const int *maxLevelCell,
    int nEdges, int nCells, int nl)
{
    const int e = e3_thread();
    if (e >= nEdges) return;
    rk *now = eNow + e * (nl + 1), *neu = eNew + e * (nl + 1);
    const int c1 = cellsOnEdge[e * 2] - 1, c2 = cellsOnEdge[e * 2 + 1] - 1;
    const int kTop = minLevelEdgeBot[e], kBot = maxLevelEdgeTop[e];
    int c = -1;
    if (c1 < nCells && maxLevelCell[c1] > 0) c = c1;
    else if (c2 < nCells && maxLevelCell[c2] > 0) c = c2;
    for (int k = 0; k <= nl; ++k) {
        now[k] = c < 0 ? 0.0 : hNow[c * (nl + 1) + kBot];
        neu[k] = c < 0 ? 0.0 : hNew[c * (nl + 1) + kBot];
    }
    if (c < 0) return;
    for (int k = kBot; k >= kTop; --k) {
        const rk mean = M(0.5, A(thicknessNew[c1 * nl + k - 1], thicknessNew[c2 * nl + k - 1]));
        now[k - 1] = S(now[k], layerThickEdgeMean[e * nl + k - 1]);
        neu[k - 1] = S(neu[k], mean);
    }
}

// ocn_diagnostic_solve_vertVel_remap: the Eulerian vertical velocity from the
// interfaces' move, on every cell
extern "C" __global__ void ocn_remap_vertical_velocity_e3sm(
    rk *vertVelocityTop, const rk *layerThickness, const rk *layerThicknessLag, const rk *bottomDepth,
    const int *minLevelCell, const int *maxLevelCell, int nCells, int nl, rk dt)
{
    const int c = e3_thread();
    if (c >= nCells) return;
    rk *w = vertVelocityTop + c * (nl + 1);
    for (int k = 0; k <= nl; ++k) w[k] = 0.0;
    rk height = M(-1.0, bottomDepth[c]), lag = height;
    for (int k = maxLevelCell[c]; k >= minLevelCell[c]; --k) {
        lag = A(lag, layerThicknessLag[c * nl + k - 1]);
        height = A(height, layerThickness[c * nl + k - 1]);
        w[k - 1] = D(S(lag, height), dt);
    }
}
