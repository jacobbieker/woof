// E3SM v3.2.0 MPAS-Ocean: ocn_diagnostic_solve.
//
// A modified derivative of E3SM v3.2.0 (E3SM-Project/E3SM,
// 648b167b7f95267a159a9fdee25faf604c2bfc4f), transcribed from
//   components/mpas-ocean/src/shared/mpas_ocn_diagnostics.F
//     (ocn_diagnostic_solve and the ocn_diagnostic_solve_* routines it
//      calls, ocn_relativeVorticity_circulation)
//   components/mpas-ocean/src/shared/mpas_ocn_equation_of_state_linear.F
//   components/mpas-ocean/src/shared/mpas_ocn_equation_of_state_wright.F
// E3SM: Copyright 2024, UChicago Argonne, LLC, BSD-3-Clause, the terms in
// licenses/LICENSE-E3SM-BSD-3-Clause.txt; MPAS-Ocean:
// Copyright (c) 2013-2019, Los Alamos National Security, LLC (LANS) and the
// University Corporation for Atmospheric Research (UCAR); BSD-3-Clause, the
// terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt. This is not the version
// available from LANS and UCAR.
//
// E3SM's ocean is double precision (RKIND 8). Every operation is an
// explicit round-to-nearest intrinsic in the Fortran's evaluation order
// (gfortran -O0 -ffp-contract=off); x**2 is x*x, MAX(a, b) is b when b > a,
// else a (gfortran -O0), and an integer mask times a
// real is the mask converted, then multiplied. E3SM bounds its loops by each
// element's minimum and maximum level (ocn_mesh's minLevel*/maxLevel*), where
// v8.4.2 starts at the top.
//
// Layout: a(nVertLevels, nCells+1) is a[iCell*nVertLevels + k] (nl+1 levels
// for the nVertLevelsP1 fields); a(n, nCells+1) of connectivity is
// a[iCell*n + i]; activeTracers(nTracers, nVertLevels, nCells+1) is
// t[(iCell*nVertLevels + k)*nTracers + i]. Connectivity and the level
// indices are 1-based, as in the Fortran.

typedef double rk;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))

__device__ __forceinline__ int e3d_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

// ocn_diagnostic_solve_z_coordinates: one thread per cell, nCellsAll cells
extern "C" __global__ void ocn_diag_z_coordinates_e3sm(
    rk *zMid, rk *zTop, rk *ssh, const rk *layerThickness, const rk *bottomDepth, const int *minLevelCell,
    const int *maxLevelCell, int nCells, int nl)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    const int kmax = maxLevelCell[iCell], kmin = minLevelCell[iCell];
    if (kmax < 1) return;
    const rk *h = layerThickness + iCell * nl;
    rk *zm = zMid + iCell * nl, *zt = zTop + iCell * nl;
    const rk mid = A(-bottomDepth[iCell], M(0.5, h[kmax - 1]));
    const rk top = A(-bottomDepth[iCell], h[kmax - 1]);
    for (int k = kmax; k <= nl; ++k) {
        zm[k - 1] = mid;
        zt[k - 1] = top;
    }
    for (int k = kmax - 1; k >= kmin; --k) {
        zm[k - 1] = A(zm[k], M(0.5, A(h[k], h[k - 1])));
        zt[k - 1] = A(zt[k], h[k - 1]);
    }
    ssh[iCell] = zt[kmin - 1];
}

// ocn_diagnostic_solve_layerThicknessEdge: one thread per edge, nEdgesAll
// edges. fluxChoice: 1 centered, 2 constant, 3 upwind; dragChoice: 1
// centered, 2 harmonic-mean
extern "C" __global__ void ocn_diag_layer_thick_edge_e3sm(
    rk *edgeMean, rk *edgeFlux, rk *edgeDrag, const rk *layerThickness, const rk *restingThickness,
    const rk *normalVelocity, const int *cellsOnEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop,
    int nEdges, int nl, int fluxChoice, int dragChoice)
{
    const int iEdge = e3d_thread();
    if (iEdge >= nEdges) return;
    const int kmin = minLevelEdgeBot[iEdge], kmax = maxLevelEdgeTop[iEdge];
    const int cell1 = cellsOnEdge[2 * iEdge] - 1, cell2 = cellsOnEdge[2 * iEdge + 1] - 1;
    const int e = iEdge * nl;
    for (int k = 1; k <= nl; ++k) edgeMean[e + k - 1] = -1.0e34;
    for (int k = kmin; k <= kmax; ++k)
        edgeMean[e + k - 1] = M(0.5, A(layerThickness[cell1 * nl + k - 1], layerThickness[cell2 * nl + k - 1]));
    if (fluxChoice == 1) {
        for (int k = 1; k <= nl; ++k) edgeFlux[e + k - 1] = edgeMean[e + k - 1];
    } else {
        for (int k = 1; k <= nl; ++k) edgeFlux[e + k - 1] = -1.0e34;
        for (int k = kmin; k <= kmax; ++k) {
            const rk h1 = layerThickness[cell1 * nl + k - 1], h2 = layerThickness[cell2 * nl + k - 1];
            rk value;
            if (fluxChoice == 2) {
                value = M(0.5, A(restingThickness[cell1 * nl + k - 1], restingThickness[cell2 * nl + k - 1]));
            } else {
                const rk u = normalVelocity[e + k - 1];
                value = u > 0.0 ? h1 : (u < 0.0 ? h2 : (h2 > h1 ? h2 : h1));
            }
            edgeFlux[e + k - 1] = value;
        }
    }
    if (dragChoice == 1) {
        for (int k = 1; k <= nl; ++k) edgeDrag[e + k - 1] = edgeMean[e + k - 1];
    } else {
        for (int k = 1; k <= nl; ++k) edgeDrag[e + k - 1] = -1.0e34;
        for (int k = kmin; k <= kmax; ++k) {
            const rk h1 = layerThickness[cell1 * nl + k - 1], h2 = layerThickness[cell2 * nl + k - 1];
            const rk sum = A(h1, h2);
            edgeDrag[e + k - 1] = D(M(M(2.0, h1), h2), 1e-9 > sum ? 1e-9 : sum);
        }
    }
}

// ocn_relativeVorticity_circulation: one thread per (vertex, level),
// nVerticesAll vertices; the sum, then the wall-slip factor, then 1/area
extern "C" __global__ void ocn_diag_vorticity_circulation_e3sm(
    rk *relativeVorticity, rk *circulation, const rk *normalVelocity, const rk *dcEdge, const rk *areaTriangle,
    const int *edgesOnVertex, const int *edgeSignOnVertex, const int *boundaryVertex,
    const int *minLevelVertexTop, const int *maxLevelVertexBot, int nVertices, int nl, int vertexDegree,
    rk wallSlipFactor)
{
    const int t = e3d_thread();
    if (t >= nVertices * nl) return;
    const int iVertex = t / nl, k = t % nl + 1;
    rk circ = 0.0, vort = 0.0;
    if (k >= minLevelVertexTop[iVertex] && k <= maxLevelVertexBot[iVertex]) {
        const rk invAreaTri1 = D(1.0, areaTriangle[iVertex]);
        for (int i = 0; i < vertexDegree; ++i) {
            const int iEdge = edgesOnVertex[iVertex * vertexDegree + i] - 1;
            const rk sign = (rk)edgeSignOnVertex[iVertex * vertexDegree + i];
            circ = A(circ, M(M(sign, dcEdge[iEdge]), normalVelocity[iEdge * nl + k - 1]));
        }
        circ = M(circ, S(1.0, M(wallSlipFactor, (rk)boundaryVertex[t])));
        vort = M(circ, invAreaTri1);
    }
    circulation[t] = circ;
    relativeVorticity[t] = vort;
}

// a kite-weighted vertex-to-cell sum, one thread per (cell, level): 0 on
// every level, then the sum over minLevelCell..maxLevelCell
// (relativeVorticityCell, normalizedRelativeVorticityCell)
extern "C" __global__ void ocn_diag_vertex_to_cell_e3sm(
    rk *out, const rk *vertexField, const rk *kiteAreasOnVertex, const rk *areaCell, const int *nEdgesOnCell,
    const int *kiteIndexOnCell, const int *verticesOnCell, const int *minLevelCell, const int *maxLevelCell,
    int nCells, int nl, int maxEdges, int vertexDegree)
{
    const int t = e3d_thread();
    if (t >= nCells * nl) return;
    const int iCell = t / nl, k = t % nl + 1;
    rk sum = 0.0;
    if (k >= minLevelCell[iCell] && k <= maxLevelCell[iCell]) {
        const rk invAreaCell1 = D(1.0, areaCell[iCell]);
        for (int i = 0; i < nEdgesOnCell[iCell]; ++i) {
            const int j = kiteIndexOnCell[iCell * maxEdges + i] - 1;
            const int iVertex = verticesOnCell[iCell * maxEdges + i] - 1;
            sum = A(sum, M(M(kiteAreasOnVertex[iVertex * vertexDegree + j], vertexField[iVertex * nl + k - 1]),
                           invAreaCell1));
        }
    }
    out[t] = sum;
}

// ocn_diagnostic_solve_vortVel's divergence loop: one thread per cell,
// nCellsHalo(2) cells. divergence, kinetic energy and the two thickness
// divergences over minLevelCell..maxLevelCell, then the upward sums from
// maxLevelCell+1 (0) to the top
extern "C" __global__ void ocn_diag_divergence_vertical_e3sm(
    rk *divergence, rk *kineticEnergyCell, rk *vertVelocityTop, rk *vertTransportVelocityTop,
    const rk *normalVelocity, const rk *normalTransportVelocity, const rk *layerThickEdgeFlux, const rk *dcEdge,
    const rk *dvEdge, const rk *areaCell, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *edgeSignOnCell, const int *minLevelCell, const int *maxLevelCell, int nCells, int nl, int maxEdges)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    const int kmin = minLevelCell[iCell], kmax = maxLevelCell[iCell];
    const rk invAreaCell1 = D(1.0, areaCell[iCell]);
    rk *w = vertVelocityTop + iCell * (nl + 1), *wt = vertTransportVelocityTop + iCell * (nl + 1);
    for (int k = 1; k < kmin; ++k) {
        w[k - 1] = 0.0;
        wt[k - 1] = 0.0;
    }
    w[kmax] = 0.0;
    wt[kmax] = 0.0;
    for (int k = nl; k >= 1; --k) {
        rk div = 0.0, ke = 0.0, divHu = 0.0, divHuT = 0.0;
        if (k >= kmin && k <= kmax) {
            for (int i = 0; i < nEdgesOnCell[iCell]; ++i) {
                const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
                const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];
                const rk dc = dcEdge[iEdge], dv = dvEdge[iEdge];
                const rk u = normalVelocity[iEdge * nl + k - 1];
                const rk hf = layerThickEdgeFlux[iEdge * nl + k - 1];
                const rk r_tmp = M(M(dv, u), invAreaCell1);
                div = S(div, M(sign, r_tmp));
                divHu = S(divHu, M(M(hf, sign), r_tmp));
                divHuT = S(divHuT, M(M(M(M(hf, sign), dv), normalTransportVelocity[iEdge * nl + k - 1]),
                                     invAreaCell1));
                ke = A(ke, M(M(M(0.25, r_tmp), dc), u));
            }
        }
        divergence[iCell * nl + k - 1] = div;
        kineticEnergyCell[iCell * nl + k - 1] = ke;
        if (k >= kmin && k <= kmax) {
            w[k - 1] = S(w[k], divHu);
            wt[k - 1] = S(wt[k], divHuT);
        }
    }
}

// tangentialVelocity: one thread per (edge, level), nEdgesHalo(2) edges;
// 0 on every level, the weighted sum over minLevelEdgeBot..maxLevelEdgeTop
extern "C" __global__ void ocn_diag_tangential_velocity_e3sm(
    rk *tangentialVelocity, const rk *normalVelocity, const rk *weightsOnEdge, const int *nEdgesOnEdge,
    const int *edgesOnEdge, const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nEdges, int nl,
    int maxEdges2)
{
    const int t = e3d_thread();
    if (t >= nEdges * nl) return;
    const int iEdge = t / nl, k = t % nl + 1;
    rk sum = 0.0;
    if (k >= minLevelEdgeBot[iEdge] && k <= maxLevelEdgeTop[iEdge]) {
        for (int i = 0; i < nEdgesOnEdge[iEdge]; ++i) {
            const int eoe = edgesOnEdge[iEdge * maxEdges2 + i] - 1;
            sum = A(sum, M(weightsOnEdge[iEdge * maxEdges2 + i], normalVelocity[eoe * nl + k - 1]));
        }
    }
    tangentialVelocity[t] = sum;
}

// ocn_diagnostic_solve_vorticity at vertices: one thread per (vertex,
// level), nVerticesHalo(2) vertices. The thickness at the vertex is the
// kite-weighted sum over the unmasked kites' area; a zero thickness leaves
// the level 0
extern "C" __global__ void ocn_diag_normalized_vorticity_vertex_e3sm(
    rk *nrvVertex, rk *npvVertex, const rk *relativeVorticity, const rk *fVertex, const rk *layerThickness,
    const rk *kiteAreasOnVertex, const int *cellsOnVertex, const int *cellMask, const int *minLevelVertexTop,
    const int *maxLevelVertexBot, int nVertices, int nl, int vertexDegree)
{
    const int t = e3d_thread();
    if (t >= nVertices * nl) return;
    const int iVertex = t / nl, k = t % nl + 1;
    rk nrv = 0.0, npv = 0.0;
    if (k >= minLevelVertexTop[iVertex] && k <= maxLevelVertexBot[iVertex]) {
        rk hVertex = 0.0, areaDual = 0.0;
        for (int i = 0; i < vertexDegree; ++i) {
            const int iCell = cellsOnVertex[iVertex * vertexDegree + i] - 1;
            const rk kite = kiteAreasOnVertex[iVertex * vertexDegree + i];
            hVertex = A(hVertex, M(layerThickness[iCell * nl + k - 1], kite));
            areaDual = A(areaDual, M((rk)cellMask[iCell * nl + k - 1], kite));
        }
        hVertex = D(hVertex, areaDual);
        if (hVertex != 0.0) {
            nrv = D(relativeVorticity[t], hVertex);
            npv = D(fVertex[iVertex], hVertex);
        }
    }
    nrvVertex[t] = nrv;
    npvVertex[t] = npv;
}

// ... at edges: one thread per (edge, level), nEdgesHalo(2) edges, the
// two-vertex mean over minLevelEdgeTop..maxLevelEdgeBot
extern "C" __global__ void ocn_diag_normalized_vorticity_edge_e3sm(
    rk *nrvEdge, rk *npvEdge, const rk *nrvVertex, const rk *npvVertex, const int *verticesOnEdge,
    const int *minLevelEdgeTop, const int *maxLevelEdgeBot, int nEdges, int nl)
{
    const int t = e3d_thread();
    if (t >= nEdges * nl) return;
    const int iEdge = t / nl, k = t % nl + 1;
    rk nrv = 0.0, npv = 0.0;
    if (k >= minLevelEdgeTop[iEdge] && k <= maxLevelEdgeBot[iEdge]) {
        const int v1 = verticesOnEdge[2 * iEdge] - 1, v2 = verticesOnEdge[2 * iEdge + 1] - 1;
        nrv = M(0.5, A(nrvVertex[v1 * nl + k - 1], nrvVertex[v2 * nl + k - 1]));
        npv = M(0.5, A(npvVertex[v1 * nl + k - 1], npvVertex[v2 * nl + k - 1]));
    }
    nrvEdge[t] = nrv;
    npvEdge[t] = npv;
}

// ocn_diagnostic_solve_surface_pressure: nCellsAll cells
extern "C" __global__ void ocn_diag_surface_pressure_e3sm(
    rk *surfacePressure, const rk *atmosphericPressure, const rk *seaIcePressure, const rk *frazilSurfacePressure,
    const rk *landIcePressure, int nCells, int withFrazil, int withLandIce)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    rk p = A(atmosphericPressure[iCell], seaIcePressure[iCell]);
    if (withFrazil) p = A(p, frazilSurfacePressure[iCell]);
    if (withLandIce) p = A(p, landIcePressure[iCell]);
    surfacePressure[iCell] = p;
}

// ocn_diagnostic_solve_pressure ('pressure_and_zmid' and the Jacobians):
// one thread per cell, nCellsAll cells, minLevelCell..maxLevelCell
extern "C" __global__ void ocn_diag_pressure_e3sm(
    rk *pressure, const rk *surfacePressure, const rk *density, const rk *layerThickness,
    const int *minLevelCell, const int *maxLevelCell, int nCells, int nl, rk gravity)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    const int kmin = minLevelCell[iCell], kmax = maxLevelCell[iCell];
    const rk *rho = density + iCell * nl, *h = layerThickness + iCell * nl;
    rk *p = pressure + iCell * nl;
    p[kmin - 1] = A(surfacePressure[iCell], M(M(M(rho[kmin - 1], gravity), 0.5), h[kmin - 1]));
    for (int k = kmin + 1; k <= kmax; ++k)
        p[k - 1] = A(p[k - 2], M(M(0.5, gravity), A(M(rho[k - 2], h[k - 2]), M(rho[k - 1], h[k - 1]))));
}

// ocn_diagnostic_solve_richardson, Brunt-Vaisala: nCellsAll cells
extern "C" __global__ void ocn_diag_brunt_vaisala_e3sm(
    rk *BruntVaisalaFreqTop, const rk *displacedDensity, const rk *density, const rk *zMid,
    const int *minLevelCell, const int *maxLevelCell, int nCells, int nl, rk coef)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    const int kmin = minLevelCell[iCell], kmax = maxLevelCell[iCell];
    const int c = iCell * nl;
    BruntVaisalaFreqTop[c + kmin - 1] = 0.0;
    for (int k = kmin + 1; k <= kmax; ++k)
        BruntVaisalaFreqTop[c + k - 1] = D(M(coef, S(displacedDensity[c + k - 2], density[c + k - 1])),
                                           S(zMid[c + k - 2], zMid[c + k - 1]));
}

// ... the gradient Richardson number: one thread per cell, nCellsHalo(2)
// cells. Every level (nVertLevelsP1) starts at 100 and every norm at 1e-12;
// the edges add from minLevelEdgeBot+1 to maxLevelEdgeTop; the levels
// minLevelCell..maxLevelCell are divided by their norm. E3SM divides a level
// no edge adds to as well (the top interface: 100/1e-12 = 1e14); with
// keepUnset (woof_e3sm_ri_unset_levels = 'fill', the correction) such a
// level keeps the fill value 100
extern "C" __global__ void ocn_diag_richardson_e3sm(
    rk *RiTopOfCell, const rk *BruntVaisalaFreqTop, const rk *zMid, const rk *normalVelocity,
    const rk *tangentialVelocity, const rk *dcEdge, const rk *dvEdge, const int *nEdgesOnCell,
    const int *edgesOnCell, const int *cellsOnCell, const int *minLevelCell, const int *maxLevelCell,
    const int *minLevelEdgeBot, const int *maxLevelEdgeTop, int nCells, int nl, int maxEdges, int keepUnset)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    rk *ri = RiTopOfCell + iCell * (nl + 1);
    for (int k = 0; k <= nl; ++k) ri[k] = 100.0;
    for (int k = 1; k <= nl; ++k) {
        // the norm of level k, accumulated in the edges' order
        rk norm = 1.0e-12;
        int added = 0;
        for (int i = 0; i < nEdgesOnCell[iCell]; ++i) {
            const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;
            const int jCell = cellsOnCell[iCell * maxEdges + i] - 1;
            if (k < minLevelEdgeBot[iEdge] + 1 || k > maxLevelEdgeTop[iEdge]) continue;
            const int e = iEdge * nl;
            const rk du = S(normalVelocity[e + k - 2], normalVelocity[e + k - 1]);
            const rk dv = S(tangentialVelocity[e + k - 2], tangentialVelocity[e + k - 1]);
            const rk delU2 = A(M(du, du), M(dv, dv));
            const rk dz = M(0.5, S(S(A(zMid[iCell * nl + k - 2], zMid[jCell * nl + k - 2]), zMid[iCell * nl + k - 1]),
                                   zMid[jCell * nl + k - 1]));
            const rk shear = D(delU2, M(dz, dz));
            const rk n2 = M(0.5, A(BruntVaisalaFreqTop[iCell * nl + k - 1], BruntVaisalaFreqTop[jCell * nl + k - 1]));
            const rk riEdge = D(n2 > 0.0 ? n2 : 0.0, A(shear, 1.0e-12));  // MAX(0, x): x when x > 0
            const rk w = M(M(0.25, dcEdge[iEdge]), dvEdge[iEdge]);
            norm = A(norm, w);
            ri[k - 1] = A(ri[k - 1], M(w, riEdge));
            added = 1;
        }
        if (keepUnset && !added) continue;
        if (k >= minLevelCell[iCell] && k <= maxLevelCell[iCell]) ri[k - 1] = D(ri[k - 1], norm);
    }
}

// tracersSurfaceValue (nCellsAll cells): the tracers at minLevelCell
extern "C" __global__ void ocn_diag_tracers_surface_value_e3sm(
    rk *tracersSurfaceValue, const rk *activeTracers, const int *minLevelCell, int nCells, int nl, int nTracers)
{
    const int t = e3d_thread();
    if (t >= nCells * nTracers) return;
    const int iCell = t / nTracers, i = t % nTracers;
    tracersSurfaceValue[t] = activeTracers[(iCell * nl + minLevelCell[iCell] - 1) * nTracers + i];
}

// normalVelocitySurfaceLayer (nEdgesAll edges): the velocity at minLevelEdgeBot
extern "C" __global__ void ocn_diag_surface_velocity_e3sm(
    rk *normalVelocitySurfaceLayer, const rk *normalVelocity, const int *minLevelEdgeBot, int nEdges, int nl)
{
    const int iEdge = e3d_thread();
    if (iEdge >= nEdges) return;
    normalVelocitySurfaceLayer[iEdge] = normalVelocity[iEdge * nl + minLevelEdgeBot[iEdge] - 1];
}

// the attenuation coefficients (nCellsHalo(1) cells)
extern "C" __global__ void ocn_diag_attenuation_e3sm(
    rk *coefficient, rk *coefficientRunoff, int nCells, rk value, rk valueRunoff)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    coefficient[iCell] = value;
    coefficientRunoff[iCell] = valueRunoff;
}

// ocn_diagnostic_solve_ssh without land ice: pressureAdjustedSSH over
// nCellsHalo(1) cells
extern "C" __global__ void ocn_diag_pressure_adjusted_ssh_e3sm(
    rk *pressureAdjustedSSH, const rk *ssh, const rk *seaIcePressure, const rk *landIceDraftForSsh, int nCells,
    int withLandIce, rk gravityRhoSw)
{
    const int iCell = e3d_thread();
    if (iCell >= nCells) return;
    const rk adjusted = A(ssh[iCell], D(seaIcePressure[iCell], gravityRhoSw));
    pressureAdjustedSSH[iCell] = withLandIce ? S(adjusted, landIceDraftForSsh[iCell]) : adjusted;
}

// ... gradSSH over nEdgesHalo(1) edges, masked by edgeMask at minLevelEdgeBot
extern "C" __global__ void ocn_diag_grad_ssh_e3sm(
    rk *gradSSH, const rk *pressureAdjustedSSH, const rk *dcEdge, const int *cellsOnEdge, const int *edgeMask,
    const int *minLevelEdgeBot, int nEdges, int nl)
{
    const int iEdge = e3d_thread();
    if (iEdge >= nEdges) return;
    const int cell1 = cellsOnEdge[2 * iEdge] - 1, cell2 = cellsOnEdge[2 * iEdge + 1] - 1;
    const rk mask = (rk)edgeMask[iEdge * nl + minLevelEdgeBot[iEdge] - 1];
    gradSSH[iEdge] = D(M(mask, S(pressureAdjustedSSH[cell2], pressureAdjustedSSH[cell1])), dcEdge[iEdge]);
}

// ocn_equation_of_state_linear_density (_only and _exp), every level of
// nCells cells; 'surfaceDisplaced' is KPP's (refused), so T and S are the
// level's own. withCoeffs: the in-situ alpha = alphaLin/rho, beta = betaLin/rho.
extern "C" __global__ void ocn_diag_eos_linear_e3sm(
    rk *density, rk *thermalExpansionCoeff, rk *salineContractionCoeff, const rk *tracers, int nCells, int nl,
    int nt, int indexT, int indexS, int withCoeffs, rk rhoRef, rk alphaLin, rk betaLin, rk tRef, rk sRef)
{
    const int t = e3d_thread();
    if (t >= nCells * nl) return;
    const rk *tr = tracers + (size_t)t * nt;
    const rk rho = A(S(rhoRef, M(alphaLin, S(tr[indexT - 1], tRef))), M(betaLin, S(tr[indexS - 1], sRef)));
    density[t] = rho;
    if (withCoeffs) {
        thermalExpansionCoeff[t] = D(alphaLin, rho);
        salineContractionCoeff[t] = D(betaLin, rho);
    }
}

// ocn_equation_of_state_wright_density (_only and _exp) with
// compute_bounded_T_S and compute_boussinesq_p, every level of nCells cells.
// 'relative': the pressure is -rho_sw*gravity*zMid at level
// max(min(k + kDisplaced, maxLevelCell), 1); 'absolute' (relative == 0): the
// reference pressure. The density alone is (p + p0)/(lambda0 + alpha0*(p + p0));
// with the coefficients it is (p + p0) times the reciprocal, as the two
// routines differ.
#define WR_A0 7.057924e-4
#define WR_A1 3.480336e-7
#define WR_A2 -1.112733e-7
#define WR_B0 5.790749e8
#define WR_B1 3.516535e6
#define WR_B2 -4.002714e4
#define WR_B3 2.084372e2
#define WR_B4 5.944068e5
#define WR_B5 -9.643486e3
#define WR_C0 1.704853e5
#define WR_C1 7.904722e2
#define WR_C2 -7.984422
#define WR_C3 5.140652e-2
#define WR_C4 -2.302158e2
#define WR_C5 -3.079464
extern "C" __global__ void ocn_diag_eos_wright_e3sm(
    rk *density, rk *thermalExpansionCoeff, rk *salineContractionCoeff, const rk *tracers, const rk *zMid,
    const int *maxLevelCell, int nCells, int nl, int nt, int indexT, int indexS, int kDisplaced, int relative,
    int withCoeffs, rk rhoSw, rk gravity, rk refPressure)
{
    const int t = e3d_thread();
    if (t >= nCells * nl) return;
    const int iCell = t / nl, k = t - iCell * nl;   // k 0-based: level k+1
    const rk *tr = tracers + (size_t)t * nt;
    // compute_bounded_T_S: MIN then MAX (b < a ? b : a; b > a ? b : a)
    rk T = tr[indexT - 1], Sx = tr[indexS - 1];
    T = 30.0 < T ? 30.0 : T;
    Sx = 38.0 < Sx ? 38.0 : Sx;
    T = -3.0 > T ? -3.0 : T;
    Sx = 28.0 > Sx ? 28.0 : Sx;
    rk p;
    if (relative) {
        int kp = k + 1 + kDisplaced;
        if (maxLevelCell[iCell] < kp) kp = maxLevelCell[iCell];
        if (kp < 1) kp = 1;
        p = -M(M(rhoSw, gravity), zMid[iCell * nl + kp - 1]);
    } else {
        p = refPressure;
    }
    const rk T2 = M(T, T), T3 = M(T, T2);
    const rk p0 = A(A(A(A(A(WR_B0, M(WR_B1, T)), M(WR_B2, T2)), M(WR_B3, T3)), M(WR_B4, Sx)), M(M(WR_B5, T), Sx));
    const rk lambda0 = A(A(A(A(A(WR_C0, M(WR_C1, T)), M(WR_C2, T2)), M(WR_C3, T3)), M(WR_C4, Sx)),
                         M(M(WR_C5, T), Sx));
    const rk alpha0 = A(A(WR_A0, M(WR_A1, T)), M(WR_A2, Sx));
    const rk pp = A(p, p0);
    if (!withCoeffs) {
        density[t] = D(pp, A(lambda0, M(alpha0, pp)));
        return;
    }
    // 2*b2, 3*b3, 2*c2, 3*c3: gfortran folds the parameter products
    const rk dp0dT = A(A(A(WR_B1, M(2.0 * WR_B2, T)), M(3.0 * WR_B3, T2)), M(WR_B5, Sx));
    const rk dp0dS = A(WR_B4, M(WR_B5, T));
    const rk dl0dT = A(A(A(WR_C1, M(2.0 * WR_C2, T)), M(3.0 * WR_C3, T2)), M(WR_C5, Sx));
    const rk dl0dS = A(WR_C4, M(WR_C5, T));
    const rk denom = D(1.0, A(lambda0, M(alpha0, pp)));
    const rk denom2 = M(denom, denom);
    const rk drhodT = M(S(M(lambda0, dp0dT), M(pp, A(dl0dT, M(pp, WR_A1)))), denom2);
    const rk drhodS = M(S(M(lambda0, dp0dS), M(pp, A(dl0dS, M(pp, WR_A2)))), denom2);
    const rk rho = M(pp, denom);
    density[t] = rho;
    thermalExpansionCoeff[t] = D(-drhodT, rho);
    salineContractionCoeff[t] = D(drhodS, rho);
}
