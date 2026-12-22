// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org (gotm_init_model: the end of
// turbulence.F90's init_turbulence, by Karsten Bolding, Hans Burchard, Manuel Ruiz Villarreal, Lars Umlauf; 2026)
// E3SM v3.2.0 mpas_ocn_vmix_gotm.F (its BSD licence) around the translated GOTM routines (GPL); the whole unit is
// under the GPL. One thread runs one column, cells first .. first + cols - 1; the mesh and field layouts are
// woof/hex/mpas_ocean_e3sm's: a(nVertLevels[P1], nCells+1) is a[iCell*nl(+1) + k-1], level 1 at the surface.

__device__ __forceinline__ int gotm_thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

// init_turbulence after its namelist is read: the closure's constants, in g; w holds one 2-level column
extern "C" __global__ void gotm_init_model(rk *g, rk *w)
{
    if (gotm_thread() != 0) return;
    const int nl = 2, cols = 1, col = 0;
    const int turb_method = (int)g[G_TURB_METHOD];
    if (turb_method == GOTM_SECOND_ORDER) init_scnd(COLUMN, (int)g[G_SCND_COEFF]);
    compute_cm0(COLUMN, turb_method, (int)g[G_STAB_METHOD], (int)g[G_SCND_METHOD]);
    g[G_CDE] = gotm_pow(g[G_CM0], 3.0);
    g[G_RCM] = D(g[G_CM0], g[G_CMSF]);
    g[G_B1] = D(2.8284270763397217, g[G_CDE]);  // 2.**1.5 in default real
    g[G_L_MIN] = D(M(g[G_CDE], gotm_pow(g[G_K_MIN], 1.5)), g[G_EPS_MIN]);
    if ((int)g[G_LEN_SCALE_METHOD] == GOTM_GENERIC_EQ && g[G_COMPUTE_PARAM] != 0.0) generate_model(COLUMN);
    else analyse_model(COLUMN);
}

// ocn_vmix_coefs_gotm_build's cell loop
extern "C" __global__ void gotm_coefs_build(
    rk *vertViscTopOfCell, rk *vertDiffTopOfCell, rk *viscNew, rk *diffNew, rk *tkeNew, rk *dissNew, rk *lengthNew,
    rk *kbNew, rk *epsbNew, const rk *viscCur, const rk *diffCur, const rk *tkeCur, const rk *dissCur,
    const rk *lengthCur, const rk *kbCur, const rk *epsbCur, const rk *normalVelocity, const rk *layerThickness,
    const rk *zMid, const rk *bruntVaisalaFreqTop, const rk *kineticEnergyCell, const rk *surfaceFrictionVelocity,
    const rk *areaCell, const rk *dcEdge, const rk *dvEdge, const int *nEdgesOnCell, const int *edgesOnCell,
    const int *maxLevelCell, rk *w, rk *g, int first, int cols, int nl, int maxEdges, rk dt, rk bottomDragCoef,
    rk surfaceRoughness, rk bottomRoughness)
{
    const int col = gotm_thread();
    if (col >= cols) return;
    const int cell = first + col, nlev = maxLevelCell[cell];
    const size_t at = (size_t)cell * nl, top = (size_t)cell * (nl + 1);
    for (int k = 0; k <= nlev; ++k) {
        V(F_SS, k) = 0.0;
        V(F_NN, k) = 0.0;
        V(F_H, k) = 0.0;
        V(F_CMUE1, k) = 0.0;
        V(F_CMUE2, k) = 0.0;
        V(F_XRF, k) = 0.0;
    }
    const rk invAreaCell = D(1.0, areaCell[cell]);
    for (int k = 1; k <= nlev - 1; ++k) {
        const int ki = nlev - k;  // the level below interface k, from 0; ki - 1 is above
        rk shear = 0.0;
        for (int i = 0; i < nEdgesOnCell[cell]; ++i) {
            const int e = edgesOnCell[(size_t)cell * maxEdges + i] - 1;
            const rk factor = M(M(M(0.5, dcEdge[e]), dvEdge[e]), invAreaCell);
            shear = A(shear, M(factor, gotm_square(S(normalVelocity[(size_t)e * nl + ki - 1],
                                                     normalVelocity[(size_t)e * nl + ki]))));
        }
        V(F_SS, k) = D(shear, gotm_square(S(zMid[at + ki - 1], zMid[at + ki])));
    }
    V(F_SS, 0) = V(F_SS, 1);
    V(F_SS, nlev) = V(F_SS, nlev - 1);
    rk waterDepth = 0.0;
    for (int k = 1; k <= nlev; ++k) {
        V(F_NN, k) = bruntVaisalaFreqTop[at + nlev - k];
        V(F_H, k) = layerThickness[at + nlev - k];
        waterDepth = A(waterDepth, layerThickness[at + nlev - k]);
    }
    const rk bottomFrictionVelocity = SQRT(M(M(2.0, bottomDragCoef), kineticEnergyCell[at + nlev - 1]));
    for (int k = 0; k <= nlev; ++k) {
        const size_t i = top + nlev - k;
        V(F_NUM, k) = viscCur[i];
        V(F_NUH, k) = diffCur[i];
        V(F_TKE, k) = tkeCur[i];
        V(F_EPS, k) = dissCur[i];
        V(F_L, k) = lengthCur[i];
        V(F_KB, k) = kbCur[i];
        V(F_EPSB, k) = epsbCur[i];
    }
    do_turbulence(COLUMN, nlev, dt, waterDepth, surfaceFrictionVelocity[cell], bottomFrictionVelocity,
                  surfaceRoughness, bottomRoughness);
    for (int k = 0; k <= nlev; ++k) {
        const size_t i = top + nlev - k;
        viscNew[i] = vertViscTopOfCell[i] = V(F_NUM, k);
        diffNew[i] = vertDiffTopOfCell[i] = V(F_NUH, k);
        tkeNew[i] = V(F_TKE, k);
        dissNew[i] = V(F_EPS, k);
        lengthNew[i] = V(F_L, k);
        kbNew[i] = V(F_KB, k);
        epsbNew[i] = V(F_EPSB, k);
    }
}

// The second-order closures never set their stability functions at the surface, so in E3SM a column takes what the
// module still holds at its level nlev: the last deeper column's, in cell order. Exact mode only; carry(2, 0:nl) is
// what the cells before this batch (and the last step's) left.
extern "C" __global__ void gotm_module_surface(
    rk *vertViscTopOfCell, rk *vertDiffTopOfCell, rk *viscNew, rk *diffNew, const int *maxLevelCell, rk *w,
    const rk *carry, int first, int cols, int nl)
{
    const int col = gotm_thread();
    if (col >= cols) return;
    const int nlev = maxLevelCell[first + col];
    rk cmue1 = carry[2 * nlev], cmue2 = carry[2 * nlev + 1];
    for (int p = col - 1; p >= 0; --p) {
        if (maxLevelCell[first + p] > nlev) {
            cmue1 = w[((size_t)F_CMUE1 * (nl + 1) + nlev) * cols + p];
            cmue2 = w[((size_t)F_CMUE2 * (nl + 1) + nlev) * cols + p];
            break;
        }
    }
    const rk x = M(SQRT(V(F_TKE, nlev)), V(F_L, nlev));
    const size_t i = (size_t)(first + col) * (nl + 1);
    viscNew[i] = vertViscTopOfCell[i] = M(cmue1, x);
    diffNew[i] = vertDiffTopOfCell[i] = M(cmue2, x);
}

extern "C" __global__ void gotm_module_carry(rk *carry, const int *maxLevelCell, const rk *w, int first, int cols,
                                             int nl)
{
    const int k = gotm_thread();
    if (k < 1 || k > nl) return;
    for (int p = cols - 1; p >= 0; --p) {
        if (maxLevelCell[first + p] > k) {
            carry[2 * k] = w[((size_t)F_CMUE1 * (nl + 1) + k) * cols + p];
            carry[2 * k + 1] = w[((size_t)F_CMUE2 * (nl + 1) + k) * cols + p];
            return;
        }
    }
}
