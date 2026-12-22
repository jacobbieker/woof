// smag2d_wfaces: the W horizontal stress divergence with each face's shear
// deformation computed once (woof/core/dycore.py, launch_wrf_smag2d_hd). On
// by default; GPUWM_SMAG_W_STRESS_CACHE=0 takes smag2d's wrf_smag_hd_w.
//
// The loader composes this unit AFTER smag2d's whole module source
// (gpuwm/core/kernels/__init__.py, module_source), on smag2d's diffusion
// compile route, so the grid, metric, density, coefficient and deformation
// functions used here are smag2d's own, compiled with smag2d's options. smag2d
// itself is not edited: its module source, and everything pinned to it, stay
// byte for byte.
//
// smag2d's wrf_smag_hd_w evaluates wrf_tau13/wrf_tau23 up to twelve times per
// point, and each evaluation recomputes its face's wrf_defor13/wrf_defor23.
// wrf_smag_w_deformation stores the two deformations on the u and v faces
// once; wrf_smag_hd_w_faces then reads them. The stress products, the
// four-face averages (in each build's own order) and the divergence are
// wrf_smag_hd_w's expressions, and both routes compile with --fmad=false, so
// a stored word is the word the call returned. The words are wrf_smag_hd_w's
// in fast and strict numerics (tests/test_smag_w_stress_cache.py) and over
// two real 3 km forecasts under default numerics, 150 x 120 x 49 for 6 h and
// 300 x 300 x 49 for 1 h (Dec 2026). A record of 29 Nov 2026 had 1,227,510
// of 4,500,000 words of one call differ on a 300 x 300 x 49 state; that does
// not reproduce on this source, and its cause was not found.
// Like wrf_smag_hd_w, the route exists in the default (diffusion) and strict
// builds.

#if defined(GPUWM_WRF_EXACT) || defined(GPUWM_WRF_EXACT_C_DIFFUSION)
// smag2d.cu #undefs its two grid macros at its end; they are restated
// here verbatim (tests/test_smag_w_stress_cache.py holds them equal).
#define WRF_SMAG_GRID_ARGS                                                     \
    const real* u, const real* v, const real* w,                              \
    const real* php, const real* phb, const real* alt, const real* qv,        \
    const real* msft, const real* msfu, const real* msfv,                     \
    const real* fnm, const real* fnp, const real* dn, const real* dnw,         \
    real rdx, real rdy, real dx, real dy, real cf1, real cf2, real cf3,        \
    int moist

#define WRF_SMAG_MAKE_GRID                                                     \
    WrfSmagGrid q = wrf_grid(u, v, w, php, phb, alt, qv, msft, msfu, msfv,    \
                             fnm, fnp, dn, dnw, rdx, rdy, dx, dy,              \
                             cf1, cf2, cf3, nz, ny, nx, phb3d,                 \
                             boundary_x, boundary_y, moist)

__device__ __forceinline__
real wrf_tau13_face(const WrfSmagGrid& q, const real* km, const real* d13,
                    int kw, int j, int i)
{
    if (kw <= 0 || kw >= q.nz) return 0.0f;
    real rhoavg = 0.5f * (q.fnm[kw] * (wrf_rho(q, kw, j, i - 1)
                                        + wrf_rho(q, kw, j, i))
                           + q.fnp[kw] * (wrf_rho(q, kw - 1, j, i - 1)
                                        + wrf_rho(q, kw - 1, j, i)));
    real kavg = 0.5f * (q.fnm[kw] * (wrf_k(q, km, kw, j, i - 1)
                                      + wrf_k(q, km, kw, j, i))
                         + q.fnp[kw] * (wrf_k(q, km, kw - 1, j, i - 1)
                                      + wrf_k(q, km, kw - 1, j, i)));
    return -rhoavg * kavg * d13[I3S(kw, j, i, q.ny, q.nx + 1)];
}

__device__ __forceinline__
real wrf_tau23_face(const WrfSmagGrid& q, const real* km, const real* d23,
                    int kw, int j, int i)
{
    if (kw <= 0 || kw >= q.nz) return 0.0f;
    real rhoavg = 0.5f * (q.fnm[kw] * (wrf_rho(q, kw, j - 1, i)
                                        + wrf_rho(q, kw, j, i))
                           + q.fnp[kw] * (wrf_rho(q, kw - 1, j - 1, i)
                                        + wrf_rho(q, kw - 1, j, i)));
    real kavg = 0.5f * (q.fnm[kw] * (wrf_k(q, km, kw, j - 1, i)
                                      + wrf_k(q, km, kw, j, i))
                         + q.fnp[kw] * (wrf_k(q, km, kw - 1, j - 1, i)
                                      + wrf_k(q, km, kw - 1, j, i)));
    return -rhoavg * kavg * d23[I3S(kw, j, i, q.ny + 1, q.nx)];
}

// smag2d's wrf_tau13_mavg / wrf_tau23_mavg, term order included.
__device__ __forceinline__
real wrf_tau13_face_mavg(const WrfSmagGrid& q, const real* km, const real* d13,
                         int k, int j, int i)
#ifdef GPUWM_WRF_EXACT_C_DIFFUSION
{
    return 0.25f * (wrf_tau13_face(q, km, d13, k + 1, j, i + 1)
                     + wrf_tau13_face(q, km, d13, k + 1, j, i)
                     + wrf_tau13_face(q, km, d13, k, j, i + 1)
                     + wrf_tau13_face(q, km, d13, k, j, i));
}
#else
{
    return 0.25f * (wrf_tau13_face(q, km, d13, k, j, i)
                     + wrf_tau13_face(q, km, d13, k, j, i + 1)
                     + wrf_tau13_face(q, km, d13, k + 1, j, i)
                     + wrf_tau13_face(q, km, d13, k + 1, j, i + 1));
}
#endif

__device__ __forceinline__
real wrf_tau23_face_mavg(const WrfSmagGrid& q, const real* km, const real* d23,
                         int k, int j, int i)
#ifdef GPUWM_WRF_EXACT_C_DIFFUSION
{
    return 0.25f * (wrf_tau23_face(q, km, d23, k + 1, j + 1, i)
                     + wrf_tau23_face(q, km, d23, k + 1, j, i)
                     + wrf_tau23_face(q, km, d23, k, j + 1, i)
                     + wrf_tau23_face(q, km, d23, k, j, i));
}
#else
{
    return 0.25f * (wrf_tau23_face(q, km, d23, k, j, i)
                     + wrf_tau23_face(q, km, d23, k, j + 1, i)
                     + wrf_tau23_face(q, km, d23, k + 1, j, i)
                     + wrf_tau23_face(q, km, d23, k + 1, j + 1, i));
}
#endif

// d13: (nz, ny, nx + 1) u faces; d23: (nz, ny + 1, nx) v faces. Grid
// (ceil((nx + 1) / TPB), ny + 1, nz). Level 0 stores wrf_defor's zero; the
// stress functions return 0 there before reading.
extern "C" __global__
void wrf_smag_w_deformation(WRF_SMAG_GRID_ARGS, real* d13, real* d23,
                            int nz, int ny, int nx, int phb3d,
                            int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (kw >= nz) return;
    WRF_SMAG_MAKE_GRID;
    if (i <= nx && j < ny)
        d13[I3S(kw, j, i, ny, nx + 1)] = wrf_defor13(q, kw, j, i);
    if (i < nx && j <= ny)
        d23[I3S(kw, j, i, ny + 1, nx)] = wrf_defor23(q, kw, j, i);
}

// smag2d's wrf_smag_hd_w (its plain-arithmetic branch, the one every engine
// build compiles), with the deformations read from d13/d23.
extern "C" __global__
void wrf_smag_hd_w_faces(WRF_SMAG_GRID_ARGS, const real* km,
                         const real* d13, const real* d23, real* tend,
                         int nz, int ny, int nx, int phb3d,
                         int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || kw >= nz + 1 || kw == 0 || kw == nz) return;
    WRF_SMAG_MAKE_GRID;
    int ii = wrf_ix(q, i), jj = wrf_iy(q, j);
    real map = msft[(SmagIndex)jj * nx + ii];
    real zx_w = 0.5f * (wrf_zx(q, kw, j, i) + wrf_zx(q, kw, j, i + 1));
    real zy_w = 0.5f * (wrf_zy(q, kw, j, i) + wrf_zy(q, kw, j + 1, i));
    real rz = wrf_rdz(q, kw, j, i);
    real divh = map * rdx * (wrf_tau13_face(q, km, d13, kw, j, i + 1)
                              - wrf_tau13_face(q, km, d13, kw, j, i))
              + map * rdy * (wrf_tau23_face(q, km, d23, kw, j + 1, i)
                              - wrf_tau23_face(q, km, d23, kw, j, i));
    real divz = map * rz * (zx_w * (wrf_tau13_face_mavg(q, km, d13, kw, j, i)
                                     - wrf_tau13_face_mavg(q, km, d13, kw - 1, j, i))
                           + zy_w * (wrf_tau23_face_mavg(q, km, d23, kw, j, i)
                                     - wrf_tau23_face_mavg(q, km, d23, kw - 1, j, i)));
    tend[I3(kw, j, i, ny, nx)] += G / (dn[kw] * rz) * (divh - divz);
}

#undef WRF_SMAG_MAKE_GRID
#undef WRF_SMAG_GRID_ARGS
#endif
