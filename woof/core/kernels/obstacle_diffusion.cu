// woof/core/kernels/obstacle_diffusion.cu
//
// Sub-grid diffusion closed at the resolved obstacles' faces
// (obstacle_diffusion_opt = 1, woof's own option; woof/core/obstacle_diffusion.py).
// The loader composes smag2d.cu (and its glibc_flt32.cuh) ahead of this unit
// (kernels/__init__.py _EXTRA_HEADERS, as smag2d_vd_s_multi.cu does), so
// smag2d.cu keeps every byte and the off path never loads this module.
//
// Horizontal: wrf_smag_flux_s writes every u- and v-face flux of a scalar row
// to its face workspaces before wrf_smag_hd_s takes their divergence (and its
// metric terms, which average the same face fluxes); obstacle_zero_faces sets
// the listed faces (those with a solid cell on either side) to zero between
// the two launches.
//
// Vertical: wrf_smag_vd_s_walls is wrf_smag_vd_s with the w-level flux at a
// face with a solid cell above or below it set to zero.  Every other face's
// flux is wrf_vd_s_h3's own expression, so an open column's words are
// wrf_smag_vd_s's words.  Same options as smag2d (DIFFUSION_OPTIONS).

// smag2d.cu's argument and grid macros, which it #undefs at its end;
// restated here character for character.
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

extern "C" __global__
void obstacle_zero_faces(real* flux, const int* face, int count)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    flux[face[t]] = 0.0f;
}

// True where the w level kw of column (j, i) touches a solid cell (the
// cell above it or the one below it); smag2d.cu's index clamps and wraps.
__device__ __forceinline__
bool obstacle_w_face_closed(const WrfSmagGrid& q, const unsigned char* solid,
                            int kw, int j, int i)
{
    if (kw <= 0 || kw >= q.nz) return false;
    int jj = wrf_iy(q, j), ii = wrf_ix(q, i);
    return solid[I3(kw, jj, ii, q.ny, q.nx)] != 0
        || solid[I3(kw - 1, jj, ii, q.ny, q.nx)] != 0;
}

extern "C" __global__
void wrf_smag_vd_s_walls(WRF_SMAG_GRID_ARGS,
                         const real* var, const real* thb,
                         int full_theta, int thb3d,
                         const real* khv, const unsigned char* solid,
                         real* tend,
                         int nz, int ny, int nx, int phb3d,
                         int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    WRF_SMAG_MAKE_GRID;
    real lower = obstacle_w_face_closed(q, solid, k, j, i) ? 0.0f
        : wrf_vd_s_h3(q, var, thb, full_theta, thb3d, khv, k, j, i);
    real upper = obstacle_w_face_closed(q, solid, k + 1, j, i) ? 0.0f
        : wrf_vd_s_h3(q, var, thb, full_theta, thb3d, khv, k + 1, j, i);
    tend[IDX3(k, j, i)] += G * (upper - lower) / dnw[k];
}

#undef WRF_SMAG_MAKE_GRID
#undef WRF_SMAG_GRID_ARGS
