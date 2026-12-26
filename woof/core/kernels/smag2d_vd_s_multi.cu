// woof/core/kernels/smag2d_vd_s_multi.cu
//
// smag2d.cu's wrf_smag_vd_s (WRF vertical_diffusion_s, :4789-4907) for
// several mass-point scalar rows in one launch.  The loader composes
// smag2d.cu (and its glibc_flt32.cuh) ahead of this unit
// (kernels/__init__.py _EXTRA_HEADERS, as smag2d_tke_faces.cu does), so
// smag2d.cu keeps every byte.
//
// wrf_smag_vd_s forms, at each of a point's two w levels, the K and
// density averages and the vertical metric (two density divides per
// average and the rdz divide) for every scalar row, though they do not
// depend on the row: a pbl-off LES step launched it once per scalar row
// (ten rows, 3.2 ms per step at 152x160x124 on an RTX A6000).  Here each
// thread forms them once, with wrf_vd_s_h3's statements, and applies them
// to every row with wrf_vd_s_h3's remaining statements, in its order.
// Same options as smag2d (DIFFUSION_OPTIONS: --fmad=false, --ftz=false,
// IEEE division), so no contraction moves across the hoist and every
// tendency word is the per-row kernel's (tests/test_smag2d_vd_s_multi.py).
//
// The rows arrive by value as device addresses (smag2d.cu's SmagRowTable):
// a row is (var, tend, full_theta, 0).  No two rows share a tend, and no
// row's var is another row's tend (woof.core.dycore checks both), so the
// order of the rows does not matter.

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

// wrf_vd_s_h3's row-independent part at w level kw: the averaged K times
// the averaged density, and rdz; ``live`` is false where wrf_vd_s_h3
// returns 0.0f.
struct WrfVdSLevel {
    SmagIndex hc, hm;
    real xkx, rdz;
    int bc, bm;
    bool live;
};

__device__ __forceinline__
WrfVdSLevel wrf_vd_s_level(const WrfSmagGrid& q, const real* khv,
                           int kw, int j, int i)
{
    WrfVdSLevel l;
    l.live = !(kw <= 0 || kw >= q.nz);
    l.hc = 0; l.hm = 0; l.xkx = 0.0f; l.rdz = 0.0f; l.bc = 0; l.bm = 0;
    if (!l.live) return l;
    int jj = wrf_iy(q, j), ii = wrf_ix(q, i);
    SmagIndex hc = I3(kw, jj, ii, q.ny, q.nx);
    SmagIndex hm = I3(kw - 1, jj, ii, q.ny, q.nx);
    real xkx = q.fnm[kw] * khv[hc] + q.fnp[kw] * khv[hm];
    xkx *= q.fnm[kw] * wrf_rho(q, kw, j, i)
         + q.fnp[kw] * wrf_rho(q, kw - 1, j, i);
    l.hc = hc; l.hm = hm; l.xkx = xkx;
    l.rdz = wrf_rdz(q, kw, j, i);
    l.bc = kw; l.bm = kw - 1;
    return l;
}

// wrf_vd_s_h3's row-dependent statements on a formed level.
__device__ __forceinline__
real wrf_vd_s_row(const WrfVdSLevel& l, const real* var, const real* thb,
                  int full_theta, int thb3d)
{
    if (!l.live) return 0.0f;
    real dvar = var[l.hc] - var[l.hm];
    if (full_theta) {
        real bc = thb3d ? thb[l.hc] : thb[l.bc];
        real bm = thb3d ? thb[l.hm] : thb[l.bm];
        dvar += bc - bm;
    }
    return -l.xkx * dvar * l.rdz;
}

extern "C" __global__
void wrf_smag_vd_s_multi(WRF_SMAG_GRID_ARGS, const real* thb, int thb3d,
                         const real* khv, SMAG_TABLE_PARAM table, int nrows,
                         int nz, int ny, int nx, int phb3d,
                         int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    WRF_SMAG_MAKE_GRID;
    WrfVdSLevel lo = wrf_vd_s_level(q, khv, k, j, i);
    WrfVdSLevel up = wrf_vd_s_level(q, khv, k + 1, j, i);
    SmagIndex at = IDX3(k, j, i);
#pragma unroll 1
    for (int r = 0; r < nrows; ++r) {
        const unsigned long long* row = table.rows[r];
        const real* var = (const real*)row[0];
        real* tend = (real*)row[1];
        int full_theta = (int)row[2];
        real lower = wrf_vd_s_row(lo, var, thb, full_theta, thb3d);
        real upper = wrf_vd_s_row(up, var, thb, full_theta, thb3d);
        tend[at] += G * (upper - lower) / dnw[k];
    }
}

#undef WRF_SMAG_MAKE_GRID
#undef WRF_SMAG_GRID_ARGS
