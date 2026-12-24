// WRF v4.8.1 phys/module_diag_afwa.F turbulence_diagnostics and phys/module_diag_functions.F CATTurbulence,
// lin_interp and LLT_Windspeed/Thermodynamic/MountainWave/TrappedWave, public domain (WRF's notice:
// tools/diag_wrf471_oracle/LICENSE-WRF.txt).  Both files' turbulence text is the same in v4.7.1.  Graded word
// for word against the Fortran by tests/test_afwa_turbulence_wrf481.py (tools/afwa_turb_wrf481_oracle).
// Each thread owns one column; arrays are (level, column) and (layer, column), column fastest.  Compiled without
// contraction (woof.core.kernels._NO_FMAD_MODULES), as gfortran evaluates it.
#define AT_LAYERS 7
#define AT_PI 3.14159265359f

__device__ __forceinline__ float at_layer_bot(int n)
{
    switch (n) {
    case 0: return 1500.0f; case 1: return 3000.0f; case 2: return 4600.0f; case 3: return 6100.0f;
    case 4: return 7600.0f; case 5: return 9100.0f; default: return 10700.0f;
    }
}

__device__ __forceinline__ float at_layer_top(int n)
{
    switch (n) {
    case 0: return 3000.0f; case 1: return 4600.0f; case 2: return 6100.0f; case 3: return 7600.0f;
    case 4: return 9100.0f; case 5: return 10700.0f; default: return 12700.0f;
    }
}

// WRF's zagl = z - ht at level k of column c
__device__ __forceinline__ float at_zagl(const float* z, const float* ht, int k, int c, int n)
{
    return z[(size_t)k * n + c] - ht[c];
}

// lin_interp(zagl(kms:kme-1), f(kms:kme-1), y): the nz mass levels
__device__ float at_interp(const float* z, const float* ht, const float* f, float y, int c, int nz, int n)
{
    int k;
    if (y <= at_zagl(z, ht, 0, c, n)) {
        k = 0;
    } else if (y >= at_zagl(z, ht, nz - 1, c, n)) {
        k = nz - 2;
    } else {
        k = 0;
        while (y > at_zagl(z, ht, k + 1, c, n) && k < nz - 1) k = k + 1;
    }
    float x0 = at_zagl(z, ht, k, c, n), x1 = at_zagl(z, ht, k + 1, c, n);
    float f0 = f[(size_t)k * n + c], f1 = f[(size_t)(k + 1) * n + c];
    float a = (f1 - f0) / (x1 - x0);
    return f0 + a * (y - x0);
}

__device__ float at_cat(float ubot, float utop, float vbot, float vtop, float d11bot, float d11top,
                        float d12bot, float d12top, float d22bot, float d22top, float zbot, float ztop)
{
    float depth = fabsf(ztop - zbot);
    float dudz = (ubot - utop) / depth;
    float dvdz = (vbot - vtop) / depth;
    float vws = sqrtf(dudz * dudz + dvdz * dvdz);
    float dudx = (d11top / 2.0f + d11bot / 2.0f) / 2.0f;
    float dvdy = (d22top / 2.0f + d22bot / 2.0f) / 2.0f;
    float stretch = dudx - dvdy;
    float shear = (d12top + d12bot) / 2.0f;
    float def = sqrtf(stretch * stretch + shear * shear);
    float conv = -(dudx + dvdy);
    float ti = vws * (def + conv) * 1.0E+07f;
    if (ti != ti) ti = 0.0f;
    if (ti < 0.0f) ti = 0.0f;
    return ti;
}

// The 0-1500 m working column: this_x(bot:top), with this_x(top) replaced by its 1500 m value.
struct AtLayer {
    const float* z; const float* ht; const float* u; const float* v; const float* t; const float* p;
    int c, n, top;
    float zt, ut, vt, tt, pt;
};

__device__ __forceinline__ float at_h(const AtLayer& s, int i) { return i == s.top ? s.zt : at_zagl(s.z, s.ht, i, s.c, s.n); }
__device__ __forceinline__ float at_u(const AtLayer& s, int i) { return i == s.top ? s.ut : s.u[(size_t)i * s.n + s.c]; }
__device__ __forceinline__ float at_v(const AtLayer& s, int i) { return i == s.top ? s.vt : s.v[(size_t)i * s.n + s.c]; }
__device__ __forceinline__ float at_t(const AtLayer& s, int i) { return i == s.top ? s.tt : s.t[(size_t)i * s.n + s.c]; }
__device__ __forceinline__ float at_p(const AtLayer& s, int i) { return i == s.top ? s.pt : s.p[(size_t)i * s.n + s.c]; }

__device__ float at_wind(const AtLayer& s)
{
    float first = sqrtf(at_u(s, 0) * at_u(s, 0) + at_v(s, 0) * at_v(s, 0));
    float last = sqrtf(at_u(s, s.top) * at_u(s, s.top) + at_v(s, s.top) * at_v(s, s.top));
    float dynamic = (first + last) / 20.0f;
    if (dynamic > 2.0f) dynamic = 2.0f;
    dynamic = (dynamic + 3.0f) / 2.0f;
    dynamic = glibc_sinf(dynamic * AT_PI);
    return (dynamic + 1.0f) / 2.0f;
}

__device__ float at_thermodynamic(const AtLayer& s)
{
    float lapse = (at_t(s, 0) - at_t(s, s.top)) * 1000.0f;
    lapse = lapse / (at_h(s, s.top) - at_h(s, 0));
    float thermodynamic = lapse / 10.0f;
    thermodynamic = (thermodynamic + 3.0f) / 2.0f;
    thermodynamic = glibc_sinf(thermodynamic * AT_PI);
    return (thermodynamic + 1.0f) / 2.0f;
}

// tdx, tdy: WRF passes terrain_dx, terrain_dy, which nothing sets; woof passes 0 (the oracle's
// -finit-local-zero words).  min_uv_term and total_mw start from those zeros too (read only when nlayer = 1).
__device__ float at_mountain_wave(const AtLayer& s, float tdx, float tdy)
{
    float min_uv_term = 0.0f, total_mw = 0.0f;
    for (int i = 1; i <= s.top; ++i) {
        float u_term = ((at_u(s, i - 1) + at_u(s, i)) / 2.0f) * tdx;
        float v_term = ((at_v(s, i - 1) + at_v(s, i)) / 2.0f) * tdy;
        float this_uv_term = (u_term + v_term) * -1.0f;
        if (min_uv_term < 0.0f) min_uv_term = 0.0f;
        if (i == 1) {
            min_uv_term = this_uv_term;
        } else if (this_uv_term < min_uv_term) {
            min_uv_term = this_uv_term;
        }
        float lapse = (at_t(s, i - 1) - at_t(s, i)) * 1000.0f;
        lapse = lapse / fabsf(at_h(s, i) - at_h(s, i - 1));
        if (lapse > 0.0f) lapse = 0.0f;
        lapse = lapse * -1.0f;
        float this_total_mw = this_uv_term * lapse * 40000.0f;
        if (i == 1) {
            total_mw = this_total_mw;
        } else if (this_total_mw > total_mw) {
            total_mw = this_total_mw;
        }
    }
    float cross_terrain = min_uv_term * 500.0f;
    if (min_uv_term < 0.03f) cross_terrain = 0.0f;
    if (cross_terrain > 50.0f) cross_terrain = 50.0f;
    if (total_mw > 50.0f) total_mw = 50.0f;
    float wave = (total_mw * (cross_terrain / 50.0f)) + cross_terrain;
    return wave / 100.0f;
}

__device__ float at_trapped_wave(const AtLayer& s)
{
    float dudv = 0.0f, scale_fact = 0.0f;
    for (int i = 1; i <= s.top; ++i) {
        float du = at_u(s, i - 1) - at_u(s, i);
        float dv = at_v(s, i - 1) - at_v(s, i);
        float this_p = at_p(s, i) / 100.0f;
        if (this_p > 950.0f) scale_fact = 0.050000f;
        else if (this_p <= 950.0f && this_p > 925.0f) scale_fact = 0.040000f;
        else if (this_p <= 925.0f && this_p > 900.0f) scale_fact = 0.025000f;
        else if (this_p <= 900.0f && this_p > 850.0f) scale_fact = 0.010000f;
        else if (this_p <= 850.0f && this_p > 800.0f) scale_fact = 0.005000f;
        else if (this_p <= 800.0f && this_p > 750.0f) scale_fact = 0.002941f;
        else if (this_p <= 750.0f && this_p > 700.0f) scale_fact = 0.001923f;
        else if (this_p <= 700.0f && this_p > 650.0f) scale_fact = 0.001351f;
        else if (this_p <= 650.0f && this_p > 600.0f) scale_fact = 0.001000f;
        else if (this_p <= 600.0f) scale_fact = 0.000800f;
        float this_dudv = ((du * du) * (dv * dv)) * scale_fact;
        if (this_dudv > dudv) dudv = this_dudv;
    }
    float trapped = dudv;
    if (trapped > 1.0f) trapped = 1.0f;
    return trapped / 4.0f;
}

// turbulence_diagnostics on n columns of nz mass levels.  u, v, t, p, z, d11, d22, d12: (nz, n); ht: (n);
// turb: (7, n); llturb..llturbsvr: (n).  With deformation == 0 the tensors are WRF's never-computed zeros
// (diff_opt = 0) and d11/d22/d12 are not read.
extern "C" __global__
void afwa_turbulence(const float* u, const float* v, const float* t, const float* p, const float* z,
                     const float* ht, const float* d11, const float* d22, const float* d12,
                     float* turb, float* llturb, float* llturblgt, float* llturbmdt, float* llturbsvr,
                     int deformation, int nz, int n)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int layer = 0; layer < AT_LAYERS; ++layer) {
        float bot = at_layer_bot(layer), top = at_layer_top(layer);
        float ugrdtop = at_interp(z, ht, u, top, c, nz, n), ugrdbot = at_interp(z, ht, u, bot, c, nz, n);
        float vgrdtop = at_interp(z, ht, v, top, c, nz, n), vgrdbot = at_interp(z, ht, v, bot, c, nz, n);
        float d11top = 0.0f, d11bot = 0.0f, d12top = 0.0f, d12bot = 0.0f, d22top = 0.0f, d22bot = 0.0f;
        if (deformation) {
            d11top = at_interp(z, ht, d11, top, c, nz, n); d11bot = at_interp(z, ht, d11, bot, c, nz, n);
            d12top = at_interp(z, ht, d12, top, c, nz, n); d12bot = at_interp(z, ht, d12, bot, c, nz, n);
            d22top = at_interp(z, ht, d22, top, c, nz, n); d22bot = at_interp(z, ht, d22, bot, c, nz, n);
        }
        turb[(size_t)layer * n + c] = at_cat(ugrdbot, ugrdtop, vgrdbot, vgrdtop, d11bot, d11top,
                                             d12bot, d12top, d22bot, d22top, bot, top);
    }
    // the 0-1500 m layer: the first level above 1500 m AGL (WRF's search also reads memory level kme, whose
    // zagl is -ht, never above 1500 m)
    int top = 0;
    for (int k = 1; k < nz; ++k) {
        if (at_zagl(z, ht, k, c, n) > 1500.0f) { top = k; break; }
    }
    AtLayer s;
    s.z = z; s.ht = ht; s.u = u; s.v = v; s.t = t; s.p = p; s.c = c; s.n = n; s.top = top;
    s.zt = 1500.0f;
    s.tt = at_interp(z, ht, t, s.zt, c, nz, n);
    s.pt = at_interp(z, ht, p, s.zt, c, nz, n);
    s.ut = at_interp(z, ht, u, s.zt, c, nz, n);
    s.vt = at_interp(z, ht, v, s.zt, c, nz, n);
    float wind = at_wind(s);
    float therm = at_thermodynamic(s);
    float mtn_wave = at_mountain_wave(s, 0.0f, 0.0f);
    float tpd_wave = at_trapped_wave(s);
    float index = 1.0f - ((1.0f - wind) * (1.0f - therm) * (1.0f - mtn_wave) * (1.0f - tpd_wave));
    llturb[c] = index;
    float x = ((((index * 100.0f) - 30.0f) * 2.5f) * 0.01f);
    float lgt = ((x * x) * 0.75f) * 100.0f;
    if (index < 0.3f) lgt = 0.0f;
    if (lgt > 90.0f) lgt = 90.0f;
    llturblgt[c] = lgt;
    x = (((((index * 100.0f) - 35.0f) * 2.22222f) * 0.01f) * 0.75f);
    float mdt = (x * x) * 88.88888f;
    if (index < 0.35f) mdt = 0.0f;
    if (mdt > 70.0f) mdt = 70.0f;
    llturbmdt[c] = mdt;
    x = (((((index * 100.0f) - 40.0f) * 2.0f) * 0.01f) * 0.5f);
    float svr = (x * x) * 100.0f;
    if (index < 0.40f) svr = 0.0f;
    if (svr > 35.0f) svr = 35.0f;
    llturbsvr[c] = svr;
}

// The hex route's deformation tensors (WRF's defor11 = 2 du/dx, defor22 = 2 dv/dy, defor12 = du/dy + dv/dx) on
// the cell-centre winds, by Green-Gauss over the cell's edges: the face wind is the mean of the two cells'
// reconstructed winds, the outward unit normal is (cos angleEdge, sin angleEdge) in the cell's local east/north,
// signed by cellsOnEdge (glibc's cosf/sinf words on every backend).  A neighbour outside the n cells (a regional
// mesh's boundary, cellsOnCell = nCells + 1) gives the face the cell's own wind.  u, v: (nl, cell_stride)
// uReconstructZonal/Meridional; cells_on_cell, edges_on_cell: (max_edges, cell_stride) one-based; cells_on_edge:
// (2, edge_stride) one-based; angle, dv: (edge_stride); area: (n); d11, d22, d12: (nl, n).
extern "C" __global__
void afwa_turb_mesh_deformation(const float* u, const float* v, const int* cells_on_cell, const int* edges_on_cell,
                                const int* n_edges_on_cell, const int* cells_on_edge, const float* angle_edge,
                                const float* dv_edge, const float* area_cell, float* d11, float* d22, float* d12,
                                int nl, int n, int cell_stride, int edge_stride, int max_edges)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    int edges = n_edges_on_cell[c];
    if (edges > max_edges) edges = max_edges;
    for (int k = 0; k < nl; ++k) {
        float uc = u[(size_t)k * cell_stride + c], vc = v[(size_t)k * cell_stride + c];
        float dudx = 0.0f, dudy = 0.0f, dvdx = 0.0f, dvdy = 0.0f;
        for (int slot = 0; slot < edges; ++slot) {
            int other = cells_on_cell[(size_t)slot * cell_stride + c] - 1;
            int edge = edges_on_cell[(size_t)slot * cell_stride + c] - 1;
            if (edge < 0) continue;
            if (other < 0 || other >= n) other = c;
            float sign = cells_on_edge[edge] - 1 == c ? 1.0f : -1.0f;
            float length = dv_edge[edge] * sign;
            float nx = glibc_cosf(angle_edge[edge]) * length, ny = glibc_sinf(angle_edge[edge]) * length;
            float uf = 0.5f * (uc + u[(size_t)k * cell_stride + other]);
            float vf = 0.5f * (vc + v[(size_t)k * cell_stride + other]);
            dudx += uf * nx; dudy += uf * ny; dvdx += vf * nx; dvdy += vf * ny;
        }
        float area = area_cell[c];
        size_t at = (size_t)k * n + c;
        d11[at] = 2.0f * (dudx / area);
        d22[at] = 2.0f * (dvdy / area);
        d12[at] = dudy / area + dvdx / area;
    }
}
