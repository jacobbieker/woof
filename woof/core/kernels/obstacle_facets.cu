// Facet energy balance on resolved obstacles (woof's opt-in
// obstacle_heat_opt = 2, with obstacle_opt = 1 or 2; not WRF, which has no
// resolved-building surface energy balance).  Composes obstacle_heat.cu for
// BEP+BEM's flux_flat (the roofs' Louis law, word for word).
//
// A facet is one surface between a fluid cell and a solid cell beside it
// (x-, x+, y-, y+: a facade) or below it (a roof), the faces
// obstacle_heat_opt = 1 heats.  Each carries a 1-D slab of nl equal layers
// with nn = nl + 1 temperature nodes: node 0 is the skin (the outside
// surface), node nl the inside surface.  The temperatures are held as a
// float32 pair (hi + lo, renormalised after every update) so that a step's
// increment, often far below one float32 word of 300 K, is kept.
//
// obstacle_facet_heat (every RK stage, after advection): one thread per
// heated cell.  Each facet's skin temperature becomes a potential
// temperature with the cell's Exner function and drives the sensible flux:
//   roofs    BEP+BEM flux_flat's sensible part (Louis 1979, with its
//            stability functions) over the cell's half height;
//   facades  the same Louis law, neutral (buoyancy acts along a wall, not
//            across it), over half the wall-normal spacing, from the wind
//            along the wall: x facades (v, w), y facades (u, w).
// The coupled theta tendency is obstacle_heat's.  The facet's real heat
// flux, positive into the surface (sf times Exner, W m-2), is written to
// hflux for the slab step.
//
// obstacle_facet_step (once per model step, after the last RK stage, whose
// fluxes are the ones the air took over the whole step): one thread per
// facet, a backward-Euler step of the slab for its increments d:
//   (c_i/dt + sum g) d_i - g d_(i-1) - g d_(i+1) = r_i
// c_i = C h per node (C h / 2 at both surfaces), g = k / h, r_i the explicit
// conduction plus the surface terms: at the skin
//   q_sw + hflux + eps (lw_in - v sigma T0^4),  the emission linearised
//   implicitly (4 eps v sigma T0^3 on the diagonal), v = lw_view the
//   facet's view of the sky and ground (the rest of its hemisphere is other
//   walls, taken at its own temperature, so that exchange nets to zero);
// at the inside surface h_in (T_in - T_nl), implicit.  Summing the rows
// telescopes the conduction away, so sum c_i d_i = dt (q_surf + q_inside)
// with q_surf and q_inside the fluxes written out: the slab stores exactly
// the heat its two surfaces take.  The Thomas sweep keeps its factors in
// the work array (no local memory).  Every operation rounds to nearest,
// no contraction, so the default and strict builds give the same words.

#define OBF_SIGMA 5.67e-8f

// The neutral Louis law (flux_flat with fm = fh = 1): sf = rho cp a^2 U
// (theta - theta_s) / rr, a = vk / ln(zz / z0), U >= 0.01 m/s.
__device__ float obf_flux_neutral(float zz, float z0, float ut, float pt,
                                  float ptg, float da) {
    const float rr = 0.74f;
    float utot = fmaxf(ut, 0.01f);
    float aa = __fdiv_rn(OBH_VK, gfk_log(__fdiv_rn(zz, z0)));
    float aau = __fmul_rn(__fmul_rn(aa, aa), utot);
    float fbpt = -__fdiv_rn(__fmul_rn(aau, __fsub_rn(pt, ptg)), rr);
    return __fmul_rn(__fmul_rn(-fbpt, da), OBH_CP_U);
}

extern "C" __global__ void obstacle_facet_heat(
    int ncell, int nx, int ny, int nn, int thb_3d, int theta_m, float dx,
    float dy, float dt, float z0,
    const int *cell, const int *slot_face, const float *dzc,
    const float *t_hi, const float *t_lo,
    const float *thb, const float *thp, const float *qv,
    const float *p, const float *alt, const float *u, const float *v,
    const float *w, const float *dnw, const float *msft, int divides_msft,
    float *rth_t, float *hflux) {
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
    float wa = __fmul_rn(0.5f, __fadd_rn(w[(k * ny + j) * nx + i], w[((k + 1) * ny + j) * nx + i]));
    float along_x = __fsqrt_rn(__fadd_rn(__fmul_rn(va, va), __fmul_rn(wa, wa)));
    float along_y = __fsqrt_rn(__fadd_rn(__fmul_rn(ua, ua), __fmul_rn(wa, wa)));
    float dz = dzc[n];
    float sx = 0.0f, sy = 0.0f, sr = 0.0f;
    for (int f = 0; f < 5; ++f) {
        int face = slot_face[5 * n + f];
        if (face < 0) continue;
        float t_s = __fadd_rn(t_hi[face * nn], t_lo[face * nn]);
        float theta_s = __fdiv_rn(t_s, exner);
        float s;
        if (f < 2) s = obf_flux_neutral(__fmul_rn(0.5f, dx), z0, along_x, theta, theta_s, da);
        else if (f < 4) s = obf_flux_neutral(__fmul_rn(0.5f, dy), z0, along_y, theta, theta_s, da);
        else s = obh_flux_flat(dz, z0, ua, va, theta, theta_s, da);
        hflux[face] = __fmul_rn(s, exner);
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

// a + b as an unevaluated pair (Knuth's TwoSum): hi + lo == a + b exactly.
__device__ void obf_two_sum(float a, float b, float *hi, float *lo) {
    float s = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
    *hi = s;
    *lo = e;
}

// T_a - T_b of two pair temperatures, rounded once more than the pair.
__device__ float obf_diff(const float *hi, const float *lo, int a, int b) {
    return __fadd_rn(__fsub_rn(hi[a], hi[b]), __fsub_rn(lo[a], lo[b]));
}

extern "C" __global__ void obstacle_facet_step(
    int nface, int nn, float dt, float t_in,
    const float *thick, const float *cond, const float *heatcap,
    const float *emis, const float *h_in, const float *q_sw,
    const float *lw_in, const float *lw_view, int lw_on, const float *hflux,
    float *t_hi, float *t_lo, float *work_c, float *work_d,
    float *q_surf, float *q_inside) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nface) return;
    int nl = nn - 1;
    float *hi = t_hi + f * nn;
    float *lo = t_lo + f * nn;
    float *cp_ = work_c + f * nn;
    float *dp_ = work_d + f * nn;
    float h = __fdiv_rn(thick[f], (float)nl);
    float g = __fdiv_rn(cond[f], h);
    float c_full = __fdiv_rn(__fmul_rn(heatcap[f], h), dt);
    float c_half = __fmul_rn(0.5f, c_full);
    float t0 = __fadd_rn(hi[0], lo[0]);
    float source = __fadd_rn(q_sw[f], hflux[f]);
    float lin = 0.0f;
    if (lw_on) {
        float t3 = __fmul_rn(__fmul_rn(t0, t0), t0);
        float sv = __fmul_rn(OBF_SIGMA, lw_view[f]);
        float emit = __fmul_rn(__fmul_rn(sv, t3), t0);
        source = __fadd_rn(source, __fmul_rn(emis[f], __fsub_rn(lw_in[f], emit)));
        lin = __fmul_rn(__fmul_rn(4.0f, __fmul_rn(emis[f], sv)), t3);
    }
    float hin = h_in[f];
    float inside = __fmul_rn(hin, __fsub_rn(__fsub_rn(t_in, hi[nl]), lo[nl]));
    // Forward sweep: row i is -g d_(i-1) + b_i d_i - g d_(i+1) = r_i.
    for (int i = 0; i < nn; ++i) {
        float b, r;
        if (i == 0) {
            b = __fadd_rn(__fadd_rn(c_half, g), lin);
            r = __fadd_rn(__fmul_rn(g, obf_diff(hi, lo, 1, 0)), source);
        } else if (i == nl) {
            b = __fadd_rn(__fadd_rn(c_half, g), hin);
            r = __fadd_rn(__fmul_rn(g, obf_diff(hi, lo, i - 1, i)), inside);
        } else {
            b = __fadd_rn(c_full, __fmul_rn(2.0f, g));
            r = __fadd_rn(__fmul_rn(g, obf_diff(hi, lo, i - 1, i)),
                          __fmul_rn(g, obf_diff(hi, lo, i + 1, i)));
        }
        if (i > 0) {
            // b_i - (-g) c'_(i-1), r_i - (-g) d'_(i-1)
            b = __fadd_rn(b, __fmul_rn(g, cp_[i - 1]));
            r = __fadd_rn(r, __fmul_rn(g, dp_[i - 1]));
        }
        cp_[i] = __fdiv_rn(-g, b);
        dp_[i] = __fdiv_rn(r, b);
    }
    // Back substitution: d_i = d'_i - c'_i d_(i+1); work_d holds d.
    for (int i = nl - 1; i >= 0; --i)
        dp_[i] = __fsub_rn(dp_[i], __fmul_rn(cp_[i], dp_[i + 1]));
    float d0 = dp_[0], dl = dp_[nl];
    for (int i = 0; i < nn; ++i) {
        float s, e;
        obf_two_sum(hi[i], dp_[i], &s, &e);
        float lo2 = __fadd_rn(lo[i], e);
        obf_two_sum(s, lo2, &hi[i], &lo[i]);
    }
    q_surf[f] = __fsub_rn(source, __fmul_rn(lin, d0));
    q_inside[f] = __fsub_rn(inside, __fmul_rn(hin, dl));
}

// ---- Rays on the obstacle mask (the facets' shading and view factors) ----
//
// obf_march walks a ray from (x, y, z) (m from the domain's corner, z above
// ground) along the unit direction d in steps of ds over the solid mask
// (nz, ny, nx; the base-state level heights zw (nz + 1, ny, nx) above
// ground) and returns 0 when it leaves to the sky (above ztop, the tallest
// solid layer's top), 1 when it reaches the ground and 2 when it enters a
// solid cell.  A periodic axis wraps.  Beyond an open side (or after
// max_steps) the ground is taken flat and bare: a falling ray reaches it
// (1), any other ray the sky (0).  Every operation rounds to nearest, no contraction.
__device__ int obf_march(float x, float y, float z, float dxr, float dyr,
                         float dzr, int nx, int ny, int nz, float dx,
                         float dy, float ds, float ztop, int max_steps,
                         int periodic_x, int periodic_y,
                         const unsigned char *solid, const float *zw) {
    float lx = __fmul_rn(dx, (float)nx), ly = __fmul_rn(dy, (float)ny);
    int k = 0;
    for (int s = 1; s <= max_steps; ++s) {
        float t = __fmul_rn(ds, (float)s);
        float px = __fadd_rn(x, __fmul_rn(t, dxr));
        float py = __fadd_rn(y, __fmul_rn(t, dyr));
        float pz = __fadd_rn(z, __fmul_rn(t, dzr));
        if (pz < 0.0f) return 1;
        if (pz >= ztop) return 0;
        if (periodic_x) px = __fsub_rn(px, __fmul_rn(lx, floorf(__fdiv_rn(px, lx))));
        if (periodic_y) py = __fsub_rn(py, __fmul_rn(ly, floorf(__fdiv_rn(py, ly))));
        int i = (int)floorf(__fdiv_rn(px, dx));
        int j = (int)floorf(__fdiv_rn(py, dy));
        if (i < 0 || i >= nx) {
            if (!periodic_x) return dzr < 0.0f ? 1 : 0;
            i = min(max(i, 0), nx - 1);
        }
        if (j < 0 || j >= ny) {
            if (!periodic_y) return dzr < 0.0f ? 1 : 0;
            j = min(max(j, 0), ny - 1);
        }
        int col = j * nx + i;
        int plane = nx * ny;
        if (k > nz - 1) k = nz - 1;
        while (k > 0 && pz < zw[k * plane + col]) --k;
        while (k < nz - 1 && pz >= zw[(k + 1) * plane + col]) ++k;
        if (solid[k * plane + col]) return 2;
    }
    return dzr < 0.0f ? 1 : 0;
}

// One thread per (facet, direction): dirs (5, ndir, 3) per slot, in the
// grid frame; code[f * ndir + d] = obf_march's answer.
extern "C" __global__ void obstacle_facet_rays(
    int nface, int ndir, int nx, int ny, int nz, float dx, float dy,
    float ds, float ztop, int max_steps, int periodic_x, int periodic_y,
    const float *origin, const int *slot, const float *dirs,
    const unsigned char *solid, const float *zw, unsigned char *code) {
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= nface * ndir) return;
    int f = t / ndir, d = t - f * ndir;
    const float *v = dirs + (slot[f] * ndir + d) * 3;
    code[t] = (unsigned char)obf_march(
        origin[3 * f], origin[3 * f + 1], origin[3 * f + 2], v[0], v[1],
        v[2], nx, ny, nz, dx, dy, ds, ztop, max_steps, periodic_x,
        periodic_y, solid, zw);
}

// The absorbed shortwave of every facet (W m-2), one thread per facet:
//   (1 - albedo) (dni cos_i lit + dif f_sky + alb_g (dir_h + dif) f_ground)
// with the sun's unit vector at the facet's column (sun (ncolumn, 3), grid
// frame, up > 0), dni = dir_h / sun_up, cos_i = n . sun, lit from a ray
// towards the sun.  dir_h, dif and alb_g are per column too (the column of
// the facet's air cell).
extern "C" __global__ void obstacle_facet_sun(
    int nface, int nx, int ny, int nz, float dx, float dy, float ds,
    float ztop, int max_steps, int periodic_x, int periodic_y,
    const float *sun, const float *origin, const int *slot,
    const int *column, const float *albedo, const float *f_sky,
    const float *f_ground, const float *dir_h, const float *dif,
    const float *alb_g, const unsigned char *solid, const float *zw,
    float *q_sw, unsigned char *lit_out) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nface) return;
    int s = slot[f];
    int c = column[f];
    float sx = sun[3 * c], sy = sun[3 * c + 1], sz = sun[3 * c + 2];
    float cosi = s == 0 ? sx : s == 1 ? -sx : s == 2 ? sy : s == 3 ? -sy : sz;
    int lit = 0;
    if (sz > 0.0f && cosi > 0.0f)
        lit = obf_march(origin[3 * f], origin[3 * f + 1], origin[3 * f + 2],
                        sx, sy, sz, nx, ny, nz, dx, dy, ds, ztop, max_steps,
                        periodic_x, periodic_y, solid, zw) == 0;
    float beam = 0.0f;
    if (lit) beam = __fmul_rn(__fdiv_rn(dir_h[c], sz), cosi);
    float sky = __fmul_rn(dif[c], f_sky[f]);
    float ground = __fmul_rn(__fmul_rn(alb_g[c], __fadd_rn(dir_h[c], dif[c])), f_ground[f]);
    q_sw[f] = __fmul_rn(__fsub_rn(1.0f, albedo[f]), __fadd_rn(__fadd_rn(beam, sky), ground));
    if (lit_out) lit_out[f] = (unsigned char)lit;
}

// The facets on a hex (MPAS Voronoi) mesh, woof.hex.obstacles: one thread
// per heated (layer, cell), flat k * ncells + c, with nslot slots (slot s <
// max_edges the facade across the cell's s-th edge, slot max_edges the
// roof below), as obstacle_heat_mesh.  slot_face holds each slot's facet
// (-1 none), dist each facade's wall-normal distance (half dcEdge).  The
// wind is the cell's horizontal speed in MPAS's kinetic-energy form; the
// facades take the neutral Louis law over dist, the roof flux_flat over dz.
// The coupled rho_zz theta_m tendency is obstacle_heat_mesh's; each facet's
// real heat flux (sf times Exner, positive into the surface) goes to hflux.
extern "C" __global__ void obstacle_facet_heat_mesh(
    int ncell, int nslot, int ncells, int nedges, int max_edges,
    int qv_present, int nn, float z0, float rvord, float cp,
    const int *cell, const int *slot_face, const float *aov,
    const float *dist, const float *dzc, const float *t_hi,
    const float *t_lo, const int *edges_on_cell, const int *n_edges_on_cell,
    const float *ke_weight, const float *u, const float *theta_m,
    const float *qv, const float *exner, const float *rho_zz,
    const float *zz, float *tend, float *hflux) {
    int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= ncell) return;
    int idx = cell[n];
    int k = idx / ncells;
    int c = idx - k * ncells;
    float moist = 1.0f;
    if (qv_present) moist = __fadd_rn(1.0f, __fmul_rn(rvord, qv[idx]));
    float theta = __fdiv_rn(theta_m[idx], moist);
    float da = __fmul_rn(rho_zz[idx], zz[idx]);
    float vsq = 0.0f;
    for (int s = 0; s < n_edges_on_cell[c]; ++s) {
        int e = edges_on_cell[c * max_edges + s];
        float ue = u[k * nedges + e];
        vsq = __fadd_rn(vsq, __fmul_rn(ke_weight[c * max_edges + s], __fmul_rn(ue, ue)));
    }
    float speed = __fsqrt_rn(vsq);
    float ex = exner[idx];
    float dz = dzc[n];
    float total = 0.0f;
    for (int f = 0; f < nslot; ++f) {
        int face = slot_face[nslot * n + f];
        if (face < 0) continue;
        float t_s = __fadd_rn(t_hi[face * nn], t_lo[face * nn]);
        float theta_s = __fdiv_rn(t_s, ex);
        float s = f < max_edges
            ? obf_flux_neutral(dist[nslot * n + f], z0, speed, theta, theta_s, da)
            : obh_flux_flat(dz, z0, speed, 0.0f, theta, theta_s, da);
        hflux[face] = __fmul_rn(s, ex);
        total = __fadd_rn(total, __fmul_rn(s, aov[nslot * n + f]));
    }
    float rate = __fdiv_rn(__fmul_rn(moist, total), __fmul_rn(zz[idx], cp));
    tend[idx] = __fsub_rn(tend[idx], rate);
}

// ---- Rays over a hex (Voronoi) mesh's obstacle mask ----------------------
//
// Positions are metres relative to a reference point X0 = R up0 on the
// sphere (float32 keeps millimetres across a city).  A point P's height
// above the sphere is num / (sqrt(R^2 + num) + R), num = 2 R up0.P + |P|^2,
// evaluated without cancellation; its column is the cell whose centre (cell, relative
// to X0, all on the sphere) is nearest, found by walking from the last
// column to nearer neighbours.  obf_march_mesh returns 0 (sky: above ztop),
// 1 (the ground) or 2 (a solid cell); on a boundary column (a limited-area
// mesh's edge) a falling ray reaches the ground and any other the sky.
__device__ float obf_height(float px, float py, float pz, float ux, float uy,
                            float uz, float radius) {
    float up = __fadd_rn(__fadd_rn(__fmul_rn(ux, px), __fmul_rn(uy, py)), __fmul_rn(uz, pz));
    float pp = __fadd_rn(__fadd_rn(__fmul_rn(px, px), __fmul_rn(py, py)), __fmul_rn(pz, pz));
    float num = __fadd_rn(__fmul_rn(__fmul_rn(2.0f, radius), up), pp);
    // |X0 + P| - R = num / (sqrt(R^2 + num) + R): no cancellation at any
    // radius (a test sphere of tens of metres or the Earth).
    float root = __fsqrt_rn(__fadd_rn(__fmul_rn(radius, radius), num));
    return __fdiv_rn(num, __fadd_rn(root, radius));
}

__device__ int obf_march_mesh(float ox, float oy, float oz, float dxr,
                              float dyr, float dzr, int start, int ncells,
                              int nlev, int max_edges, float ds, float ztop,
                              int max_steps, float ux, float uy, float uz,
                              float radius, const float *centre,
                              const int *cells_on_cell,
                              const int *n_edges_on_cell,
                              const unsigned char *boundary,
                              const unsigned char *solid, const float *zw) {
    int c = start;
    int k = 0;
    float fall = __fadd_rn(__fadd_rn(__fmul_rn(ux, dxr), __fmul_rn(uy, dyr)), __fmul_rn(uz, dzr));
    for (int s = 1; s <= max_steps; ++s) {
        float t = __fmul_rn(ds, (float)s);
        float px = __fadd_rn(ox, __fmul_rn(t, dxr));
        float py = __fadd_rn(oy, __fmul_rn(t, dyr));
        float pz = __fadd_rn(oz, __fmul_rn(t, dzr));
        float h = obf_height(px, py, pz, ux, uy, uz, radius);
        if (h < 0.0f) return 1;
        if (h >= ztop) return 0;
        // Walk to the nearest centre (a few neighbour hops per step).
        for (int hop = 0; hop < 64; ++hop) {
            float bx = __fsub_rn(px, centre[3 * c]);
            float by = __fsub_rn(py, centre[3 * c + 1]);
            float bz = __fsub_rn(pz, centre[3 * c + 2]);
            float best = __fadd_rn(__fadd_rn(__fmul_rn(bx, bx), __fmul_rn(by, by)), __fmul_rn(bz, bz));
            int next = c;
            for (int e = 0; e < n_edges_on_cell[c]; ++e) {
                int n = cells_on_cell[c * max_edges + e];
                if (n < 0 || n >= ncells) continue;
                float qx = __fsub_rn(px, centre[3 * n]);
                float qy = __fsub_rn(py, centre[3 * n + 1]);
                float qz = __fsub_rn(pz, centre[3 * n + 2]);
                float d = __fadd_rn(__fadd_rn(__fmul_rn(qx, qx), __fmul_rn(qy, qy)), __fmul_rn(qz, qz));
                if (d < best) { best = d; next = n; }
            }
            if (next == c) break;
            c = next;
        }
        if (boundary[c]) return fall < 0.0f ? 1 : 0;
        if (k > nlev - 1) k = nlev - 1;
        while (k > 0 && h < zw[k * ncells + c]) --k;
        while (k < nlev - 1 && h >= zw[(k + 1) * ncells + c]) ++k;
        if (solid[k * ncells + c]) return 2;
    }
    return fall < 0.0f ? 1 : 0;
}

// One thread per (facet, direction): the cosine-weighted hemisphere about
// the facet's normal n, first tangent t1 (frame: n then t1 per facet), in
// rings (sin theta = sqrt((r + 1/2) / rings)) by equal azimuths (their
// cosines and sines from the host, (a + 1/2) 2 pi / azimuths).
extern "C" __global__ void obstacle_facet_rays_mesh(
    int nface, int rings, int azimuths, int ncells, int nlev, int max_edges,
    float ds, float ztop, int max_steps, float ux, float uy, float uz,
    float radius, const float *origin, const float *frame,
    const int *column, const float *centre, const int *cells_on_cell,
    const int *n_edges_on_cell, const unsigned char *boundary,
    const unsigned char *solid, const float *zw, const float *cos_phi,
    const float *sin_phi, unsigned char *code) {
    int ndir = rings * azimuths;
    int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= nface * ndir) return;
    int f = t / ndir, d = t - f * ndir;
    int r = d / azimuths, a = d - r * azimuths;
    const float *fr = frame + 6 * f;
    float nx = fr[0], ny = fr[1], nz = fr[2];
    float t1x = fr[3], t1y = fr[4], t1z = fr[5];
    float t2x = __fsub_rn(__fmul_rn(ny, t1z), __fmul_rn(nz, t1y));
    float t2y = __fsub_rn(__fmul_rn(nz, t1x), __fmul_rn(nx, t1z));
    float t2z = __fsub_rn(__fmul_rn(nx, t1y), __fmul_rn(ny, t1x));
    float s2 = __fdiv_rn(__fadd_rn((float)r, 0.5f), (float)rings);
    float st = __fsqrt_rn(s2), ct = __fsqrt_rn(__fsub_rn(1.0f, s2));
    float cp = cos_phi[a], sp = sin_phi[a];
    float dx = __fadd_rn(__fmul_rn(ct, nx), __fmul_rn(st, __fadd_rn(__fmul_rn(cp, t1x), __fmul_rn(sp, t2x))));
    float dy = __fadd_rn(__fmul_rn(ct, ny), __fmul_rn(st, __fadd_rn(__fmul_rn(cp, t1y), __fmul_rn(sp, t2y))));
    float dz = __fadd_rn(__fmul_rn(ct, nz), __fmul_rn(st, __fadd_rn(__fmul_rn(cp, t1z), __fmul_rn(sp, t2z))));
    code[t] = (unsigned char)obf_march_mesh(
        origin[3 * f], origin[3 * f + 1], origin[3 * f + 2], dx, dy, dz,
        column[f], ncells, nlev, max_edges, ds, ztop, max_steps, ux, uy, uz,
        radius, centre, cells_on_cell, n_edges_on_cell, boundary, solid, zw);
}

// The absorbed shortwave of every hex facet, as obstacle_facet_sun: sun
// (ncolumn, 3) the unit vector towards the sun at each column and up
// (ncolumn, 3) the column's local vertical, both in the mesh's frame.
extern "C" __global__ void obstacle_facet_sun_mesh(
    int nface, int ncells, int nlev, int max_edges, float ds, float ztop,
    int max_steps, float ux, float uy, float uz, float radius,
    const float *sun, const float *up, const float *origin,
    const float *frame, const int *column, const float *albedo,
    const float *f_sky, const float *f_ground, const float *dir_h,
    const float *dif, const float *alb_g, const float *centre,
    const int *cells_on_cell, const int *n_edges_on_cell,
    const unsigned char *boundary, const unsigned char *solid,
    const float *zw, float *q_sw, unsigned char *lit_out) {
    int f = blockDim.x * blockIdx.x + threadIdx.x;
    if (f >= nface) return;
    int c = column[f];
    float sx = sun[3 * c], sy = sun[3 * c + 1], sz = sun[3 * c + 2];
    float cz = __fadd_rn(__fadd_rn(__fmul_rn(sx, up[3 * c]), __fmul_rn(sy, up[3 * c + 1])),
                         __fmul_rn(sz, up[3 * c + 2]));
    const float *fr = frame + 6 * f;
    float cosi = __fadd_rn(__fadd_rn(__fmul_rn(sx, fr[0]), __fmul_rn(sy, fr[1])), __fmul_rn(sz, fr[2]));
    int lit = 0;
    if (cz > 0.0f && cosi > 0.0f)
        lit = obf_march_mesh(origin[3 * f], origin[3 * f + 1], origin[3 * f + 2],
                             sx, sy, sz, c, ncells, nlev, max_edges, ds, ztop,
                             max_steps, ux, uy, uz, radius, centre,
                             cells_on_cell, n_edges_on_cell, boundary, solid,
                             zw) == 0;
    float beam = 0.0f;
    if (lit) beam = __fmul_rn(__fdiv_rn(dir_h[c], cz), cosi);
    float sky = __fmul_rn(dif[c], f_sky[f]);
    float ground = __fmul_rn(__fmul_rn(alb_g[c], __fadd_rn(dir_h[c], dif[c])), f_ground[f]);
    q_sw[f] = __fmul_rn(__fsub_rn(1.0f, albedo[f]), __fadd_rn(__fadd_rn(beam, sky), ground));
    if (lit_out) lit_out[f] = (unsigned char)lit;
}
