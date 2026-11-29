extern "C" __global__ void average_mass_faces(
    const float* mu, float* out, int ny, int nx, int yface) {
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    int width = nx + (yface ? 0 : 1);
    int height = ny + (yface ? 1 : 0);
    if (at >= width * height) return;
    int j = at / width;
    int i = at - j * width;
    int jj = j % ny;
    int ii = i % nx;
    int other_j = yface ? (jj + ny - 1) % ny : jj;
    int other_i = yface ? ii : (ii + nx - 1) % nx;
    out[at] = __fmul_rn(0.5f, __fadd_rn(mu[jj * nx + ii],
                                      mu[other_j * nx + other_i]));
}

// ieva.stage_face_masses in one launch: mux (ny, nx+1) for the first
// ny*(nx+1) threads, then muy (ny+1, nx).  Every face takes
// average_mass_faces' word; on a bounded axis (edge_x / edge_y) the two
// boundary faces take the boundary cell's mass instead, the words of the
// four slice copies that used to follow the two averaging launches.
extern "C" __global__ void stage_mass_faces(
    const float* mu, float* mux, float* muy, int ny, int nx, int edge_x,
    int edge_y) {
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    const int xfaces = ny * (nx + 1);
    if (at < xfaces) {
        const int j = at / (nx + 1);
        const int i = at - j * (nx + 1);
        if (edge_x && (i == 0 || i == nx)) {
            mux[at] = mu[j * nx + (i == 0 ? 0 : nx - 1)];
            return;
        }
        const int ii = i % nx;
        const int other_i = (ii + nx - 1) % nx;
        mux[at] = __fmul_rn(0.5f, __fadd_rn(mu[j * nx + ii],
                                          mu[j * nx + other_i]));
        return;
    }
    at -= xfaces;
    if (at >= (ny + 1) * nx) return;
    const int j = at / nx;
    const int i = at - j * nx;
    if (edge_y && (j == 0 || j == ny)) {
        muy[at] = mu[(j == 0 ? 0 : ny - 1) * nx + i];
        return;
    }
    const int jj = j % ny;
    const int other_j = (jj + ny - 1) % ny;
    muy[at] = __fmul_rn(0.5f, __fadd_rn(mu[jj * nx + i],
                                      mu[other_j * nx + i]));
}

// The strict (GPUWM_WRF_EXACT) form of stage_mass_faces, WRF calc_mu_uv:
// 0.5*(((mp + mp_w) + mb) + mb_w) with the west (south) neighbour wrapped,
// face nx (ny) the copy of face 0, and on a bounded axis the boundary
// faces 0.5*(((m + m) + b) + b) of the boundary cell -- the words of the
// roll/concatenate chain in ieva.stage_face_masses, one rounding each.
extern "C" __global__ void stage_mass_faces_wrf(
    const float* mp, const float* mb, float* mux, float* muy, int ny, int nx,
    int edge_x, int edge_y) {
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    const int xfaces = ny * (nx + 1);
    int a, b;
    float* out;
    if (at < xfaces) {
        const int j = at / (nx + 1);
        const int i = at - j * (nx + 1);
        out = mux + at;
        if (edge_x && (i == 0 || i == nx)) {
            a = b = j * nx + (i == 0 ? 0 : nx - 1);
        } else {
            const int ii = i % nx;
            a = j * nx + ii;
            b = j * nx + (ii + nx - 1) % nx;
        }
    } else {
        at -= xfaces;
        if (at >= (ny + 1) * nx) return;
        const int j = at / nx;
        const int i = at - j * nx;
        out = muy + at;
        if (edge_y && (j == 0 || j == ny)) {
            a = b = (j == 0 ? 0 : ny - 1) * nx + i;
        } else {
            const int jj = j % ny;
            a = jj * nx + i;
            b = ((jj + ny - 1) % ny) * nx + i;
        }
    }
    *out = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(__fadd_rn(mp[a], mp[b]), mb[a]),
                                     mb[b]));
}
