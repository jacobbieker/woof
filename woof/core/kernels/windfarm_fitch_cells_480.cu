// WRF v4.8.0's windfarm_induction = 1 branch of the Fitch wind-farm drag
// (phys/module_wind_fitch.F at c9d69bf7f105, the axial induction
// correction; byte-identical in v4.8.1) on columns of unequal area.
// Public domain, plus the Fraunhofer IWES MIT notice for the induction lines
// (tools/wind_mav_wrf471_oracle/fraunhofer_license.txt).
//
//   fitch_induction_cells  fitch_column_cells (windfarm_fitch_cells.cu) with
//                          the hub speed corrected back to free stream
//                          before the coefficients are read, as WRF's
//                          wind_fitch_480 fitch_induction_480 does it.
//
// Per turbine, after WRF's hub-height speed V0 (fitch_column's steps 1-2):
//   * the hub-level wind direction, angle = atan(vh/uh) with uh, vh the
//     means of the two mass levels about the hub;
//   * L = dx*min(|1/cos(angle)|, |1/sin(angle)|), the length of the cell
//     along the wind (Vollmer et al. 2024, WES 9, 1689-1693);
//   * a first guess a = 0.25*A/(D*L), speed V = V0/(1-a)**n with n the
//     column's turbine count, then Ct(V); a = 0.5*(1-sqrt(1-Ct))*A/(D*L),
//     scale = (1-a)**n, V = V0/scale, and the coefficients again at V.  Ct is
//     held in [1e-4, 0.9999] on this branch (WRF's clamp);
//   * the power, the layer speeds and the momentum winds are divided by
//     scale (u/scale, |V_k|/scale) before WRF's own drag and TKE lines;
//   * THRUST = 0.5*1.23*V**2*A*Ct per turbine, summed over the column (N).
//
// THE CELL.  WRF's dx is the side of a square cell aligned with the grid; a
// column of an unstructured mesh takes dx_col = sqrt(area) (the side of the
// square of its area) and the angle of the zonal/meridional wind.  A column
// whose area word is float32(dx)*float32(dx) has sqrt(area) == dx, so with
// grid-relative winds it reproduces wind_fitch_480's words.
//
// Deviations from WRF, each where WRF reads an undefined value or forms a
// NaN; elsewhere every statement is WRF's, in WRF's order:
//   * fitch_column's (windfarm_fitch.cu): a hub below the first mass level
//     or above the top one, and the clipped layer offsets; for the
//     direction, below the first mass level both levels about the hub are
//     the first, above the top both are the top;
//   * uh = vh = 0 (atan(0/0)): angle = 0.
//
// Squares are products (gfortran folds **2.), cubes glibc's powf (REAL**3.),
// (1-a)**n WRF's integer power by squaring, atan a binary64 series rounded
// once (wind_fitch_480.cu's), sin/cos glibc 2.43's.  Compiled after
// windfarm_fitch.cu (wf_layer_area) with -fmad=false --ftz=false.

__device__ double wfi_atan_series(double x)
{
    double ax = fabs(x), offset = 0.0;
    bool inv = ax > 1.0;
    if (inv) ax = 1.0 / ax;
    if (ax > 0.4142135623730950488) {
        ax = (ax - 1.0) / (ax + 1.0);
        offset = 0.7853981633974483096;
    }
    double term = ax, sum = ax, xx = ax * ax;
    for (int n = 1; n <= 36; ++n) {
        term = -term * xx;
        sum = sum + term / double(2 * n + 1);
    }
    sum = offset + sum;
    if (inv) sum = 1.5707963267948966192 - sum;
    return copysign(sum, x);
}

__device__ __forceinline__ real wfi_powi(real x, int n)
{
    real y = 1.0f;
    for (;;) {
        if (n & 1) y = y * x;
        n >>= 1;
        if (!n) return y;
        x = x * x;
    }
}

__device__ __forceinline__ real wfi_cube(real x) { return gfk_pow(x, 3.0f); }

__device__ __forceinline__ real wfi_speed(const real *u, const real *v,
                                          size_t i)
{
    return __fsqrt_rn(u[i] * u[i] + v[i] * v[i]);
}

// dragcof (wind_fitch_480.cu f480_drag with the clamp on).
__device__ void wfi_drag(real s, const real *ws, const real *tc,
                         const real *tp, int nv, real stc1, real stc2,
                         real area, real factor, real &tk, real &pc,
                         real &ct)
{
    int k = 1;
    for (; k < nv; ++k) if (ws[k] > s) break;
    if (s <= ws[0]) ct = stc1;
    else if (s >= ws[nv - 1]) ct = stc2;
    else ct = tc[k - 1] + (tc[k] - tc[k - 1]) / (ws[k] - ws[k - 1])
                          * (s - ws[k - 1]);
    ct = fmaxf(fminf(ct, 0.9999f), 0.0001f);
    pc = 0.0f;
    if (s > ws[0] && s < ws[nv - 1]) {
        real x = ws[k - 1], y = ws[k];
        real f1 = 1000.0f / (0.5f * 1.23f * wfi_cube(x) * area);
        real f2 = 1000.0f / (0.5f * 1.23f * wfi_cube(y) * area);
        pc = tp[k - 1] * f1 + (tp[k] * f2 - tp[k - 1] * f1) / (y - x) * (s - x);
    }
    tk = factor * (ct - pc);
    if (tk < 0.0f) tk = 0.0f;
}

extern "C" __global__
void fitch_induction_cells(const real *u, const real *v, const real *z_w,
                           const int *offsets, const int *g_count,
                           const int *g_curve, const real *g_hub,
                           const real *g_dia, const real *turbws,
                           const real *turbtc, const real *turbpw,
                           const int *nval, const real *stc,
                           real *du, real *dv, real *qke, real *power,
                           real *thrust, const real *wfdensity_col,
                           const real *dx_col, real dt, real tke_factor,
                           int nz, int ncol_in, int maxvals)
{
    size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t ncol = (size_t)ncol_in;
    if (col >= ncol) return;
    real pw = 0.0f, th = 0.0f;
    if (offsets[col] == offsets[col + 1]) {
        power[col] = pw;
        if (thrust) thrust[col] = th;
        return;
    }
    real wfdensity = wfdensity_col[col];
    real dx = dx_col[col];
    real zw0 = z_w[col];
    // WRF's count: every turbine listed in the cell.
    int count = 0;
    for (int g = offsets[col]; g < offsets[col + 1]; ++g)
        if (g_count[g] > 0) count += g_count[g];
    for (int g = offsets[col]; g < offsets[col + 1]; ++g) {
        int nturb = g_count[g];
        if (nturb <= 0) continue;
        real hub = g_hub[g];
        real dia = g_dia[g];
        int t = g_curve[g];
        const real *ws = turbws + (size_t)t * maxvals;
        const real *tc = turbtc + (size_t)t * maxvals;
        const real *tp = turbpw + (size_t)t * maxvals;
        int nv = nval[t];
        real stc1 = stc[t];
        real stc2 = tc[nv - 1];

        real half = dia / 2.0f;
        real blade_l = hub - half;
        real blade_u = hub + half;

        int k_bot = -1, k_top = -1;
        bool kfound = false;
        real zl = 0.0f;
        for (int k = 0; k < nz && !kfound; ++k) {
            real dz = z_w[(size_t)(k + 1) * ncol + col]
                      - z_w[(size_t)k * ncol + col];
            real zu = zl + dz;
            if (blade_l >= zl && blade_l <= zu) k_bot = k;
            if (blade_u >= zl && blade_u <= zu) { k_top = k; kfound = true; }
            zl = zu;
        }
        if (!kfound || k_bot < 0) continue;

        int kb = nz - 1, kt = nz - 1;
        bool hfound = false;
        real z1 = 0.0f, z2 = 0.0f;
        zl = 0.0f;
        for (int k = 0; k < nz && !hfound; ++k) {
            real dz = z_w[(size_t)(k + 1) * ncol + col]
                      - z_w[(size_t)k * ncol + col];
            z2 = zl + 0.5f * dz;
            if (hub >= z2) {
                kb = k;
            } else {
                kt = k;
                hfound = true;
            }
            if (!hfound) z1 = z2;
            zl = z2 + 0.5f * dz;
        }
        if (hfound && kt == 0) kb = 0;
        real area = (3.14159265358979323846f / 4.0f) * (dia * dia);
        size_t ib = (size_t)kb * ncol + col, it = (size_t)kt * ncol + col;
        real uh = (u[it] + u[ib]) / 2.0f, vh = (v[it] + v[ib]) / 2.0f;
        real angle = (uh == 0.0f && vh == 0.0f) ? 0.0f
            : __double2float_rn(wfi_atan_series(double(vh / uh)));
        real base;
        if (!hfound) {
            base = wfi_speed(u, v, (size_t)(nz - 1) * ncol + col);
        } else if (kt == 0) {
            z1 = z2;
            base = wfi_speed(u, v, col) * hub / z1;
        } else {
            real s1 = wfi_speed(u, v, ib);
            real s2 = wfi_speed(u, v, it);
            base = s1 + ((s2 - s1) / (z2 - z1)) * (hub - z1);
        }
        real cell_len = fminf(fabsf(1.0f / glibc_cosf(angle)),
                              fabsf(1.0f / glibc_sinf(angle)));
        real a = 0.25f * area / (dia * dx * cell_len);
        real sp = base / wfi_powi(1.0f - a, count), tk, pc, ct;
        wfi_drag(sp, ws, tc, tp, nv, stc1, stc2, area, tke_factor, tk, pc, ct);
        a = (0.5f * (1.0f - __fsqrt_rn(1.0f - ct))) * area
            / (dia * dx * cell_len);
        real scale = wfi_powi(1.0f - a, count);
        sp = base / scale;
        wfi_drag(sp, ws, tc, tp, nv, stc1, stc2, area, tke_factor, tk, pc, ct);
        real power1 = 0.5f * 1.23f * wfi_cube(sp) * area * pc;

        real power2 = 0.0f;
        for (int k = k_bot; k <= k_top; ++k) {
            size_t i = (size_t)k * ncol + col;
            real tarea = wf_layer_area(z_w, i, ncol, blade_l, zw0, dia,
                                       wfdensity);
            real speed = wfi_speed(u, v, i) / scale;
            power2 = power2 + 0.5f * pc * 1.23f * wfi_cube(speed) * tarea
                              / wfdensity;
        }
        real ec = (power1 == 0.0f || power2 == 0.0f) ? 1.0f : power1 / power2;

        for (int n = 0; n < nturb; ++n) pw = power1 + pw;
        real th1 = 0.5f * 1.23f * (sp * sp) * area * ct;
        for (int n = 0; n < nturb; ++n) th = th1 + th;
        for (int k = k_bot; k <= k_top; ++k) {
            size_t i = (size_t)k * ncol + col;
            real tarea = wf_layer_area(z_w, i, ncol, blade_l, zw0, dia,
                                       wfdensity);
            real speed = wfi_speed(u, v, i) / scale;
            real dz = z_w[i + ncol] - z_w[i];
            real dq = wfi_cube(speed) * tarea * tk * dt / dz * ec;
            real fu = 0.5f * (u[i] / scale) * ct * speed * tarea / dz * ec;
            real fv = 0.5f * (v[i] / scale) * ct * speed * tarea / dz * ec;
            real du_i = du[i], dv_i = dv[i];
            real qke_i = qke ? qke[i] : 0.0f;
            for (int n = 0; n < nturb; ++n) {
                qke_i = qke_i + dq;
                du_i = du_i - fu;
                dv_i = dv_i - fv;
            }
            du[i] = du_i;
            dv[i] = dv_i;
            if (qke) qke[i] = qke_i;
        }
    }
    power[col] = pw;
    if (thrust) thrust[col] = th;
}
