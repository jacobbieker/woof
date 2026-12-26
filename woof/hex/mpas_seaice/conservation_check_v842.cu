// MPAS-Seaice v8.4.2: the conservation-check analysis member's sums
// (energy_conservation, mass_conservation, salt_conservation,
// compute_total_energy, compute_total_mass, compute_total_salt).
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_seaice/analysis_members/mpas_seaice_conservation_check.F
// (Adrian K. Turner, LANL). Copyright (c) 2013-2019, Los Alamos National
// Security, LLC (LANS) and the University Corporation for Atmospheric Research
// (UCAR); BSD-3-Clause, the terms in licenses/LICENSE-MPAS-BSD-3-Clause.txt.
// This is not the version available from LANS and UCAR.
//
// real(8) only. Every operation is an explicit round-to-nearest intrinsic in
// the Fortran's evaluation order (gfortran -O0 -ffp-contract=off): each term
// is the Fortran's word. Two summations of those words:
//   serial: one thread runs the Fortran's loop, every running sum a plain
//     real(8) add in the loop's order (v8.4.2's words; the exact mode's);
//   dd: one thread per cell makes the cell's terms' double-double, then one
//     thread per sum adds the cells' double-doubles in cell order (a fixed
//     order: the same words on every backend and every run).
// The flux sums are 12 rows: 0-4 energy (surface, ocean, freezing potential,
// snowfall heat, latent heat), 5-9 mass (rain, snow, evaporation, fresh
// water, frazil), 10-11 salt (ocean, frazil). f is (NF, n) row-major in
// conservation_check_v842.FLUX_FIELDS' order.

typedef double r8;
#define A(a,b) __dadd_rn((a),(b))
#define S(a,b) __dsub_rn((a),(b))
#define M(a,b) __dmul_rn((a),(b))
#define D(a,b) __ddiv_rn((a),(b))

#define F_AREA 0
#define F_ICE_AREA 1
#define F_ICE_AREA_INITIAL 2
#define F_ABSORBED_SW 3
#define F_OCEAN_SW 4
#define F_SENSIBLE 5
#define F_LW_UP 6
#define F_LW_DOWN 7
#define F_SURFACE_HEAT 8
#define F_LATENT 9
#define F_EVAPORATION 10
#define F_OCEAN_HEAT_AREA 11
#define F_FREEZING_POTENTIAL_INITIAL 12
#define F_SNOWFALL 13
#define F_RAINFALL 14
#define F_OCEAN_FRESH_WATER_AREA 15
#define F_FRAZIL 16
#define F_OCEAN_SALT_AREA 17
#define NROWS 12

__device__ __forceinline__ void two_sum(r8 a, r8 b, r8* s, r8* e)
{
    const r8 x = A(a, b);
    const r8 bv = S(x, a);
    const r8 av = S(x, bv);
    *s = x;
    *e = A(S(a, av), S(b, bv));
}

// (hi, lo) += (b, c)
__device__ __forceinline__ void dd_add(r8* hi, r8* lo, r8 b, r8 c)
{
    r8 s, e;
    two_sum(*hi, b, &s, &e);
    e = A(e, A(*lo, c));
    two_sum(s, e, hi, lo);
}

// max(0.0_RKIND, x)
__device__ __forceinline__ r8 max0(r8 x)
{
    return x > 0.0 ? x : 0.0;
}

// Cell i's terms, row by row, each as its statement adds it: t[r] is the word
// the Fortran adds into sumArray (row 0 with the surface temperature computed
// adds two, t[0] then t0b; rows a sum subtracts carry the subtrahend negated,
// which a serial sum takes back as a subtraction). frazil: the frazil rows
// are added (config_update_ocean_fluxes and mushy).
__device__ void cell_terms(const r8* __restrict__ f, int n, int i, int calc, int frazil, r8 lfresh, r8 lvap,
                           r8 rhoi, r8 salinity, r8 dt, r8* t, r8* t0b)
{
#define FV(k) f[(size_t)(k) * n + i]
    const r8 area = FV(F_AREA), iac = FV(F_ICE_AREA), iaci = FV(F_ICE_AREA_INITIAL);
    if (calc) {
        t[0] = M(M(A(A(S(FV(F_ABSORBED_SW), FV(F_OCEAN_SW)), FV(F_SENSIBLE)), FV(F_LW_UP)), iac), area);
        *t0b = M(M(FV(F_LW_DOWN), iaci), area);
    } else {
        t[0] = M(M(S(FV(F_SURFACE_HEAT), FV(F_LATENT)), iac), area);
        *t0b = 0.0;
    }
    t[1] = M(FV(F_OCEAN_HEAT_AREA), area);
    t[2] = M(max0(FV(F_FREEZING_POTENTIAL_INITIAL)), area);
    t[3] = -M(M(M(FV(F_SNOWFALL), iaci), area), lfresh);
    t[4] = M(M(M(FV(F_EVAPORATION), iac), area), lvap);
    t[5] = M(M(FV(F_RAINFALL), iaci), area);
    t[6] = M(M(FV(F_SNOWFALL), iaci), area);
    t[7] = M(M(FV(F_EVAPORATION), iac), area);
    t[8] = M(FV(F_OCEAN_FRESH_WATER_AREA), area);
    t[9] = frazil ? D(M(M(FV(F_FRAZIL), area), rhoi), dt) : 0.0;
    t[10] = M(FV(F_OCEAN_SALT_AREA), area);
    t[11] = frazil ? D(M(M(M(M(FV(F_FRAZIL), area), rhoi), salinity), 0.001), dt) : 0.0;
#undef FV
}

// serial: one thread, out[r] = row r's sum in the Fortran's loop order
extern "C" __global__ void seaice_cc_flux_serial_v842(
    const r8* __restrict__ f, int n, int calc, int frazil, r8 lfresh, r8 lvap, r8 rhoi, r8 salinity, r8 dt,
    r8* __restrict__ out)
{
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    r8 s[NROWS];
    for (int r = 0; r < NROWS; ++r) s[r] = 0.0;
    for (int i = 0; i < n; ++i) {
        r8 t[NROWS], t0b;
        cell_terms(f, n, i, calc, frazil, lfresh, lvap, rhoi, salinity, dt, t, &t0b);
        // sumArray(1) + a * iceAreaCell * areaCell + longwaveDown * ... : (s + a) + b
        s[0] = calc ? A(A(s[0], t[0]), t0b) : A(s[0], t[0]);
        s[1] = A(s[1], t[1]);
        s[2] = A(s[2], t[2]);
        s[3] = S(s[3], -t[3]);
        s[4] = A(s[4], t[4]);
        for (int r = 5; r < 9; ++r) s[r] = A(s[r], t[r]);
        if (frazil) s[9] = A(s[9], t[9]);
        s[10] = A(s[10], t[10]);
        if (frazil) s[11] = A(s[11], t[11]);
    }
    for (int r = 0; r < NROWS; ++r) out[r] = s[r];
}

// dd: one thread per cell, row r's double-double at (hi, lo)[r * n + i]
extern "C" __global__ void seaice_cc_flux_cells_v842(
    const r8* __restrict__ f, int n, int calc, int frazil, r8 lfresh, r8 lvap, r8 rhoi, r8 salinity, r8 dt,
    r8* __restrict__ hi, r8* __restrict__ lo)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    r8 t[NROWS], t0b;
    cell_terms(f, n, i, calc, frazil, lfresh, lvap, rhoi, salinity, dt, t, &t0b);
    for (int r = 0; r < NROWS; ++r) {
        r8 h = t[r], l = 0.0;
        if (r == 0 && calc) two_sum(t[0], t0b, &h, &l);
        hi[(size_t)r * n + i] = h;
        lo[(size_t)r * n + i] = l;
    }
}

// one thread per row: the cells' double-doubles in cell order; out[2r] + out[2r+1] is row r's sum
extern "C" __global__ void seaice_cc_dd_rows_v842(
    const r8* __restrict__ hi, const r8* __restrict__ lo, int nrows, int n, r8* __restrict__ out)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    r8 s = 0.0, e = 0.0;
    for (int i = 0; i < n; ++i) dd_add(&s, &e, hi[(size_t)r * n + i], lo[(size_t)r * n + i]);
    out[2 * r] = s;
    out[2 * r + 1] = e;
}

// Cell i's content terms in the Fortran's order: energy (every category, its
// ice layers then its snow layers), mass (the cell's ice and snow, then with
// topo ponds the categories' pond terms) and salt (the cell's ice volume times
// its area; the total is scaled once after the sum). Either added in the loop's
// order into e/m/s (serial) or into the cell's double-doubles.
// Tracer arrays are (nCells+1, ncat, nlayers) row-major (Fortran (nlayers, ncat, nCells)).
extern "C" __global__ void seaice_cc_totals_v842(
    const r8* __restrict__ area, const r8* __restrict__ ivc, const r8* __restrict__ svc,
    const r8* __restrict__ qi, const r8* __restrict__ qs, const r8* __restrict__ vic, const r8* __restrict__ vsc,
    const r8* __restrict__ aic, const r8* __restrict__ lia, const r8* __restrict__ liv, int n, int ncat, int nil,
    int nsl, int topo, r8 rhoi, r8 rhos, int serial, r8* __restrict__ hi, r8* __restrict__ lo)
{
    const r8 inv_i = D(1.0, (r8)nil), inv_s = D(1.0, (r8)nsl);
    if (serial) {
        if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
        r8 energy = 0.0, mass = 0.0, salt = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < ncat; ++c) {
                const r8 vi = vic[(size_t)i * ncat + c], vs = vsc[(size_t)i * ncat + c];
                for (int k = 0; k < nil; ++k)
                    energy = A(energy, M(M(M(qi[((size_t)i * ncat + c) * nil + k], vi), inv_i), area[i]));
                for (int k = 0; k < nsl; ++k)
                    energy = A(energy, M(M(M(qs[((size_t)i * ncat + c) * nsl + k], vs), inv_s), area[i]));
            }
            mass = A(mass, M(A(M(ivc[i], rhoi), M(svc[i], rhos)), area[i]));
            salt = A(salt, M(ivc[i], area[i]));
        }
        if (topo) {
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < ncat; ++c) {
                    const size_t w = (size_t)i * ncat + c;
                    mass = A(mass, M(M(M(aic[w], lia[w]), liv[w]), area[i]));
                }
        }
        hi[0] = energy;
        hi[1] = mass;
        hi[2] = salt;
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    r8 eh = 0.0, el = 0.0, mh = 0.0, ml = 0.0;
    for (int c = 0; c < ncat; ++c) {
        const r8 vi = vic[(size_t)i * ncat + c], vs = vsc[(size_t)i * ncat + c];
        for (int k = 0; k < nil; ++k)
            dd_add(&eh, &el, M(M(M(qi[((size_t)i * ncat + c) * nil + k], vi), inv_i), area[i]), 0.0);
        for (int k = 0; k < nsl; ++k)
            dd_add(&eh, &el, M(M(M(qs[((size_t)i * ncat + c) * nsl + k], vs), inv_s), area[i]), 0.0);
    }
    dd_add(&mh, &ml, M(A(M(ivc[i], rhoi), M(svc[i], rhos)), area[i]), 0.0);
    if (topo) {
        for (int c = 0; c < ncat; ++c) {
            const size_t w = (size_t)i * ncat + c;
            dd_add(&mh, &ml, M(M(M(aic[w], lia[w]), liv[w]), area[i]), 0.0);
        }
    }
    hi[i] = eh;
    lo[i] = el;
    hi[(size_t)n + i] = mh;
    lo[(size_t)n + i] = ml;
    hi[(size_t)2 * n + i] = M(ivc[i], area[i]);
    lo[(size_t)2 * n + i] = 0.0;
}
