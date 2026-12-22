// WOOF-OPTIN: gotm
// What the translated routines (GPL) are written in. A column's arrays are V(field, level), levels 0 (bottom) to
// nlev (surface) as GOTM's; the module's scalars are g[G_NAME]. Every operation is rounded to nearest on its own.
typedef double rk;
#define A(a, b) __dadd_rn((a), (b))
#define S(a, b) __dsub_rn((a), (b))
#define M(a, b) __dmul_rn((a), (b))
#define D(a, b) __ddiv_rn((a), (b))
#define SQRT(a) __dsqrt_rn(a)
#define COLUMN_ARGS rk *w, rk *g, int nl, int cols, int col
#define COLUMN w, g, nl, cols, col
#define V(field, level) w[((size_t)(field) * (nl + 1) + (level)) * cols + col]
enum {
    F_TKE, F_EPS, F_L, F_KB, F_EPSB, F_NUM, F_NUH, F_TKEO, F_P, F_B, F_PB, F_CMUE1, F_CMUE2, F_AS, F_AN, F_AT, F_XRF,
    F_NN, F_SS, F_H, F_AU, F_BU, F_CU, F_DU, F_RU, F_QU, F_LOCAL
};
// glibc's pow, out of line: the closures call it at 170 places
__device__ __noinline__ rk gotm_pow(rk a, rk b) { return glibc_pow(a, b); }
// MIN/MAX as gfortran compiles them (minsd, maxsd): the second argument if either is not a number
__device__ __forceinline__ rk gotm_min(rk a, rk b) { return a < b ? a : b; }
__device__ __forceinline__ rk gotm_max(rk a, rk b) { return a > b ? a : b; }
__device__ __forceinline__ rk gotm_square(rk x) { return M(x, x); }
// libgcc's __powidf2, which gfortran -O0 calls for x**3 and x**(-3)
__device__ __forceinline__ rk gotm_powi(rk x, int m)
{
    unsigned int n = m < 0 ? -(unsigned int)m : (unsigned int)m;
    rk y = (n % 2) ? x : 1.0;
    while (n >>= 1) {
        x = M(x, x);
        if (n % 2) y = M(y, x);
    }
    return m < 0 ? D(1.0, y) : y;
}
