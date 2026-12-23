// Grading entry points for tools/glibc239_libm_gpu/glibc239_atan2_flt64.cuh
// (built and called by grade_atan2.py).
#include "cuda_host_shim.h"
#include "glibc239_trig_flt64.cuh"
#include "glibc239_atan2_flt64.cuh"
#include <dlfcn.h>
#include <stdint.h>

#include "grade_atan2_args.h"

extern "C" {

static double (*host_atan2)(double, double) = nullptr;

int atan2_bind_host_libm(void) {
    void *h = dlopen("libm.so.6", RTLD_NOW);
    if (h) host_atan2 = (double (*)(double, double))dlsym(h, "atan2");
    return host_atan2 != nullptr;
}

void atan2_words(uint64_t n, const double *y, const double *x, double *out) {
    for (uint64_t i = 0; i < n; ++i) out[i] = g239::g239_atan2(y[i], x[i]);
}

void atan2_evaluate(uint64_t start, uint64_t n, double *y, double *x, double *out) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        atan2_args(start + (uint64_t)i, &y[i], &x[i]);
        out[i] = g239::g239_atan2(y[i], x[i]);
    }
}

// words of arguments start..start+n that differ from the host libm's (every
// NaN equals every NaN), and the first such argument
uint64_t atan2_sweep(uint64_t start, uint64_t n, uint64_t *first_bad) {
    uint64_t bad = 0, first = ~0ULL;
#pragma omp parallel for schedule(static) reduction(+:bad) reduction(min:first)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        double y, x;
        atan2_args(start + (uint64_t)i, &y, &x);
        const double a = g239::g239_atan2(y, x), b = host_atan2(y, x);
        if (!(a != a && b != b) && __double_as_longlong(a) != __double_as_longlong(b)) {
            ++bad;
            if (start + (uint64_t)i < first) first = start + (uint64_t)i;
        }
    }
    *first_bad = first;
    return bad;
}

}
