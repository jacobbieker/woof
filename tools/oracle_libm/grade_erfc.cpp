// Grading entry points for woof/core/kernels/cr_erfc_flt64.cuh (built and
// called by grade_erfc.py): the transcription against CORE-MATH's own C
// (upstream/erfc.c, built as it is) and, on a glibc host, libm.so.6's erfc.
#include "cuda_host_shim.h"
#include "cr_erfc_flt64.cuh"
#include <dlfcn.h>
#include <stdint.h>

#include "grade_erfc_args.h"

extern "C" {

double cr_erfc(double);  // upstream/erfc.c

static double (*host_erfc)(double) = nullptr;

int erfc_bind_host_libm(void) {
    void *h = dlopen("libm.so.6", RTLD_NOW);
    if (h) host_erfc = (double (*)(double))dlsym(h, "erfc");
    return host_erfc != nullptr;
}

void erfc_evaluate(uint64_t start, uint64_t n, double *x, double *y) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)n; ++i) y[i] = g64_erfc::cr_erfc(x[i] = erfc_arg(start + (uint64_t)i));
}

void erfc_words(uint64_t n, const double *x, double *ours, double *upstream, double *host) {
    for (uint64_t i = 0; i < n; ++i) {
        ours[i] = g64_erfc::cr_erfc(x[i]);
        upstream[i] = cr_erfc(x[i]);
        host[i] = host_erfc ? host_erfc(x[i]) : ours[i];
    }
}

static bool differ(double a, double b) {
    return !(a != a && b != b) && g64_erfc::asuint64(a) != g64_erfc::asuint64(b);  // every NaN equals every NaN
}

// arguments start..start+n: words that differ from upstream's and from the
// host libm's, how many took the accurate path, and the first differing index
void erfc_sweep(uint64_t start, uint64_t n, uint64_t *count, uint64_t *first_bad) {
    uint64_t up = 0, lib = 0, slow = 0, first = ~0ULL;
#pragma omp parallel for schedule(static) reduction(+:up, lib, slow) reduction(min:first)
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        const uint64_t at = start + (uint64_t)i;
        const double x = erfc_arg(at), y = g64_erfc::cr_erfc(x);
        const bool a = differ(y, cr_erfc(x)), b = host_erfc && differ(y, host_erfc(x));
        up += a;
        lib += b;
        if ((a || b) && at < first) first = at;
        if (x > -5.8 && x < 27.2 && (x > 1e-16 || x < -1e-16)) {
            double h, l;
            const double err = g64_erfc::cr_erfc_fast(&h, &l, x);
            slow += h + (l - err) != h + (l + err);
        }
    }
    count[0] = up; count[1] = lib; count[2] = slow;
    *first_bad = first;
}

}
