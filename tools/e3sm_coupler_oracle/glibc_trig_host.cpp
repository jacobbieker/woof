// glibc's sin, cos, asin and pow words for the E3SM coupler oracle's orbital albedo on a host whose
// libm is not glibc (Apple's, on macOS).
//
// The committed fixture's words are what gfortran's sin, cos, asin and pow calls return from glibc
// 2.39 or later (x86-64, the FMA ifunc variants). Another libm returns different words for some
// arguments, so build.sh links this object into run_flux_ocnalb there; being part of the executable,
// its functions take the place of libm's. It is the repository's own transcriptions, compiled for the
// host through woof/backend/host/cuda_host_shim.h, the text the GPU kernels call:
// tools/glibc239_libm_gpu/glibc239_trig_flt64.cuh (sin, cos, asin; glibc 2.39's IBM code, LGPL, equal
// to glibc 2.39 and 2.44 words on every argument the albedo reaches; test tooling only, never shipped)
// and woof/core/kernels/glibc_flt64.cuh (pow; Arm optimized-routines, MIT).
//
//   c++ -c -O0 -ffp-contract=off -std=c++17 -fno-exceptions -fno-rtti \
//       -I woof/backend/host -I woof/core/kernels -I tools/glibc239_libm_gpu glibc_trig_host.cpp
#include "cuda_host_shim.h"
#include "glibc_flt64.cuh"
#include "glibc239_trig_flt64.cuh"

extern "C" {
double sin(double x) { return g239::g239_sin(x); }
double cos(double x) { return g239::g239_cos(x); }
double asin(double x) { return g239::g239_asin(x); }
double pow(double x, double y) { return glibc_pow(x, y); }
}
