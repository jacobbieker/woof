// HAILCAST's intrinsic calls in the words of the referee's libm (glibc 2.39,
// x86-64), for the generations translate.py emits with libm="glibc"
// (hailcast_version = "wrf_481").  The older generations keep CUDA's own
// powf/expf/logf/log10f/sinf through hailcast_support.cuh's lake_* helpers,
// which agree with their Fortran to a tolerance, not word for word.
//
// The type rules are lake_pow's (the REAL or REAL*8 kind of the operands);
// the implementations are the repository's transcriptions:
//   float  pow/exp/log   gfk_pow/gfk_exp/gfk_log       glibc_flt32.cuh
//   float  log10         gfk_log10                     glibc_flt32_extra.cuh
//   float  sin           glibc_sinf                    glibc_trig_flt32.cuh
//   double pow/exp/log   glibc_pow/glibc_exp/glibc_log glibc_flt64.cuh
// gfortran's own lowering of a power is kept: an INTEGER exponent is
// expanded into multiplications (X**2 is X*X; HAILCAST has no negative or
// larger integer power), and a REAL exponent of exactly 2 is folded to X*X;
// every other REAL power is a libm pow call.
#pragma once
template<class A,class B> __device__ auto hailcast_glibc_pow(A a,B b)->decltype(a+b) {
    typedef decltype(a+b) R;
    if(sizeof(R)>4) {
        if((double)b==2.0) return (R)a*(R)a;
        return (R)glibc_pow((double)a,(double)b);
    }
    if((float)b==2.f) return (R)a*(R)a;
    return (R)gfk_pow((float)a,(float)b);
}
// INTEGER exponent: gfortran multiplies (X**2 = X*X); HAILCAST has no other.
template<class A> __device__ A hailcast_glibc_pow(A a,int b) {
    A result=(A)1;
    for(int j=0;j<b;j++) result=j?result*a:a;
    return b<0?(A)0/(A)0:result;
}
__device__ inline float hailcast_glibc_exp(float a) { return gfk_exp(a); }
__device__ inline double hailcast_glibc_exp(double a) { return glibc_exp(a); }
__device__ inline float hailcast_glibc_log(float a) { return gfk_log(a); }
__device__ inline double hailcast_glibc_log(double a) { return glibc_log(a); }
__device__ inline float hailcast_glibc_log10(float a) { return gfk_log10(a); }
__device__ inline float hailcast_glibc_sin(float a) { return glibc_sinf(a); }
