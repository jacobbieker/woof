// MPAS-Seaice v8.4.2: seaice_init_mesh's Coriolis parameter (coriolis_parameter).
//
// A modified derivative of MPAS-Model v8.4.2 (MPAS-Dev/MPAS-Model,
// f34984b2c89353cf31c235b08d3b4acd96b37bb3), transcribed from
//   src/core_seaice/shared/mpas_seaice_mesh.F (coriolis_parameter)
// The rescale and the boundary masks are array arithmetic in mesh_init_v842.py.
//
// fVertex(iVertex) = 2.0_RKIND * omega * sin(latVertex(iVertex)), iVertex = 1..nVertices. RKIND 8
// calls glibc 2.39's binary64 sin behind SI_TRIG_GLIBC (the opt-in transcription, the oracle's words)
// and the correctly rounded one otherwise (corrected mode).
#ifdef SI_TRIG_GLIBC
#define SI_SIN(x) g239::g239_sin(x)
#else
#define SI_SIN(x) wcr_sin(x)
#endif

extern "C" __global__ void seaice_coriolis_parameter_v842(double* fVertex, const double* latVertex,
                                                          const double omega, const int nVertices) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nVertices) return;
    fVertex[i] = __dmul_rn(__dmul_rn(2.0, omega), SI_SIN(latVertex[i]));
}
