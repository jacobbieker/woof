// WOOF-OPTIN: gotm
// Copyright by the GOTM-team under the GNU Public License - www.gnu.org
// Original author(s): Karsten Bolding, Hans Burchard, Manuel Ruiz Villarreal, Lars Umlauf
// Original author(s): Lars Umlauf
// Original author(s): Karsten Bolding, Hans Burchard, Lars Umlauf
// Original author(s): Hans Burchard, Karsten Bollding, Lars Umlauf
// Original author(s): Karsten Bolding
// Original author(s): Jorn Bruggeman
// Translated in 2026 to CUDA C++ from GOTM's src/*/*.F90 by optional/gotm/tools/translate.py;
// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md.

__device__ void tridiagonal(COLUMN_ARGS, int n, int fi, int lt, int value);
__device__ void diff_face(COLUMN_ARGS, int n, rk dt, rk cnpar, int bcup, int bcdw, rk yup, rk ydw, int nuy, int lsour, int qsour, int y);
__device__ rk fk_craig(COLUMN_ARGS, rk u_tau, rk eta);
__device__ void init_scnd(COLUMN_ARGS, int scnd_coeff);
__device__ void generate_model(COLUMN_ARGS);
__device__ void analyse_model(COLUMN_ARGS);
__device__ void do_turbulence(COLUMN_ARGS, int nlev, rk dt, rk depth, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void do_tke(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void do_kb(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void do_lengthscale(COLUMN_ARGS, int nlev, rk dt, rk depth, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void do_epsb(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void kolpran(COLUMN_ARGS, int nlev);
__device__ void stabilityfunctions(COLUMN_ARGS, int nlev);
__device__ void compute_cm0(COLUMN_ARGS, int turb_method, int stab_method, int scnd_method);
__device__ rk k_bc(COLUMN_ARGS, int bc, int type, rk zi, rk z0, rk u_tau);
__device__ rk q2over2_bc(COLUMN_ARGS, int bc, int type, rk zi, rk z0, rk u_tau);
__device__ rk epsilon_bc(COLUMN_ARGS, int bc, int type, rk zi, rk ki, rk z0, rk u_tau);
__device__ rk psi_bc(COLUMN_ARGS, int bc, int type, rk zi, rk ki, rk z0, rk u_tau);
__device__ rk q2l_bc(COLUMN_ARGS, int bc, int type, rk zi, rk ki, rk z0, rk u_tau);
__device__ void production(COLUMN_ARGS, int nlev);
__device__ void alpha_mnb(COLUMN_ARGS, int nlev);
__device__ void cmue_c(COLUMN_ARGS, int nlev);
__device__ void cmue_d(COLUMN_ARGS, int nlev);
__device__ void cmue_ma(COLUMN_ARGS, int nlev);
__device__ void cmue_rf(COLUMN_ARGS, int nlev);
__device__ void cmue_sg(COLUMN_ARGS, int nlev);
__device__ rk compute_rist(COLUMN_ARGS, rk c1, rk c2, rk c3);
__device__ rk compute_cpsi3(COLUMN_ARGS, rk c1, rk c2, rk ri);
__device__ void tkealgebraic(COLUMN_ARGS, int nlev, rk u_taus, rk u_taub);
__device__ void tkeeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void q2over2eq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void kbalgebraic(COLUMN_ARGS, int nlev);
__device__ void kbeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void epsbalgebraic(COLUMN_ARGS, int nlev);
__device__ void ispralength(COLUMN_ARGS, int nlev, rk depth);
__device__ void algebraiclength(COLUMN_ARGS, int method, int nlev, rk z0b, rk z0s, rk depth);
__device__ void potentialml(COLUMN_ARGS, int nlev, rk z0b, rk z0s, rk depth);
__device__ void dissipationeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void genericeq(COLUMN_ARGS, int nlev, rk dt, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void lengthscaleeq(COLUMN_ARGS, int nlev, rk dt, rk depth, rk u_taus, rk u_taub, rk z0s, rk z0b);
__device__ void internal_wave(COLUMN_ARGS, int nlev);
