#!/usr/bin/env bash
# Build the MPAS-Ocean v8.4.2 oracles (run_oracle: four tendency terms;
# run_pgrad_hmix: pressure gradient and horizontal momentum mixing;
# run_tendency: ocn_tend_vel/thick; run_eos: the equation of state;
# run_diagnostics: ocn_diagnostic_solve; run_tracer_advection: the tracer
# advection; run_tracer_hmix: horizontal tracer mixing; run_tend_tracer:
# ocn_tend_tracer; run_vmix: implicit vertical mixing; run_vert_transport:
# ocn_vert_transport_velocity_top; run_btr_subcycle: the split-explicit
# barotropic stage; run_split_step: the whole split-explicit step;
# run_forward: the forward mode over N steps; run_frazil: frazil formation;
# run_land_ice: the land-ice fluxes and effective density; run_gm: the GM
# bolus velocity; run_deriv_two: the mesh initialisation's second derivatives; run_units: fraction absorbed, the coupled time averages and
# the frequency-filtered thickness tendency, one unit a run; run_init: the init mode's shared machinery, idealised
# cases and isomip_plus) at the strict
# recipe, in both precisions.
#
#   bash tools/mpas_ocean_oracle/build.sh MPAS_SOURCE_ROOT BUILD_DIR
#
# MPAS_SOURCE_ROOT is an MPAS-Model v8.4.2 tree (f34984b2).  The ocean modules
# and the kind module are compiled verbatim (checked against SOURCES.sha256)
# with gfortran at -O0 -ffp-contract=off (deriv_two's cut adds flags, below),
# twice: MPAS's default single
# precision (-DSINGLE_PRECISION, RKIND = 4 -> run_oracle_r4) and its double
# build (RKIND = 8 -> run_oracle_r8), the precision MPAS-Ocean is run at in
# practice.  stubs.F90 supplies the framework types the routines walk;
# run_oracle.F90 drives them.  The objects must contain no FMA instruction
# (checked with objdump when it is present).  gfortran is the mpas-oracle
# pixi environment's unless GFORTRAN names one.  On a host whose libm is not
# glibc the oracles link tools/oracle_libm/glibc_host.cpp, so their libm calls
# return glibc's words (TOOLCHAIN.txt records which).
#
# CVMix: at RKIND 8 only (mpas_ocn_vmix_cvmix.F does not compile at RKIND 4:
# CVMix is real(8) throughout), when a CVMix v0.84-beta source directory (its
# src/shared, as MPAS's get_cvmix.sh links it) is found at CVMIX_SOURCE or at
# MPAS_SOURCE_ROOT/src/core_ocean/cvmix, its ten modules (checked against
# CVMIX_SOURCES.sha256) and mpas_ocn_vmix_cvmix.F are compiled verbatim with
# the vertical mixing into run_vmix_cvmix_r8, and linked in place of
# stubs_vmix.F90 into run_split_step_cvmix_r8 and run_forward_cvmix_r8 (the
# step and the forward mode, every other object theirs).  Nothing of CVMix is in this
# repository; the oracle compiles what it downloads.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo "usage: build.sh MPAS_SOURCE_ROOT BUILD_DIR" >&2
    exit 2
fi
source_root=$(cd "$1" && pwd)
mkdir -p "$2"
build_dir=$(cd "$2" && pwd)
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -r -a fc <<< "${GFORTRAN:-gfortran}"

( cd "${source_root}" && grep -v '^#' "${script_dir}/SOURCES.sha256" \
    | { command -v sha256sum >/dev/null && sha256sum -c --quiet - || shasum -a 256 -c --quiet -; } ) || {
    echo "an MPAS source differs from SOURCES.sha256; refusing to build" >&2
    exit 3
}

ocean="${source_root}/src/core_ocean/shared"
cvmix_root="${CVMIX_SOURCE:-${source_root}/src/core_ocean/cvmix}"
if [[ -f "${cvmix_root}/cvmix_kpp.F90" ]]; then
    cvmix_root=$(cd "${cvmix_root}" && pwd)
    ( cd "${cvmix_root}" && grep -v '^#' "${script_dir}/CVMIX_SOURCES.sha256" \
        | { command -v sha256sum >/dev/null && sha256sum -c --quiet - || shasum -a 256 -c --quiet -; } ) || {
        echo "a CVMix source differs from CVMIX_SOURCES.sha256; refusing to build" >&2
        exit 3
    }
else
    echo "no CVMix source (CVMIX_SOURCE or ${source_root}/src/core_ocean/cvmix): run_{vmix,split_step,forward}_cvmix_r8 are not built" >&2
    cvmix_root=""
fi
for precision in r4 r8; do
    rm -rf "${build_dir}/${precision}" && mkdir -p "${build_dir}/${precision}" && cd "${build_dir}/${precision}"
    flags=(-c -cpp -O0 -ffp-contract=off -ffree-form -ffree-line-length-none)
    [[ ${precision} == r4 ]] && flags+=(-DSINGLE_PRECISION)
    "${fc[@]}" "${flags[@]}" "${source_root}/src/framework/mpas_kind_types.F"
    "${fc[@]}" "${flags[@]}" -DMPAS_OCEAN_OPERATORS_VERBATIM "${script_dir}/stubs.F90"
    "${fc[@]}" "${flags[@]}" "${source_root}/src/framework/mpas_constants.F"
    # the operators the tensor hmix forms call, cut verbatim (awk ranges) out of
    # src/operators/mpas_{matrix,vector,tensor}_operations.F into one file, a
    # module each (operators_cut_head.F90's uses); stubs.F90's stand-ins are
    # compiled out.  The object is named for the hmix modules it serves, so
    # every link of mpas_ocn_vel_*.o (here and the E3SM coupler oracle's
    # hybrid ocean) carries it.
    cut_routines() {  # cut_routines FILE ROUTINE...
        local file=$1; shift
        for routine in "$@"; do
            awk -v r="${routine}" '$0 ~ "^ *subroutine " r "\\(" {on=1} on {print} on && $0 ~ "^ *end subroutine " r "[^a-zA-Z_0-9]" {on=0}' \
                "${file}"
        done
    }
    { awk '/^!! module mpas_matrix_operations/ {on=1; next} /^!! / {on=0} on' "${script_dir}/operators_cut_head.F90"
      cut_routines "${source_root}/src/operators/mpas_matrix_operations.F" mpas_matrix_sym6index_to_3x3 \
          mpas_matrix_3x3_to_sym6index mpas_matrix_cell_to_edge
      echo "end module mpas_matrix_operations"
      awk '/^!! module mpas_vector_operations/ {on=1; next} /^!! / {on=0} on' "${script_dir}/operators_cut_head.F90"
      cut_routines "${source_root}/src/operators/mpas_vector_operations.F" mpas_vector_R3Cell_to_2DEdge \
          mpas_vector_R3Cell_to_normalVectorEdge
      echo "end module mpas_vector_operations"
      awk '/^!! module mpas_tensor_operations/ {on=1; next} /^!! / {on=0} on' "${script_dir}/operators_cut_head.F90"
      cut_routines "${source_root}/src/operators/mpas_tensor_operations.F" mpas_strain_rate_R3Cell \
          mpas_divergence_of_tensor_R3Cell
      echo "end module mpas_tensor_operations"; } > mpas_ocn_vel_hmix_operators_cut.F
    "${fc[@]}" "${flags[@]}" mpas_ocn_vel_hmix_operators_cut.F
    "${fc[@]}" "${flags[@]}" "${ocean}/mpas_ocn_constants.F"
    "${fc[@]}" "${flags[@]}" "${script_dir}/stubs_tendency.F90"
    "${fc[@]}" "${flags[@]}" "${script_dir}/stubs_unported.F90"
    "${fc[@]}" "${flags[@]}" "${script_dir}/stubs_frazil.F90"
    "${fc[@]}" "${flags[@]}" "${script_dir}/stubs_land_ice.F90"
    # the tracer packages (restoring, decay, ideal age, TTD) verbatim; the
    # surface restoring's and the variable (ohlmann00) short wave's routines
    # cut verbatim (awk ranges) out of their modules, less the monthly-forcing
    # readers (surface_restoring_cut_head.F90, sw_variable_cut_head.F90)
    for unit in mpas_ocn_tracer_interior_restoring mpas_ocn_tracer_exponential_decay mpas_ocn_tracer_ideal_age \
                mpas_ocn_tracer_TTD; do
        "${fc[@]}" "${flags[@]}" "${ocean}/${unit}.F"
    done
    { cat "${script_dir}/surface_restoring_cut_head.F90"
      for routine in ocn_tracer_surface_restoring_compute ocn_tracer_surface_restoring_init; do
          awk -v r="${routine}" '$0 ~ "^ *subroutine " r "\\(" {on=1} on {print} on && $0 ~ "^ *end subroutine " r "[^a-zA-Z_]" {on=0}' \
              "${ocean}/mpas_ocn_tracer_surface_restoring.F"
      done
      echo "end module ocn_tracer_surface_restoring"; } > mpas_ocn_tracer_surface_restoring_cut.F
    "${fc[@]}" "${flags[@]}" mpas_ocn_tracer_surface_restoring_cut.F
    { cat "${script_dir}/sw_variable_cut_head.F90"
      for routine in ocn_tracer_short_wave_absorption_variable_tend ocn_tracer_short_wave_absorption_variable_init \
                     ocn_get_variable_sw_fraction ocn_get_os00_coeffs; do
          awk -v r="${routine}" '$0 ~ "^ *subroutine " r "\\(" {on=1} on {print} on && $0 ~ "^ *end subroutine " r "[^a-zA-Z_]" {on=0}' \
              "${ocean}/mpas_ocn_tracer_short_wave_absorption_variable.F"
      done
      echo "end module ocn_tracer_short_wave_absorption_variable"; } > mpas_ocn_tracer_sw_variable_cut.F
    "${fc[@]}" "${flags[@]}" mpas_ocn_tracer_sw_variable_cut.F
    for unit in mpas_ocn_vel_coriolis mpas_ocn_vel_vadv mpas_ocn_thick_hadv mpas_ocn_thick_vadv \
                mpas_ocn_vel_pressure_grad mpas_ocn_vel_hmix_del2 mpas_ocn_vel_hmix_leith mpas_ocn_vel_hmix_del4 \
                mpas_ocn_vel_hmix mpas_ocn_forcing mpas_ocn_surface_bulk_forcing mpas_ocn_thick_surface_flux \
                mpas_ocn_vel_forcing_surface_stress mpas_ocn_vel_forcing_explicit_bottom_drag \
                mpas_ocn_vel_forcing_rayleigh mpas_ocn_vel_forcing mpas_ocn_high_freq_thickness_hmix_del2 \
                mpas_ocn_tendency; do
        "${fc[@]}" "${flags[@]}" "${ocean}/${unit}.F"
    done
    for driver in run_oracle run_pgrad_hmix run_tendency; do
        "${fc[@]}" "${flags[@]}" "${script_dir}/${driver}.F90"
    done
    # the equation of state, verbatim, in a directory of its own: its modules
    # replace stubs_tendency.F90's ocn_equation_of_state (and ocn_diagnostics)
    # there.  ocn_diagnostic_solve, ocn_diagnostics_init and
    # ocn_compute_land_ice_flux_input_fields are cut verbatim out of
    # mpas_ocn_diagnostics.F (awk ranges) into diagnostics_cut_head.F90's module.
    mkdir -p eos
    ( cd eos
      for unit in mpas_ocn_equation_of_state_linear mpas_ocn_equation_of_state_jm mpas_ocn_equation_of_state \
                  mpas_ocn_diagnostics_routines mpas_ocn_thick_ale; do
          "${fc[@]}" "${flags[@]}" -I.. "${ocean}/${unit}.F"
      done
      { cat "${script_dir}/diagnostics_cut_head.F90"
        for routine in ocn_diagnostic_solve ocn_diagnostics_init ocn_compute_land_ice_flux_input_fields \
                       ocn_compute_KPP_input_fields ocn_vert_transport_velocity_top ocn_fuperp \
                       ocn_filter_btr_mode_tend_vel; do
            awk -v r="${routine}" '$0 ~ "^ *subroutine " r "\\(" {on=1} on {print} on && $0 ~ "^ *end subroutine " r "[^a-zA-Z_]" {on=0}' \
                "${ocean}/mpas_ocn_diagnostics.F"
        done
        echo "end module ocn_diagnostics"; } > ocn_diagnostics_cut.F
      "${fc[@]}" "${flags[@]}" -I.. ocn_diagnostics_cut.F
      # tracer advection: the two vertical stencils cut out of the operators'
      # helpers, then the three advection modules verbatim
      { cat "${script_dir}/tracer_advection_helpers_head.F90"
        for fn in mpas_tracer_advection_vflux4 mpas_tracer_advection_vflux3; do
            awk -v r="${fn}" '$0 ~ "function " r "\\(" {on=1} on {print} on && $0 ~ "^ *end function" {on=0}' \
                "${source_root}/src/operators/mpas_tracer_advection_helpers.F"
        done
        echo "end module mpas_tracer_advection_helpers"; } > mpas_tracer_advection_helpers_cut.F
      "${fc[@]}" "${flags[@]}" -I.. mpas_tracer_advection_helpers_cut.F
      for unit in mpas_ocn_tracer_advection_std mpas_ocn_tracer_advection_mono mpas_ocn_tracer_advection; do
          "${fc[@]}" "${flags[@]}" -I.. "${ocean}/${unit}.F"
      done
      for unit in mpas_ocn_tracer_hmix_del2 mpas_ocn_tracer_hmix_del4 mpas_ocn_tracer_hmix_redi mpas_ocn_tracer_hmix; do
          "${fc[@]}" "${flags[@]}" -I.. "${ocean}/${unit}.F"
      done
      # ocn_tend_tracer: the remaining tracer modules, the bulk forcing,
      # frazil and the land-ice fluxes verbatim, against the real equation of state, then
      # mpas_ocn_tendency.F itself against the real tracer modules
      # (stubs_unported.F90 for the rest)
      for unit in mpas_ocn_tracer_nonlocalflux mpas_ocn_tracer_surface_flux_to_tend \
                  mpas_ocn_tracer_short_wave_absorption_jerlov mpas_ocn_tracer_short_wave_absorption \
                  mpas_ocn_surface_bulk_forcing mpas_ocn_frazil_forcing mpas_ocn_surface_land_ice_fluxes \
                  mpas_ocn_tendency; do
          "${fc[@]}" "${flags[@]}" -I.. "${ocean}/${unit}.F"
      done
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/oracle_stream.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_eos.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_diagnostics.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_tracer_advection.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_tracer_hmix.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_tend_tracer.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_frazil.F90"
      # vertical mixing, after mpas_ocn_tendency.F (which links stubs_unported.F90's ocn_vmix)
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/stubs_vmix.F90"
      for unit in mpas_ocn_vmix_coefs_const mpas_ocn_vmix_coefs_tanh mpas_ocn_vmix_coefs_rich \
                  mpas_ocn_vmix_coefs_redi mpas_ocn_vmix; do
          "${fc[@]}" "${flags[@]}" -I.. "${ocean}/${unit}.F"
      done
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_vmix.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_vert_transport.F90"
      # the split-explicit step's barotropic stage: ocn_time_integrator_split's
      # declarations, config lookups and stage 2, cut verbatim (awk ranges)
      split="${source_root}/src/core_ocean/mode_forward/mpas_ocn_time_integration_split.F"
      { cat "${script_dir}/btr_subcycle_cut_head.F90"
        awk '/subroutine ocn_time_integrator_split\(domain, dt\)/ {on=1; next} on {print} on && /integer :: temp_mask/ {on=0}' "${split}"
        awk "/call mpas_pool_get_config\(domain % configs, 'config_n_bcl_iter_beg'/ {on=1} on {print} on && /'config_compute_active_tracer_budgets', config_compute_active_tracer_budgets\)/ {on=0}" "${split}"
        awk '/^ *oldBtrSubcycleTime = 1 *$/ {on=1} on {print} on && /endif ! split_explicit *$/ {on=0}' "${split}"
        echo "    end subroutine ocn_btr_stage"
        echo "end module ocn_btr_stage_cut"; } > ocn_btr_stage_cut.F
      "${fc[@]}" "${flags[@]}" -I.. ocn_btr_stage_cut.F
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_btr_subcycle.F90"
      # the whole split-explicit step: the vector reconstruction's two routines
      # and ocn_time_integrator_split cut verbatim (awk ranges), the time
      # averaging and land-ice effective density verbatim, GM verbatim (at
      # RKIND 4 with -fno-range-check: it assigns huge(0D0) to RKIND arrays)
      # and ocn_reconstruct_gm_vectors cut out of mpas_ocn_diagnostics.F
      { cat "${script_dir}/vector_reconstruction_cut_head.F90"
        for routine in mpas_reconstruct_2d mpas_reconstruct_1d; do
            awk -v r="${routine}" '$0 ~ "^ *subroutine " r "\\(" {on=1} on {print} on && $0 ~ "^ *end subroutine " r "[^a-zA-Z_0-9]" {on=0}' \
                "${source_root}/src/operators/mpas_vector_reconstruction.F"
        done
        echo "end module mpas_vector_reconstruction"; } > mpas_vector_reconstruction_cut.F
      "${fc[@]}" "${flags[@]}" -I.. mpas_vector_reconstruction_cut.F
      gm_flags=("${flags[@]}")
      [[ ${precision} == r4 ]] && gm_flags+=(-fno-range-check)
      "${fc[@]}" "${gm_flags[@]}" -I.. "${ocean}/mpas_ocn_gm.F"
      { cat "${script_dir}/gm_vectors_cut_head.F90"
        awk '/^ *subroutine ocn_reconstruct_gm_vectors\(/ {on=1} on {print} on && /^ *end subroutine ocn_reconstruct_gm_vectors[^a-zA-Z_0-9]/ {on=0}' \
            "${ocean}/mpas_ocn_diagnostics.F"
        echo "end module split_gm_vectors"; } > ocn_gm_vectors_cut.F
      "${fc[@]}" "${flags[@]}" -I.. ocn_gm_vectors_cut.F
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/stubs_split.F90"
      for unit in mpas_ocn_time_average_coupled mpas_ocn_effective_density_in_land_ice; do
          "${fc[@]}" "${flags[@]}" -I.. "${ocean}/${unit}.F"
      done
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_land_ice.F90"
      { cat "${script_dir}/split_step_cut_head.F90"
        awk '/^ *subroutine ocn_time_integrator_split\(domain, dt\)/ {on=1} on {print} on && /^ *end subroutine ocn_time_integrator_split/ {on=0}' "${split}"
        awk '/^ *subroutine ocn_time_integration_split_init\(domain\)/ {on=1} on {print} on && /^ *end subroutine ocn_time_integration_split_init/ {on=0}' "${split}"
        echo "end module ocn_split_step_cut"; } > ocn_split_step_cut.F
      "${fc[@]}" "${flags[@]}" -I.. ocn_split_step_cut.F
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_split_step.F90"
      # three units the steps reach only whole: fraction absorbed, the coupled time
      # averages and the frequency-filtered thickness tendency (run_units.F90)
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_units.F90"
      # RK4, verbatim (mpas_ocn_time_integration_rk4.F), against the same modules as the split step
      "${fc[@]}" "${flags[@]}" -I.. "${source_root}/src/core_ocean/mode_forward/mpas_ocn_time_integration_rk4.F"
      # the forward mode: ocn_timestep and ocn_timestep_init cut verbatim
      { cat "${script_dir}/timestep_cut_head.F90"
        for routine in ocn_timestep ocn_timestep_init; do
            awk -v r="${routine}" '$0 ~ "^ *subroutine " r "\\(" {on=1} on {print} on && $0 ~ "^ *end subroutine " r "[^a-zA-Z_0-9]" {on=0}' \
                "${source_root}/src/core_ocean/mode_forward/mpas_ocn_time_integration.F"
        done
        echo "end module ocn_timestep_cut"; } > ocn_timestep_cut.F
      "${fc[@]}" "${flags[@]}" -I.. ocn_timestep_cut.F
      # the forward mode's mesh scaling: ocn_init_routines_compute_mesh_scaling cut verbatim
      { cat "${script_dir}/init_routines_cut_head.F90"
        awk '/^ *subroutine ocn_init_routines_compute_mesh_scaling\(/ {on=1} on {print}
             on && /^ *end subroutine ocn_init_routines_compute_mesh_scaling[^a-zA-Z_0-9]/ {on=0}' \
            "${ocean}/mpas_ocn_init_routines.F"
        echo "end module ocn_init_routines_cut"; } > ocn_init_routines_cut.F
      "${fc[@]}" "${flags[@]}" -I.. ocn_init_routines_cut.F
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_forward.F90" )
    # CVMix (RKIND 8 only), verbatim, with mpas_ocn_vmix_cvmix.F and the
    # vertical mixing recompiled against it in a directory of its own (its
    # ocn_vmix_cvmix replaces stubs_vmix.F90's there)
    if [[ ${precision} == r8 && -n ${cvmix_root} ]]; then
        mkdir -p cvmix
        ( cd cvmix
          for unit in cvmix_kinds_and_types cvmix_utils cvmix_math cvmix_put_get cvmix_background \
                      cvmix_convection cvmix_shear cvmix_tidal cvmix_ddiff cvmix_kpp; do
              "${fc[@]}" "${flags[@]}" "${cvmix_root}/${unit}.F90"
          done
          "${fc[@]}" "${flags[@]}" -I. -I../eos -I.. "${ocean}/mpas_ocn_vmix_cvmix.F"
          for unit in mpas_ocn_vmix_coefs_const mpas_ocn_vmix_coefs_tanh mpas_ocn_vmix_coefs_rich \
                      mpas_ocn_vmix_coefs_redi mpas_ocn_vmix; do
              "${fc[@]}" "${flags[@]}" -I. -I../eos -I.. "${ocean}/${unit}.F"
          done
          "${fc[@]}" "${flags[@]}" -I. -I../eos -I.. "${script_dir}/run_vmix.F90" )
    fi
    # GM, verbatim, in a directory of its own for run_gm (its own driver and
    # stream); it assigns huge(0D0) to RKIND arrays, which gfortran
    # converts at RKIND 4 (to +Inf) only with -fno-range-check
    mkdir -p gm
    ( cd gm
      gm_flags=("${flags[@]}")
      [[ ${precision} == r4 ]] && gm_flags+=(-fno-range-check)
      "${fc[@]}" "${gm_flags[@]}" -I.. "${ocean}/mpas_ocn_gm.F"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/oracle_stream.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_gm.F90" )
    # the init mode (run_init), verbatim, in a directory of its own: the
    # vertical grids, the cell markers, the idealised cases, isomip_plus with
    # the interpolation and the ssh/land-ice-pressure balance, and
    # ocn_init_routines_compute_mesh_scaling cut from mpas_ocn_init_routines.F
    mkdir -p init
    ( cd init
      init_dir="${source_root}/src/core_ocean/mode_init"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/oracle_stream.F90"
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/stubs_stream.F90"
      for unit in mpas_ocn_init_vertical_grids mpas_ocn_init_cell_markers mpas_ocn_init_baroclinic_channel \
                  mpas_ocn_init_lock_exchange mpas_ocn_init_overflow mpas_ocn_init_internal_waves \
                  mpas_ocn_init_sea_mount mpas_ocn_init_soma mpas_ocn_init_ziso; do
          "${fc[@]}" "${flags[@]}" -I.. "${init_dir}/${unit}.F"
      done
      # isomip_plus: its topography file read through stubs_io.F90's I/O
      # stand-ins, its balance through the equation of state (eos/, ahead of
      # stubs_tendency.F90's stand-in module of the same name)
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/stubs_io.F90"
      for unit in mpas_ocn_init_interpolation mpas_ocn_init_ssh_and_landIcePressure mpas_ocn_init_isomip_plus; do
          "${fc[@]}" "${flags[@]}" -I../eos -I.. "${init_dir}/${unit}.F"
      done
      { cat "${script_dir}/init_routines_cut_head.F90"
        awk '/^ *subroutine ocn_init_routines_compute_mesh_scaling\(/ {on=1} on {print}
             on && /^ *end subroutine ocn_init_routines_compute_mesh_scaling[^a-zA-Z_0-9]/ {on=0}' \
            "${ocean}/mpas_ocn_init_routines.F"
        echo "end module ocn_init_routines_cut"; } > ocn_init_routines_cut.F
      "${fc[@]}" "${flags[@]}" -I.. ocn_init_routines_cut.F
      "${fc[@]}" "${flags[@]}" -I../eos -I.. "${script_dir}/run_init.F90" )
    # the mesh initialisation's second derivatives (run_deriv_two), in a
    # directory of its own: mpas_initialize_deriv_two, mpas_poly_fit_2 and the
    # matrix inverse and sphere geometry it calls, cut verbatim (awk ranges)
    # out of src/operators into modules of the same names.  Compiled as MPAS's
    # Makefile and tools/mpas_ocean_native compile them: -ffrontend-optimize
    # inlines mpas_poly_fit_2's MATMUL (at -O0 a libgfortran call, whose
    # variant, FMA or not, is picked by the CPU at run time; matrices past
    # gfortran's inline limit would still call it, and run_deriv_two.F90's
    # own _gfortran_matmul_r4/r8 stop the run if they do), and r8 promotes
    # the default reals (pii = 2.*asin(1.0) is binary64 pi)
    mkdir -p deriv
    deriv_flags=(-ffrontend-optimize)
    [[ ${precision} == r8 ]] && deriv_flags+=(-fdefault-real-8 -fdefault-double-8)
    ( cd deriv
      cutg() {  # cutg FILE ROUTINE...: the subroutines and functions, verbatim
          local file=$1; shift
          for routine in "$@"; do
              awk -v r="${routine}" '{ l = tolower($0) }
                  l !~ /^ *!/ && l ~ "(subroutine|function) +" tolower(r) " *\\(" && l !~ /^ *end/ {on=1}
                  on {print}
                  on && l ~ "^ *end +(subroutine|function) +" tolower(r) "([^a-z_0-9]|$)" {on=0}' "${file}"
          done
      }
      ops="${source_root}/src/operators"
      { printf 'module mpas_matrix_operations\n  use mpas_kind_types\n  use mpas_derived_types\n'
        printf '  use mpas_pool_routines\n  use mpas_log\n  implicit none\n  public\ncontains\n'
        cutg "${ops}/mpas_matrix_operations.F" mpas_migs mpas_elgs
        printf 'end module mpas_matrix_operations\n'
        printf 'module mpas_geometry_utils\n  use mpas_kind_types\n  use mpas_derived_types\n'
        printf '  use mpas_pool_routines\n  use mpas_log\n  implicit none\n  public\ncontains\n'
        cutg "${ops}/mpas_geometry_utils.F" mpas_sphere_angle mpas_arc_length mpas_arc_bisect mpas_poly_fit_2
        printf 'end module mpas_geometry_utils\n'
        printf 'module mpas_tracer_advection_helpers\n  use mpas_kind_types\n  use mpas_derived_types\n'
        printf '  use mpas_pool_routines\n  use mpas_log\n  use mpas_geometry_utils\n  implicit none\n  public\ncontains\n'
        cutg "${ops}/mpas_tracer_advection_helpers.F" mpas_initialize_deriv_two
        printf 'end module mpas_tracer_advection_helpers\n'; } > deriv_two_cut.F
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/oracle_stream.F90"
      "${fc[@]}" "${flags[@]}" "${deriv_flags[@]}" -I.. deriv_two_cut.F
      "${fc[@]}" "${flags[@]}" -I.. "${script_dir}/run_deriv_two.F90" )
    if command -v objdump >/dev/null; then
        if objdump -d mpas_ocn_*.o eos/mpas_ocn_*.o eos/ocn_*.o gm/mpas_ocn_*.o init/ocn_*.o init/mpas_ocn_*.o deriv/deriv_two_cut.o mpas_constants.o \
                $(compgen -G 'cvmix/*.o' || true) | grep -Eq '\bv?fn?m(add|sub)([0-9]|[[:space:]]|$)'; then
            echo "an oracle object contains an FMA instruction; refusing" >&2
            exit 4
        fi
    fi
    # glibc's expf/cosf/sinf/exp words: the host libm on glibc, else the
    # repository's transcriptions (tools/oracle_libm)
    libm_objects=()
    while read -r object; do libm_objects+=("${object}"); done \
        < <(bash "${script_dir}/../oracle_libm/build_host_libm.sh" 2> libm.txt)
    for driver in run_oracle run_pgrad_hmix run_tendency; do
        "${fc[@]}" -o "${build_dir}/${driver}_${precision}" "${driver}.o" mpas_ocn_*.o mpas_constants.o \
            stubs_tendency.o stubs_unported.o stubs_frazil.o stubs_land_ice.o stubs.o mpas_kind_types.o \
            ${libm_objects[@]+"${libm_objects[@]}"}
    done
    "${fc[@]}" -o "${build_dir}/run_eos_${precision}" eos/run_eos.o eos/mpas_ocn_equation_of_state*.o \
        mpas_ocn_constants.o stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_diagnostics_${precision}" eos/run_diagnostics.o eos/oracle_stream.o \
        eos/ocn_diagnostics_cut.o eos/mpas_ocn_diagnostics_routines.o eos/mpas_ocn_thick_ale.o eos/mpas_ocn_equation_of_state*.o \
        mpas_ocn_constants.o mpas_constants.o stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_tracer_advection_${precision}" eos/run_tracer_advection.o eos/oracle_stream.o \
        eos/mpas_ocn_tracer_advection*.o eos/mpas_tracer_advection_helpers_cut.o mpas_ocn_constants.o \
        mpas_constants.o stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_tracer_hmix_${precision}" eos/run_tracer_hmix.o eos/oracle_stream.o \
        eos/mpas_ocn_tracer_hmix*.o mpas_ocn_constants.o mpas_constants.o stubs.o mpas_kind_types.o \
        ${libm_objects[@]+"${libm_objects[@]}"}
    # the tendency module and every real module it reaches, from both directories
    "${fc[@]}" -o "${build_dir}/run_tend_tracer_${precision}" eos/run_tend_tracer.o eos/oracle_stream.o \
        eos/mpas_ocn_tendency.o eos/mpas_ocn_surface_bulk_forcing.o eos/mpas_ocn_frazil_forcing.o \
        eos/mpas_ocn_surface_land_ice_fluxes.o eos/mpas_ocn_tracer_*.o mpas_ocn_tracer_*.o \
        eos/mpas_tracer_advection_helpers_cut.o eos/ocn_diagnostics_cut.o eos/mpas_ocn_diagnostics_routines.o eos/mpas_ocn_thick_ale.o \
        eos/mpas_ocn_equation_of_state*.o mpas_ocn_vel_*.o mpas_ocn_thick_*.o mpas_ocn_forcing.o \
        mpas_ocn_high_freq_thickness_hmix_del2.o mpas_ocn_constants.o mpas_constants.o stubs_unported.o stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_frazil_${precision}" eos/run_frazil.o eos/oracle_stream.o \
        eos/mpas_ocn_frazil_forcing.o eos/mpas_ocn_equation_of_state*.o mpas_ocn_constants.o mpas_constants.o \
        stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_land_ice_${precision}" eos/run_land_ice.o eos/oracle_stream.o \
        eos/mpas_ocn_surface_land_ice_fluxes.o eos/mpas_ocn_effective_density_in_land_ice.o \
        eos/mpas_ocn_equation_of_state*.o mpas_ocn_constants.o mpas_constants.o stubs.o mpas_kind_types.o \
        ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_vmix_${precision}" eos/run_vmix.o eos/oracle_stream.o eos/mpas_ocn_vmix*.o \
        eos/stubs_vmix.o eos/mpas_ocn_equation_of_state*.o mpas_ocn_constants.o mpas_constants.o stubs.o \
        mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_vert_transport_${precision}" eos/run_vert_transport.o eos/oracle_stream.o \
        eos/ocn_diagnostics_cut.o eos/mpas_ocn_diagnostics_routines.o eos/mpas_ocn_thick_ale.o \
        eos/mpas_ocn_equation_of_state*.o mpas_ocn_constants.o mpas_constants.o stubs.o mpas_kind_types.o \
        ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_btr_subcycle_${precision}" eos/run_btr_subcycle.o eos/oracle_stream.o \
        eos/ocn_btr_stage_cut.o mpas_constants.o stubs.o mpas_kind_types.o
    # the step: every real module of the tendencies, diagnostics, tracers and vertical mixing
    "${fc[@]}" -o "${build_dir}/run_split_step_${precision}" eos/run_split_step.o eos/oracle_stream.o \
        eos/ocn_split_step_cut.o eos/mpas_vector_reconstruction_cut.o eos/stubs_split.o \
        eos/mpas_ocn_gm.o eos/ocn_gm_vectors_cut.o \
        eos/mpas_ocn_time_average_coupled.o eos/mpas_ocn_effective_density_in_land_ice.o \
        eos/mpas_ocn_tendency.o eos/mpas_ocn_surface_bulk_forcing.o eos/mpas_ocn_frazil_forcing.o \
        eos/mpas_ocn_surface_land_ice_fluxes.o eos/mpas_ocn_tracer_*.o mpas_ocn_tracer_*.o \
        eos/mpas_tracer_advection_helpers_cut.o eos/ocn_diagnostics_cut.o eos/mpas_ocn_diagnostics_routines.o \
        eos/mpas_ocn_thick_ale.o eos/mpas_ocn_vmix*.o eos/stubs_vmix.o eos/mpas_ocn_equation_of_state*.o \
        mpas_ocn_vel_*.o mpas_ocn_thick_hadv.o mpas_ocn_thick_vadv.o mpas_ocn_thick_surface_flux.o mpas_ocn_forcing.o \
        mpas_ocn_high_freq_thickness_hmix_del2.o mpas_ocn_constants.o mpas_constants.o stubs_unported.o stubs.o mpas_kind_types.o \
        ${libm_objects[@]+"${libm_objects[@]}"}
    # the units: the step's objects, driven one unit at a time
    "${fc[@]}" -o "${build_dir}/run_units_${precision}" eos/run_units.o eos/oracle_stream.o \
        eos/ocn_split_step_cut.o eos/mpas_vector_reconstruction_cut.o eos/stubs_split.o \
        eos/mpas_ocn_gm.o eos/ocn_gm_vectors_cut.o \
        eos/mpas_ocn_time_average_coupled.o eos/mpas_ocn_effective_density_in_land_ice.o \
        eos/mpas_ocn_tendency.o eos/mpas_ocn_surface_bulk_forcing.o eos/mpas_ocn_frazil_forcing.o \
        eos/mpas_ocn_surface_land_ice_fluxes.o eos/mpas_ocn_tracer_*.o mpas_ocn_tracer_*.o \
        eos/mpas_tracer_advection_helpers_cut.o eos/ocn_diagnostics_cut.o eos/mpas_ocn_diagnostics_routines.o \
        eos/mpas_ocn_thick_ale.o eos/mpas_ocn_vmix*.o eos/stubs_vmix.o eos/mpas_ocn_equation_of_state*.o \
        mpas_ocn_vel_*.o mpas_ocn_thick_hadv.o mpas_ocn_thick_vadv.o mpas_ocn_thick_surface_flux.o mpas_ocn_forcing.o \
        mpas_ocn_high_freq_thickness_hmix_del2.o mpas_ocn_constants.o mpas_constants.o stubs_unported.o stubs.o mpas_kind_types.o \
        ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_forward_${precision}" eos/run_forward.o eos/ocn_timestep_cut.o eos/oracle_stream.o \
        eos/ocn_init_routines_cut.o \
        eos/mpas_ocn_time_integration_rk4.o eos/ocn_split_step_cut.o eos/mpas_vector_reconstruction_cut.o eos/stubs_split.o \
        eos/mpas_ocn_gm.o eos/ocn_gm_vectors_cut.o \
        eos/mpas_ocn_time_average_coupled.o eos/mpas_ocn_effective_density_in_land_ice.o \
        eos/mpas_ocn_tendency.o eos/mpas_ocn_surface_bulk_forcing.o eos/mpas_ocn_frazil_forcing.o \
        eos/mpas_ocn_surface_land_ice_fluxes.o eos/mpas_ocn_tracer_*.o mpas_ocn_tracer_*.o \
        eos/mpas_tracer_advection_helpers_cut.o eos/ocn_diagnostics_cut.o eos/mpas_ocn_diagnostics_routines.o \
        eos/mpas_ocn_thick_ale.o eos/mpas_ocn_vmix*.o eos/stubs_vmix.o eos/mpas_ocn_equation_of_state*.o \
        mpas_ocn_vel_*.o mpas_ocn_thick_hadv.o mpas_ocn_thick_vadv.o mpas_ocn_thick_surface_flux.o mpas_ocn_forcing.o \
        mpas_ocn_high_freq_thickness_hmix_del2.o mpas_ocn_constants.o mpas_constants.o stubs_unported.o stubs.o mpas_kind_types.o \
        ${libm_objects[@]+"${libm_objects[@]}"}
    if [[ -d cvmix ]]; then
        "${fc[@]}" -o "${build_dir}/run_vmix_cvmix_${precision}" cvmix/run_vmix.o eos/oracle_stream.o \
            cvmix/mpas_ocn_vmix*.o cvmix/cvmix_*.o eos/mpas_ocn_equation_of_state*.o mpas_ocn_constants.o \
            mpas_constants.o stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
        # the step and the forward mode with CVMix: the same objects, the vertical
        # mixing (and CVMix) from cvmix/ in place of eos/'s and stubs_vmix's
        step_objects=(eos/mpas_ocn_time_integration_rk4.o eos/ocn_split_step_cut.o eos/mpas_vector_reconstruction_cut.o eos/stubs_split.o \
            eos/mpas_ocn_gm.o eos/ocn_gm_vectors_cut.o \
            eos/mpas_ocn_time_average_coupled.o eos/mpas_ocn_effective_density_in_land_ice.o \
            eos/mpas_ocn_tendency.o eos/mpas_ocn_surface_bulk_forcing.o eos/mpas_ocn_frazil_forcing.o \
            eos/mpas_ocn_surface_land_ice_fluxes.o eos/mpas_ocn_tracer_*.o mpas_ocn_tracer_*.o \
            eos/mpas_tracer_advection_helpers_cut.o eos/ocn_diagnostics_cut.o eos/mpas_ocn_diagnostics_routines.o \
            eos/mpas_ocn_thick_ale.o cvmix/mpas_ocn_vmix*.o cvmix/cvmix_*.o eos/mpas_ocn_equation_of_state*.o \
            mpas_ocn_vel_*.o mpas_ocn_thick_hadv.o mpas_ocn_thick_vadv.o mpas_ocn_thick_surface_flux.o \
            mpas_ocn_forcing.o mpas_ocn_high_freq_thickness_hmix_del2.o mpas_ocn_constants.o mpas_constants.o \
            stubs_unported.o stubs.o mpas_kind_types.o)
        "${fc[@]}" -o "${build_dir}/run_split_step_cvmix_${precision}" eos/run_split_step.o eos/oracle_stream.o \
            "${step_objects[@]}" ${libm_objects[@]+"${libm_objects[@]}"}
        "${fc[@]}" -o "${build_dir}/run_forward_cvmix_${precision}" eos/run_forward.o eos/ocn_timestep_cut.o \
            eos/ocn_init_routines_cut.o \
            eos/oracle_stream.o "${step_objects[@]}" ${libm_objects[@]+"${libm_objects[@]}"}
    fi
    "${fc[@]}" -o "${build_dir}/run_deriv_two_${precision}" deriv/run_deriv_two.o deriv/oracle_stream.o deriv/deriv_two_cut.o \
        mpas_constants.o stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_init_${precision}" init/run_init.o init/oracle_stream.o init/stubs_stream.o init/mpas_ocn_init_*.o \
        init/stubs_io.o init/ocn_init_routines_cut.o eos/mpas_ocn_equation_of_state*.o mpas_ocn_constants.o mpas_constants.o stubs.o mpas_kind_types.o \
        ${libm_objects[@]+"${libm_objects[@]}"}
    "${fc[@]}" -o "${build_dir}/run_gm_${precision}" gm/run_gm.o gm/oracle_stream.o gm/mpas_ocn_gm.o \
        mpas_ocn_constants.o mpas_constants.o stubs.o mpas_kind_types.o ${libm_objects[@]+"${libm_objects[@]}"}
done
{
    echo "gfortran: $("${fc[@]}" --version | head -1)"
    echo "flags: -O0 -ffp-contract=off -cpp -ffree-form -ffree-line-length-none; r4 adds -DSINGLE_PRECISION (and -fno-range-check for mpas_ocn_gm.F); deriv_two_cut.F adds -ffrontend-optimize, and at r8 -fdefault-real-8 -fdefault-double-8"
    echo "host: $(uname -srm)"
    cat "${build_dir}/r4/libm.txt"
    if [[ -n ${cvmix_root} ]]; then echo "CVMix: ${cvmix_root} (CVMIX_SOURCES.sha256), RKIND 8 only"; fi
} > "${build_dir}/TOOLCHAIN.txt"
echo "built ${build_dir}/run_{oracle,pgrad_hmix,tendency,eos,diagnostics,tracer_advection,tracer_hmix,tend_tracer,vmix,vert_transport,btr_subcycle,split_step,forward,frazil,land_ice,gm,init,units,deriv_two}_{r4,r8}${cvmix_root:+ and run_vmix_cvmix_r8, run_split_step_cvmix_r8, run_forward_cvmix_r8}"
