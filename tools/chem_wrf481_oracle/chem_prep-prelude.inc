 use module_model_constants
 ! Registry/registry.em_shared_collection: moist(:,:,:,1) is the unused
 ! scalar slot, QV the first real one (frame/module_state_description,
 ! generated): P_QV = PARAM_FIRST_SCALAR = 2.
 integer, parameter :: PARAM_FIRST_SCALAR=2, P_QV=2
 type grid_config_rec_type
  integer :: use_theta_m=0
 end type
