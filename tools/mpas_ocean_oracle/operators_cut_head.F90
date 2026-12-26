! The heads of the three operator modules build.sh cuts out of the pinned
! src/operators/mpas_{matrix,vector,tensor}_operations.F: each section below
! (from its "!! module" line to the next) opens one module, and build.sh
! appends that module's routines verbatim and its "end module".  Only the
! routines the tensor hmix forms reach are cut:
!
!   mpas_matrix_operations: mpas_matrix_sym6index_to_3x3,
!     mpas_matrix_3x3_to_sym6index, mpas_matrix_cell_to_edge
!   mpas_vector_operations: mpas_vector_R3Cell_to_2DEdge,
!     mpas_vector_R3Cell_to_normalVectorEdge
!   mpas_tensor_operations: mpas_strain_rate_R3Cell,
!     mpas_divergence_of_tensor_R3Cell
!
! The modules' other routines (rotations, LU inversion, lon-lat transforms,
! the vector initialisation, mpas_test_tensor) need the domain and block
! framework, which the oracles stand in for; none is on the hmix path.
!! module mpas_matrix_operations
module mpas_matrix_operations
   use mpas_derived_types
   use mpas_pool_routines
   use mpas_constants
   implicit none
   private
   public :: mpas_matrix_sym6index_to_3x3, mpas_matrix_3x3_to_sym6index, mpas_matrix_cell_to_edge
contains
!! module mpas_vector_operations
module mpas_vector_operations
   use mpas_derived_types
   use mpas_pool_routines
   use mpas_constants
   implicit none
   private
   public :: mpas_vector_R3Cell_to_2DEdge, mpas_vector_R3Cell_to_normalVectorEdge
contains
!! module mpas_tensor_operations
module mpas_tensor_operations
   use mpas_derived_types
   use mpas_pool_routines
   use mpas_constants
   use mpas_matrix_operations
   implicit none
   private
   public :: mpas_strain_rate_R3Cell, mpas_divergence_of_tensor_R3Cell
contains
!! end
