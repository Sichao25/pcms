// petsc requires these headers be included before petscvec
#if defined(PETSC_HAVE_KOKKOS)
#include <petscmat_kokkos.hpp>
#include <petscvec_kokkos.hpp>
#endif

#include "pcms/transfer/petsc_utils.hpp"

namespace pcms::transfer
{
PetscErrorCode createAIJMat(MPI_Comm comm, PetscInt m, PetscInt M, Mat* mat)
{
  PetscFunctionBeginUser;
  PetscCall(MatCreate(comm, mat));
  PetscCall(MatSetSizes(*mat, m, m, M, M));
#if defined(PETSC_HAVE_KOKKOS) &&                                              \
  (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP))
  PetscCall(MatSetType(*mat, MATAIJKOKKOS));
#else
  PetscCall(MatSetType(*mat, MATAIJ));
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode createVec(MPI_Comm comm, PetscInt n, PetscInt N, Vec* vec)
{
  PetscFunctionBeginUser;
  PetscCall(VecCreate(comm, vec));
  PetscCall(VecSetSizes(*vec, n, N));
#if defined(PETSC_HAVE_KOKKOS) &&                                              \
  (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP))
  PetscCall(VecSetType(*vec, VECKOKKOS));
#else
  PetscCall(VecSetType(*vec, VECSTANDARD));
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}
} // namespace pcms::transfer
