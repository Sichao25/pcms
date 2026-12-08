#ifndef PCMS_TRANSFER_PETSC_UTILS_HPP
#define PCMS_TRANSFER_PETSC_UTILS_HPP

#include <petscconf.h>
#include <petscmat.h>
#include <petscvec.h>
#include <Kokkos_Macros.hpp>

// GPU builds require PETSc with Kokkos support for device-resident
// matrix/vector types
#if (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)) &&             \
  !defined(PETSC_HAVE_KOKKOS)
#error "GPU build (CUDA/HIP) requires PETSc compiled with Kokkos support \
(configure with --with-kokkos)"
#endif

namespace pcms::transfer
{
// Creates an AIJ matrix distributed over `comm`, with `m` rows and columns on
// this rank and `M` in all: Kokkos AIJ on GPU builds, AIJ otherwise.
// Preallocate it with MatSetPreallocationCOO.
PetscErrorCode createAIJMat(MPI_Comm comm, PetscInt m, PetscInt M, Mat* mat);

// Creates a vector distributed over `comm`, with `n` entries on this rank and
// `N` in all: a Kokkos vector on GPU builds, a standard one otherwise.
PetscErrorCode createVec(MPI_Comm comm, PetscInt n, PetscInt N, Vec* vec);
} // namespace pcms::transfer

#endif // PCMS_TRANSFER_PETSC_UTILS_HPP
