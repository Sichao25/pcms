#ifndef PCMS_TRANSFER_PETSC_UTILS_HPP
#define PCMS_TRANSFER_PETSC_UTILS_HPP

#include <petscconf.h>
#include <petscmat.h>
#include <petscvec.h>
#include <Kokkos_Core.hpp>
#include <Kokkos_Macros.hpp>
#include <Omega_h_array.hpp>
#include <mpi.h>

#include "pcms/backends/omega_h/lagrange_layout.hpp"
#include "pcms/utility/memory_spaces.hpp"

// GPU builds require PETSc with Kokkos support for device-resident
// matrix/vector types
#if (defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)) &&             \
  !defined(PETSC_HAVE_KOKKOS)
#error "GPU build (CUDA/HIP) requires PETSc compiled with Kokkos support \
(configure with --with-kokkos)"
#endif

namespace pcms::transfer
{
// An AIJ matrix distributed over `comm`: this rank owns `m` rows and the
// diagonal block's `n` columns; the global size is `M` x `N`. Uses the Kokkos
// type when PETSc has Kokkos. Preallocate with MatSetPreallocationCOO.
PetscErrorCode createAIJMat(MPI_Comm comm, PetscInt m, PetscInt n, PetscInt M,
                            PetscInt N, Mat* mat);

// A vector distributed over `comm`: `n` entries on this rank, `N` in total.
PetscErrorCode createVec(MPI_Comm comm, PetscInt n, PetscInt N, Vec* vec);

/**
 * \brief How the DOF holders of an Omega_h Lagrange layout map to the rows of
 * a parallel PETSc matrix or vector.
 *
 * Each rank owns a contiguous block of rows, `[row_start, row_start +
 * num_owned)`, one per DOF holder the mesh says it owns, in ascending global-id
 * order. A ghost DOF holder maps to its owner's row, so a rank can assemble
 * into it and PETSc delivers the contribution to the owner.
 *
 * On a single rank this is the same numbering `GetGlobalToLocalPermutation()`
 * gives: every DOF holder is owned, ordered by global id.
 */
struct PetscDofNumbering
{
  /// The communicator the rows are distributed over (the mesh's).
  MPI_Comm comm = MPI_COMM_NULL;
  /// Rows owned by this rank.
  PetscInt num_owned = 0;
  /// Rows over all ranks.
  PetscInt num_global = 0;
  /// First row this rank owns.
  PetscInt row_start = 0;
  /// The PETSc row of each local DOF holder, ghosts included.
  Kokkos::View<PetscInt*, DeviceMemorySpace> local_to_row;
};

/// Build the numbering for `layout`. Collective over the layout's mesh.
[[nodiscard]] PetscDofNumbering BuildPetscDofNumbering(
  const omega_h::OmegaHLagrangeLayout& layout);

/// Whether element `e` of `mesh` should be assembled on this rank: only its
/// owner does, so no element is counted on more than one rank.
[[nodiscard]] inline Omega_h::Read<Omega_h::I8> AssembledElements(
  Omega_h::Mesh& mesh)
{
  return mesh.owned(mesh.dim());
}

/// Write the rows this rank owns of `solution` (row order, as a solve returns
/// them) into `values`, indexed by owned DOF holder of `layout`. Ghosts are not
/// part of `values`; synchronize them from their owners after writing the
/// field.
template <typename Values>
void ScatterOwnedSolution(const PetscDofNumbering& numbering,
                          const FieldLayout& layout,
                          const Omega_h::Reals& solution, int num_components,
                          Values values)
{
  const auto rows = numbering.local_to_row;
  const PetscInt row_start = numbering.row_start;
  const LO num_owned = layout.GetNumDofHolder();
  const bool has_ghosts = layout.HasGhosts();
  const auto owned_indices = layout.GetOwnedIndices();
  Kokkos::parallel_for(
    "scatter_owned_solution",
    Kokkos::RangePolicy<DeviceMemorySpace::execution_space>(0, num_owned),
    KOKKOS_LAMBDA(int o) {
      const LO i = has_ghosts ? owned_indices(o) : o;
      const PetscInt r = rows(i) - row_start;
      for (int c = 0; c < num_components; ++c) {
        values(o, c) = solution[r * num_components + c];
      }
    });
}
} // namespace pcms::transfer

#endif // PCMS_TRANSFER_PETSC_UTILS_HPP
