// petsc requires these headers be included before petscvec
#if defined(PETSC_HAVE_KOKKOS)
#include <petscmat_kokkos.hpp>
#include <petscvec_kokkos.hpp>
#endif

#include "pcms/transfer/petsc_utils.hpp"
#include "pcms/utility/assert.hpp"

#include <Omega_h_array.hpp>
#include <Omega_h_mesh.hpp>

#include <algorithm>
#include <numeric>
#include <vector>

namespace pcms::transfer
{
PetscErrorCode createAIJMat(MPI_Comm comm, PetscInt m, PetscInt n, PetscInt M,
                            PetscInt N, Mat* mat)
{
  PetscFunctionBeginUser;
  PetscCall(MatCreate(comm, mat));
  PetscCall(MatSetSizes(*mat, m, n, M, N));
#if defined(PETSC_HAVE_KOKKOS)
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
#if defined(PETSC_HAVE_KOKKOS)
  PetscCall(VecSetType(*vec, VECKOKKOS));
#else
  PetscCall(VecSetType(*vec, VECSTANDARD));
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscDofNumbering BuildPetscDofNumbering(
  const omega_h::OmegaHLagrangeLayout& layout)
{
  Omega_h::Mesh& mesh = layout.GetMesh();
  const int dim = layout.GetDOFHolderEntityDim();
  PCMS_ALWAYS_ASSERT(dim >= 0 && dim <= mesh.dim());
  const auto n_local = static_cast<LO>(mesh.nents(dim));
  PCMS_ALWAYS_ASSERT(n_local == layout.GetNumDofHolderWithGhosts());

  // This rank's owned DOF holders (their index among the DOF holders with
  // ghosts), in ascending global-id order.
  const auto owned_indices = layout.GetOwnedIndicesHost();
  const auto owned_gids = layout.GetGidsHost();
  std::vector<LO> by_gid(owned_gids.size());
  std::iota(by_gid.begin(), by_gid.end(), 0);
  std::stable_sort(by_gid.begin(), by_gid.end(),
                   [&](LO a, LO b) { return owned_gids(a) < owned_gids(b); });
  std::vector<LO> owned_local(by_gid.size());
  for (size_t k = 0; k < by_gid.size(); ++k) {
    owned_local[k] = owned_indices(by_gid[k]);
  }

  PetscDofNumbering numbering;
  numbering.comm = mesh.comm()->get_impl();
  numbering.num_owned = static_cast<PetscInt>(owned_local.size());
  MPI_Allreduce(&numbering.num_owned, &numbering.num_global, 1, MPIU_INT,
                MPI_SUM, numbering.comm);
  PetscInt row_start = 0;
  MPI_Exscan(&numbering.num_owned, &row_start, 1, MPIU_INT, MPI_SUM,
             numbering.comm);
  int rank = 0;
  MPI_Comm_rank(numbering.comm, &rank);
  numbering.row_start = rank == 0 ? 0 : row_start; // Exscan leaves rank 0 unset

  // Owned holders get their row here; ghosts get their owner's row from the
  // mesh's ghost synchronization.
  Omega_h::HostWrite<Omega_h::GO> rows(n_local, "petsc rows");
  for (LO i = 0; i < n_local; ++i) {
    rows[i] = -1;
  }
  for (size_t k = 0; k < owned_local.size(); ++k) {
    rows[owned_local[k]] =
      static_cast<Omega_h::GO>(numbering.row_start + static_cast<PetscInt>(k));
  }
  const auto synced = Omega_h::HostRead<Omega_h::GO>(
    mesh.sync_array(dim, Omega_h::Read<Omega_h::GO>(rows.write()), 1));

  Kokkos::View<PetscInt*, HostMemorySpace> rows_h("petsc rows", n_local);
  for (LO i = 0; i < n_local; ++i) {
    PCMS_ALWAYS_ASSERT(synced[i] >= 0 && synced[i] < numbering.num_global);
    rows_h(i) = static_cast<PetscInt>(synced[i]);
  }
  numbering.local_to_row =
    Kokkos::create_mirror_view_and_copy(DeviceMemorySpace{}, rows_h);
  return numbering;
}

} // namespace pcms::transfer
