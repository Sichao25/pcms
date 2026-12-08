#include "pcms/transfer/petsc_solver.hpp"
#include "pcms/configuration.hpp"
#include "pcms/field/point_rows.hpp"
#include "pcms/transfer/petsc_utils.hpp"
#include "pcms/utility/assert.hpp"
#ifdef PCMS_ENABLE_OMEGA_H
#include "pcms/backends/omega_h/lagrange_layout.hpp"
#include <Omega_h_comm.hpp>
#endif
#ifdef PCMS_ENABLE_OMEGA_H_MESHFIELDS
#include "pcms/backends/omega_h_meshfields/layout.hpp"
#endif
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#include <petscao.h>
#include <petscksp.h>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace pcms::transfer::detail
{

namespace
{

void Check(PetscErrorCode ierr)
{
  if (ierr != PETSC_SUCCESS) {
    throw pcms_error("PetscSolver: PETSc error " + std::to_string(ierr));
  }
}

// Destroys a PETSc object.
template <auto Destroy>
struct PetscDestroy
{
  template <typename Handle>
  void operator()(Handle handle) const
  {
    Destroy(&handle);
  }
};

template <typename Handle, auto Destroy>
using PetscPtr =
  std::unique_ptr<std::remove_pointer_t<Handle>, PetscDestroy<Destroy>>;

template <typename T>
using DeviceView = Kokkos::View<T*, DeviceMemorySpace>;
using UnmanagedScalars = Kokkos::View<PetscScalar*, DeviceMemorySpace,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

constexpr bool DeviceIsHost =
  Kokkos::SpaceAccessibility<Kokkos::HostSpace, DeviceMemorySpace>::accessible;

// the array of `vector` in DeviceMemorySpace
void RequireDeviceArray(PetscMemType memtype)
{
  if (DeviceIsHost != static_cast<bool>(PetscMemTypeHost(memtype))) {
    throw pcms_error("PetscSolver: the PETSc vector is not in the memory "
                     "space of the PCMS device");
  }
}

// The owned global ids in ascending order: row r of the matrix is the r-th.
DeviceView<GO> SortedGids(GlobalIDView<DeviceMemorySpace> gids)
{
  DeviceView<GO> sorted(
    Kokkos::view_alloc(Kokkos::WithoutInitializing, "petsc_sorted_gids"),
    gids.size());
  Kokkos::parallel_for(
    "pcms::PetscSolver::CopyGids",
    Kokkos::RangePolicy<DefaultExecutionSpace>(
      0, static_cast<LO>(sorted.extent(0))),
    KOKKOS_LAMBDA(const LO i) { sorted(i) = gids[i]; });
  Kokkos::sort(sorted);
  return sorted;
}

// The ranks the rows of `layout` are distributed over: PETSC_COMM_SELF for a
// serial layout, MPI_COMM_NULL for a distributed one whose ranks are unknown.
MPI_Comm Communicator(const FieldLayout& layout)
{
  if (!layout.IsDistributed()) {
    return PETSC_COMM_SELF;
  }
#ifdef PCMS_ENABLE_OMEGA_H
  if (const auto* omega_h =
        dynamic_cast<const omega_h::OmegaHLagrangeLayout*>(&layout)) {
    return omega_h->GetMesh().comm()->get_impl();
  }
#endif
#ifdef PCMS_ENABLE_OMEGA_H_MESHFIELDS
  if (const auto* meshfields =
        dynamic_cast<const omega_h_meshfields::MeshFieldsAdapterLayout*>(
          &layout)) {
    return meshfields->GetMesh().comm()->get_impl();
  }
#endif
  return MPI_COMM_NULL;
}

// The rows of a distributed matrix: each rank owns the rows [start, start +
// size) of its owned holders, in ascending global-id order.
struct Numbering
{
  PetscInt start = 0;
  PetscInt global = 0;
  // the row of each holder the evaluation rows index: a ghost has its owner's
  // row, a holder no rank owns -1 (PETSc ignores the entry)
  DeviceView<PetscInt> holder_rows;
};

PetscInt ToPetscInt(GO value)
{
  if (value > std::numeric_limits<PetscInt>::max()) {
    throw pcms_error("PetscSolver: a global id exceeds the PETSc index range; "
                     "configure PETSc with --with-64-bit-indices");
  }
  return static_cast<PetscInt>(value);
}

// Collective over `comm`.
Numbering Number(MPI_Comm comm, const DeviceView<GO>& sorted,
                 GlobalIDView<DeviceMemorySpace> holder_gids)
{
  const auto sorted_h =
    Kokkos::create_mirror_view_and_copy(HostMemorySpace{}, sorted);
  const auto size = static_cast<PetscInt>(sorted_h.extent(0));
  Numbering numbering;
  MPI_Exscan(&size, &numbering.start, 1, MPIU_INT, MPI_SUM, comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  if (rank == 0) {
    numbering.start = 0; // MPI_Exscan leaves it undefined there
  }
  MPI_Allreduce(&size, &numbering.global, 1, MPIU_INT, MPI_SUM, comm);
  const GO local_max_gid = size > 0 ? sorted_h(size - 1) : -1;
  GO max_gid = -1;
  MPI_Allreduce(&local_max_gid, &max_gid, 1, MPI_INT64_T, MPI_MAX, comm);

  std::vector<PetscInt> application(size);
  std::vector<PetscInt> petsc(size);
  for (PetscInt i = 0; i < size; ++i) {
    application[i] = ToPetscInt(sorted_h(i));
    petsc[i] = numbering.start + i;
  }
  // global ids 0..global-1 (one owner each) allow the memory-scalable map
  const bool permutation = max_gid + 1 == numbering.global;
  AO ao = nullptr;
  if (permutation) {
    Check(AOCreateMemoryScalable(comm, size, application.data(), petsc.data(),
                                 &ao));
  } else {
    Check(AOCreateMapping(comm, size, application.data(), petsc.data(), &ao));
  }
  const PetscPtr<AO, AODestroy> owner(ao);

  const auto num_holders = static_cast<PetscInt>(holder_gids.size());
  std::vector<PetscInt> rows(num_holders);
  {
    Kokkos::View<GO*, DeviceMemorySpace> gids(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "petsc_holder_gids"),
      num_holders);
    Kokkos::parallel_for(
      "pcms::PetscSolver::CopyHolderGids",
      Kokkos::RangePolicy<DefaultExecutionSpace>(0, num_holders),
      KOKKOS_LAMBDA(const LO h) { gids(h) = holder_gids[h]; });
    const auto gids_h =
      Kokkos::create_mirror_view_and_copy(HostMemorySpace{}, gids);
    for (PetscInt h = 0; h < num_holders; ++h) {
      // the memory-scalable map knows only 0..global-1
      const GO gid = gids_h(h);
      rows[h] = gid < 0 || (permutation && gid > max_gid) ? -1 : ToPetscInt(gid);
    }
  }
  Check(AOApplicationToPetsc(ao, num_holders, rows.data()));
  Kokkos::View<PetscInt*, HostMemorySpace> rows_h(rows.data(), rows.size());
  numbering.holder_rows = Kokkos::create_mirror_view_and_copy(
    DeviceMemorySpace{}, rows_h);
  return numbering;
}

// the local row of `gid`, or -1 if no owned holder has it
KOKKOS_INLINE_FUNCTION PetscInt RowOf(const DeviceView<GO>& sorted, GO gid)
{
  LO lo = 0;
  LO hi = static_cast<LO>(sorted.extent(0));
  while (lo < hi) {
    const LO mid = lo + (hi - lo) / 2;
    if (sorted(mid) < gid) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < static_cast<LO>(sorted.extent(0)) && sorted(lo) == gid
           ? static_cast<PetscInt>(lo)
           : PetscInt{-1};
}

// the row of each owned holder
DeviceView<PetscInt> OwnedRows(GlobalIDView<DeviceMemorySpace> gids,
                               const DeviceView<GO>& sorted)
{
  DeviceView<PetscInt> rows(
    Kokkos::view_alloc(Kokkos::WithoutInitializing, "petsc_owned_rows"),
    gids.size());
  Kokkos::parallel_for(
    "pcms::PetscSolver::OwnedRows",
    Kokkos::RangePolicy<DefaultExecutionSpace>(0,
                                               static_cast<LO>(rows.extent(0))),
    KOKKOS_LAMBDA(const LO o) { rows(o) = RowOf(sorted, gids[o]); });
  return rows;
}

// The COO entries of E^T W E: one n x n block per run of consecutive points
// with the same support (an element's points), in the holders' global rows.
struct Coo
{
  DeviceView<PetscInt> rows;
  DeviceView<PetscInt> columns;
  DeviceView<PetscScalar> values;
};

// whether point p's support differs from point p - 1's
KOKKOS_INLINE_FUNCTION bool StartsBlock(
  const Kokkos::View<const LO*, DeviceMemorySpace>& offsets,
  const Kokkos::View<const LO*, DeviceMemorySpace>& holders, LO p)
{
  if (p == 0) {
    return true;
  }
  const LO n = offsets(p + 1) - offsets(p);
  if (n != offsets(p) - offsets(p - 1)) {
    return true;
  }
  for (LO i = 0; i < n; ++i) {
    if (holders(offsets(p) + i) != holders(offsets(p - 1) + i)) {
      return true;
    }
  }
  return false;
}

Coo AssembleCoo(const pcms::detail::PointRows& rows,
                const DeviceView<PetscInt>& holder_rows,
                const Kokkos::View<const Real*, DeviceMemorySpace>& weights)
{
  const auto num_points = static_cast<LO>(rows.offsets.extent(0)) - 1;
  const auto offsets = rows.offsets;
  const auto holders = rows.holders;
  const auto entries = rows.values;

  // the first point of each block, and num_points after the last
  DeviceView<LO> first(
    Kokkos::view_alloc(Kokkos::WithoutInitializing, "coo_block_first"),
    num_points + 1);
  LO num_blocks = 0;
  Kokkos::parallel_scan(
    "pcms::PetscSolver::CooBlocks",
    Kokkos::RangePolicy<DefaultExecutionSpace>(0, num_points + 1),
    KOKKOS_LAMBDA(const LO p, LO& partial, const bool final) {
      const bool starts = p == num_points || StartsBlock(offsets, holders, p);
      if (final && starts) {
        first(partial) = p;
      }
      if (p < num_points && starts) {
        ++partial;
      }
    },
    num_blocks);

  DeviceView<LO> start("coo_start", num_blocks + 1);
  Kokkos::parallel_scan(
    "pcms::PetscSolver::CooOffsets",
    Kokkos::RangePolicy<DefaultExecutionSpace>(0, num_blocks + 1),
    KOKKOS_LAMBDA(const LO b, LO& partial, const bool final) {
      if (final) {
        start(b) = partial;
      }
      if (b < num_blocks) {
        const LO n = offsets(first(b) + 1) - offsets(first(b));
        partial += n * n;
      }
    });
  LO nnz = 0;
  Kokkos::deep_copy(nnz, Kokkos::subview(start, num_blocks));
  Coo coo{DeviceView<PetscInt>("coo_rows", nnz),
          DeviceView<PetscInt>("coo_columns", nnz),
          DeviceView<PetscScalar>("coo_values", nnz)};
  const auto out_rows = coo.rows;
  const auto out_columns = coo.columns;
  const auto out_values = coo.values;
  Kokkos::parallel_for(
    "pcms::PetscSolver::Coo",
    Kokkos::RangePolicy<DefaultExecutionSpace>(0, num_blocks),
    KOKKOS_LAMBDA(const LO b) {
      const LO head = offsets(first(b));
      const LO n = offsets(first(b) + 1) - head;
      for (LO i = 0; i < n; ++i) {
        for (LO j = 0; j < n; ++j) {
          Real value = 0;
          for (LO p = first(b); p < first(b + 1); ++p) {
            value +=
              weights(p) * entries(offsets(p) + i) * entries(offsets(p) + j);
          }
          const LO k = start(b) + i * n + j;
          out_rows(k) = holder_rows(holders(head + i));
          out_columns(k) = holder_rows(holders(head + j));
          out_values(k) = value;
        }
      }
    });
  return coo;
}

// x = B^-1 b by a KSP on the assembled B, one solve per component, over the
// ranks of the layout
class PetscSolver final : public LinearSolver
{
public:
  PetscSolver(const BilinearForm& form,
              const pcms::detail::LinearSolveOptions& options)
  {
    const auto& layout = *form.TestSpace()->GetLayout();
    const MPI_Comm comm = Communicator(layout);
    if (comm == MPI_COMM_NULL) {
      throw pcms_error("PetscSolver: the layout is distributed over ranks the "
                       "assembled solve cannot number its rows on");
    }
    if (form.UsesMetric()) {
      throw pcms_error("PetscSolver: the assembled solve needs G = I");
    }
    const auto* source = pcms::detail::AsRowsSource(form.TestEvaluator());
    if (source == nullptr) {
      throw pcms_error("PetscSolver: the assembled solve needs an evaluator "
                       "with evaluation rows");
    }
    const auto gids = layout.GetGids();
    const auto sorted = SortedGids(gids);
    size_ = static_cast<PetscInt>(sorted.extent(0));
    owned_rows_ = OwnedRows(gids, sorted);

    // only the owner of an element has its points, so the ranks' entries,
    // which PETSc adds up, count each element once
    const auto numbering = Number(comm, sorted, source->HolderGids());
    const auto coo = AssembleCoo(source->Rows(), numbering.holder_rows,
                                 form.GetQuadrature().weights);
    const auto nnz = static_cast<PetscCount>(coo.rows.extent(0));
    // the symbolic phase of PETSc runs on the host
    auto coo_rows =
      Kokkos::create_mirror_view_and_copy(HostMemorySpace{}, coo.rows);
    auto coo_columns =
      Kokkos::create_mirror_view_and_copy(HostMemorySpace{}, coo.columns);
    Mat matrix = nullptr;
    Check(createAIJMat(comm, size_, numbering.global, &matrix));
    matrix_.reset(matrix);
    Check(MatSetPreallocationCOO(matrix_.get(), nnz, coo_rows.data(),
                                 coo_columns.data()));
    Check(MatSetValuesCOO(matrix_.get(), coo.values.data(), INSERT_VALUES));
    Vec vector = nullptr;
    Check(createVec(comm, size_, numbering.global, &vector));
    rhs_.reset(vector);
    Check(createVec(comm, size_, numbering.global, &vector));
    solution_.reset(vector);

    KSP ksp = nullptr;
    Check(KSPCreate(comm, &ksp));
    ksp_.reset(ksp);
    Check(KSPSetOperators(ksp_.get(), matrix_.get(), matrix_.get()));
    Check(KSPSetType(ksp_.get(), KSPCG));
    PC pc = nullptr;
    Check(KSPGetPC(ksp_.get(), &pc));
    Check(PCSetType(pc, PCJACOBI));
    Check(KSPSetNormType(ksp_.get(), KSP_NORM_UNPRECONDITIONED));
    Check(KSPSetTolerances(
      ksp_.get(), options.relative_tolerance, PETSC_DEFAULT, PETSC_DEFAULT,
      options.max_iterations > 0 ? options.max_iterations : numbering.global));
    if (!options.petsc_options_prefix.empty()) {
      Check(
        KSPSetOptionsPrefix(ksp_.get(), options.petsc_options_prefix.c_str()));
    }
    Check(KSPSetFromOptions(ksp_.get()));
    Check(KSPSetUp(ksp_.get()));
  }

  void Solve(const Field<Real>& functional,
             Field<Real>& solution) const override
  {
    const auto b = functional.GetDOFHolderData().GetValues();
    const auto rows = owned_rows_;
    Kokkos::View<Real**, DeviceMemorySpace> x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "petsc_solution"),
      b.extent(0), b.extent(1));
    for (std::size_t c = 0; c < b.extent(1); ++c) {
      PetscScalar* rhs_array = nullptr;
      PetscMemType memtype{};
      Check(VecGetArrayWriteAndMemType(rhs_.get(), &rhs_array, &memtype));
      RequireDeviceArray(memtype);
      const UnmanagedScalars rhs(rhs_array, static_cast<std::size_t>(size_));
      Kokkos::deep_copy(rhs, PetscScalar(0));
      Kokkos::parallel_for(
        "pcms::PetscSolver::Pack",
        Kokkos::RangePolicy<DefaultExecutionSpace>(0, rows.extent(0)),
        KOKKOS_LAMBDA(const LO o) { rhs(rows(o)) = b(o, c); });
      Kokkos::fence();
      Check(VecRestoreArrayWriteAndMemType(rhs_.get(), &rhs_array));
      Check(KSPSolve(ksp_.get(), rhs_.get(), solution_.get()));
      KSPConvergedReason reason{};
      Check(KSPGetConvergedReason(ksp_.get(), &reason));
      if (reason < 0) {
        throw pcms_error("PetscSolver: the KSP did not converge");
      }
      const PetscScalar* result_array = nullptr;
      Check(
        VecGetArrayReadAndMemType(solution_.get(), &result_array, &memtype));
      RequireDeviceArray(memtype);
      const Kokkos::View<const PetscScalar*, DeviceMemorySpace,
                         Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        result(result_array, static_cast<std::size_t>(size_));
      Kokkos::parallel_for(
        "pcms::PetscSolver::Unpack",
        Kokkos::RangePolicy<DefaultExecutionSpace>(0, rows.extent(0)),
        KOKKOS_LAMBDA(const LO o) { x(o, c) = result(rows(o)); });
      Kokkos::fence();
      Check(VecRestoreArrayReadAndMemType(solution_.get(), &result_array));
    }
    solution.SetDOFHolderDataUnchecked(MakeConstRank2View(x));
  }

private:
  PetscInt size_ = 0;
  DeviceView<PetscInt> owned_rows_;
  // destroyed in reverse order: the KSP before the matrix it uses
  PetscPtr<Mat, MatDestroy> matrix_;
  PetscPtr<Vec, VecDestroy> rhs_;
  PetscPtr<Vec, VecDestroy> solution_;
  PetscPtr<KSP, KSPDestroy> ksp_;
};

} // namespace

std::unique_ptr<LinearSolver> CreatePetscSolver(
  const BilinearForm& form, const pcms::detail::LinearSolveOptions& options)
{
  PetscBool initialized = PETSC_FALSE;
  Check(PetscInitialized(&initialized));
  if (!initialized) {
    throw pcms_error("PetscSolver: PETSc is not initialized; keep a "
                     "pcms::ScopeGuard (pcms/utility/scope_guard.hpp) in "
                     "scope, or call PetscInitialize");
  }
  return std::make_unique<PetscSolver>(form, options);
}

} // namespace pcms::transfer::detail
