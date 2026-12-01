// Conservative (Galerkin) projection on a partitioned mesh.
//
// The source and target are different meshes of the unit square/cube, each
// partitioned over every rank. Two properties must hold whatever the rank
// count:
//
//  - Exactness: a linear source field is reproduced exactly at every target
//    DOF, by P1 with the consistent mass matrix and by P0 (its cell averages
//    are the values at the centroids). This fails if the PETSc rows are
//    numbered per rank, if the solution is written to the wrong DOFs, or if a
//    target element misses a source element it overlaps.
//  - Conservation: the global integral of the target equals the source's. This
//    fails if ghost elements are assembled on more than one rank.
//  - Agreement with one rank: a nonlinear source field, which no target space
//    represents exactly, gives the same target values as the projection on a
//    single rank. This covers the cases the two checks above cannot pin down
//    (the lumped values, a P0 result shuffled between equal-area elements).
#include "distributed_test_utils.hpp"

#include "pcms/backends/omega_h/lagrange_layout.hpp"
#include "pcms/backends/omega_h/omega_h.hpp"
#include "pcms/field/function_spaces.hpp"
#include "pcms/transfer/mass_matrix_type.hpp"
#include "pcms/transfer/omega_h_conservative_projection.hpp"
#include "pcms/utility/coordinate_systems/cartesian.hpp"
#include "pcms/utility/mesh_geometry.hpp"

#include <Omega_h_build.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <petscsys.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <vector>

using distributed_test::require;
using pcms::LO;
using pcms::Real;

namespace
{

template <int Dim>
KOKKOS_INLINE_FUNCTION Real Linear(const Real* x)
{
  Real value = 0.5;
  for (int d = 0; d < Dim; ++d) {
    value += static_cast<Real>(d + 1) * x[d];
  }
  return value;
}

/// A field neither P0 nor P1 represents exactly, so a projection that puts
/// values on the wrong DOFs cannot match the reference by coincidence.
template <int Dim>
KOKKOS_INLINE_FUNCTION Real Nonlinear(const Real* x)
{
  Real value = x[0] * x[1];
  for (int d = 0; d < Dim; ++d) {
    value += static_cast<Real>(d + 1) * x[d] * x[d];
  }
  return value;
}

// Cells per axis of the source and target meshes.
template <int Dim>
constexpr LO kSourceCells = Dim == 2 ? 12 : 4;
template <int Dim>
constexpr LO kTargetCells = Dim == 2 ? 7 : 3;

/// The unit square (2D) or cube (3D), `n` cells per axis, partitioned over
/// `world` with `layers` ghost layers.
template <int Dim>
Omega_h::Mesh BuildMesh(Omega_h::CommPtr world, LO n, int layers)
{
  const Real z = Dim == 2 ? 0.0 : 1.0;
  const LO nz = Dim == 2 ? 0 : n;
  auto mesh =
    Omega_h::build_box(world, OMEGA_H_SIMPLEX, 1.0, 1.0, z, n, n, nz, false);
  mesh.set_parting(OMEGA_H_GHOSTED, layers, false);
  return mesh;
}

std::shared_ptr<const pcms::FunctionSpace> MakeSpace(Omega_h::Mesh& mesh,
                                                     int order)
{
  pcms::LagrangeOptions options;
  options.backend = pcms::LagrangeBackend::OmegaH;
  return pcms::CreateLagrangeSpace(
    pcms::omega_h::CreateGeometry(mesh, pcms::detail::DeferredCartesian()),
    order, 1, options);
}

/// Coordinates of every DOF holder, owned and ghost, on the host,
/// `[num_with_ghosts][Dim]`: the centroids of the mesh entities the DOF
/// holders live on (vertices for P1, elements for P0).
using HostMatrix = Kokkos::View<Real**, pcms::HostMemorySpace>;

template <int Dim>
HostMatrix DofCoordsHost(const pcms::FieldLayout& layout)
{
  const auto& oh =
    dynamic_cast<const pcms::omega_h::OmegaHLagrangeLayout&>(layout);
  auto& mesh = oh.GetMesh();
  const auto centroids = Omega_h::HostRead<Real>(
    pcms::utility::get_entity_centroids(mesh, oh.GetDOFHolderEntityDim()));
  const auto n = static_cast<LO>(centroids.size() / Dim);
  HostMatrix coords("dof coords", n, Dim);
  for (LO i = 0; i < n; ++i) {
    for (int d = 0; d < Dim; ++d) {
      coords(i, d) = centroids[i * Dim + d];
    }
  }
  return coords;
}

/// Sets every local DOF (owned and ghost) of `field` to `f`: writes the owned
/// DOFs, then synchronizes the ghosts from their owners.
template <int Dim, typename F>
void SetField(pcms::Field<Real>& field, const F& f)
{
  const auto coords = DofCoordsHost<Dim>(field.GetLayout());
  const auto n = static_cast<LO>(coords.extent(0));
  std::vector<Real> values(static_cast<size_t>(n));
  for (LO i = 0; i < n; ++i) {
    Real x[Dim];
    for (int d = 0; d < Dim; ++d) {
      x[d] = coords(i, d);
    }
    values[static_cast<size_t>(i)] = f(x);
  }
  const auto& layout = field.GetLayout();
  const auto owned = layout.GetOwnedHost();
  const LO n_owned = layout.GetNumDofHolder();
  std::vector<Real> owned_values;
  owned_values.reserve(static_cast<size_t>(n_owned));
  for (LO i = 0; i < n; ++i) {
    if (!layout.HasGhosts() || owned[i]) {
      owned_values.push_back(values[static_cast<size_t>(i)]);
    }
  }
  require(static_cast<LO>(owned_values.size()) == n_owned,
          "owned flags do not match the owned count");
  field.SetDOFHolderDataHost(distributed_test::TagLike(
    field, pcms::Rank2View<const Real, pcms::HostMemorySpace>(
             owned_values.data(), n_owned, 1)));
  field.Synchronize();
}

/// The global integral of a P0 or P1 field, over the elements each rank owns.
Real IntegrateField(Omega_h::Mesh& mesh, const pcms::Field<Real>& field,
                    int order)
{
  const int dim = mesh.dim();
  const int nv = dim + 1;
  const auto elem_verts = Omega_h::HostRead<LO>(mesh.ask_elem_verts());
  const auto coords = Omega_h::HostRead<Real>(mesh.coords());
  const auto owned = Omega_h::HostRead<Omega_h::I8>(mesh.owned(dim));
  const auto values = distributed_test::ValuesWithGhostsHost(field);
  Real local = 0.0;
  for (LO e = 0; e < mesh.nelems(); ++e) {
    if (owned[e] == 0) {
      continue;
    }
    // Simplex measure from the vertex coordinates (determinant / dim!).
    Real m[3][3] = {};
    const LO v0 = elem_verts[e * nv];
    for (int k = 1; k < nv; ++k) {
      const LO vk = elem_verts[e * nv + k];
      for (int d = 0; d < dim; ++d) {
        m[k - 1][d] = coords[vk * dim + d] - coords[v0 * dim + d];
      }
    }
    const Real det = dim == 2
                       ? m[0][0] * m[1][1] - m[0][1] * m[1][0]
                       : m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                           m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const Real measure = std::fabs(det) / (dim == 2 ? 2.0 : 6.0);
    Real mean = 0.0;
    if (order == 0) {
      mean = values(e, 0);
    } else {
      for (int k = 0; k < nv; ++k) {
        mean += values(elem_verts[e * nv + k], 0);
      }
      mean /= nv;
    }
    local += measure * mean;
  }
  return mesh.comm()->allreduce(local, Omega_h_Op::OMEGA_H_SUM);
}

/// The largest error over the DOFs this rank owns, reduced over every rank.
template <int Dim, typename F>
Real MaxOwnedError(Omega_h::Mesh& mesh, const pcms::Field<Real>& field,
                   const F& f)
{
  const auto& layout = field.GetLayout();
  const auto coords = DofCoordsHost<Dim>(layout);
  const auto owned = layout.GetOwnedHost();
  const auto values = distributed_test::ValuesWithGhostsHost(field);
  Real worst = 0.0;
  for (LO i = 0; i < static_cast<LO>(coords.extent(0)); ++i) {
    if (!owned[static_cast<size_t>(i)]) {
      continue;
    }
    Real x[Dim];
    for (int d = 0; d < Dim; ++d) {
      x[d] = coords(i, d);
    }
    worst = std::max(worst, std::fabs(values(i, 0) - f(x)));
  }
  return mesh.comm()->allreduce(worst, Omega_h_Op::OMEGA_H_MAX);
}

/// The largest error over every local DOF, ghosts included: ghosts must hold
/// their owner's value after the projection.
template <int Dim, typename F>
Real MaxLocalError(Omega_h::Mesh& mesh, const pcms::Field<Real>& field,
                   const F& f)
{
  const auto coords = DofCoordsHost<Dim>(field.GetLayout());
  const auto values = distributed_test::ValuesWithGhostsHost(field);
  Real worst = 0.0;
  for (LO i = 0; i < static_cast<LO>(coords.extent(0)); ++i) {
    Real x[Dim];
    for (int d = 0; d < Dim; ++d) {
      x[d] = coords(i, d);
    }
    worst = std::max(worst, std::fabs(values(i, 0) - f(x)));
  }
  return mesh.comm()->allreduce(worst, Omega_h_Op::OMEGA_H_MAX);
}

/// DOF coordinates rounded to a grid fine enough to tell the DOFs of the
/// test meshes apart and coarse enough to absorb roundoff, so the same DOF on
/// different partitions gets the same key.
using CoordKey = std::array<long long, 3>;

template <int Dim>
CoordKey KeyOf(const HostMatrix& coords, LO i)
{
  CoordKey key{0, 0, 0};
  for (int d = 0; d < Dim; ++d) {
    key[d] = std::llround(coords(i, d) * 1e6);
  }
  return key;
}

/// Projects `f` between the test meshes built on `comm` and returns the target
/// value of every local DOF, ghosts included, keyed by its coordinates.
template <int Dim, typename F>
std::map<CoordKey, Real> ProjectByCoords(Omega_h::CommPtr comm,
                                         int target_order,
                                         pcms::MassMatrixType mass_type,
                                         const F& f)
{
  auto source_mesh = BuildMesh<Dim>(comm, kSourceCells<Dim>, /*layers=*/3);
  auto target_mesh = BuildMesh<Dim>(comm, kTargetCells<Dim>, /*layers=*/1);
  auto source_space = MakeSpace(source_mesh, 1);
  auto target_space = MakeSpace(target_mesh, target_order);
  auto source = source_space->template CreateFunction<Real>();
  auto target = target_space->template CreateFunction<Real>();
  pcms::transfer::OmegaHConservativeProjection projection(
    source_space, target_space, mass_type);
  SetField<Dim>(source, f);
  projection.Apply(source, target);

  const auto coords = DofCoordsHost<Dim>(target.GetLayout());
  const auto values = distributed_test::ValuesWithGhostsHost(target);
  std::map<CoordKey, Real> by_coords;
  for (LO i = 0; i < static_cast<LO>(coords.extent(0)); ++i) {
    by_coords[KeyOf<Dim>(coords, i)] = values(i, 0);
  }
  require(static_cast<LO>(by_coords.size()) ==
            static_cast<LO>(coords.extent(0)),
          "two target DOFs share a coordinate key");
  return by_coords;
}

/// The largest difference, over every local DOF of every rank, between the
/// projection of a nonlinear field on `world` and on a single rank.
template <int Dim>
Real MaxDifferenceFromOneRank(Omega_h::CommPtr world, Omega_h::CommPtr self,
                              int target_order, pcms::MassMatrixType mass_type)
{
  const auto nonlinear = [](const Real* x) { return Nonlinear<Dim>(x); };
  const auto distributed =
    ProjectByCoords<Dim>(world, target_order, mass_type, nonlinear);
  const auto reference =
    ProjectByCoords<Dim>(self, target_order, mass_type, nonlinear);
  Real worst = 0.0;
  for (const auto& [key, value] : distributed) {
    const auto it = reference.find(key);
    require(it != reference.end(),
            "a target DOF has no match on the single-rank mesh");
    worst = std::max(worst, std::fabs(value - it->second));
  }
  return world->allreduce(worst, Omega_h_Op::OMEGA_H_MAX);
}

template <int Dim>
void check_projection(Omega_h::CommPtr world, Omega_h::CommPtr self,
                      int target_order, pcms::MassMatrixType mass_type)
{
  // The projection needs every source element that overlaps a target element
  // to be on that element's rank. The two meshes are partitioned separately,
  // so their partition boundaries differ; on 4 ranks one source ghost layer
  // misses some overlaps (the integral comes out about 0.3% low). Three
  // layers cover them. Gathering the missing source elements is still to do.
  auto source_mesh = BuildMesh<Dim>(world, kSourceCells<Dim>, /*layers=*/3);
  auto target_mesh = BuildMesh<Dim>(world, kTargetCells<Dim>, /*layers=*/1);
  auto source_space = MakeSpace(source_mesh, 1);
  auto target_space = MakeSpace(target_mesh, target_order);

  auto source = source_space->template CreateFunction<Real>();
  auto target = target_space->template CreateFunction<Real>();
  pcms::transfer::OmegaHConservativeProjection projection(
    source_space, target_space, mass_type);

  const auto linear = [](const Real* x) { return Linear<Dim>(x); };
  SetField<Dim>(source, linear);
  projection.Apply(source, target);

  const Real source_integral = IntegrateField(source_mesh, source, 1);
  const Real target_integral =
    IntegrateField(target_mesh, target, target_order);
  // P0 is exact for any mass type: its mass matrix is already diagonal.
  const bool exact =
    target_order == 0 || mass_type == pcms::MassMatrixType::Consistent;
  const Real owned_error =
    exact ? MaxOwnedError<Dim>(target_mesh, target, linear) : 0.0;
  const Real local_error =
    exact ? MaxLocalError<Dim>(target_mesh, target, linear) : 0.0;
  const Real one_rank_difference =
    MaxDifferenceFromOneRank<Dim>(world, self, target_order, mass_type);

  if (world->rank() == 0) {
    std::printf(
      "%dD P1 -> P%d (%s mass), %d ranks: integral %.12f vs %.12f "
      "(diff %.3g); max error owned %.3g, with ghosts %.3g; nonlinear "
      "difference from one rank %.3g\n",
      Dim, target_order,
      mass_type == pcms::MassMatrixType::Lumped ? "lumped" : "consistent",
      world->size(), target_integral, source_integral,
      std::fabs(target_integral - source_integral), owned_error, local_error,
      one_rank_difference);
  }
  require(std::fabs(target_integral - source_integral) <
            1e-8 * std::fabs(source_integral),
          "the projection does not conserve the global integral");
  require(one_rank_difference < 1e-8,
          "a nonlinear field projects differently than on a single rank");
  if (exact) {
    require(owned_error < 1e-8,
            "a linear field is not reproduced at the owned target DOFs");
    require(local_error < 1e-8,
            "ghost target DOFs do not hold their owner's projected value");
  }
}

} // namespace

int main(int argc, char** argv)
{
  try {
    MPI_Init(&argc, &argv);
    {
      Omega_h::Library library(&argc, &argv);
      // PETSc uses Kokkos, which Omega_h::Library has initialized.
      PetscInitialize(&argc, &argv, nullptr, nullptr);
      {
        auto world = library.world();
        auto self = library.self();
        const int size = world->size();
        require((size & (size - 1)) == 0,
                "needs a power-of-two rank count (Omega_h::build_box)");

        using pcms::MassMatrixType;
        check_projection<2>(world, self, 1, MassMatrixType::Consistent);
        check_projection<2>(world, self, 1, MassMatrixType::Lumped);
        check_projection<2>(world, self, 0, MassMatrixType::Consistent);
        check_projection<3>(world, self, 1, MassMatrixType::Consistent);

        if (world->rank() == 0) {
          std::printf("distributed projection test passed\n");
        }
      }
      PetscFinalize();
    }
    MPI_Finalize();
    return 0;
  } catch (const std::exception& e) {
    distributed_test::AbortAllRanks(e.what());
  } catch (...) {
    distributed_test::AbortAllRanks("unknown exception");
  }
}
