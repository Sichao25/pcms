// Galerkin projections between differently partitioned meshes.
//
// The source and target meshes of the unit square or cube have different
// resolutions and are split into blocks of consecutive elements, the target's
// shifted by one rank, so the quadrature points of a target element lie in
// source elements of other ranks. Each projection must
//  - reproduce a linear source where the target space can (exactness),
//  - conserve the integral, when its right-hand side is polynomial-exact,
//  - give the target values of the same projection on a single rank, for a
//    source no target space represents (the solve and its PETSc numbering
//    over the ranks).
// The conservative projection, which intersects the meshes on each rank, runs
// on unshifted blocks with a ghosted source instead.
#include "distributed_test_utils.hpp"

#include "pcms/backends/omega_h/omega_h.hpp"
#include "pcms/field/detail/field_ops.hpp"
#include "pcms/field/function_spaces.hpp"
#include "pcms/transfer/detail/projection.hpp"
#include "pcms/transfer/l2_inner_product.hpp"
#include "pcms/transfer/projection.hpp"
#include "pcms/utility/coordinate_systems/cartesian.hpp"
#include "pcms/utility/scope_guard.hpp"

#include <Kokkos_Core.hpp>
#include <Omega_h_build.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <Omega_h_remotes.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using pcms::LO;
using pcms::Real;
using Space = std::shared_ptr<const pcms::FunctionSpace>;
using Operator = std::unique_ptr<pcms::TransferOperator<Real>>;

namespace
{

int failures = 0;

int Rank()
{
  int rank = -1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

Real MaxOverRanks(Real local)
{
  Real global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return global;
}

// Checks a value that is the same on every rank; rank 0 reports it.
void CheckClose(Real value, Real expected, Real tolerance,
                const std::string& what)
{
  if (!(std::abs(value - expected) <= tolerance)) {
    ++failures;
    if (Rank() == 0) {
      std::fprintf(stderr, "check failed: %s: %.17g != %.17g\n", what.c_str(),
                   value, expected);
    }
  }
}

// A box of `cells` cells per axis on `comm`. On several ranks it is built on
// rank 0, then split into blocks of consecutive elements of equal size, block
// (rank + shift) % ranks on each rank, with `layers` ghost layers.
Omega_h::Mesh BuildBox(Omega_h::Library& library, Omega_h::CommPtr comm,
                       int dim, LO cells, int shift, int layers)
{
  const auto build = [&](Omega_h::CommPtr on) {
    return Omega_h::build_box(on, OMEGA_H_SIMPLEX, 1.0, 1.0,
                              dim == 3 ? 1.0 : 0.0, cells, cells,
                              dim == 3 ? cells : 0, false);
  };
  if (comm->size() == 1) {
    return build(comm);
  }
  Omega_h::Mesh mesh(&library);
  if (comm->rank() == 0) {
    mesh = build(library.self());
  }
  mesh.set_comm(comm);
  LO total = mesh.nelems();
  comm->bcast(total);
  const int ranks = comm->size();
  const int block = (comm->rank() + shift) % ranks;
  const LO begin = block * total / ranks;
  const LO end = (block + 1) * total / ranks;
  // the elements this rank will own, by their current rank (0) and index
  Omega_h::Remotes owners(Omega_h::Write<Omega_h::I32>(end - begin, 0),
                          Omega_h::Write<LO>(end - begin, begin, 1));
  mesh.migrate(owners);
  if (layers > 0) {
    mesh.set_parting(OMEGA_H_GHOSTED, layers, false);
  }
  return mesh;
}

Space Lagrange(Omega_h::Mesh& mesh, int order)
{
  pcms::LagrangeOptions options;
  options.backend = pcms::LagrangeBackend::OmegaH;
  return pcms::CreateLagrangeSpace(
    pcms::omega_h::CreateGeometry(mesh, pcms::csys::CreateCartesian(mesh.dim())),
    order, 1, options);
}

pcms::Function<Real> LinearOn(const Space& space)
{
  return distributed_test::LinearField(*space);
}

// a field no P0 or P1 space represents
pcms::Function<Real> NonlinearOn(const Space& space)
{
  const auto nonlinear =
    KOKKOS_LAMBDA(const pcms::AnalyticPoint& x, const pcms::AnalyticValue& v)
  {
    Real value = x(0) * x(1);
    for (int d = 0; d < static_cast<int>(x.extent(0)); ++d) {
      value += (d + 1.0) * x(d) * x(d);
    }
    v(0) = value;
  };
  auto field = space->CreateFunction<Real>();
  pcms::Interpolate(nonlinear, field);
  return field;
}

// DOF holder coordinates rounded so that the same holder on any partition
// has the same key
using Key = std::array<long long, 3>;

// The owned values of `field` by the coordinates of their holders.
std::map<Key, Real> ByCoordinates(const pcms::Field<Real>& field)
{
  const auto coords =
    field.GetLayout().GetDOFHolderCoordinates().GetValues();
  Kokkos::View<Real**, pcms::DeviceMemorySpace> device(
    "coords", coords.extent(0), coords.extent(1));
  pcms::ConvertMismatchLayoutView2D(device, coords);
  Kokkos::View<Real**, pcms::HostMemorySpace> host(
    "coords_host", coords.extent(0), coords.extent(1));
  pcms::DeepCopyMismatchLayouts(host, device);
  const auto values = field.GetDOFHolderDataHost().GetValues();
  std::map<Key, Real> by_key;
  for (size_t i = 0; i < host.extent(0); ++i) {
    Key key{0, 0, 0};
    for (size_t d = 0; d < host.extent(1); ++d) {
      key[d] = std::llround(host(i, d) * 1e8);
    }
    by_key[key] = values(i, 0);
  }
  distributed_test::require(by_key.size() == host.extent(0),
                            "two DOF holders share a coordinate key");
  return by_key;
}

struct Case
{
  std::string name;
  std::function<Operator(Space, Space)> create;
  // whether it reproduces a linear source on a P0 / P1 target
  bool exact_p0;
  bool exact_p1;
  bool conservative;
};

std::vector<Case> Cases()
{
  using pcms::detail::LinearSolveOptions;
  using pcms::detail::ProjectionOptions;
  const auto with = [](ProjectionOptions options) {
    return [options](Space source, Space target) {
      return pcms::detail::CreateProjection(std::move(source),
                                            std::move(target), options);
    };
  };
  return {
    // on several ranks the default solve is matrix free
    {"automatic",
     [](Space source, Space target) {
       return pcms::CreateProjection(std::move(source), std::move(target));
     },
     true, true, true},
    {"assembled",
     with({.solve = {.method = LinearSolveOptions::Method::Assembled}}), true,
     true, true},
    {"matrix free",
     with({.solve = {.method = LinearSolveOptions::Method::MatrixFree}}), true,
     true, true},
    // P0's mass is diagonal, so lumping changes nothing there
    {"lumped", with({.mass_matrix_type = pcms::MassMatrixType::Lumped}), true,
     false, true},
    // exact where the interpolation is; the Monte Carlo right-hand side only
    // estimates the integral
    {"control variate",
     [](Space source, Space target) {
       return pcms::CreateControlVariateProjection(
         std::move(source), std::move(target), {.samples_per_element = 3});
     },
     false, true, false},
  };
}

// Checks `c` from `source` onto `target`, against `serial_source` onto
// `serial_target` on one rank.
void Check(const Case& c, const std::string& name, const Space& source,
           const Space& target, const Space& serial_source,
           const Space& serial_target, int order)
{
  const auto u = LinearOn(source);
  const auto f = NonlinearOn(source);
  const auto serial_f = NonlinearOn(serial_source);
  const Real integral = pcms::L2Integral(source).Apply(u);
  const auto expected = LinearOn(target);
  const auto projection = c.create(source, target);
  auto pu = target->CreateFunction<Real>();
  projection->Apply(u, pu);
  if (order == 0 ? c.exact_p0 : c.exact_p1) {
    CheckClose(pcms::detail::MaxDifference(pu, expected), 0, 1e-9,
               name + ": reproduces a linear source");
  }
  if (c.conservative) {
    CheckClose(pcms::L2Integral(target).Apply(pu), integral,
               1e-10 * std::max(1.0, std::abs(integral)),
               name + ": conserves the integral");
  }

  auto pf = target->CreateFunction<Real>();
  projection->Apply(f, pf);
  auto serial_pf = serial_target->CreateFunction<Real>();
  c.create(serial_source, serial_target)->Apply(serial_f, serial_pf);
  const auto reference = ByCoordinates(serial_pf);
  Real worst = 0;
  for (const auto& [key, value] : ByCoordinates(pf)) {
    const auto it = reference.find(key);
    distributed_test::require(it != reference.end(),
                              "a target DOF holder is not on one rank");
    worst = std::max(worst, std::abs(value - it->second));
  }
  CheckClose(MaxOverRanks(worst), 0, 1e-9,
             name + ": matches the projection on one rank");
}

void RunCases(Omega_h::Library& library, int dim, bool ghosted)
{
  const LO source_cells = dim == 2 ? 12 : 4;
  const LO target_cells = dim == 2 ? 7 : 3;
  const auto world = library.world();
  const auto self = library.self();
  auto source_mesh =
    BuildBox(library, world, dim, source_cells, 0, ghosted ? 1 : 0);
  auto target_mesh =
    BuildBox(library, world, dim, target_cells, 1, ghosted ? 1 : 0);
  auto serial_source_mesh = BuildBox(library, self, dim, source_cells, 0, 0);
  auto serial_target_mesh = BuildBox(library, self, dim, target_cells, 0, 0);
  const auto source = Lagrange(source_mesh, 1);
  const auto serial_source = Lagrange(serial_source_mesh, 1);
  for (int order : {0, 1}) {
    const auto target = Lagrange(target_mesh, order);
    const auto serial_target = Lagrange(serial_target_mesh, order);
    for (const auto& c : Cases()) {
      Check(c,
            std::to_string(dim) + "D" + (ghosted ? " ghosted" : "") +
              " P1 onto P" + std::to_string(order) + ", " + c.name,
            source, target, serial_source, serial_target, order);
    }
  }
}

// The conservative projection intersects the meshes on each rank, so the
// source elements on a rank must cover its owned target elements: the source
// has four ghost layers, and the blocks of the two meshes are not shifted.
void RunConservative(Omega_h::Library& library, int dim)
{
  const LO source_cells = dim == 2 ? 12 : 4;
  const LO target_cells = dim == 2 ? 7 : 3;
  const auto world = library.world();
  const auto self = library.self();
  auto source_mesh = BuildBox(library, world, dim, source_cells, 0, 4);
  auto target_mesh = BuildBox(library, world, dim, target_cells, 0, 1);
  auto serial_source_mesh = BuildBox(library, self, dim, source_cells, 0, 0);
  auto serial_target_mesh = BuildBox(library, self, dim, target_cells, 0, 0);
  const auto source = Lagrange(source_mesh, 1);
  const auto serial_source = Lagrange(serial_source_mesh, 1);
  const auto with = [](pcms::MassMatrixType mass) {
    return [mass](Space source, Space target) {
      return pcms::CreateConservativeProjection(
        std::move(source), std::move(target), {.mass_matrix_type = mass});
    };
  };
  const std::vector<Case> cases{
    {"conservative", with(pcms::MassMatrixType::Consistent), true, true,
     true},
    {"conservative lumped", with(pcms::MassMatrixType::Lumped), true, false,
     true},
  };
  for (int order : {0, 1}) {
    const auto target = Lagrange(target_mesh, order);
    const auto serial_target = Lagrange(serial_target_mesh, order);
    for (const auto& c : cases) {
      Check(c,
            std::to_string(dim) + "D P1 onto P" + std::to_string(order) +
              ", " + c.name,
            source, target, serial_source, serial_target, order);
    }
  }
}

} // namespace

int main(int argc, char** argv)
{
  // MPI, Kokkos, and PETSc for the assembled solve; outside the try, so that
  // a failure is reported before they are finalized
  const pcms::ScopeGuard guard(argc, argv);
  try {
    {
      Omega_h::Library library(&argc, &argv);
      for (int dim : {2, 3}) {
        for (bool ghosted : {false, true}) {
          RunCases(library, dim, ghosted);
        }
        RunConservative(library, dim);
      }
    }
    int total = 0;
    MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (Rank() == 0) {
      std::printf("distributed projection test: %d failed checks\n", total);
    }
    return total == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    distributed_test::AbortAllRanks(e.what());
  } catch (...) {
    distributed_test::AbortAllRanks("unknown exception");
  }
}
