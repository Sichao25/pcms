// Interpolation of a vertex field from one Omega_h mesh read from a .osh file
// to another, partitioned over MPI ranks; a basis for scaling studies of field
// transfer.
//
// The two meshes are distinct (e.g. an initial mesh and a version of it scaled
// to another element count), so each is partitioned on its own and their
// partitions differ: PCMS finds the owning rank of each target point itself.
// The interpolation code is the same as for serial meshes. Every rank runs
// every call below (they are collective).
//
// Make the meshes with Omega_h's osh_scale, e.g.
//   osh_scale initial.osh 100000 scaled_1e5.osh
// and run
//   mpirun -np 8 ./interpolation_scaling initial.osh scaled_1e5.osh out
// The source mesh must have the real vertex tags bed_topography, temperature
// and basal_friction; each is interpolated to the target as
// TAG_interpolation with all its components at once, and both meshes are
// written to OUTPUT_DIR as VTK (humboldt_input and humboldt_transfer). A mesh
// written on fewer parts than there are ranks is repartitioned over all of
// them.
#include <Kokkos_Core.hpp>
#include <Kokkos_Timer.hpp>
#include <Omega_h_file.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <Omega_h_shape.hpp>
#include <pcms/backends/omega_h/omega_h.hpp>
#include <pcms/field/function_spaces.hpp>
#include <pcms/transfer/interpolator.hpp>
#include <pcms/utility/coordinate_systems/cartesian.hpp>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace pcms;
using HostView = Kokkos::View<Real**, HostMemorySpace>;

namespace
{

// The number of components of the real vertex tag `name` of `mesh`.
int NumComponents(Omega_h::Mesh& mesh, const std::string& name)
{
  if (!mesh.has_tag(0, name) ||
      !Omega_h::is<Omega_h::Real>(mesh.get_tagbase(0, name))) {
    throw std::runtime_error("expected a real vertex tag: " + name);
  }
  return mesh.get_tagbase(0, name)->ncomps();
}

// Sets `field` to the real vertex tag `name` of `mesh`, which has as many
// components as `field`.
void ReadTag(Omega_h::Mesh& mesh, const std::string& name,
             Function<Real>& field)
{
  const int ncomps = field.GetLayout().GetNumComponents();
  if (NumComponents(mesh, name) != ncomps) {
    throw std::runtime_error("unexpected number of components: " + name);
  }
  const Omega_h::HostRead<Omega_h::Real> tag(
    mesh.get_array<Omega_h::Real>(0, name));
  const Omega_h::HostRead<Omega_h::I8> owned(mesh.owned(0));
  HostView values("values", field.GetLayout().GetNumDofHolder(), ncomps);
  // Omega_h P1 DOFs are the owned vertices, in vertex order.
  LO row = 0;
  for (LO vertex = 0; vertex < mesh.nverts(); ++vertex) {
    if (owned[vertex]) {
      for (int c = 0; c < ncomps; ++c) {
        values(row, c) = tag[vertex * ncomps + c];
      }
      ++row;
    }
  }
  // The checked write also brings the other ranks' copies up to date.
  field.SetDOFHolderDataHost(ValueView<const Real, HostMemorySpace>(
    field.GetData().GetValueBasis(), MakeConstRank2View(values)));
}

// Sets the vertex tag `name` of `mesh` to `field`, with all its components.
void WriteTag(Omega_h::Mesh& mesh, const std::string& name,
              const Function<Real>& field)
{
  const int ncomps = field.GetLayout().GetNumComponents();
  const auto values = field.GetDOFHolderDataHost().GetValues();
  Omega_h::HostWrite<Omega_h::Real> tag(mesh.nverts() * ncomps);
  const Omega_h::HostRead<Omega_h::I8> owned(mesh.owned(0));
  LO row = 0;
  for (LO vertex = 0; vertex < mesh.nverts(); ++vertex) {
    if (owned[vertex]) {
      for (int c = 0; c < ncomps; ++c) {
        tag[vertex * ncomps + c] = values(row, c);
      }
      ++row;
    }
  }
  const auto data = mesh.sync_array(0, Omega_h::read(tag.write()), ncomps);
  if (mesh.has_tag(0, name)) {
    mesh.set_tag(0, name, data);
  } else {
    mesh.add_tag(0, name, ncomps, data);
  }
}

// The integral over `mesh` of each component of the real vertex tag `name`,
// summed over the ranks; exact for the linear field the vertex values define.
std::vector<double> Integrals(Omega_h::Mesh& mesh, const std::string& name)
{
  const int ncomps = NumComponents(mesh, name);
  const int nverts_per_elem = mesh.dim() + 1;
  const Omega_h::HostRead<Omega_h::Real> tag(
    mesh.get_array<Omega_h::Real>(0, name));
  const Omega_h::HostRead<Omega_h::LO> elem_verts(mesh.ask_elem_verts());
  const Omega_h::HostRead<Omega_h::Real> measures(
    Omega_h::measure_elements_real(&mesh));
  const Omega_h::HostRead<Omega_h::I8> owned(mesh.owned(mesh.dim()));
  std::vector<double> integrals(ncomps, 0.0);
  for (LO elem = 0; elem < mesh.nelems(); ++elem) {
    if (!owned[elem]) {
      continue;
    }
    for (int c = 0; c < ncomps; ++c) {
      double sum = 0;
      for (int v = 0; v < nverts_per_elem; ++v) {
        sum += tag[elem_verts[elem * nverts_per_elem + v] * ncomps + c];
      }
      integrals[c] += measures[elem] * sum / nverts_per_elem;
    }
  }
  for (auto& integral : integrals) {
    integral = mesh.comm()->allreduce(integral, OMEGA_H_SUM);
  }
  return integrals;
}

// The measure (area or volume) of `mesh`, summed over the ranks.
double Measure(Omega_h::Mesh& mesh)
{
  const Omega_h::HostRead<Omega_h::Real> measures(
    Omega_h::measure_elements_real(&mesh));
  const Omega_h::HostRead<Omega_h::I8> owned(mesh.owned(mesh.dim()));
  double measure = 0;
  for (LO elem = 0; elem < mesh.nelems(); ++elem) {
    if (owned[elem]) {
      measure += measures[elem];
    }
  }
  return mesh.comm()->allreduce(measure, OMEGA_H_SUM);
}

// |b - a| relative to |a|, or absolute if a is 0.
double RelativeDifference(double a, double b)
{
  return a == 0 ? std::abs(b - a) : std::abs(b - a) / std::abs(a);
}

// Spaces and interpolator for fields with one number of components.
struct Transfer
{
  std::shared_ptr<const FunctionSpace> source_space;
  std::shared_ptr<const FunctionSpace> target_space;
  std::unique_ptr<TransferOperator<Real>> interpolator;
};

// The mesh at `path`, partitioned over all ranks.
Omega_h::Mesh ReadMesh(Omega_h::Library& lib, const std::string& path)
{
  const auto world = lib.world();
  // A mesh with fewer parts than ranks is read onto the first ranks only;
  // balance spreads it, with its tags, over all of them.
  auto mesh = Omega_h::binary::read(path, world, /*strict=*/false);
  mesh.balance();
  if (world->allreduce(mesh.nelems(), OMEGA_H_MIN) == 0) {
    throw std::runtime_error(path + ": a rank holds no elements after "
                                    "partitioning; try another rank count");
  }
  return mesh;
}

// Times steps over all ranks: each step starts after a barrier, and its time
// is the max over the ranks.
class StepTimer
{
public:
  explicit StepTimer(Omega_h::CommPtr world) : world_(std::move(world))
  {
    Restart();
  }

  // Starts a step.
  void Restart()
  {
    world_->barrier();
    timer_.reset();
  }

  // Prints the time since the step started as `step` and starts the next.
  void Lap(const std::string& step)
  {
    const double seconds = world_->allreduce(timer_.seconds(), OMEGA_H_MAX);
    if (world_->rank() == 0) {
      std::printf("%-36s %.3e s\n", step.c_str(), seconds);
    }
    Restart();
  }

private:
  Omega_h::CommPtr world_;
  Kokkos::Timer timer_;
};

} // namespace

int main(int argc, char** argv)
{
  try {
    Omega_h::Library lib(&argc, &argv);
    const auto world = lib.world();
    if (argc != 4) {
      if (world->rank() == 0) {
        std::fprintf(stderr, "usage: %s SOURCE.osh ADAPTED.osh OUTPUT_DIR\n",
                     argv[0]);
      }
      return 1;
    }

    auto source_mesh = ReadMesh(lib, argv[1]);
    auto target_mesh = ReadMesh(lib, argv[2]);
    if (source_mesh.dim() != target_mesh.dim()) {
      throw std::runtime_error("the meshes have different dimensions");
    }
    const auto dim = source_mesh.dim();
    const long long source_elems = source_mesh.nglobal_ents(dim);
    const long long target_elems = target_mesh.nglobal_ents(dim);
    if (world->rank() == 0) {
      std::printf("ranks %d  source elements %lld  target elements %lld\n",
                  world->size(), source_elems, target_elems);
    }

    const std::vector<std::string> tags{"bed_topography", "temperature",
                                        "basal_friction"};

    // Timed: the setup (geometries, spaces and interpolators) and each
    // transfer.
    StepTimer timer(world);

    // Geometries and linear Lagrange spaces, exactly as in serial code, one
    // pair per number of components (temperature has one per layer). The
    // Omega_h backend is the one whose DOFs ReadTag and WriteTag assume.
    const auto system = csys::CreateCartesian(source_mesh.dim());
    const LagrangeOptions native{.backend = LagrangeBackend::OmegaH};
    const auto source_geometry = omega_h::CreateGeometry(source_mesh, system);
    const auto target_geometry = omega_h::CreateGeometry(target_mesh, system);
    std::map<int, Transfer> transfers;
    for (const auto& tag : tags) {
      const int ncomps = NumComponents(source_mesh, tag);
      auto& transfer = transfers[ncomps];
      if (transfer.source_space == nullptr) {
        transfer.source_space =
          CreateLagrangeSpace(source_geometry, 1, ncomps, native);
        transfer.target_space =
          CreateLagrangeSpace(target_geometry, 1, ncomps, native);
      }
    }

    // Once per interpolator: finds the source element and owning rank of each
    // target DOF holder, and plans the exchange of their values. Target points
    // outside the source mesh get 0.
    const OutOfBoundsPolicy outside{OutOfBoundsMode::FILL, 0.0};
    for (auto& [ncomps, transfer] : transfers) {
      transfer.interpolator = CreateInterpolator<Real>(
        transfer.source_space, transfer.target_space, outside);
    }
    timer.Lap("setup");

    // Every tag reuses the plan made above: Apply only evaluates and
    // exchanges values along it.
    Omega_h::TagSet source_tags;
    Omega_h::TagSet target_tags;
    for (const auto& tag : tags) {
      const auto interpolated = tag + "_interpolation";
      const int ncomps = NumComponents(source_mesh, tag);
      const auto& transfer = transfers.at(ncomps);
      auto source = transfer.source_space->CreateFunction<Real>(tag);
      auto target = transfer.target_space->CreateFunction<Real>(interpolated);
      ReadTag(source_mesh, tag, source);
      timer.Restart();
      transfer.interpolator->Apply(source, target);
      timer.Lap("transfer " + tag + " (" + std::to_string(ncomps) +
                " components)");
      WriteTag(target_mesh, interpolated, target);
      source_tags[0].insert(tag);
      target_tags[0].insert(interpolated);
    }

    // A rough check: interpolation is not conservative, but on meshes of the
    // same shape the integrals should be close, and closer as the target is
    // refined. A difference in domain measure shows where the boundaries
    // differ.
    const double source_measure = Measure(source_mesh);
    const double target_measure = Measure(target_mesh);
    if (world->rank() == 0) {
      std::printf("measure  source %.6e  target %.6e  relative difference "
                  "%.2e\n",
                  source_measure, target_measure,
                  RelativeDifference(source_measure, target_measure));
    }
    for (const auto& tag : tags) {
      const auto source_integrals = Integrals(source_mesh, tag);
      const auto target_integrals =
        Integrals(target_mesh, tag + "_interpolation");
      for (std::size_t c = 0; c < source_integrals.size(); ++c) {
        const auto name = source_integrals.size() == 1
                            ? tag
                            : tag + "[" + std::to_string(c) + "]";
        if (world->rank() == 0) {
          std::printf(
            "integral %s  source %.6e  target %.6e  relative "
            "difference %.2e\n",
            name.c_str(), source_integrals[c], target_integrals[c],
            RelativeDifference(source_integrals[c], target_integrals[c]));
        }
      }
    }

    source_tags[dim].insert("owner");
    target_tags[dim].insert("owner");
    const std::filesystem::path directory(argv[3]);
    if (world->rank() == 0) {
      std::filesystem::create_directories(directory);
    }
    world->barrier();
    Omega_h::vtk::write_parallel((directory / "humboldt_input").string(),
                                 &source_mesh, dim, source_tags);
    Omega_h::vtk::write_parallel((directory / "humboldt_transfer").string(),
                                 &target_mesh, dim, target_tags);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
