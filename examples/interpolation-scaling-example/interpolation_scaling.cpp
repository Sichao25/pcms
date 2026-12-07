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
// The source mesh must have the scalar real vertex tags ice_thickness and
// surface_height; each is interpolated to the target as TAG_interpolation,
// and both meshes are written to OUTPUT_DIR as VTK (humboldt_input and
// humboldt_transfer). A mesh written on fewer parts than there are ranks is
// repartitioned over all of them.
#include <Kokkos_Core.hpp>
#include <Kokkos_Timer.hpp>
#include <Omega_h_file.hpp>
#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <pcms/backends/omega_h/omega_h.hpp>
#include <pcms/field/function_spaces.hpp>
#include <pcms/transfer/interpolator.hpp>
#include <pcms/utility/coordinate_systems/cartesian.hpp>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>

using namespace pcms;
using HostView = Kokkos::View<Real**, HostMemorySpace>;

namespace
{

// Sets `field` to the scalar real vertex tag `name` of `mesh`.
void ReadTag(Omega_h::Mesh& mesh, const std::string& name,
             Function<Real>& field)
{
  if (!mesh.has_tag(0, name) ||
      !Omega_h::is<Omega_h::Real>(mesh.get_tagbase(0, name)) ||
      mesh.get_tagbase(0, name)->ncomps() != 1) {
    throw std::runtime_error("expected a scalar real vertex tag: " + name);
  }
  const Omega_h::HostRead<Omega_h::Real> tag(
    mesh.get_array<Omega_h::Real>(0, name));
  const Omega_h::HostRead<Omega_h::I8> owned(mesh.owned(0));
  HostView values("values", field.GetLayout().GetNumDofHolder(), 1);
  // Omega_h P1 DOFs are the owned vertices, in vertex order.
  LO row = 0;
  for (LO vertex = 0; vertex < mesh.nverts(); ++vertex) {
    if (owned[vertex]) {
      values(row++, 0) = tag[vertex];
    }
  }
  // The checked write also brings the other ranks' copies up to date.
  field.SetDOFHolderDataHost(ValueView<const Real, HostMemorySpace>(
    field.GetData().GetValueBasis(), MakeConstRank2View(values)));
}

// Sets the vertex tag `name` of `mesh` to `field`.
void WriteTag(Omega_h::Mesh& mesh, const std::string& name,
              const Function<Real>& field)
{
  const auto values = field.GetDOFHolderDataHost().GetValues();
  Omega_h::HostWrite<Omega_h::Real> tag(mesh.nverts());
  const Omega_h::HostRead<Omega_h::I8> owned(mesh.owned(0));
  LO row = 0;
  for (LO vertex = 0; vertex < mesh.nverts(); ++vertex) {
    if (owned[vertex]) {
      tag[vertex] = values(row++, 0);
    }
  }
  const auto data = mesh.sync_array(0, Omega_h::read(tag.write()), 1);
  if (mesh.has_tag(0, name)) {
    mesh.set_tag(0, name, data);
  } else {
    mesh.add_tag(0, name, 1, data);
  }
}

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

// Max over the ranks of the seconds since `timer` was reset.
double MaxSeconds(const Omega_h::CommPtr& world, const Kokkos::Timer& timer)
{
  return world->allreduce(timer.seconds(), OMEGA_H_MAX);
}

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

    // Geometries and linear Lagrange spaces, exactly as in serial code. The
    // Omega_h backend is the one whose DOFs ReadTag and WriteTag assume.
    const auto system = csys::CreateCartesian(source_mesh.dim());
    const LagrangeOptions native{.backend = LagrangeBackend::OmegaH};
    auto source_space = CreateLagrangeSpace(
      omega_h::CreateGeometry(source_mesh, system), 1, 1, native);
    auto target_space = CreateLagrangeSpace(
      omega_h::CreateGeometry(target_mesh, system), 1, 1, native);

    auto source = source_space->CreateFunction<Real>("source");
    auto target = target_space->CreateFunction<Real>("target");

    // Once: finds the source element and owning rank of each target DOF
    // holder, and plans the exchange of their values. Target points outside
    // the source mesh get 0.
    const OutOfBoundsPolicy outside{OutOfBoundsMode::FILL, 0.0};
    world->barrier();
    Kokkos::Timer timer;
    const auto interpolator =
      CreateInterpolator<Real>(source_space, target_space, outside);
    const double create_seconds = MaxSeconds(world, timer);

    const auto dim = source_mesh.dim();
    const long long source_elems = source_mesh.nglobal_ents(dim);
    const long long target_elems = target_mesh.nglobal_ents(dim);
    if (world->rank() == 0) {
      std::printf("ranks %d  source elements %lld  target elements %lld\n"
                  "create %.3e s\n",
                  world->size(), source_elems, target_elems, create_seconds);
    }

    // Every tag reuses the plan made above: Apply only evaluates and
    // exchanges values along it. Only Apply is timed.
    Omega_h::TagSet source_tags;
    Omega_h::TagSet target_tags;
    for (const std::string tag : {"ice_thickness", "surface_height"}) {
      const auto interpolated = tag + "_interpolation";
      ReadTag(source_mesh, tag, source);
      world->barrier();
      timer.reset();
      interpolator->Apply(source, target);
      const double apply_seconds = MaxSeconds(world, timer);
      WriteTag(target_mesh, interpolated, target);
      source_tags[0].insert(tag);
      target_tags[0].insert(interpolated);
      if (world->rank() == 0) {
        std::printf("apply %.3e s  %s\n", apply_seconds, tag.c_str());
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
