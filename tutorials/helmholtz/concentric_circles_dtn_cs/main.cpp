#include "gmsh.h"

#include <gmshddm/ContextDtNCRS.h>
#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include <gmshfem/gmshfemDefines.h>

#include <petsc.h>

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;
using namespace gmshddm::mpi;

using namespace gmshfem;
using namespace gmshfem::domain;
using namespace gmshfem::equation;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;

namespace {

  // nDom annuli bounded by nDom + 1 complete circles. Every interface is one
  // closed curve shared by exactly two annuli: there are deliberately no
  // cross-points or endpoint constraints in this tutorial.
  void concentricAnnuli(unsigned nDom, double rInner, double rOuter, double lc)
  {
    gmsh::model::add("concentric_annuli_dtn");
    // Meshing is performed on rank zero below. Keeping it single-threaded also
    // makes standalone runs reproducible.
    gmsh::option::setNumber("General.NumThreads", 1.);

    std::vector< int > circles(nDom + 1), loops(nDom + 1), surfaces(nDom);
    for(unsigned i = 0; i <= nDom; ++i) {
      const double radius = std::sqrt(rInner * rInner
                                      + static_cast< double >(i) * (rOuter * rOuter - rInner * rInner) / nDom);
      circles[i] = gmsh::model::occ::addCircle(0., 0., 0., radius);
      loops[i] = gmsh::model::occ::addCurveLoop({circles[i]});
    }
    for(unsigned i = 0; i < nDom; ++i) {
      // OCC expects the exterior wire first, followed by the hole wires.
      surfaces[i] = gmsh::model::occ::addPlaneSurface({loops[i + 1], loops[i]});
    }

    gmsh::model::occ::synchronize();

    gmsh::model::addPhysicalGroup(1, {circles.front()}, 1);
    gmsh::model::setPhysicalName(1, 1, "gammaInner");
    gmsh::model::addPhysicalGroup(1, {circles.back()}, 2);
    gmsh::model::setPhysicalName(1, 2, "gammaOuter");

    for(unsigned i = 0; i < nDom; ++i) {
      gmsh::model::addPhysicalGroup(2, {surfaces[i]}, i + 1);
      gmsh::model::setPhysicalName(2, i + 1, "omega_" + std::to_string(i));
      if(i + 1 < nDom) {
        gmsh::model::addPhysicalGroup(1, {circles[i + 1]}, 200 + i);
        gmsh::model::setPhysicalName(1, 200 + i, "sigma_" + std::to_string(i) + "_" + std::to_string(i + 1));
      }
    }

    std::vector< std::pair< int, int > > points;
    gmsh::model::getEntities(points, 0);
    gmsh::model::mesh::setSize(points, lc);

    if(getMPISize() == 1) {
      gmsh::model::mesh::generate(2);
      return;
    }

    // The unstructured mesher can assign different node tags when invoked
    // independently by several MPI processes. Generate one mesh and reload it
    // everywhere so opposing interface fields have exactly the same DOF keys.
    unsigned long long meshRunId = 0;
    if(getMPIRank() == 0) {
      meshRunId = static_cast< unsigned long long >(
          std::chrono::high_resolution_clock::now().time_since_epoch().count());
    }
    MPI_Bcast(&meshRunId, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    const std::string meshFile =
        ".gmshddm_concentric_" + std::to_string(meshRunId) + ".msh";
    if(getMPIRank() == 0) {
      gmsh::model::mesh::generate(2);
      gmsh::model::mesh::createEdges();
      gmsh::model::mesh::createFaces();
      gmsh::write(meshFile);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    gmsh::clear();
    gmsh::open(meshFile);
    MPI_Barrier(MPI_COMM_WORLD);
    if(getMPIRank() == 0) std::remove(meshFile.c_str());
    MPI_Barrier(MPI_COMM_WORLD);
  }

  DtNEigenvalueSelection parseEigenvalueSelection(const std::string &name)
  {
    if(name == "modulus") return DtNEigenvalueSelection::SmallestMagnitude;
    if(name == "real") return DtNEigenvalueSelection::SmallestReal;
    throw gmshfem::common::Exception(
        "eigSelection must be either 'modulus' or 'real'");
  }

  TwoLevelCorrection parseCoarseCorrection(const std::string &name)
  {
    if(name == "additive") return TwoLevelCorrection::Additive;
    if(name == "multiplicative") return TwoLevelCorrection::FineThenCoarse;
    if(name == "reverse") return TwoLevelCorrection::CoarseThenFine;
    throw gmshfem::common::Exception(
        "coarseCorrection must be 'multiplicative', 'reverse', or 'additive'");
  }

  using Complex = std::complex< double >;
  using LocalFormulation = gmshfem::problem::Formulation< Complex >;
  using DdmFormulation = gmshddm::problem::Formulation< Complex >;
  using VolumeField = SubdomainField< Complex, Form::Form0 >;
  using TraceField = InterfaceField< Complex, Form::Form0 >;

  void activateOnly(LocalFormulation &formulation, const std::set< unsigned > &termTags)
  {
    for(auto term : formulation) {
      if(!term->isBilinear()) continue;
      if(termTags.count(term->tag())) term->activate();
      else term->deactivate();
    }
  }

  gmshfem::algebra::MatrixCRS< Complex > assembleActiveMatrix(
      LocalFormulation &formulation)
  {
    formulation.setSystemToZero();
    formulation.assemble();
    gmshfem::algebra::MatrixCRS< Complex > matrix;
    formulation.getLHS(matrix);
    return matrix;
  }

  void restoreProblemTerms(
      LocalFormulation &formulation, const std::set< unsigned > &temporaryTags)
  {
    for(auto term : formulation) {
      if(!term->isBilinear()) continue;
      if(temporaryTags.count(term->tag())) term->deactivate();
      else term->activate();
    }
    formulation.setSystemToZero();
    formulation.assemble();
  }

  Mat buildDtNCoarseSpace(
      DdmFormulation &formulation, VolumeField &u, const TraceField &g,
      const Interface &sigma, const std::vector< std::vector< unsigned > > &topology,
      const std::vector< std::set< unsigned > > &neumannTags,
      const std::string &quadrature, int nev, DtNEigenvalueSelection selection)
  {
    ContextDtNCRS< Complex > context(formulation.size());
    for(unsigned idom = 0; idom < formulation.size(); ++idom) {
      if(!isItMySubdomain(idom)) continue;

      auto &local = formulation(idom);
      activateOnly(local, neumannTags[idom]);
      context.setNeumannMatrix(idom, assembleActiveMatrix(local));

      std::set< unsigned > massTags;
      for(unsigned neighbor : topology[idom]) {
        massTags.insert(local.integral(
            dof(u(idom)), tf(u(idom)), sigma(idom, neighbor), quadrature));
      }
      activateOnly(local, massTags);
      context.setMassMatrix(idom, assembleActiveMatrix(local));
      restoreProblemTerms(local, massTags);
    }

    PetscCallAbort(MPI_COMM_WORLD,
                   context.build(formulation, u, g, nev, selection));
    return context.releaseCoarseSpace();
  }

} // namespace

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  unsigned nDom = 4;
  double rInner = 0.5;
  double rOuter = 2.5;
  double lc = 0.10;
  double k = 2. * std::acos(-1.);
  double theta = std::acos(-1.) / 6.;
  int order = 2;
  int nev = 4;
  std::string eigenSelection = "modulus";
  std::string coarseCorrection = "multiplicative";
  std::string outerBC = "neumann";
  int useCoarseSpace = 1;
  int iterMax = 1000;
  std::string gauss = "Gauss10";
  gmshDdm.userDefinedParameter(nDom, "nDom");
  gmshDdm.userDefinedParameter(rInner, "rInner");
  gmshDdm.userDefinedParameter(rOuter, "rOuter");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(theta, "theta");
  gmshDdm.userDefinedParameter(order, "order");
  gmshDdm.userDefinedParameter(nev, "nev");
  gmshDdm.userDefinedParameter(eigenSelection, "eigSelection");
  gmshDdm.userDefinedParameter(coarseCorrection, "coarseCorrection");
  gmshDdm.userDefinedParameter(outerBC, "outerBC");
  gmshDdm.userDefinedParameter(useCoarseSpace, "coarse");
  gmshDdm.userDefinedParameter(iterMax, "iter");
  gmshDdm.userDefinedParameter(gauss, "gauss");

  if(nDom < 2 || rInner <= 0. || rOuter <= rInner) {
    msg::error << "Require nDom >= 2 and 0 < rInner < rOuter." << msg::endl;
    return 1;
  }
  const DtNEigenvalueSelection selection = parseEigenvalueSelection(eigenSelection);
  const TwoLevelCorrection correction = parseCoarseCorrection(coarseCorrection);
  if(outerBC != "robin" && outerBC != "dirichlet" && outerBC != "neumann") {
    msg::error << "outerBC must be 'robin', 'dirichlet', or 'neumann'." << msg::endl;
    return 1;
  }
  concentricAnnuli(nDom, rInner, rOuter, lc);

  Subdomain omega(nDom), gammaInner(nDom), gammaOuter(nDom);
  Interface sigma(nDom);
  std::vector< std::vector< unsigned > > topology(nDom);
  for(unsigned i = 0; i < nDom; ++i) {
    omega(i) = Domain(2, i + 1);
    if(i == 0) gammaInner(i) = Domain(1, 1);
    if(i + 1 == nDom) gammaOuter(i) = Domain(1, 2);
    if(i > 0) {
      sigma(i, i - 1) = Domain(1, 200 + i - 1);
      topology[i].push_back(i - 1);
    }
    if(i + 1 < nDom) {
      sigma(i, i + 1) = Domain(1, 200 + i);
      topology[i].push_back(i + 1);
    }
  }

  DdmFormulation formulation("concentric Helmholtz", topology);
  VolumeField u(
      "u", omega | gammaInner | gammaOuter | sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  TraceField g(
      "g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  formulation.addInterfaceField(g);

  const std::complex< double > im(0., 1.);
  const double dx = std::cos(theta), dy = std::sin(theta);
  const ScalarFunction< std::complex< double > > planeWave = exp< std::complex< double > >(
      im * k * (dx * x< std::complex< double > >() + dy * y< std::complex< double > >()));
  // For the Robin variant, use a smooth lifting q*uExact for the
  // non-homogeneous inner Dirichlet data. The DDM unknown is
  // w = uExact - q*uExact and therefore has a homogeneous strong constraint.
  // The all-Neumann variant uses the plane wave directly: it has zero volume
  // source, no strong constraints, and exact physical normal-derivative data
  // on both circles. The two-Dirichlet variant uses a homogeneous polynomial
  // envelope around the plane wave.
  const double liftingDenominator = rOuter * rOuter - rInner * rInner;
  const ScalarFunction< std::complex< double > > planeCoordinate =
      dx * x< std::complex< double > >() + dy * y< std::complex< double > >();
  const ScalarFunction< std::complex< double > > radiusSquared =
      x< std::complex< double > >() * x< std::complex< double > >()
      + y< std::complex< double > >() * y< std::complex< double > >();
  const ScalarFunction< std::complex< double > > dirichletShape =
      4. * (radiusSquared - rInner * rInner)
      * (rOuter * rOuter - radiusSquared)
      / (liftingDenominator * liftingDenominator);
  const ScalarFunction< std::complex< double > > uExact =
      outerBC == "dirichlet" ? dirichletShape * planeWave : planeWave;
  const ScalarFunction< std::complex< double > > liftingFactor =
      (rOuter * rOuter - radiusSquared)
      / liftingDenominator;
  const ScalarFunction< std::complex< double > > lifting =
      outerBC == "robin" ? liftingFactor * uExact : 0. * uExact;
  // Manufactured volume data for each boundary-condition variant.
  const ScalarFunction< std::complex< double > > volumeData =
      outerBC == "neumann"
          ? 0. * uExact
          : outerBC == "dirichlet"
          ? (16. * (4. * radiusSquared - rInner * rInner - rOuter * rOuter)
                 / (liftingDenominator * liftingDenominator)
             - 16. * im * k
                 * (rInner * rInner + rOuter * rOuter - 2. * radiusSquared)
                 * planeCoordinate / (liftingDenominator * liftingDenominator))
                * planeWave
          : (-4. / liftingDenominator
             - 4. * im * k * planeCoordinate / liftingDenominator) * uExact;
  // Exact data for dw/dn - i*k*w on the outer circle.
  const ScalarFunction< std::complex< double > > robinData =
      (im * k * (planeCoordinate / rOuter - 1.)
       + 2. * rOuter / liftingDenominator) * uExact;
  const ScalarFunction< std::complex< double > > innerNeumannData =
      -im * k * planeCoordinate / rInner * uExact;
  const ScalarFunction< std::complex< double > > outerNeumannData =
      im * k * planeCoordinate / rOuter * uExact;
  if(outerBC != "neumann") {
    u(0).addConstraint(gammaInner(0), 0.);
  }
  if(outerBC == "dirichlet") {
    u(nDom - 1).addConstraint(gammaOuter(nDom - 1), 0.);
  }

  // Store the local operator terms so the same formulation can be reassembled
  // to construct the DtN eigenproblems below.
  std::vector< std::set< unsigned > > neumannTags(nDom);
  for(unsigned i = 0; i < nDom; ++i) {
    neumannTags[i].insert(formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss));
    neumannTags[i].insert(formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss));
    formulation(i).integral(-formulation.physicalSource(volumeData), tf(u(i)), omega(i), gauss);
    if(outerBC == "neumann" && i == 0) {
      formulation(i).integral(-formulation.physicalSource(innerNeumannData), tf(u(i)), gammaInner(i), gauss);
    }
    if(outerBC == "neumann" && i + 1 == nDom) {
      formulation(i).integral(-formulation.physicalSource(outerNeumannData), tf(u(i)), gammaOuter(i), gauss);
    }
    if(i + 1 == nDom && outerBC == "robin") {
      neumannTags[i].insert(formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), gammaOuter(i), gauss));
      formulation(i).integral(-formulation.physicalSource(robinData), tf(u(i)), gammaOuter(i), gauss);
    }

    for(unsigned j : topology[i]) {
      formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      formulation(i).integral(formulation.artificialSource(-g(j, i)), tf(u(i)), sigma(i, j), gauss);
      formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(formulation.artificialSource(g(j, i)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(2. * im * k * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
    }
  }

  formulation.pre();

  Mat coarseZ = nullptr;
  if(useCoarseSpace) {
    coarseZ = buildDtNCoarseSpace(
        formulation, u, g, sigma, topology, neumannTags, gauss, nev, selection);
    formulation.setCoarseSpace(coarseZ, correction);
  }
  formulation.solve("gmres", 1.e-8, iterMax, true);
  if(getMPIRank() == 0) {
    msg::print << "DDM Krylov iterations = " << formulation.numberOfIterations() << msg::endl;
  }

  double localError = 0., localNorm = 0.;
  for(unsigned i = 0; i < nDom; ++i) {
    if(!isItMySubdomain(i)) continue;
    const double domainError = std::real(integrate(
        (u(i) + lifting - uExact) * conj(u(i) + lifting - uExact), omega(i), gauss));
    const double domainNorm = std::real(integrate(uExact * conj(uExact), omega(i), gauss));
    localError += domainError;
    localNorm += domainNorm;
  }
  double globalError = 0., globalNorm = 0.;
  MPI_Allreduce(&localError, &globalError, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&localNorm, &globalNorm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  if(getMPIRank() == 0) {
    msg::print << "Relative L2 error against the manufactured solution = "
               << std::sqrt(globalError / globalNorm) << msg::endl;
  }

  if(coarseZ) MatDestroy(&coarseZ);
  return 0;
}
