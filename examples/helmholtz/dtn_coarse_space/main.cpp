#include "gmsh.h"

#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/DistributedField.h>
#include <gmshfem/GmshFem.h>
#include <gmshfem/Message.h>
#include <optional>

#include <petsc.h>
#include <slepc.h>

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;
using namespace gmshddm::mpi;

using namespace gmshfem;
using namespace gmshfem::domain;
using namespace gmshfem::equation;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;

#include <cstring>
#include <fstream>
#include <sstream>

int main(int argc, char **argv)
{

  GmshDdm ddm(argc, argv);

  gmsh::model::add("dtn_coarse_space");
  double L = 1.0;
  double H = L;
  double wavelength = 0.3;
  double G = 10;
  double k = 2 * M_PI / wavelength;
  double lc = wavelength / G;
  unsigned ndom = 4;

  gmsh::model::geo::addPoint(0, 0, 0, lc, 1);
  gmsh::model::geo::addPoint(L, 0, 0, lc, 2);
  gmsh::model::geo::addPoint(L, H, 0, lc, 3);
  gmsh::model::geo::addPoint(0, H, 0, lc, 4);
  gmsh::model::geo::addLine(1, 2, 1);
  gmsh::model::geo::addLine(2, 3, 2);
  gmsh::model::geo::addLine(3, 4, 3);
  gmsh::model::geo::addLine(4, 1, 4);
  gmsh::model::geo::addCurveLoop({1, 2, 3, 4}, 1);
  gmsh::model::geo::addPlaneSurface({1}, 1);
  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate(2);
  gmsh::model::mesh::partition(ndom);
  gmsh::write("dtn_coarse_space.msh");

  gmshddm::domain::Subdomain omega(ndom), gamma(ndom);
  std::vector<std::vector<unsigned>> topology;
  auto sigma = gmshddm::domain::Interface::buildInterface(topology);
  gmsh::vectorpair entities;
  gmsh::model::getEntities(entities, -1);
  for (auto&& [dim, tag]: entities) {
    int parDim, parTag;
    gmsh::model::getParent(dim, tag, parDim, parTag);
    std::vector<int> partitions;
    gmsh::model::getPartitions(dim, tag, partitions);
    if (dim == 2 && parDim == 2 && parTag == 1) {
      if (partitions.size() == 1) {
        omega(partitions[0]-1).addEntity(2, tag);
      }
      else {
        throw gmshfem::common::Exception("Element " + std::to_string(tag) +
                                        " belongs to multiple partitions");
      }
    }
    else if (dim == 1 && parDim == 1) {
      if (partitions.size() != 1) {
        throw gmshfem::common::Exception("Element " + std::to_string(tag) +
                                        " belongs to multiple partitions");
      }
      gamma(partitions[0]-1).addEntity(1, tag);
    }
  }

  /*for (int idom = 0; idom < ndom; idom++) {
    post::save(ScalarFunction<double>(idom+1), omega(idom), "omega_" + std::to_string(idom+1), "pos");
    post::save(ScalarFunction<double>(idom+1), gamma(idom), "gamma_" + std::to_string(idom+1), "pos");
    for (auto j : topology[idom]) {
      post::save(ScalarFunction<double>(idom+1), sigma(idom,j), "sigma_" + std::to_string(idom) + "_" + std::to_string(j), "pos");
    }
  }*/

  gmshddm::problem::Formulation<PetscScalar> formulation("Helmholtz", topology);
  constexpr PetscScalar im(0., 1.);
  auto S = im * k;          // First order absorbing condition
  auto dS = 0;
  std::string gauss = "Gauss10";

  SubdomainField<PetscScalar, gmshfem::field::Form::Form0> u("u", omega | gamma,  FunctionSpaceTypeForm0::Lagrange);
  InterfaceField<PetscScalar, gmshfem::field::Form::Form0> g("g", sigma,  FunctionSpaceTypeForm0::Lagrange);
  formulation.addInterfaceField(g);

  std::vector<gmshfem::problem::Formulation<PetscScalar>> formulationDtN;
  std::vector<gmshfem::algebra::MatrixCRS<PetscScalar>> neumannMatrices(ndom), massSigmaMatrices(ndom);

  for (unsigned i = 0; i < ndom; ++i) {
    formulationDtN.emplace_back("DtN_" + std::to_string(i));
    gmshfem::field::Field<PetscScalar, gmshfem::field::Form::Form0> localU("localU", omega(i) | gamma(i), FunctionSpaceTypeForm0::Lagrange);
    auto& form = formulationDtN.back();
    if (!isItMySubdomain(i)) continue;
    form.integral(grad(dof(localU)), grad(tf(localU)), omega(i), gauss);
    form.integral(-k * k * dof(localU), tf(localU), omega(i), gauss);
    form.integral(-im * k * dof(localU), tf(localU), gamma(i), gauss);
    form.pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
    form.assemble();
    gmshfem::algebra::MatrixCRS<PetscScalar> NeumannMatrix;
    form.getLHS(NeumannMatrix);
    neumannMatrices[i] = std::move(NeumannMatrix);

    form.removeTerms();
    form.setSystemToZero();
    for (unsigned j = 0; j < topology[i].size(); ++j) {
      form.integral(dof(localU), tf(localU), sigma(i, topology[i][j]), gauss);
    }
    form.assemble();

    gmshfem::algebra::MatrixCRS< PetscScalar > MassSigmaMatrix;
    form.getLHS(MassSigmaMatrix);
    massSigmaMatrices[i] = std::move(MassSigmaMatrix);


    Mat A, M;
    A = neumannMatrices[i].getPetsc();
    M = massSigmaMatrices[i].getPetsc();
    EPS eps;
    PetscCall(EPSCreate(PETSC_COMM_WORLD, &eps));
    PetscCall(EPSSetOperators(eps, A, M));
    PetscCall(EPSSetProblemType(eps, EPS_PGNHEP));
    PetscCall(EPSSetDimensions(eps, 10, 50, 40));
    PetscCall(EPSSetWhichEigenpairs(eps, EPS_SMALLEST_REAL));

    PetscCall(EPSSetFromOptions(eps));
    PetscCall(EPSSolve(eps));
    // Now we have a volume representation of eigenmodes. Projet to a global g_in then to local field variables ?
  }

  for(unsigned int i = 0; i < ndom; ++i) {
    // VOLUME TERMS
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), gamma(i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(-S * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      formulation(i).integral(dS * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);

      formulation.algebraicArtificialSourceTerm(formulation(i).integral(-dof(g(i, j)), tf(u(i)), sigma(i, j), gauss));
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation.algebraicArtificialSourceTerm(formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss));

      formulation(i).integral(2. * S * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(-2. * dS * grad(dof(u(i))), grad(tf(g(i, j))), sigma(i, j), gauss);
    }
  }

  // Physical source
  ScalarFunction<PetscScalar> r2 = pow(x<PetscScalar>() - L/2, 2) + pow(y<PetscScalar>() - H/2, 2);
  ScalarFunction<PetscScalar> source = exp(-100. * r2);
  for(unsigned int i = 0; i < ndom; ++i) {
    formulation.physicalSourceTerm(formulation(i).integral(-source, tf(u(i)), omega(i), gauss));
  }

  formulation.pre();
  formulation.solve("gmres", 1e-6, 1000, true);
  for(unsigned int i = 0; i < ndom; ++i) {
    if(isItMySubdomain(i)) {
      post::save(u(i), omega(i), "u_" + std::to_string(i+1), "pos");
    }
  }

  return 0;
}