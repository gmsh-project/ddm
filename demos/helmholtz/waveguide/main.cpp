#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshfem/Message.h>
#include "mpi.h"
#include "gmsh.h"

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;

using namespace gmshfem;
using namespace gmshfem::domain;
using namespace gmshfem::equation;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;

void waveguide(const unsigned int nDom, const double l, const double L, const double lc)
{
  if(nDom < 2) {
    gmshfem::msg::error << "nDom should be at least equal to 2." << gmshfem::msg::endl;
    exit(0);
  }
  gmsh::model::add("waveguide");

  const double domainSize = L / nDom;

  std::vector< std::vector< int > > borders(nDom);
  std::vector< int > omegas(nDom);
  std::vector< int > sigmas(nDom - 1);

  int p[2];

  p[0] = gmsh::model::geo::addPoint(0., l, 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 0., 0., lc);

  int line = gmsh::model::geo::addLine(p[0], p[1]);
  gmsh::model::addPhysicalGroup(1, {line}, 1);
  gmsh::model::setPhysicalName(1, 1, "gammaDir");

  for(unsigned int i = 0; i < nDom; ++i) {
    std::vector< std::pair< int, int > > extrudeEntities;
    gmsh::model::geo::extrude({std::make_pair(1, line)}, domainSize, 0., 0., extrudeEntities, {static_cast< int >((domainSize) / lc)}, std::vector< double >(), true);
    line = extrudeEntities[0].second;
    omegas[i] = extrudeEntities[1].second;
    borders[i].push_back(extrudeEntities[2].second);
    borders[i].push_back(extrudeEntities[3].second);
    sigmas[i] = line;
  }

  gmsh::model::addPhysicalGroup(1, {line}, 2);
  gmsh::model::setPhysicalName(1, 2, "gammaInf");

  for(unsigned int i = 0; i < borders.size(); ++i) {
    gmsh::model::addPhysicalGroup(1, borders[i], 100 + i);
    gmsh::model::setPhysicalName(1, 100 + i, "border_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < omegas.size(); ++i) {
    gmsh::model::addPhysicalGroup(2, {omegas[i]}, i + 1);
    gmsh::model::setPhysicalName(2, i + 1, "omega_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < sigmas.size(); ++i) {
    gmsh::model::addPhysicalGroup(1, {sigmas[i]}, 200 + i);
    gmsh::model::setPhysicalName(1, 200 + i, "sigma_" + std::to_string(i) + "_" + std::to_string(i + 1));
  }

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  //rank and size
  int MPI_Size; int MPI_Rank;
  MPI_Comm_size(MPI_COMM_WORLD,&MPI_Size);
  MPI_Comm_rank(MPI_COMM_WORLD,&MPI_Rank);
  printf("I am processor of rank %d out of %d processes \n", MPI_Rank, MPI_Size);

  double pi = 3.14159265359;

  int nDom = 3;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  double L = 5;
  double l = 1;
  double lc = 0.05;
  double k = 5 * pi;
  double kIn = 3.;
  gmshDdm.userDefinedParameter(L, "L");
  gmshDdm.userDefinedParameter(l, "l");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(kIn, "kIn");

  int FEMorder = 4;
  gmshDdm.userDefinedParameter(FEMorder, "FEMorder");
  std::string gauss = "Gauss10";
  gmshDdm.userDefinedParameter(gauss, "gauss");

  // Build geometry and mesh using gmsh API
  waveguide(nDom, l, L, lc); // for the moment all the rank do the meshing

  // Define domain
  Subdomain omega(nDom);
  Subdomain gammaInf(nDom);
  Subdomain gammaDir(nDom);
  Subdomain border(nDom);
  Interface sigma(nDom);

  for(unsigned int i = 0; i < nDom; ++i) {
    omega(i) = Domain(2, i + 1);
    if(i == nDom - 1) {
      gammaInf(i) = Domain(1, 2);
    }

    if(i == 0) {
      gammaDir(i) = Domain(1, 1);
    }
    border(i) = Domain(1, 100 + i);

    if(i != 0) {
      sigma(i, i - 1) = Domain(1, 200 + i - 1);
    }
    if(i != nDom - 1) {
      sigma(i, i + 1) = Domain(1, 200 + i);
    }
  }

  // Define topology
  std::vector< std::vector< unsigned int > > topology(nDom);
  for(unsigned int i = 0; i < nDom; ++i) {
    omega(i) = Domain(2, i + 1);
    if(i != 0) {
      topology[i].push_back(i - 1);
    }
    if(i != nDom - 1) {
      topology[i].push_back(i + 1);
    } 
  }

  // Create DDM formulation
  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);

  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | gammaDir | gammaInf | border | sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  SubdomainField< std::complex< double >, Form::Form0 > lambda("lambda", gammaDir | border, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);

  std::complex< double > im(0., 1.);
  std::complex< double > kx;
  double Argsqrt = k*k - (kIn * pi / l)*(kIn * pi / l);
  if (Argsqrt >= 0) {
    kx = sqrt(Argsqrt);
    if ( MPI_Rank == 0 ) { // print physical info
      msg::info << " propagative mode " << msg::endl;
    }
  }
  else {
    kx = - im * sqrt(abs(Argsqrt));
    if ( MPI_Rank == 0 ) { // print physical info
      msg::info << " evanescent mode " << msg::endl;
    }
  }

  float pointsByWl = (2*pi*FEMorder/k) / lc;
  if ( MPI_Rank == 0 ) { // print physical info
    msg::info << " - Approximate dofs by wavelength = " << pointsByWl << "" << msg::endl;
  }

  // define transmission condition
  std::complex< double > S = im*kx;
  // define output absorbing boundary condition
  std::complex< double > ABC = -im*kx;

  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);
  
  for(unsigned int i = 0; i < nDom; ++i) { 
    // VOLUME TERMS
    formulation(i).galerkin(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(- k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).galerkin(ABC * dof(u(i)), tf(u(i)), gammaInf(i), gauss);

    // Physical source
    formulation(i).galerkin(dof(lambda(i)), tf(u(i)), gammaDir(i) | border(i), gauss);
    formulation(i).galerkin(dof(u(i)), tf(lambda(i)), gammaDir(i) | border(i), gauss);
    formulation(i).galerkin(formulation.physicalSource( -sin< std::complex< double > >((kIn * pi / l) * y< std::complex< double > >() ) ), tf(lambda(i)), gammaDir(i) | border(i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).galerkin(- S * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
      formulation(i).galerkin(formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i,j).galerkin(dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
      formulation(i,j).galerkin(formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
      formulation(i,j).galerkin(2. * S * u(i), tf(g(i,j)), sigma(i,j), gauss);
    }  
  }
 
  // Solve the DDM formulation
  formulation.pre();
  formulation.solve("jacobi",1e-10);
  
  for(unsigned int i = 0; i < nDom; ++i) {
    if ( i % MPI_Size == MPI_Rank ) {
      save(u(i));
    }
  }

  return 0;
}
