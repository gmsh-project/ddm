#include "GmshDdm.h"

#include "FormulationDDM.h"

#include "Message.h"

#include "gmsh.h"

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;

using namespace gmshfem;
using namespace gmshfem::domain;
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
  
  double pi = 3.14159265359;
  
  int nDom = 2;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  double L = 5;
  double l = 1;
  double lc = 0.1;
  double k = 2 * pi;
  double kIn = 1.;
  gmshDdm.userDefinedParameter(L, "L");
  gmshDdm.userDefinedParameter(l, "l");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(kIn, "kIn");
  std::string gauss = "Gauss3";
  gmshDdm.userDefinedParameter(gauss, "gauss");
  
  // Build geometry and mesh using gmsh API
  waveguide(nDom, l, L, lc);
  
  // Define domain
  VolumeDomain omega(nDom);
  VolumeDomain gammaInf(nDom);
  VolumeDomain gammaDir(nDom);
  VolumeDomain border(nDom);
  InterfaceDomain sigma(nDom);
  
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
    if(i != 0) {
      topology[i].push_back(i - 1);
    }
    if(i != nDom - 1) {
      topology[i].push_back(i + 1);
    }
  }
  
  // Create resolution
  Resolution< std::complex< double > > resolution("DDM");

  
  // Create DDM formulation
  FormulationDDM< std::complex< double > > formulation("Helmholtz", resolution, topology);
  
  // Create fields
  VolumeField< std::complex< double >, Form::Form0 > u(resolution, "u", omega | gammaDir | gammaInf | border | sigma, FunctionSpaceType::Lagrange);
  VolumeField< std::complex< double >, Form::Form0 > lambda(resolution, "lambda", gammaDir | border, FunctionSpaceType::Lagrange);
  InterfaceField< std::complex< double >, Form::Form0 > g(resolution, "g", sigma, FunctionSpaceType::Lagrange);
  
  std::complex< double > im(0., 1.);
  
  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);
  
  // Add terms to the formulation
  for(unsigned int i = 0; i < nDom; ++i) {
    // VOLUME TERMS
    
    formulation.galerkin(i, grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation.galerkin(i, - k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation.galerkin(i, - im * k * dof(u(i)), tf(u(i)), gammaInf(i), gauss);
    
    // Physical source
    formulation.galerkin(i, dof(lambda(i)), tf(u(i)), gammaDir(i) | border(i), gauss);
    formulation.galerkin(i, dof(u(i)), tf(lambda(i)), gammaDir(i) | border(i), gauss);
    formulation.galerkin(i, formulation.physicalSource( -sin< std::complex< double > >((kIn * pi / l) * y< std::complex< double > >() ) ), tf(lambda(i)), gammaDir(i) | border(i), gauss);
    
    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation.galerkin(i, - im * k * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
      formulation.galerkin(i, formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
    }
    
    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation.galerkin(i, j, dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
      formulation.galerkin(i, j, formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
      formulation.galerkin(i, j, 2. * im * k * u(i), tf(g(i,j)), sigma(i,j), gauss);
    }
  }
  
  // Solve the DDM formulation
  formulation.solve("gmres");
  
  for(unsigned int i = 0; i < nDom; ++i) {
    save(u(i));
  }
  
  return 0;
}
