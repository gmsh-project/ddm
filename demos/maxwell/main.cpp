#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>

#include <gmshfem/Message.h>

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

void waveguide(const unsigned int nDom, const double a,const double b, const double L, const double lc)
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

  int p[4];

  p[0] = gmsh::model::geo::addPoint(0., 0, 0., lc);
  p[1] = gmsh::model::geo::addPoint(a, 0., 0., lc);
  p[2] = gmsh::model::geo::addPoint(a, b, 0., lc);
  p[3] = gmsh::model::geo::addPoint(0, b, 0., lc);
  int line[4];

  line[0] = gmsh::model::geo::addLine(p[0], p[1]);
  line[1] = gmsh::model::geo::addLine(p[2], p[1]);
  line[2] = gmsh::model::geo::addLine(p[2], p[3]);
  line[3] = gmsh::model::geo::addLine(p[3], p[0]);

  int curveLoop=gmsh::model::geo::addCurveLoop({line[3],line[0],-line[1],line[2]});

  int tagSurface=gmsh::model::geo::addPlaneSurface({curveLoop});
  //gmsh::model::geo::mesh::setReverse(2,tagSurface);
  gmsh::model::geo::mesh::setTransfiniteSurface(tagSurface);
  gmsh::model::geo::mesh::setRecombine(2,tagSurface);
  gmsh::model::addPhysicalGroup(2, {tagSurface}, 1);
  gmsh::model::setPhysicalName(2, 1, "gammaDir");

  for(unsigned int i = 0; i < nDom; ++i) {
    std::vector< std::pair< int, int > > extrudeEntities;
    gmsh::model::geo::extrude({std::make_pair(2, tagSurface)},0., 0., domainSize, extrudeEntities, {static_cast< int >((domainSize) / lc)}, std::vector< double >(), true);
    tagSurface = extrudeEntities[0].second;
    omegas[i] = extrudeEntities[1].second;
    borders[i].push_back(extrudeEntities[2].second);
    borders[i].push_back(extrudeEntities[3].second);
    borders[i].push_back(extrudeEntities[4].second);
    borders[i].push_back(extrudeEntities[5].second);
    sigmas[i] = tagSurface;
  }

  gmsh::model::addPhysicalGroup(2, {tagSurface}, 2);
  gmsh::model::setPhysicalName(2, 2, "gammaInf");

  for(unsigned int i = 0; i < borders.size(); ++i) {
    gmsh::model::addPhysicalGroup(2, borders[i], 100 + i);
    gmsh::model::setPhysicalName(2, 100 + i, "border_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < omegas.size(); ++i) {
    gmsh::model::addPhysicalGroup(3, {omegas[i]}, i + 1);
    gmsh::model::setPhysicalName(3, i + 1, "omega_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < sigmas.size(); ++i) {
    gmsh::model::addPhysicalGroup(2, {sigmas[i]}, 200 + i);
    gmsh::model::setPhysicalName(2, 200 + i, "sigma_" + std::to_string(i) + "_" + std::to_string(i + 1));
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
  double L = 4;
  double a = 2;
  double b = 1;
  double lc = 0.1;
  double k = 2 * pi;
  double mode_m = 1.;
  double mode_n = 0.;
  int FEorder=0;
  gmshDdm.userDefinedParameter(L, "L");
  gmshDdm.userDefinedParameter(a, "a");
  gmshDdm.userDefinedParameter(b, "b");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(FEorder, "FEorder");
  std::string gauss = "Gauss4";
  gmshDdm.userDefinedParameter(gauss, "gauss");
  double kx = mode_m*pi/a;
  double ky = mode_n*pi/b;
  std::complex< double > im(0., 1.);
  //TE
  VectorFunction< std::complex< double > > Einc = vector< std::complex< double > >(sin< std::complex< double > >( ky * y < std::complex< double > >())*cos< std::complex< double > >( kx
    * x < std::complex< double > >()),-sin< std::complex< double > >( kx* x < std::complex< double > >())*cos< std::complex< double > >( ky
    * y < std::complex< double > >()), 0.);

  // Build geometry and mesh using gmsh API
  waveguide(nDom, a, b,L, lc);
  // Define domain
  Subdomain omega(nDom);
  Subdomain gammaInf(nDom);
  Subdomain gammaDir(nDom);
  Subdomain border(nDom);
  Interface sigma(nDom);

  for(unsigned int i = 0; i < unsigned(nDom); ++i) {
    omega(i) = Domain(3, i + 1);

    if(i == unsigned(nDom) - 1) {
      gammaInf(i) = Domain(2, 2);
    }

    if(i == 0) {
      gammaDir(i) = Domain(2, 1);
    }

    border(i) = Domain(2, 100 + i);

    if(i != 0) {
      sigma(i, i - 1) =Domain(2, 200 + i - 1);
    }
    if(i != unsigned(nDom) - 1) {
      sigma(i, i + 1) =Domain(2, 200 + i);
    }
  }

  // Define topology
  std::vector< std::vector< unsigned int > > topology(nDom);
  for(unsigned int i = 0; i < unsigned(nDom); ++i) {
    if(i != 0) {
      topology[i].push_back(i - 1);
    }
    if(i != unsigned(nDom) - 1) {
      topology[i].push_back(i + 1);
    }
  }

  // Create DDM formulation
  gmshddm::problem::Formulation< std::complex< double > > formulation("Maxwell", topology);

  // Create fields
  SubdomainField< std::complex< double >, Form::Form1 > E("E", omega | gammaDir | gammaInf | border | sigma, FunctionSpaceTypeForm1::HierarchicalHCurl,FEorder);
  SubdomainField< std::complex< double >, Form::Form1 > lambda("lambda", gammaDir , FunctionSpaceTypeForm1::HierarchicalHCurl,FEorder);
  InterfaceField< std::complex< double >, Form::Form1 > g("g", sigma, FunctionSpaceTypeForm1::HierarchicalHCurl,0);



  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);

  // Add terms to the formulation
  VectorFunction< std::complex< double > > n = normal< std::complex< double > >();
  for(unsigned int i = 0; i < unsigned(nDom); ++i) {
    // VOLUME TERMS
    formulation(i).galerkin(curl(dof(E(i))), curl(tf(E(i))), omega(i), gauss);
    formulation(i).galerkin(- k * k * dof(E(i)), tf(E(i)), omega(i), gauss);
    // Silver Muller
    formulation(i).galerkin(- im * k * dof(E(i)), tf(E(i)), gammaInf(i), gauss);
    // Physical source using Lagrange mutiplier
    formulation(i).galerkin(dof(lambda(i)), tf(E(i)), gammaDir(i) | border(i) , gauss);
    formulation(i).galerkin(dof(E(i)), tf(lambda(i)), gammaDir(i) | border(i) , gauss);
    formulation(i).galerkin(formulation.physicalSource(Einc), tf(lambda(i)), gammaDir(i) , gauss);
    formulation(i).galerkin(0, tf(lambda(i)), border(i) , gauss);

    // Artificial source on transmission boundaries
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).galerkin(- im * k *dof(E(i)) , tf(E(i)), sigma(i,j), gauss);
      formulation(i).galerkin(formulation.artificialSource( g(j,i) ), tf(E(i)), sigma(i,j), gauss);
    }
    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i,j).galerkin(dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
      formulation(i,j).galerkin(formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
      formulation(i,j).galerkin(-2. * im * k * E(i), tf(g(i,j)), sigma(i,j), gauss);
    }
  }

  // Solve the DDM formulation
  formulation.solve("gmres");

  for(int i = 0; i < nDom; ++i) {
    save(E(i),omega(i),"E"+std::to_string(i));
  }

  return 0;
}
