#include "DDMFormulation.h"
#include "Graph.h"
#include "DDMFieldInterface.h"
#include "AnalyticalFunction.h"
#include "InterfaceFieldNode.h"
#include "VolumeFieldNode.h"
#include "scalarVolumeFieldOperators.h"
#include "Subdomain.h"
#include "Interface.h"

#include "GmshFem.h"

using namespace Topology;
using namespace Problem;
using namespace Fields;
using namespace Analytics;
using namespace Analytics::Helmholtz2D;
using namespace Functions;
using namespace Common;

void circleConcentric(Graph< double > &graph, const unsigned int nDom, const double rMin, const double rMax, const double lc)
{
  if(nDom < 2) {
    Msg::error << "The number of subdomains must be at least equal to 2." << Msg::endl;
    exit(0);
  }
  
  std::vector< double > r(nDom + 1);
  for(unsigned int i = 0; i <= nDom; ++i) {
    r[i] = std::sqrt(i * (rMax * rMax - rMin * rMin) / nDom + rMin * rMin);
  }

  gmsh::model::add("circleConcentric");

  // create a geometry

  int pC = gmsh::model::geo::addPoint(0., 0., 0., lc); // center
  std::vector< int > ll(nDom + 1);
  for(int i = 0; i <= nDom; i++) {
    int pE = gmsh::model::geo::addPoint(r[i], 0., 0., lc);
    int pN = gmsh::model::geo::addPoint(0, r[i], 0., lc);
    int pW = gmsh::model::geo::addPoint(-r[i], 0., 0., lc);
    int pS = gmsh::model::geo::addPoint(0, -r[i], 0., lc);

    int lNE = gmsh::model::geo::addCircleArc(pE, pC, pN);
    int lNW = gmsh::model::geo::addCircleArc(pN, pC, pW);
    int lSW = gmsh::model::geo::addCircleArc(pW, pC, pS);
    int lSE = gmsh::model::geo::addCircleArc(pS, pC, pE);

    if(i == 0) {
      gmsh::model::addPhysicalGroup(1, {lNE, lNW, lSW, lSE}, 1);
      gmsh::model::setPhysicalName(1, 1, "gammaScat");
    }
    else if(i == nDom) {
      gmsh::model::addPhysicalGroup(1, {lNE, lNW, lSW, lSE}, 2);
      gmsh::model::setPhysicalName(1, 2, "gammaInf");
    }
    else {
      gmsh::model::addPhysicalGroup(1, {lNE, lNW, lSW, lSE}, 1000 + i - 1);
      gmsh::model::setPhysicalName(1, 1000 + i - 1, "sigma_" + std::to_string(i - 1));
    }

    ll[i] = gmsh::model::geo::addCurveLoop({lNE, lNW, lSW, lSE});
  }
  
  std::vector< Subdomain< double > * > subdomains(nDom);
  for(unsigned int i = 0; i < nDom; ++i) {
    int s = gmsh::model::geo::addPlaneSurface({ll[i + 1], ll[i]});
    gmsh::model::addPhysicalGroup(2, {s}, i + 1);
    gmsh::model::setPhysicalName(2, i + 1, "omega_" + std::to_string(i));
    
    subdomains[i] = graph.addSubdomain(2, i + 1);
    if(i == 0) {
      subdomains[i]->addDomain("gammaScat", 1, 1);
    }
    else if(i == nDom - 1) {
      subdomains[i]->addDomain("gammaInf", 1, 2);
    }
  }
  
  for(unsigned int i = 0; i < nDom; ++i) {
    if(i != nDom - 1) {
      Interface< double > *outerInterface = subdomains[i]->addInterface(subdomains[i + 1]);
      outerInterface->addDomain("sigma", 1, 1000 + i);
    }
    if(i != 0) {
      Interface< double > *innerInterface = subdomains[i]->addInterface(subdomains[i - 1]);
      innerInterface->addDomain("sigma", 1, 1000 + i - 1);
    }
  }

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
}

int main(int argc, char **argv) {
  GmshFem gmshFem(argc, argv);
  
  Graph< double > graph;
  circleConcentric(graph, 2, 1., 5., 0.1);
  //gmsh::fltk::run();
  
  DDMFormulation< std::complex< double > > formulation(graph);
  
  VolumeField< std::complex< double >, Fields::Form::Form0 > u("u", graph, graph.domain("omega"), FunctionSpaceType::Lagrange);
  VolumeField< std::complex< double >, Fields::Form::Form0 > lambda("lambda", graph, graph.domain("gammaScat"), FunctionSpaceType::Lagrange);
  InterfaceField< std::complex< double >, Fields::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
  
  const double k = 2. * 3.14159265358979323846264338327950288;
  const std::complex< double >I(0., 1.);
  const std::string gauss = "Gauss6";
  
  AnalyticalFunction< SoftScatteringByACylinder< std::complex< double > > > solution(k, 1., 2. * k);
  
  formulation.setInterfaceField(&g);
  formulation.setU(&u);
  
  // Volumic
  formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
  formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
  
  formulation.volumeGalerkin(dof(lambda), tf(u), graph.domain("gammaScat"), gauss);
  formulation.volumeGalerkin(dof(u), tf(lambda), graph.domain("gammaScat"), gauss);
  formulation.volumeGalerkin(formulation.physicalSource(- solution), tf(lambda), graph.domain("gammaScat"), gauss);
  
  formulation.volumeGalerkin(- I * k * dof(u), tf(u), graph.domain("gammaInf"), gauss);
  formulation.volumeGalerkin(formulation.artificialSource(- neighbor(g)), tf(u), graph.interfaceDomain("sigma"), gauss);
  formulation.volumeGalerkin(- I * k * dof(u), tf(u), graph.interfaceDomain("sigma"), gauss);
  
  // Surfacic
  formulation.interfaceGalerkin(dof(g), tf(g), graph.interfaceDomain("sigma"), gauss);
  formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), graph.interfaceDomain("sigma"), gauss);
  formulation.interfaceGalerkin(2. * I * k * u, tf(g), graph.interfaceDomain("sigma"), gauss);
  
  formulation.solve("matrix");
  
  formulation.save(u);
  formulation.post();
  
  return 0;
}

