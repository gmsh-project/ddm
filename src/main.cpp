#include "DDMFormulation.h"
#include "Graph.h"
#include "DDMFieldInterface.h"
#include "AnalyticalFunction.h"
#include "InterfaceFieldNode.h"
#include "VolumeFieldNode.h"
#include "scalarVolumeFieldOperators.h"
#include "vectorVolumeFieldOperators.h"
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

void simpleWaveguideWithoutPML(Graph< double > &graph, const double lc, const double pmlSize)
{
  gmsh::model::add("waveguide");
  
  int p[2];
  
  p[0] = gmsh::model::geo::addPoint(0., 0., 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 1., 0., lc);
  
  int l = gmsh::model::geo::addLine(p[1], p[0]);
  
  std::vector< std::pair< int, int > > extrudeEntities[4];
  
  gmsh::model::addPhysicalGroup(1, {l}, 100);
  gmsh::model::setPhysicalName(1, 100, "gammaDir");
  
  gmsh::model::geo::extrude({std::make_pair(1, l)}, 1. - pmlSize, 0., 0., extrudeEntities[0], {static_cast< int >((1. - pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[0][1].second}, 1);
  gmsh::model::setPhysicalName(2, 1, "omega_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[0][2].second}, 1);
  gmsh::model::setPhysicalName(1, 1, "bottomOmega_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[0][3].second}, 2);
  gmsh::model::setPhysicalName(1, 2, "topOmega_0");
  
  gmsh::model::geo::extrude({std::make_pair(1, extrudeEntities[0][0].second)}, pmlSize, 0., 0., extrudeEntities[1], {static_cast< int >((pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[1][1].second}, 20);
  gmsh::model::setPhysicalName(2, 20, "pml_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[1][2].second}, 21);
  gmsh::model::setPhysicalName(1, 21, "bottomPml_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[1][3].second}, 22);
  gmsh::model::setPhysicalName(1, 22, "topPml_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[1][0].second}, 300);
  gmsh::model::setPhysicalName(1, 300, "sigma");
  
  gmsh::model::geo::extrude({std::make_pair(1, extrudeEntities[1][0].second)}, pmlSize, 0., 0., extrudeEntities[2], {static_cast< int >((pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[2][1].second}, 10);
  gmsh::model::setPhysicalName(2, 10, "pml_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[2][2].second}, 11);
  gmsh::model::setPhysicalName(1, 11, "bottomPml_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[2][3].second}, 12);
  gmsh::model::setPhysicalName(1, 12, "topPml_0");
  
  gmsh::model::geo::extrude({std::make_pair(1, extrudeEntities[2][0].second)}, 1. - pmlSize, 0., 0., extrudeEntities[3], {static_cast< int >((1. - pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[3][1].second}, 2);
  gmsh::model::setPhysicalName(2, 2, "omega_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[3][2].second}, 3);
  gmsh::model::setPhysicalName(1, 3, "bottomOmega_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[3][3].second}, 4);
  gmsh::model::setPhysicalName(1, 4, "topOmega_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[3][0].second}, 200);
  gmsh::model::setPhysicalName(1, 200, "gammaInf");
  
  std::vector< Subdomain< double > * > subdomains(2);
  
  subdomains[0] = graph.addSubdomain(2, 1);
  subdomains[0]->addDomain("omega", 2, 20);
  subdomains[0]->addDomain("gammaDir", 1, 100);
  subdomains[0]->addDomain("border", 1, 1);
  subdomains[0]->addDomain("border", 1, 2);
  subdomains[0]->addDomain("border", 1, 21);
  subdomains[0]->addDomain("border", 1, 22);
  
  subdomains[1] = graph.addSubdomain(2, 2);
  subdomains[1]->addDomain("omega", 2, 10);
  subdomains[1]->addDomain("gammaInf", 1, 200);
  subdomains[1]->addDomain("border", 1, 3);
  subdomains[1]->addDomain("border", 1, 4);
  subdomains[1]->addDomain("border", 1, 11);
  subdomains[1]->addDomain("border", 1, 12);
  
  std::vector< Interface< double > * > interfaces(2);
  
  interfaces[0] = subdomains[0]->addInterface(subdomains[1]);
  interfaces[0]->addDomain("sigma", 1, 300);
  
  interfaces[1] = subdomains[1]->addInterface(subdomains[0]);
  interfaces[1]->addDomain("sigma", 1, 300);
  
  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
}

void simpleWaveguideWithPML(Graph< double > &graph, const double lc, const double pmlSize)
{
  gmsh::model::add("waveguide");
  
  int p[2];
  
  p[0] = gmsh::model::geo::addPoint(0., 0., 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 1., 0., lc);
  
  int l = gmsh::model::geo::addLine(p[1], p[0]);
  
  std::vector< std::pair< int, int > > extrudeEntities[4];
  
  gmsh::model::addPhysicalGroup(1, {l}, 100);
  gmsh::model::setPhysicalName(1, 100, "gammaDir");
  
  gmsh::model::geo::extrude({std::make_pair(1, l)}, 1. - pmlSize, 0., 0., extrudeEntities[0], {static_cast< int >((1. - pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[0][1].second}, 1);
  gmsh::model::setPhysicalName(2, 1, "omega_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[0][2].second}, 1);
  gmsh::model::setPhysicalName(1, 1, "bottomOmega_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[0][3].second}, 2);
  gmsh::model::setPhysicalName(1, 2, "topOmega_0");
  
  gmsh::model::geo::extrude({std::make_pair(1, extrudeEntities[0][0].second)}, pmlSize, 0., 0., extrudeEntities[1], {static_cast< int >((pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[1][1].second}, 20);
  gmsh::model::setPhysicalName(2, 20, "pml_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[1][2].second}, 21);
  gmsh::model::setPhysicalName(1, 21, "bottomPml_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[1][3].second}, 22);
  gmsh::model::setPhysicalName(1, 22, "topPml_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[1][0].second}, 300);
  gmsh::model::setPhysicalName(1, 300, "sigma");
  
  gmsh::model::geo::extrude({std::make_pair(1, extrudeEntities[1][0].second)}, pmlSize, 0., 0., extrudeEntities[2], {static_cast< int >((pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[2][1].second}, 10);
  gmsh::model::setPhysicalName(2, 10, "pml_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[2][2].second}, 11);
  gmsh::model::setPhysicalName(1, 11, "bottomPml_0");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[2][3].second}, 12);
  gmsh::model::setPhysicalName(1, 12, "topPml_0");
  
  gmsh::model::geo::extrude({std::make_pair(1, extrudeEntities[2][0].second)}, 1. - pmlSize, 0., 0., extrudeEntities[3], {static_cast< int >((1. - pmlSize)/lc)}, std::vector< double >(), true);
  gmsh::model::addPhysicalGroup(2, {extrudeEntities[3][1].second}, 2);
  gmsh::model::setPhysicalName(2, 2, "omega_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[3][2].second}, 3);
  gmsh::model::setPhysicalName(1, 3, "bottomOmega_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[3][3].second}, 4);
  gmsh::model::setPhysicalName(1, 4, "topOmega_1");
  gmsh::model::addPhysicalGroup(1, {extrudeEntities[3][0].second}, 200);
  gmsh::model::setPhysicalName(1, 200, "gammaInf");
  
  std::vector< Subdomain< double > * > subdomains(2);
  
  subdomains[0] = graph.addSubdomain(2, 1);
  subdomains[0]->addDomain("omega", 2, 20);
  subdomains[0]->addDomain("gammaDir", 1, 100);
  subdomains[0]->addDomain("border", 1, 1);
  subdomains[0]->addDomain("border", 1, 2);
  subdomains[0]->addDomain("border", 1, 21);
  subdomains[0]->addDomain("border", 1, 22);
  
  subdomains[1] = graph.addSubdomain(2, 2);
  subdomains[1]->addDomain("omega", 2, 10);
  subdomains[1]->addDomain("gammaInf", 1, 200);
  subdomains[1]->addDomain("border", 1, 3);
  subdomains[1]->addDomain("border", 1, 4);
  subdomains[1]->addDomain("border", 1, 11);
  subdomains[1]->addDomain("border", 1, 12);
  
  std::vector< Interface< double > * > interfaces(2);
  
  interfaces[0] = subdomains[0]->addInterface(subdomains[1]);
  interfaces[0]->addDomain("sigma", 1, 300);
  interfaces[0]->addDomain("pml", 2, 10);
  
  interfaces[1] = subdomains[1]->addInterface(subdomains[0]);
  interfaces[1]->addDomain("sigma", 1, 300);
  interfaces[1]->addDomain("pml", 2, 20);
  
  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
}

int main(int argc, char **argv) {
  GmshFem gmshFem(argc, argv);
  
  Graph< double > graph;
  
  int testCase = 1;
  gmshFem.userDefinedParameter(testCase, "testCase");
  
  if(testCase == 1) { // Ok: field u shows a linear descrease in the PML
    const double pmlSize = 0.1;
    simpleWaveguideWithPML(graph, 0.02, pmlSize);
    
    DDMFormulation< std::complex< double > > formulation(graph);
    
    VolumeField< std::complex< double >, Fields::Form::Form0 > u("u", graph, graph.domain("omega") | graph.interfaceDomain("pml"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, Fields::Form::Form0 > lambda("lambda", graph, graph.domain("gammaDir"), FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, Fields::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
    
    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double >I(0., 1.);
    const std::string gauss = "Gauss6";
    
    formulation.setInterfaceField(&g);
    formulation.setU(&u);
    
    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
    formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
    
    ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - 1.);
    ScalarFunction< std::complex< double > > sigmaX = 1./(pmlSize - distSigma);
    ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX/k;
    ScalarFunction< std::complex< double > > ky = 1.;
    ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex <double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    ScalarFunction< std::complex< double > > E = kx * ky * kz;
    
    formulation.volumeGalerkin(dof(lambda), tf(u), graph.domain("gammaDir"), gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), graph.domain("gammaDir"), gauss);
    formulation.volumeGalerkin(formulation.physicalSource(- 1.), tf(lambda), graph.domain("gammaDir"), gauss);
    
    formulation.volumeGalerkin(- I * k * dof(u), tf(u), graph.domain("gammaInf"), gauss);
    formulation.volumeGalerkin(formulation.artificialSource(- neighbor(g)), tf(u), graph.interfaceDomain("sigma"), gauss);
    formulation.volumeGalerkin(D * grad(dof(u)), grad(tf(u)), graph.interfaceDomain("pml"), gauss);
    formulation.volumeGalerkin(- k * k * E * dof(u), tf(u), graph.interfaceDomain("pml"), gauss);
    
    // Surfacic
    formulation.interfaceGalerkin(dof(g), tf(g), graph.interfaceDomain("sigma"), gauss);
    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), graph.interfaceDomain("sigma"), gauss);
    formulation.interfaceGalerkin(- 2. * D * grad(u), grad(tf(g)), graph.interfaceDomain("pml"), gauss);
    formulation.interfaceGalerkin(2. * k * k * E * u, tf(g), graph.interfaceDomain("pml"), gauss);
    
    formulation.solve("gmres");
    
    formulation.save(u);
    formulation.save(norm(+u), graph.interfaceDomain("pml"), "uPml");
    formulation.post();
  }
  else if(testCase == 2) {
    const double pmlSize = 0.1;
    simpleWaveguideWithPML(graph, 0.02, pmlSize);
    
    DDMFormulation< std::complex< double > > formulation(graph);
    
    VolumeField< std::complex< double >, Fields::Form::Form0 > u("u", graph, graph.domain("omega") | graph.interfaceDomain("pml"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, Fields::Form::Form0 > lambda("lambda", graph, graph.domain("gammaDir"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, Fields::Form::Form0 > lambdaBorder("lambdaBorder", graph, graph.domain("border"), FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, Fields::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
    
    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double >I(0., 1.);
    const std::string gauss = "Gauss6";
    
    formulation.setInterfaceField(&g);
    formulation.setU(&u);
    
    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
    formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
    
    ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - 1.);
    ScalarFunction< std::complex< double > > sigmaX = 1./(pmlSize - distSigma);
    ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX/k;
    ScalarFunction< std::complex< double > > ky = 1.;
    ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex <double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    ScalarFunction< std::complex< double > > E = kx * ky * kz;
    
    formulation.volumeGalerkin(D * grad(dof(u)), grad(tf(u)), graph.interfaceDomain("pml"), gauss);
    formulation.volumeGalerkin(- k * k * E * dof(u), tf(u), graph.interfaceDomain("pml"), gauss);
    
    formulation.volumeGalerkin(dof(lambda), tf(u), graph.domain("gammaDir"), gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), graph.domain("gammaDir"), gauss);
    int n = 1;
    gmshFem.userDefinedParameter(n, "n");
    formulation.volumeGalerkin(formulation.physicalSource(- sin(n * pi * y< std::complex< double > >())), tf(lambda), graph.domain("gammaDir"), gauss);
    
    formulation.volumeGalerkin(dof(lambdaBorder), tf(u), graph.domain("border"), gauss);
    formulation.volumeGalerkin(dof(u), tf(lambdaBorder), graph.domain("border"), gauss);
    formulation.volumeGalerkin(formulation.physicalSource(0.), tf(lambdaBorder), graph.domain("border"), gauss);
    
    formulation.volumeGalerkin(- I * k * dof(u), tf(u), graph.domain("gammaInf"), gauss);
    formulation.volumeGalerkin(formulation.artificialSource(- neighbor(g)), tf(u), graph.interfaceDomain("sigma"), gauss);
    formulation.volumeGalerkin(- I * k * dof(u), tf(u), graph.interfaceDomain("sigma"), gauss);
    
    // Surfacic
    formulation.interfaceGalerkin(dof(g), tf(g), graph.interfaceDomain("sigma"), gauss);
    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), graph.interfaceDomain("sigma"), gauss);
    formulation.interfaceGalerkin(2. * I * k * u, tf(g), graph.interfaceDomain("sigma"), gauss);
    
    formulation.solve("gmres");
    
    formulation.save(u);
    formulation.save(norm(+u), graph.interfaceDomain("pml"), "uPml");
    formulation.post();
  }
  
  return 0;
}

