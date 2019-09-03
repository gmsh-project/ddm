#include "DDMFormulation.h"
#include "Graph.h"
#include "DDMFieldInterface.h"
#include "AnalyticalFunction.h"
#include "InterfaceFieldNode.h"
#include "FieldNode.h"
#include "scalarVolumeFieldOperators.h"
#include "vectorVolumeFieldOperators.h"
#include "Subdomain.h"
#include "Interface.h"

#include "GmshFem.h"

using namespace Topology;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::analytics;
using namespace gmshfem::analytics::helmholtz2D;
using namespace gmshfem::function;
using namespace gmshfem::common;
using namespace Functions;
using namespace Fields;
using namespace Problem;
using namespace gmshfem;

void waveguide(Graph< double > &graph, const unsigned int nDom, const double l, const double L, const double lc, const double pmlSize)
{
  if(nDom < 2) {
    gmshfem::msg::error << "nDom should be at least equal to 2." << gmshfem::msg::endl;
    exit(0);
  }
  gmsh::model::add("waveguide");
  
  const double domainSize = L / nDom;
  if(domainSize - 2. * pmlSize < 0) {
    gmshfem::msg::error << "The pml size is too big." << gmshfem::msg::endl;
    exit(0);
  }
  
  std::vector< std::vector< int > > borders(nDom);
  std::vector< int > omegas(nDom);
  std::vector< int > sigmas(nDom - 1);
  std::vector< std::pair< int, int > > pmls(nDom - 1);
  
  int p[2];
  
  p[0] = gmsh::model::geo::addPoint(0., l, 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 0., 0., lc);
  
  int line = gmsh::model::geo::addLine(p[0], p[1]);
  gmsh::model::addPhysicalGroup(1, {line}, 1);
  gmsh::model::setPhysicalName(1, 1, "gammaDir");
  
  for(unsigned int i = 0; i < nDom; ++i) {
    std::vector< std::pair< int, int > > extrudeEntities;
    gmsh::model::geo::extrude({std::make_pair(1, line)}, domainSize - 2. * pmlSize, 0., 0., extrudeEntities, {static_cast< int >((domainSize - 2. * pmlSize) / lc)}, std::vector< double >(), true);
    line = extrudeEntities[0].second;
    omegas[i] = extrudeEntities[1].second;
    borders[i].push_back(extrudeEntities[2].second);
    borders[i].push_back(extrudeEntities[3].second);
    
    if(i != nDom - 1) {
      gmsh::model::geo::extrude({std::make_pair(1, line)}, pmlSize, 0., 0., extrudeEntities, {static_cast< int >(pmlSize / lc)}, std::vector< double >(), true);
      line = extrudeEntities[0].second;
      sigmas[i] = extrudeEntities[0].second;
      pmls[i].first = extrudeEntities[1].second;
      borders[i].push_back(extrudeEntities[2].second);
      borders[i].push_back(extrudeEntities[3].second);
      borders[i+1].push_back(extrudeEntities[2].second);
      borders[i+1].push_back(extrudeEntities[3].second);
      
      gmsh::model::geo::extrude({std::make_pair(1, line)}, pmlSize, 0., 0., extrudeEntities, {static_cast< int >(pmlSize / lc)}, std::vector< double >(), true);
      line = extrudeEntities[0].second;
      pmls[i].second = extrudeEntities[1].second;
      borders[i].push_back(extrudeEntities[2].second);
      borders[i].push_back(extrudeEntities[3].second);
      borders[i+1].push_back(extrudeEntities[2].second);
      borders[i+1].push_back(extrudeEntities[3].second);
    }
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
  
  for(unsigned int i = 0; i < pmls.size(); ++i) {
    gmsh::model::addPhysicalGroup(2, {pmls[i].first}, 1000 + i);
    gmsh::model::setPhysicalName(2, 1000 + i, "pml_" + std::to_string(i + 1) + "_" + std::to_string(i));
    
    gmsh::model::addPhysicalGroup(2, {pmls[i].second}, 1100 + i);
    gmsh::model::setPhysicalName(2, 1100 + i, "pml_" + std::to_string(i) + "_" + std::to_string(i + 1));
  }

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
  
  std::vector< Subdomain< double > * > subdomains(nDom);
  for(unsigned int i = 0; i < nDom; ++i) {
    subdomains[i] = graph.addSubdomain(2, i + 1);
    if(i != 0) {
      subdomains[i]->addDomain("omega", 2, 1100 + i - 1);
    }
    if(i != nDom - 1) {
      subdomains[i]->addDomain("omega", 2, 1000 + i);
    }
    
    if(i == 0) {
      subdomains[i]->addDomain("gammaDir", 1, 1);
    }
    else if(i == nDom - 1) {
      subdomains[i]->addDomain("gammaInf", 1, 2);
    }
    
    for(unsigned int j = 0; j < borders[i].size(); ++j) {
      subdomains[i]->addDomain("border", 1, 100 + i);
    }
  }
  
  std::vector< std::pair< Interface< double > *, Interface< double > * > > interfaces(nDom);
  for(unsigned int i = 0; i < nDom; ++i) {
    if(i != 0) {
      interfaces[i].first = subdomains[i]->addInterface(subdomains[i - 1]);
      interfaces[i].first->addDomain("sigma", 1, 200 + i - 1);
      interfaces[i].first->addDomain("pml", 2, 1000 + i - 1);
    }
    if(i != nDom - 1) {
      interfaces[i].second = subdomains[i]->addInterface(subdomains[i + 1]);
      interfaces[i].second->addDomain("sigma", 1, 200 + i);
      interfaces[i].second->addDomain("pml", 2, 1100 + i);
    }
  }
}

int main(int argc, char **argv) {
  GmshFem gmshFem(argc, argv);
  
  Graph< double > graph;
  
  int testCase = 2;
  gmshFem.userDefinedParameter(testCase, "testCase");
  
  int nDom = 2;
  gmshFem.userDefinedParameter(nDom, "nDom");
  
  double pmlSize = 0.1;
  gmshFem.userDefinedParameter(pmlSize, "pmlSize");
  
  if(testCase == 1) { // Ok: field u shows a linear descrease in the PML
    waveguide(graph, nDom, 1., 2., 0.01, pmlSize);
    // gmsh::fltk::run();
    
    DDMFormulation< std::complex< double > > formulation(graph);
    
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", graph, graph.domain("omega") | graph.interfaceDomain("pml"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", graph, graph.domain("gammaDir"), FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
    
    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double >I(0., 1.);
    const std::string gauss = "Gauss6";
    
    formulation.setInterfaceField(&g);
    formulation.setU(&u);
    
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - 0.9);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1./(pmlSize - distSigma);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX/k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
    gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex <double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    gmshfem::function::ScalarFunction< std::complex< double > > E = kx * ky * kz;
    
    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
    formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
    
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
    
    formulation.save(u, graph.domain("omega"), "u");
    formulation.save(norm(+u), graph.interfaceDomain("pml"), "uPml");
    formulation.post();
  }
  else if(testCase == 2) {
    const double l = 1.;
    waveguide(graph, nDom, l, 2., 0.01, pmlSize);
    
    DDMFormulation< std::complex< double > > formulation(graph);
    
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", graph, graph.domain("omega") | graph.interfaceDomain("pml"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", graph, graph.domain("gammaDir"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambdaBorder("lambdaBorder", graph, graph.domain("border"), FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
    
    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double >I(0., 1.);
    const std::string gauss = "Gauss6";
    
    formulation.setInterfaceField(&g);
    formulation.setU(&u);
    
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - 0.9);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1./(pmlSize - distSigma);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX/k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
    gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex <double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    gmshfem::function::ScalarFunction< std::complex< double > > E = kx * ky * kz;
    
    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
    formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
    
    formulation.volumeGalerkin(dof(lambda), tf(u), graph.domain("gammaDir"), gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), graph.domain("gammaDir"), gauss);
    int n = 1;
    gmshFem.userDefinedParameter(n, "n");
    formulation.volumeGalerkin(formulation.physicalSource(- sin(n / l * pi * y< std::complex< double > >())), tf(lambda), graph.domain("gammaDir"), gauss);
    
    formulation.volumeGalerkin(dof(lambdaBorder), tf(u), graph.domain("border"), gauss);
    formulation.volumeGalerkin(dof(u), tf(lambdaBorder), graph.domain("border"), gauss);
    formulation.volumeGalerkin(formulation.physicalSource(0.), tf(lambdaBorder), graph.domain("border"), gauss);
    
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
    
    formulation.save(u, graph.domain("omega"), "u");
    formulation.post();
  }
  else if(testCase == 3) {
    const double l = 1.;
    const double L = 4.;
    waveguide(graph, nDom, l, L, 0.01, pmlSize);
    
    DDMFormulation< std::complex< double > > formulation(graph);
    
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", graph, graph.domain("omega") | graph.interfaceDomain("pml"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", graph, graph.domain("gammaDir"), FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambdaBorder("lambdaBorder", graph, graph.domain("border"), FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
    
    const double pi = 3.14159265358979323846264338327950288;
    const std::complex< double >I(0., 1.);
    const std::string gauss = "Gauss6";
    
    formulation.setInterfaceField(&g);
    formulation.setU(&u);
    
    double om = 20. * pi;
    gmshfem::function::ScalarFunction< std::complex< double > > c = 1.25 * (1. - 0.4 * exp(-32 * (y< std::complex< double > >() - l / 2.) * (y< std::complex< double > >() - l / 2.)));
    gmshfem::function::ScalarFunction< std::complex< double > > k = om / c;
    
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - 1.9);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1./(pmlSize - distSigma);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX/k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
    gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex <double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    gmshfem::function::ScalarFunction< std::complex< double > > E = kx * ky * kz;
    
    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
    formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
    
    formulation.volumeGalerkin(dof(lambda), tf(u), graph.domain("gammaDir"), gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), graph.domain("gammaDir"), gauss);
    int n = 2;
    gmshFem.userDefinedParameter(n, "n");
    formulation.volumeGalerkin(formulation.physicalSource(- sin(n / l * pi * y< std::complex< double > >())), tf(lambda), graph.domain("gammaDir"), gauss);
    
    formulation.volumeGalerkin(dof(lambdaBorder), tf(u), graph.domain("border"), gauss);
    formulation.volumeGalerkin(dof(u), tf(lambdaBorder), graph.domain("border"), gauss);
    formulation.volumeGalerkin(formulation.physicalSource(0.), tf(lambdaBorder), graph.domain("border"), gauss);
    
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
    
    formulation.save(k, graph.domain("omega"), "k");
    formulation.save(u, graph.domain("omega"), "u");
    formulation.post();
  }
  
  return 0;
}

