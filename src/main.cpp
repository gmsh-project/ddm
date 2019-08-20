#include "DDMFormulation.h"
#include "Graph.h"
#include "DDMFieldInterface.h"
#include "AnalyticalFunction.h"
#include "InterfaceFieldNode.h"
#include "VolumeFieldNode.h"
#include "scalarVolumeFieldOperators.h"

using namespace Topology;
using namespace Problem;
using namespace Fields;
using namespace Analytics;
using namespace Analytics::Helmholtz2D;
using namespace Functions;

int main(int argc, char **argv) {
  Graph< double > graph;
  DDMFormulation< std::complex< double > > formulation(graph);
  
  VolumeField< std::complex< double >, Fields::Form::Form0 > u("u", graph, graph.domain("omega"), FunctionSpaceType::Lagrange);
  VolumeField< std::complex< double >, Fields::Form::Form0 > lambda("lambda", graph, graph.domain("gammaScat"), FunctionSpaceType::Lagrange);
  InterfaceField< std::complex< double >, Fields::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
  
  const double k = 2. * 3.141592;
  const std::complex< double >I(0., 1.);
  const std::string gauss = "Gauss6";
  
  AnalyticalFunction< SoftScatteringByACylinder< std::complex< double > > > solution(k, 1., 2. * k);
  
  // Volumic
  formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
  formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
  
  formulation.volumeGalerkin(dof(lambda), tf(u), graph.domain("gammaScat"), gauss);
  formulation.volumeGalerkin(dof(u), tf(lambda), graph.domain("gammaScat"), gauss);
  formulation.volumeGalerkin(formulation.physicalSource(- solution), tf(lambda), graph.domain("gammaScat"), gauss);
  
  formulation.volumeGalerkin(- I * k * dof(u), tf(u), graph.domain("gammaInf"), gauss);
  formulation.volumeGalerkin(formulation.artificialSource(- my(g)), tf(u), graph.interfaceDomain("sigma"), gauss);
  formulation.volumeGalerkin(- I * k * dof(u), tf(u), graph.interfaceDomain("sigma"), gauss);
  
  // Surfacic
  formulation.interfaceGalerkin(dof(g), tf(g), graph.interfaceDomain("sigma"), gauss);
  formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), graph.interfaceDomain("sigma"), gauss);
  formulation.interfaceGalerkin(2. * I * k * u, tf(g), graph.interfaceDomain("sigma"), gauss);
  
  /*formulation.solve();
  formulation.post();*/
  
  return 0;
}

