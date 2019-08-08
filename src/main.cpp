#include "DDMFormulation.h"
#include "Graph.h"
#include "DDMField.h"
#include "DDMInterfaceField.h"
#include "AnalyticalFunction.h"
#include "DDMFieldOperator.h"

using namespace Topology;
using namespace Problem;
using namespace Fields;
using namespace Analytics;
using namespace Analytics::Helmholtz2D;
using namespace Functions;

int main(int argc, char **argv) {
  Graph< double > graph;
  DDMFormulation< std::complex< double > > formulation(graph);
  
  DDMField< std::complex< double >, Fields::Form::Form0 > u("u", graph, graph.domain("omega"), FunctionSpaceType::Lagrange);
  DDMField< std::complex< double >, Fields::Form::Form0 > lambda("lambda", graph, graph.domain("gammaDir"), FunctionSpaceType::Lagrange);
  DDMInterfaceField< std::complex< double >, Fields::Form::Form0 > g("g", graph, graph.interfaceDomain("sigma"), FunctionSpaceType::Lagrange);
  
  const double k = 2. * 3.141592;
  const std::complex< double >I(0., 1.);
  const std::string gauss = "Gauss6";
  
  AnalyticalFunction< SoftScatteringByACylinder< std::complex< double > > > solution(k, 1., 2. * k);
  
  // Volumic
  formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), graph.domain("omega"), gauss);
  formulation.volumeGalerkin(- k * k * dof(u), tf(u), graph.domain("omega"), gauss);
  /*
  formulation.volumeGalerkin(dof(lambda), tf(u), gammaScat, gauss);
  formulation.volumeGalerkin(dof(u), tf(lambda), gammaScat, gauss);
  formulation.volumeGalerkin(physicalSource(- solution), tf(lambda), gammaScat, gauss);
  
  formulation.volumeGalerkin(- I * k * dof(u), tf(u), gammaInf, gauss);
  
  formulation.volumeGalerkin(artificialSource(- g), tf(u), it->second.border, gauss);
  formulation.volumeGalerkin(- I * k * dof(u), tf(u), it->second.border, gauss);
  
  // Surfacic
  formulation.surfaceGalerkin(dof(g), tf(g), it->second.border, gauss);
  formulation.surfaceGalerkin(artificialSource(neighbor(g)), tf(g), it->second.border, gauss);
  formulation.surfaceGalerkin(2. * I * k * u, tf(g), it->second.border, gauss);
  
  formulation.solve();
  formulation.post();*/
  
  return 0;
}

