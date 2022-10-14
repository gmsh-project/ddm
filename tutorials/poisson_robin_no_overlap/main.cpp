#include "gmsh.h"

#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>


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


int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  unsigned int nDom = 2;
  int order = 1;
  double lc = 0.05;
  std::string gauss = "Gauss10";

  gmshDdm.userDefinedParameter(nDom, "nDom");
  gmshDdm.userDefinedParameter(order, "order");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(gauss, "gauss");

  gmsh::open("../domain.geo"); // Assume we run from the "build" subfolder
  gmsh::model::mesh::generate();

  // Domains are partitions of the x-axis.
  Domain omega0("omega0");
  Domain omega1("omega1");

  // Curves
  Domain left("left"); // 0 to 1.2
  Domain interface("interface"); // 0.8 to 1.2
  Domain right("right"); // 0.8 to 2

  

  Subdomain omega(nDom);
  Interface sigma(nDom);
  omega(0) = omega0;
  omega(1) = omega1;

  sigma(0, 1) = interface;
  sigma(1, 0) = interface;

  std::vector< std::vector< unsigned int > > topology(nDom);
  topology[0] = {1};
  topology[1] = {0};

  // Create DDM formulation
  // And BCs on the subdomain problems
  gmshddm::problem::Formulation< std::complex< double > > formulation("Laplace", topology);
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega,  FunctionSpaceTypeForm0::HierarchicalH1, order);

  // Toy problem with solution u(x,y) = x
  u(0).addConstraint(left, 0);
  u(1).addConstraint(right, 0);
  auto trueSolution = 0.5 * x<std::complex< double >>() * (2.0 - x<std::complex< double >>());


  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  formulation.addInterfaceField(g);

  double alpha = 1;

  // First interface (What 0 sends to 1)
  // Compute g(0,1) such that g(0,1) + g(1,0) = 2 u(0)

  for (int i = 0; i <= 1; ++i) {
    std::complex<double> im(0.0, 1.0);
    auto other = 1-i;
    // Domain
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(formulation.physicalSource(-1.0), tf(u(i)), omega(i), gauss);
    formulation(i).integral(formulation.artificialSource(-g(other, i)), tf(u(i)), interface, gauss);
    formulation(i).integral(alpha * (dof(u(i))), tf(u(i)), interface, gauss);

    // Interface
    formulation(i, other).integral(dof(g(i, other)), tf(g(i, other)), sigma(i, other), gauss);
    formulation(i, other).integral(formulation.artificialSource(g(other, i)), tf(g(i, other)), sigma(i, other), gauss);
    // It is critical that u(i) be not an artificial source (why ?)
    formulation(i, other).integral(((-2.0 * alpha) * u(i)), tf(g(i, other)), sigma(i, other), gauss);
  }


  formulation.pre();
  int iterMax = 1000;
  gmshDdm.userDefinedParameter(iterMax, "iter");
  formulation.solve("gmres", 1e-6, iterMax);


  for(unsigned int i = 0; i < nDom; ++i) {
    if(isItMySubdomain(i)) {
      save(u(i), omega(i), "u_" + std::to_string(i));
      save(u(i) - trueSolution, omega(i), "err_" + std::to_string(i));
    }
  }

  save(trueSolution, omega(0) | omega(1) | interface, "true_sol");


  return 0;
}
