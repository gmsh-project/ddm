// g++ -std=c++11 -I/usr/local/include/gmshddm -I/usr/local/include/gmshfem
// -I/usr/local/include/eigen3/Eigen ismail.cpp -lgmshddm -lgmshfem -lgmsh

#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>

#include "GmshDdm.h"
#include "FormulationDDM.h"
#include "Message.h"
#include "gmsh.h"

class BemFormulation
  : public gmshfem::problem::Formulation<std::complex<double> > {
private:
  std::string _name;
  pybind11::module _bem;
  gmshfem::field::FieldInterface<std::complex<double> > *_u;
public:
  BemFormulation(const std::string &name,
                 gmshfem::field::FieldInterface<std::complex<double> > *u)
    : gmshfem::problem::Formulation<std::complex<double> >(name), _u(u)
  {
    // load our bem.py module
    _bem = pybind11::module::import("bem");
  }
  void initSystem(const std::string &matrixOptions = "") {}
  void removeTerms()
  {
    gmshfem::msg::info << "bem remove terms" << gmshfem::msg::endl;
  }
  void removeSystem()
  {
    gmshfem::msg::info << "bem remove system" << gmshfem::msg::endl;
  }
  void setSystemToZero()
  {
    gmshfem::msg::info << "bem set system to zero" << gmshfem::msg::endl;
  }
  void setRHSToZero()
  {
    gmshfem::msg::info << "bem set rhs to zero" << gmshfem::msg::endl;
  }
  gmshfem::common::Timer
  pre(const gmshfem::problem::DofsSort::Algorithm algo =
        gmshfem::common::Options::instance()->dofsSortAlgorithm)
  {
    gmshfem::msg::info << "bem pre" << gmshfem::msg::endl;
    return gmshfem::common::Timer();
  }
  gmshfem::common::Timer
  assemble(const gmshfem::problem::ElementsSort::Algorithm algo =
             gmshfem::common::Options::instance()->elementsSortAlgorithm)
  {
    gmshfem::msg::info << "bem assemble" << gmshfem::msg::endl;
    return gmshfem::common::Timer();
  }
  gmshfem::common::Timer solve(const bool reusePreconditioner = false)
  {
    gmshfem::msg::info << "bem solve" << gmshfem::msg::endl;
    gmshfem::common::Timer time;
    time.tick();

    std::vector<std::complex<double>> input, output;

    input.resize(10000, std::complex<double>(1., 2.));
    pybind11::object res = _bem.attr("mycompute")(input);
    output = pybind11::cast<std::vector<std::complex<double> > >(res);

    for(std::size_t i = 0; i < 10; i++)
      gmshfem::msg::info << "c++ got back " << output[i] << gmshfem::msg::endl;

    time.tock();
    return time;
  }
};

int main(int argc, char **argv)
{
  gmshddm::common::GmshDdm gmshDdm(argc, argv);

  // start python interpreter
  pybind11::scoped_interpreter guard{};

  int nDom = 2;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  double rInf = 5;
  double r0 = 1;
  double lc = 0.05;
  gmshDdm.userDefinedParameter(rInf, "rInf");
  gmshDdm.userDefinedParameter(r0, "r0");
  gmshDdm.userDefinedParameter(lc, "lc");
  std::string gauss = "Gauss4";
  gmshDdm.userDefinedParameter(gauss, "gauss");

  // Build geometry and mesh
  gmsh::model::add("sphere");
  gmsh::model::occ::addPoint(0.5, 0, 0, 1);
  gmsh::model::occ::addSphere(0, 0, 0, 1, 1);
  gmsh::model::occ::addSphere(0, 0, 0, 2, 2);
  std::vector<std::pair<int, int> > ov;
  std::vector<std::vector<std::pair<int, int> > > ovv;
  gmsh::model::occ::fragment({{3, 1}, {3, 2}}, {}, ov, ovv);
  gmsh::model::occ::synchronize();
  gmsh::model::mesh::embed(0, {1}, 3, 1);
  gmsh::model::addPhysicalGroup(3, {1}, 1);
  gmsh::model::setPhysicalName(3, 1, "Inside volume (sphere)");
  gmsh::model::addPhysicalGroup(3, {2}, 2);
  gmsh::model::setPhysicalName(3, 2, "Outside volume (corona)");
  gmsh::model::addPhysicalGroup(2, {1}, 11);
  gmsh::model::setPhysicalName(2, 11, "Inside surface");
  gmsh::model::addPhysicalGroup(2, {2}, 12);
  gmsh::model::setPhysicalName(2, 12, "Outside surface");
  gmsh::model::addPhysicalGroup(0, {1}, 101);
  gmsh::model::setPhysicalName(0, 101, "Point source");
  gmsh::option::setNumber("Mesh.CharacteristicLengthMin", 0.2);
  gmsh::option::setNumber("Mesh.CharacteristicLengthMax", 0.2);
  gmsh::model::mesh::generate(3);
  // gmsh::fltk::run();

  // Define domain
  gmshddm::domain::Subdomain omega(2);
  gmshddm::domain::Interface sigma(2);
  omega(0) = gmshfem::domain::Domain(3, 1);
  omega(1) = gmshfem::domain::Domain(2, 11);
  sigma(0, 1) = gmshfem::domain::Domain(2, 11);
  sigma(1, 0) = gmshfem::domain::Domain(2, 11);

  // Create fields
  gmshddm::field::SubdomainField<std::complex<double>,
                                 gmshfem::field::Form::Form0>
    u("u", omega | sigma, gmshfem::field::FunctionSpaceTypeForm0::Lagrange);
  gmshddm::field::InterfaceField<std::complex<double>,
                                 gmshfem::field::Form::Form0>
    g("g", sigma, gmshfem::field::FunctionSpaceTypeForm0::Lagrange);

  // Define subdomain formulations
  std::vector<gmshfem::problem::Formulation<std::complex<double> > *> vol(2);
  vol[0] = new gmshfem::problem::Formulation<std::complex<double> >("in");
  vol[1] = new BemFormulation("out", &u(1));

  // Define interface formulations
  std::vector<std::unordered_map<
    unsigned int, gmshfem::problem::Formulation<std::complex<double> > *> > sur(2);
  sur[0][1] =
    new gmshfem::problem::Formulation<std::complex<double> >("interface");
  sur[1][0] =
    new gmshfem::problem::Formulation<std::complex<double> >("interface");

  // Define ddm formulation
  gmshddm::problem::FormulationDDM<std::complex<double> > formulation(
    "weak coupling", vol, sur);

  // Add dummy terms for now
  formulation(0).galerkin(gmshfem::equation::dof(u(0)),
                          gmshfem::equation::tf(u(0)),
                          omega(0), gauss);
  formulation(0).galerkin(1.,
                          gmshfem::equation::tf(u(0)),
                          omega(0), gauss);

  formulation(0, 1).galerkin(gmshfem::equation::dof(g(0, 1)),
                             gmshfem::equation::tf(g(0, 1)),
                             sigma(0, 1), gauss);
  formulation(0, 1).galerkin(1,
                             gmshfem::equation::tf(g(0, 1)),
                             sigma(0, 1), gauss);
  formulation(1, 0).galerkin(gmshfem::equation::dof(g(1, 0)),
                             gmshfem::equation::tf(g(1, 0)),
                             sigma(1, 0), gauss);
  formulation(1, 0).galerkin(1,
                             gmshfem::equation::tf(g(1, 0)),
                             sigma(1, 0), gauss);

  // Solve the DDM formulation
  formulation.solve("jacobi");

  //gmshfem::post::save(u(0));
  //gmshfem::post::save(u(1));

  return 0;
}
