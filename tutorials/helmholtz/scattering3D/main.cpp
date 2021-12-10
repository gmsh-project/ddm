#include <gmsh.h>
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

void sphere(const double Rin, const double Rext, const double lc)
{
  gmsh::model::add("sphere");
  int s_in = gmsh::model::occ::addSphere(0, 0, 0, Rin);
  int s_ext = gmsh::model::occ::addSphere(0, 0, 0, Rext);

  std::vector< std::pair< int, int > > ov_phy;
  std::vector< std::vector< std::pair< int, int > > > ovv_phy;
  gmsh::model::occ::cut({{3, s_ext}}, {{3, s_in}}, ov_phy, ovv_phy, 5);

  gmsh::model::occ::synchronize();

  gmsh::model::addPhysicalGroup(2, {s_ext}, 1);
  gmsh::model::setPhysicalName(2, 1, "gamma_scat");
  gmsh::model::addPhysicalGroup(2, {s_in}, 2);
  gmsh::model::setPhysicalName(2, 2, "gamma_ext");

  gmsh::model::addPhysicalGroup(3, {5}, 1);
  gmsh::model::setPhysicalName(3, 1, "omega");

  gmsh::option::setNumber("Mesh.MeshSizeMax", lc);
  gmsh::model::occ::synchronize();
  gmsh::model::mesh::generate(3);
}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  // rank and size
  const unsigned int MPI_Rank = getMPIRank();

  const double pi = 3.14159265358979323846264338327950288;
  const std::complex< double > im(0., 1.);

  std::string mesh = "";
  gmshDdm.userDefinedParameter(mesh, "mesh");

  int nDom = 2;
  gmshDdm.userDefinedParameter(nDom, "nDom");

  double lc = 0.1;
  gmshDdm.userDefinedParameter(lc, "lc");

  double Rin = 0.5;
  gmshDdm.userDefinedParameter(Rin, "Rin");

  double Rext = 1.5;
  gmshDdm.userDefinedParameter(Rin, "Rext");

  double k = 2 * pi;
  gmshDdm.userDefinedParameter(k, "k");

  int FEMorder = 2;
  gmshDdm.userDefinedParameter(FEMorder, "FEMorder");
  std::string gauss = "Gauss" + std::to_string(2 * FEMorder + 1);

  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");

  double alpha = -pi / 2.;
  gmshDdm.userDefinedParameter(alpha, "alpha");

  if(mesh.empty()) {
    float pointsByWl = 2 * pi * FEMorder / k / lc;
    if(!MPI_Rank)
      msg::info << " - dofs density by wavelength = " << pointsByWl << "" << msg::endl;
    // build geometry and mesh
    sphere(Rin, Rext, lc);
    // partition
    gmsh::model::mesh::partition(nDom);

    // debug
    gmsh::write("sphere.msh");
  }
  else {
    // read a pre-generated partitioned and distributed mesh
    for(unsigned int i = 0; i < nDom; ++i) {
      if (mpi::isItMySubdomain(i)) {
        gmsh::merge(mesh + "_" + std::to_string(i + 1) + ".msh");
      }
    }

    if(gmsh::model::getNumberOfPartitions() != nDom)
      msg::error << "Wrong number of partitions in mesh file " << gmsh::model::getNumberOfPartitions() << " vs. " << nDom << msg::endl;
  }

  Subdomain omega = Subdomain::buildSubdomainOf(gmshfem::domain::Domain("omega"));
  Subdomain gammaScat = Subdomain::buildSubdomainOf(gmshfem::domain::Domain("gamma_scat"));
  Subdomain gammaExt = Subdomain::buildSubdomainOf(gmshfem::domain::Domain("gamma_ext"));

  std::vector< std::vector< unsigned int > > topology;
  Interface sigma = Interface::buildInterface(topology);

  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);

  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | gammaScat | gammaExt | sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  ScalarFunction< std::complex< double > > Si = 0., dS = 0.;
  if(Transmission == "Taylor0") {
    if(!MPI_Rank)
      msg::info << " - Use Sommerfeld transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im * k * exp(im * alpha / 2.);
    dS = 0.;
  }
  else if(Transmission == "Taylor2") {
    if(!MPI_Rank)
      msg::info << " - Use second order transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im * k * cos(alpha / 2.);
    dS = im * exp(-im * alpha / 2.) / (2.0 * k);
  }

  ScalarFunction< std::complex< double > > uinc, dn_uinc;
  uinc = exp< std::complex< double > >(im * k * x< std::complex< double > >());
  dn_uinc = normal< std::complex< double > >() * vector< std::complex< double > > (im * k * uinc, 0, 0);

  for(unsigned int i = 0; i < nDom; ++i) {
    // Volume weak form
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);

    // Sommerfeld BC
    formulation(i).integral(im * k * dof(u(i)), tf(u(i)), gammaExt(i), gauss);

    // Incident field
    formulation(i).integral(formulation.physicalSource(dn_uinc), tf(u(i)), gammaScat(i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i, j).isEmpty()) {
        formulation(i).integral(formulation.artificialSource(-g(j, i)), tf(u(i)), sigma(i, j), gauss);
        // Transmission conditions terms
        formulation(i).integral(Si * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
        formulation(i).integral(-dS * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);
      }
    }

    // Interface terms
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i, j).isEmpty()) {
        formulation(i, j).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
        formulation(i, j).integral(formulation.artificialSource(g(j, i)), tf(g(i, j)), sigma(i, j), gauss);
        // Transmission conditions terms
        formulation(i, j).integral(-2. * Si * u(i), tf(g(i, j)), sigma(i, j), gauss);
        formulation(i, j).integral(2. * dS * grad(u(i)), grad(tf(g(i, j))), sigma(i, j), gauss);
      }
    }
  }

  // Solve DDM
  double tolerence = 1e-6;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter, true);

  // save solutions
  gmsh::option::setNumber("Mesh.Binary", 1);
  gmsh::option::setNumber("PostProcessing.Binary", 1);
  gmsh::option::setNumber("PostProcessing.SaveMesh", 0);
  for(auto i = 0; i < nDom; ++i) {
    if(gmshddm::mpi::isItMySubdomain(i)) {
      int tag = save(u(i) - uinc, omega(i), "u", "", "", true, 0, 0., i + 1);
      gmsh::view::write(tag, "u_" + std::to_string(i + 1) + ".msh");

      // also save a cut
      for(int step = 0; step < 2; step++) {
        gmsh::view::option::setNumber(tag, "TimeStep", step);
        gmsh::view::option::setNumber(tag, "AdaptVisualizationGrid", 1);
        gmsh::plugin::setNumber("CutPlane", "View", gmsh::view::getIndex(tag));
        gmsh::plugin::setNumber("CutPlane", "A", 0);
        gmsh::plugin::setNumber("CutPlane", "B", 0);
        gmsh::plugin::setNumber("CutPlane", "C", 1);
        gmsh::plugin::setNumber("CutPlane", "D", 0);
        gmsh::plugin::setNumber("CutPlane", "RecurLevel", FEMorder);
        gmsh::plugin::setNumber("CutPlane", "TargetError", -1); // 1e-4 to get decent AMR
        int tag2 = gmsh::plugin::run("CutPlane");
        std::string name2 = std::string("u_cut_step") + std::to_string(step) + "_" + std::to_string(i + 1);
        gmsh::view::option::setString(tag2, "Name", name2);
        gmsh::view::write(tag2, name2 + ".pos");
      }
    }
  }

  return 0;
}
