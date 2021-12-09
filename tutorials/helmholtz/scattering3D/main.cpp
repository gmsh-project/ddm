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

void GetTopology(std::vector< std::vector< unsigned int > > &topology, std::vector< gmshddm::domain::Subdomain > &omega,
                 gmshddm::domain::Interface &sigma,
                 std::vector< gmshddm::domain::Subdomain > &gammaBC, std::vector< std::pair< int, std::string > > tagNameBC,
                 std::map< std::pair< int, int >, std::pair< int, int > > parents, std::map< std::pair< int, int >, std::vector< int > > partitions,
                 int dim)
{

  if(partitions.empty() || parents.empty()) { // try to fill parents and partitions if they are not specified
    std::vector< std::pair< int, int > > entities;
    gmsh::model::getEntities(entities);
    for(auto e : entities) {
      std::vector< int > part;
      int pdim, ptag;
      gmsh::model::getPartitions(e.first, e.second, part);
      if(part.size()) {
        partitions.insert({std::make_pair(e.first, e.second), part});
        gmsh::model::getParent(e.first, e.second, pdim, ptag);
        parents.insert({std::make_pair(e.first, e.second), std::make_pair(pdim, ptag)});
      }
    }
  }

  std::vector< int > iptags;
  for(auto p : partitions) {
    auto e = p.first;
    std::pair< int, int > key_parents;
    if(e.first > 0) {
      key_parents = parents.at(p.first);
    }
    std::string type;
    gmsh::model::getType(e.first, e.second, type);
    std::vector< int > part = p.second;
    bool verbose = false;
    if(verbose) {
      std::cout << " - Entity (" << e.first << "," << e.second << ") "
                << "of type " << type << "\n";
      std::cout << " Parent: (" << key_parents.first << "," << key_parents.second << ")\n";
      std::cout << " Partition(s):";
      for(auto pp : part) {
        std::cout << " " << pp;
      }
      std::cout << "\n";
      std::vector< std::pair< int, int > > bnd;
      gmsh::model::getBoundary({e}, bnd);
      std::cout << " - Boundary:";
      for(auto b : bnd) {
        std::cout << " (" << b.first << "," << b.second << ")";
      }
      std::cout << "\n";
    }

    int pdim = key_parents.first;
    int ptag = key_parents.second;
    // assign partitioned volumes
    if(e.first == dim) {
      if(!std::count(iptags.begin(), iptags.end(), ptag)) iptags.push_back(ptag);
      gmsh::model::addPhysicalGroup(dim, {e.second}, e.second + 10);
      gmsh::model::setPhysicalName(dim, e.second + 10, "omega_" + std::to_string(part[0] - 1) + "dom_" + std::to_string(ptag));
      if(verbose) {
        std::cout << "Set up omega_i, i=" << (part[0] - 1) << "\n";
      }
      omega[iptags.size() - 1](part[0] - 1) |= Domain(dim, e.second + 10);
    }

    // assign ddm interfaces
    if((pdim == dim) && (e.first == (dim - 1))) {
      gmsh::model::addPhysicalGroup(dim - 1, {e.second}, e.second + 1000);
      gmsh::model::setPhysicalName(dim - 1, e.second + 1000, "sigma_" + std::to_string(part[0] - 1) + "_" + std::to_string(part[1] - 1) + "dom_" + std::to_string(ptag));
      if(verbose) {
        std::cout << "Set up sigma_ij, i=" << (part[0] - 1) << ", j=" << (part[1] - 1) << "\n";
      }
      sigma(part[0] - 1, part[1] - 1) |= Domain(dim - 1, e.second + 1000);
      sigma(part[1] - 1, part[0] - 1) |= Domain(dim - 1, e.second + 1000);

      topology[part[0] - 1].push_back(part[1] - 1);
      topology[part[1] - 1].push_back(part[0] - 1);
    }

    // assign partitioned BC
    for(unsigned t = 0; t < tagNameBC.size(); t++) {
      if((e.first == (dim - 1)) && (pdim == (dim - 1)) && (ptag == tagNameBC[t].first)) {
        if(verbose) {
          std::cout << "Set up boundary of tag " << tagNameBC[t].first << " and name " << tagNameBC[t].second << "\n";
        }
        gmsh::model::addPhysicalGroup(dim - 1, {e.second}, e.second + 2000);
        gmsh::model::setPhysicalName(dim - 1, e.second + 2000, tagNameBC[t].second + "_" + std::to_string(part[0] - 1));
        gammaBC[t](part[0] - 1) |= Domain(dim - 1, e.second + 2000);
      }
    }
  }
}

void sphere(const double Rin, const double Rext, const int Npml, const double lc)
{
  gmsh::model::add("sphere");
  int s_in = gmsh::model::occ::addSphere(0, 0, 0, Rin);
  int s_ext = gmsh::model::occ::addSphere(0, 0, 0, Rext);

  std::vector< std::pair< int, int > > ov_phy;
  std::vector< std::vector< std::pair< int, int > > > ovv_phy;
  gmsh::model::occ::cut({{3, s_ext}}, {{3, s_in}}, ov_phy, ovv_phy, 5);

  gmsh::model::occ::synchronize();

  gmsh::model::addPhysicalGroup(2, {s_ext}, 1);
  gmsh::model::setPhysicalName(2, 1, "sphere_scat");
  gmsh::model::addPhysicalGroup(2, {s_in}, 2);
  gmsh::model::setPhysicalName(2, 2, "sphere_ext");

  gmsh::model::addPhysicalGroup(3, {5}, 1);
  gmsh::model::setPhysicalName(3, 1, "vol_phy");

  gmsh::model::occ::synchronize();
  gmsh::model::mesh::generate(3);
  gmsh::write("m.msh");
}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  // rank and size
  const unsigned int MPI_Rank = getMPIRank();

  const double pi = 3.14159265358979323846264338327950288;
  const std::complex< double > im(0., 1.);

  int nDom = 2;
  gmshDdm.userDefinedParameter(nDom, "nDom");

  double lc = 0.02;
  gmshDdm.userDefinedParameter(lc, "lc");
  double Rin = 0.5;
  gmshDdm.userDefinedParameter(Rin, "Rin");
  double Rext = 1.5;
  gmshDdm.userDefinedParameter(Rin, "Rext");
  int Npml = 2;
  gmshDdm.userDefinedParameter(Npml, "Npml");

  double k = 3 * pi;
  gmshDdm.userDefinedParameter(k, "k");
  int FEMorder = 3;
  gmshDdm.userDefinedParameter(FEMorder, "FEMorder");
  std::string gauss = "Gauss" + std::to_string(2 * FEMorder + 1);

  // ddm transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi / 2.;
  gmshDdm.userDefinedParameter(alpha, "alpha");

  float pointsByWl = 2 * pi * FEMorder / k / lc;
  if(MPI_Rank == 0) {
    msg::info << " - dofs density by wavelength = " << pointsByWl << "" << msg::endl;
  }

  // Build geometry and mesh using gmsh API
  sphere(Rin, Rext, Npml, lc);

  std::map< std::pair< int, int >, std::pair< int, int > > parents;
  std::map< std::pair< int, int >, std::vector< int > > partitions;
  // Metis
  gmsh::model::mesh::partition(nDom);
  gmsh::write("part_metis.msh");

  Subdomain omega = Subdomain::buildSubdomainOf(gmshfem::domain::Domain("vol_phy"));
  Subdomain gammaScat = Subdomain::buildSubdomainOf(gmshfem::domain::Domain("sphere_scat"));
  Subdomain gammaExt = Subdomain::buildSubdomainOf(gmshfem::domain::Domain("sphere_ext"));

  std::vector< std::vector< unsigned int > > topology;
  Interface sigma = Interface::buildInterface(topology);
  
//  for(auto i = 0; i < topology.size(); ++i) {
//    for(auto j = 0; j < topology[i].size(); ++j) {
//      gmshfem::msg::info << topology[i][j] << " ";
//    }
//    gmshfem::msg::info << gmshfem::msg::endl;
//  }
//
//  for(auto i = 0; i < topology.size(); ++i) {
//    for(auto j = 0; j < topology[i].size(); ++j) {
//      sigma(i, topology[i][j]).printDebug();
//    }
//  }
//  omega(0).printDebug();
//  gammaScat(0).printDebug();
//  gammaExt(0).printDebug();
//  exit(0);

  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);
  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | gammaScat | gammaExt | sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  ScalarFunction< std::complex< double > > Si = 0., dS = 0.;
  if(Transmission == "Taylor0") {
    msg::info << " - Use Sommerfeld transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im * k * exp(im * alpha / 2.);
    dS = 0.;
  }
  else if(Transmission == "Taylor2") {
    msg::info << " - Use second order transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im * k * cos(alpha / 2.);
    dS = im * exp(-im * alpha / 2.) / (2.0 * k);
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    // Volume weak form
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    // Sommerfeld BC
    formulation(i).integral(im * k * dof(u(i)), tf(u(i)), gammaExt(i), gauss);
    // Incident field
    formulation(i).integral(formulation.physicalSource(cos< std::complex< double > >(k * x< std::complex< double > >())), tf(u(i)), gammaScat(i), gauss);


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
  formulation.solve("gmres", tolerence, maxIter);

  // save solutions
  for(auto i = 0; i < nDom; ++i) {
    if(gmshddm::mpi::isItMySubdomain(i)) {
      save(u(i), omega(i), "u_" + std::to_string(i), "msh");
    }
  }

  return 0;
}
