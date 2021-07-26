#include <iostream>
#include <fstream>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include "gmsh.h"
#include "../../common/NacelleFunctions.h"
#include "../../common/Topology.h"

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;
using namespace gmshddm::mpi;

using namespace gmshfem;
using namespace gmshfem::problem;
using namespace gmshfem::domain;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;
using namespace gmshfem::equation;

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  const unsigned int MPI_Size = getMPISize();
  const unsigned int MPI_Rank = getMPIRank();

  int FEMorder = 2;
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+4);
  double pi = 3.14159265358979323846264338327950288;

  double h_near = 0.2;
  double h_far = 0.2;
  gmshDdm.userDefinedParameter(h_far, "h_far");
  gmshDdm.userDefinedParameter(h_near, "h_near");

  // Build geometry and mesh using gmsh API
  int ElemOrder = 2;
  double D = 3.;
  double R = 2.5;
  Nacelle(h_near, h_far, D, R, ElemOrder, 0.);
  //gmsh::open("nacelle.msh");

  // initialize parents and partitions if necessary
  std::map<std::pair<int, int>, std::pair<int, int>> parents;
  std::map<std::pair<int, int>, std::vector<int>> partitions;

  std::string ddm = "Chess";
  unsigned int nDom;
  int Nx=1, Ny=2, Nz=2;
  // build mesh partition
  if (ddm == "Metis") {
    nDom = 4;
    partitionMetis(nDom);
  }
  else if (ddm == "Chess") {
    partitionChess3D(Nx, Ny, Nz, parents, partitions);
    nDom = Nx*Ny*Nz;
  }

  std::vector< std::vector< unsigned int > > topology(nDom);
  std::vector<Subdomain> omegaT(1,nDom);
  Subdomain omega(nDom);
  Interface sigma(nDom);

  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair< int, std::string > > tag_name;
  tag_name.push_back({10,"fanFace"});
  tag_name.push_back({7,"liner"});
  tag_name.push_back({2,"GammaExt_1"});
  tag_name.push_back({3,"GammaExt_2"});
  tag_name.push_back({4,"GammaExt_3"});
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);

  std::pair<gmshddm::domain::Interface, gmshddm::domain::Interface > corners(nDom,nDom);
  GetTopology(topology, omegaT, sigma, gammaBC, tag_name, corners, parents, partitions, 3);
  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");

  omega = omegaT[0];
  Subdomain gammaExt(nDom);
  gammaExt = gammaBC[2] | gammaBC[3] | gammaBC[4];

  // Physical parameters
  double frequency = 0.5*1300; // Normalized frequency, 1BPF
  double w = 2*pi*frequency/340.;
  std::complex< double > im(0., 1.);
  float pointsByWlFar = 2*pi*FEMorder / w / h_far;
  float pointsByWlNear = 2*pi*FEMorder / w / h_near;
  if (MPI_Rank == 0) {
    msg::info << " - Approximate number of points by wavelength (far) = " << pointsByWlFar << "" << msg::endl;
    msg::info << " - Approximate number of points by wavelength (near) = " << pointsByWlNear << "" << msg::endl;
  }
  // Annular duct mode
  std::complex<double> kx;
  double krmn;
  ScalarFunction< std::complex<double> > psi;
  double z_duct = 0.; // duct length at fan face
  getInputMode(z_duct, 6, 0, w, 0, kx, krmn, psi, 3);
  if (MPI_Rank == 0) {
    msg::info << " - Axial wavenumber kx = " << kx << ", radial wavenumber krmn = " << krmn << msg::endl;
  }

  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);
  // Create fields
  std::vector< FieldInterface< std::complex< double > > * > fieldBucket;
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/2.;
  gmshDdm.userDefinedParameter(alpha, "alpha");
  ScalarFunction< std::complex< double > > Si=0., dS=0.;
  if ( Transmission == "Taylor0" ) {
    Si = im*w*exp(im*alpha/2.);
    dS = 0.;
  }
  else if ( Transmission == "Taylor2" ) {
    Si = im*w*cos(alpha/2.);
    dS = im*exp(-im*alpha/2.) / (2.0*w);
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    // Volume weak form
    formulation(i).galerkin( grad(dof( u(i) )), grad(tf( u(i) )), omega(i), gauss);
    formulation(i).galerkin(- w * w * dof( u(i) ), tf( u(i) ), omega(i), gauss);

    // Mode BC at the fan face
    //formulation(i).galerkin(formulation.physicalSource(-im*kx), tf(u(i)), gammaBC[0](i), gauss);
    formulation(i).galerkin(formulation.physicalSource(-im*kx*psi), tf(u(i)), gammaBC[0](i), gauss);

    // Sommerfeld BC
    formulation(i).galerkin( im*w * dof(u(i)) , tf(u(i)), gammaExt(i), gauss);
    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).galerkin(formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).galerkin( Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(- dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }
    // Interface terms
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).galerkin(dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).galerkin(- 2. * Si * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin( 2. * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
      }
    }
    if ( Transmission == "Pade" ) {
      int padeOrder = 4;
      gmshDdm.userDefinedParameter(padeOrder, "padeOrder");
      const double Np = 2. * padeOrder + 1.;
      const std::complex< double > exp1 = std::complex<double>(std::cos(alpha),std::sin(alpha));
      const std::complex< double > exp2 = std::complex<double>(std::cos(alpha/2.),std::sin(alpha/2.));
      const std::complex< double > coef = 2./Np;

      for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
        const unsigned int j = topology[i][jj];
        formulation(i).galerkin( im * w * exp2 * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        // interface unknowns
        formulation(i,j).galerkin(-2. * (im * w * exp2) * u(i), tf(g(i,j)), sigma(i,j), gauss);

        // define Pade coefficients
        std::vector< std::complex< double > > c(padeOrder, 0.);
        for(int l = 0; l < padeOrder; ++l) {
          c[l] = std::tan((l + 1) * pi / Np);
          c[l] *= c[l];
        }

        // define the auxiliary fields
        std::vector< Field< std::complex< double >, Form::Form0 >* > phi;
        for(int l = 0; l < padeOrder; ++l) {
          phi.push_back(new Field< std::complex< double >, Form::Form0 >("phi_" + std::to_string(l), sigma(i,j), FunctionSpaceTypeForm0::HierarchicalH1, FEMorder));
          fieldBucket.push_back(phi.back());
        }

        // write the augmented weak form
        for(int l = 0; l < padeOrder; ++l) {
          // boundary integral terms relating the auxiliary fields
          formulation(i).galerkin(im * w * exp2 * coef * c[l] * dof(*phi[l]), tf(u(i)), sigma(i,j), gauss);
          formulation(i).galerkin(im * w * exp2 * coef * c[l] * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
          // coupling of the auxiliary equations
          //std::complex<double> weps = w - im*0.4;
          formulation(i).galerkin(- grad(dof(*phi[l])), grad(tf(*phi[l])), sigma(i,j), gauss);
          formulation(i).galerkin( (w*w) * (exp1 * c[l] + 1.) * dof(*phi[l]), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).galerkin( (w*w) * exp1 * (c[l] + 1.) * dof(u(i)), tf(*phi[l]), sigma(i,j), gauss);
        }
        // interfaces unknowns
        for(int l = 0; l < padeOrder; ++l) {
          formulation(i,j).galerkin(- 2. * (im * w * exp2) * coef * c[l] * (*phi[l]), tf(g(i,j)), sigma(i,j), gauss);
          formulation(i,j).galerkin(- 2. * (im * w * exp2) * coef * c[l] * u(i), tf(g(i,j)), sigma(i,j), gauss);
        }
      } // end loop topology j
    } // end condition padé
  }

  // Solve DDM
  double tolerence = 1e-6;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);

  // save solutions
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    if ( i % MPI_Size == MPI_Rank) {
      save(u(i), omega(i),"u_"+std::to_string(i), "pos");
    }
  }

  // TODO plot DDM solution on cutting planes

  // ***************************************************************************************
  // monodomain solution
  Domain fanFaceMono;
  Domain GammaExtMono;
  Domain omegaMono;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
    GammaExtMono |= gammaExt(i);
    omegaMono |= omega(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("Helmholtz");

  monodomain.galerkin( grad(dof(uMono)), grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(- w * w * dof(uMono), tf(uMono), omegaMono, gauss);
  // Sommerfeld BC
  monodomain.galerkin( im * w * dof(uMono), tf(uMono), GammaExtMono, gauss);
  // Mode BC fan face
  monodomain.galerkin(-im*kx*psi, tf(uMono), fanFaceMono, gauss);

  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();

  // ***************************************************************************************
  // Post-pro - small issue petsc seg fault
  save(uMono, omegaMono, "uMono");
  Plane planeXYMono("planeXYmono", -0.4, -R, 0., D+0.9, 0., 0., 0., 2*R, 0., 200, 200);
  Plane planeXZMono("planeXZmono", -0.4, 0., -R, D+0.9, 0., 0., 0., 0., 2*R, 200, 200);
  Disk planeYZ("planeYZmono", -0.4, 0., 0., 1.5, 1., 0., 0., 400);
  save(uMono, planeYZ, "FanFace", "pos");
  save(uMono, planeXYMono, "uMonoXY", "pos");
  save(uMono, planeXZMono, "uMonoXZ", "pos");
  // Monodomain L2 error
  double num = 0., den = 0.;
  double local_err;
  for(unsigned int i = 0; i < nDom; ++i) {
    if ( i % MPI_Size == MPI_Rank) {
      std::complex< double > denLocal = integrate(pow(abs( uMono ), 2), omega(i), gauss);
      std::complex< double > numLocal = integrate(pow(abs(uMono - u(i)), 2), omega(i), gauss);
      num += numLocal.real();
      den += denLocal.real();
      local_err = sqrt(num / den);
    }
  }

  double L2_err;
  MPI_Reduce(&local_err, &L2_err, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  gmshfem::msg::info << "ddm-monodomain L2 error = " << local_err << " on rank " << MPI_Rank << msg::endl;
  if ( MPI_Rank == 0 ) {
    msg::info << "Global ddm-monodomain L2 error = " << L2_err << msg::endl;
  }

  return 0;
}
