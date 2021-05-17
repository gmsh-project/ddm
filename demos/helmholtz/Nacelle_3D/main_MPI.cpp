#include <iostream>
#include <fstream>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include "gmsh.h"
#include "myFunctions.h"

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

  double h_near = 0.15;
  double h_far = 0.15;
  gmshDdm.userDefinedParameter(h_far, "h_far");
  gmshDdm.userDefinedParameter(h_near, "h_near");

  // Build geometry and mesh using gmsh API
  int ElemOrder = 2;
  double D = 3.;
  double R = 2.5;
  double Lpml = h_far;
  Nacelle(h_near, h_far, D, R, ElemOrder, Lpml);

  //gmsh::open("nacelle.msh");

  // build mesh partition
  unsigned int nDom = 6;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  partitionMetis(nDom);

  int FEMorder = 2;
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+1);
  double pi = 3.14159265358979323846264338327950288;

  std::vector< std::vector< unsigned int > > topology(nDom);
  Subdomain omega(nDom);
  Interface sigma(nDom);

  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair< int, std::string > > tag_name;
  tag_name.push_back({23,"fanFace"});
  tag_name.push_back({15,"GammaExt_1"});
  tag_name.push_back({16,"GammaExt_2"});
  tag_name.push_back({17,"GammaExt_3"});
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);

  GetTopology(topology, omega, sigma, gammaBC, tag_name);
  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");

  Subdomain gammaExt(nDom);
  gammaExt = gammaBC[1] | gammaBC[2] | gammaBC[3];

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
  double z_duct = 0; // duct length at fan face
  getInputMode(z_duct, 6, 0, w, 0., kx, krmn, psi);
  if (MPI_Rank == 0) {
    msg::info << " - Axial wavenumber kx = " << kx << ", radial wavenumber krmn = " << krmn << msg::endl;
  }

  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);
  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/2.;
  gmshDdm.userDefinedParameter(alpha, "alpha");
  ScalarFunction< std::complex< double > > Si, dS;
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
  }

  // Solve DDM
  double tolerence = 1e-6;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);

  // save solutions
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    if ( i % MPI_Size == MPI_Rank) {
      save(u(i), omega(i),"u_"+std::to_string(i));
    }
  }

  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    if ( i % MPI_Size == MPI_Rank ) {
      // plot solution on cutting planes - small issue petsc seg fault
      // Plane(xOrigin, yOrigin, zOrigin, vecXX, vecXY, vecXZ, vecYX, vecYY, vecYZ, nX, nY);
      Plane planeXY("planeXY_"+std::to_string(i), -0.4, -R, 0., D+0.4, 0., 0., 0., 2*R, 0., 100, 100);
      save(u(i), planeXY, "uXY_"+std::to_string(i), "pos");
    }
  }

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
  //monodomain.galerkin(-im*kx, tf(uMono), fanFaceMono, gauss);
  monodomain.galerkin(-im*kx*psi, tf(uMono), fanFaceMono, gauss);

  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();

  // ***************************************************************************************
  // Post-pro - small issue petsc seg fault
  // Plane planeXYMono("planeXYmono", -0.4, -3.0, 0., 3.4, 0., 0., 0., 6.0, 0., 100, 100);
  // save(uMono, planeXYMono, "uMonoXY", "pos");
  save(uMono, omegaMono, "uMono");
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
