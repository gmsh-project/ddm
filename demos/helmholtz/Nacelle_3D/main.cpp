#include <iostream>
#include <fstream>
#include "gmsh.h"
#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshfem/Message.h>
#include "../../common/NacelleFunctions.h"
#include "../../common/Topology.h"

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;

using namespace gmshfem;
using namespace gmshfem::problem;
using namespace gmshfem::domain;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::analytics;
using namespace gmshfem::post;
using namespace gmshfem::equation;

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  int FEMorder = 2;
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+2);
  double pi = 3.14159265358979323846264338327950288;

  int ElemOrder = 2;
  double h_near = 0.2;
  double h_far = 0.2;
  double D = 3.;
  double R = 2.5;
  double Lpml = 2*h_far;

  // Build geometry and mesh using gmsh API
  Nacelle(h_near, h_far, D, R, ElemOrder, Lpml);

  // initialize parents and partitions if necessary
  std::map<std::pair<int, int>, std::pair<int, int>> parents;
  std::map<std::pair<int, int>, std::vector<int>> partitions;
  // build mesh partition
  unsigned int nDom = 6;
  partitionMetis(nDom);

  Interface sigma(nDom);
  std::vector<Subdomain> omegaV(2,nDom);
  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair< int, std::string > > tag_name;
  tag_name.push_back({15,"fanFace"});
  tag_name.push_back({12,"liner"});
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  std::pair<gmshddm::domain::Interface, gmshddm::domain::Interface > corners(nDom,nDom);
  GetTopology(topology, omegaV, sigma, gammaBC, tag_name, corners, parents, partitions, 3);

  Subdomain omega_phy(nDom);
  Subdomain omega_pml(nDom);
  for (unsigned int i=0; i<nDom; i++) {
    omega_phy(i) = omegaV[0](i);
    omega_pml(i) = omegaV[1](i);
  }

  Domain omegaPml;
  Domain omegaPhy;
  for (unsigned int i=0; i<nDom; i++) {
    omegaPml |= omega_pml(i);
    omegaPhy |= omega_phy(i);
  }

  Subdomain omega(nDom);
  for (unsigned int i=0; i<nDom; i++) {
    if(!omega_pml(i).isEmpty()) {
      omega(i) = omega_phy(i) | omega_pml(i);
      gmshfem::msg::info << "set up omega(" << i << ") containing PML" << gmshfem::msg::endl;
    }
    else {
      omega(i) = omega_phy(i);
      gmshfem::msg::info << "set up omega(" << i << ")" << gmshfem::msg::endl;
    }
  }

  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");

  // Physical parameters
  double frequency = 0.5*1300; // Hz
  double w = 2*pi*frequency/340.;
  std::complex< double > im(0., 1.);
  float pointsByWl = 2*pi*FEMorder / w / h_far;
  msg::info << " - Approximate number of points by wavelength = " << pointsByWl << "" << msg::endl;

  double L_duct = -0.4; // duct length at fan face
  ScalarFunction< std::complex<double> > psi;
  std::complex< double > kx; // propagative wavenumber
  double ky;
  getInputMode(0., 6, 0, w, 0, kx, ky, psi, 3);
  msg::info << "propagative wavenumber kx = " << kx << ", transverse wavenumber ky = " << ky << msg::endl;
  //msg::info << "plane wave input " << msg::endl;

  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);
  // Create fields
  std::vector< FieldInterface< std::complex< double > > * > fieldBucket;
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0], FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Pade";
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

  // PML (Bermudez) - Cylindrical coordinates
  double Sigma0 = 1;
  // r, theta = (y,z)
  ScalarFunction< std::complex< double > > ryz = sqrt( y< std::complex< double > >()*y< std::complex< double > >() + z< std::complex< double > >()*z< std::complex< double > >() );
  ScalarFunction< std::complex< double > > cosT = y< std::complex< double > >() / ryz;
  ScalarFunction< std::complex< double > > sinT = z< std::complex< double > >() / ryz;
  ScalarFunction< std::complex< double > > dampingProfileR = heaviside(ryz - R) * Sigma0 / ( (Lpml+R) - ryz );
  ScalarFunction< std::complex< double > > dampingProfileInt = - heaviside(ryz - R) * Sigma0 *ln( ( (Lpml+R) - ryz) / Lpml);
  ScalarFunction< std::complex< double > > cR = 1. - im * dampingProfileR / w;
  ScalarFunction< std::complex< double > > cStretch = 1. - im * (1. / ryz) * dampingProfileInt / w;
  // X
  double L_ductpml = L_duct - Lpml;
  ScalarFunction< std::complex< double > > SigmaX = heaviside(x< std::complex< double > >() - D) * Sigma0 / ( (Lpml+D) - abs(x< std::complex< double > >()) );
    + heaviside(-x< std::complex< double > >() + L_duct ) * Sigma0/(abs(L_ductpml) - abs(x< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > gammaX = 1-(im/w)*SigmaX;
  ScalarFunction< std::complex< double > > detJpml = cStretch * cR * gammaX;
  TensorFunction< std::complex< double > > J_PML_inv = tensor< std::complex <double > >(1./gammaX,0.,0.,
                                                        0., cosT/cR, sinT/cR,
                                                        0., -sinT/cStretch, cosT/cStretch );

  for(unsigned int i = 0; i < nDom; ++i) {
    // Volume weak form
    // Pml
    formulation(i).galerkin( detJpml * J_PML_inv*grad(dof( u(i) )), J_PML_inv*grad(tf( u(i) )), omega_pml(i), gauss);
    formulation(i).galerkin(- w * w * detJpml * dof( u(i) ), tf( u(i) ), omega_pml(i), gauss);
    // Phy
    formulation(i).galerkin( grad(dof( u(i) )), grad(tf( u(i) )), omega_phy(i), gauss);
    formulation(i).galerkin(- w * w * dof( u(i) ), tf( u(i) ), omega_phy(i), gauss);
    // Input BC
    formulation(i).galerkin(formulation.physicalSource(-im*kx*psi), tf(u(i)), gammaBC[0](i), gauss);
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

  // ***************************************************************************************
  // monodomain solution
  Domain fanFaceMono;
  Domain omegaMono = omegaPhy | omegaPml;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("Helmholtz");
  // Pml
  monodomain.galerkin( detJpml * J_PML_inv*grad(dof(uMono)), J_PML_inv*grad(tf(uMono)), omegaPml, gauss);
  monodomain.galerkin(- w * w * detJpml * dof(uMono), tf(uMono), omegaPml, gauss);
  // Phy
  monodomain.galerkin( grad(dof(uMono)), grad(tf(uMono)), omegaPhy, gauss);
  monodomain.galerkin(- w * w * dof(uMono), tf(uMono), omegaPhy, gauss);
  // fan face BC
  monodomain.galerkin( -im*kx*psi, tf(uMono), fanFaceMono, gauss);

  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();

  // ***************************************************************************************
  // Monodomain L2 error
  double num = 0., den = 0.;
  for(unsigned int i = 0; i < nDom; ++i) {
    std::complex< double > denLocal = integrate(pow(abs( uMono ), 2), omega(i), gauss);
    std::complex< double > numLocal = integrate(pow(abs(uMono - u(i)), 2), omega(i), gauss);
    num += numLocal.real();
    den += denLocal.real();
  }
  gmshfem::msg::info << "ddm-monodomain L2 error = " << std::sqrt(num/den) << gmshfem::msg::endl;

  // Post-pro
  save(+uMono, omegaMono, "uMono");
  Plane planeXYMono("planeXYmono", -0.4-Lpml, -R-Lpml, 0., D+0.8+Lpml, 0., 0., 0., 2*R+2*Lpml, 0., 200, 200);
  Plane planeXZMono("planeXZmono", -0.4-Lpml, 0., -R-Lpml, D+0.8+Lpml, 0., 0., 0., 0., 2*R+2*Lpml, 200, 200);
  Disk planeYZ("planeYZmono", -0.4, 0., 0., 1.5, 1., 0., 0., 400);
  save(uMono, planeYZ, "FanFace", "pos");
  save(uMono, planeXYMono, "uMonoXY", "pos");
  save(uMono, planeXZMono, "uMonoXZ", "pos");
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    save(+u(i), omega(i),"u_"+std::to_string(i));
    save(u(i)-uMono, omega(i),"errMono_"+std::to_string(i));
  }

  return 0;
}
