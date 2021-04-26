#include <iostream>
#include <fstream>
#include "gmsh.h"
#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshfem/Message.h>
#include "myFunctions.h"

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
  gmshddm::common::GmshDdm gmshDdm(argc, argv);

  int ElemOrder = 2;
  double h_near = 0.2;
  double h_far = 0.3;
  double D = 3.;
  double R = 3.;
  double Lpml = h_far;

  // Build geometry and mesh using gmsh API
  Nacelle(h_near, h_far, D, R, ElemOrder, Lpml);

  // build mesh partition
  unsigned int nDom = 6;
  partitionMetis(nDom);
  
  int FEMorder = 3;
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
  double frequency = 2; // Hz
  double w = 2*pi*frequency;
  std::complex< double > im(0., 1.);
  float pointsByWl = 2*pi*FEMorder / w / h_far;
  msg::info << " - Approximate number of points by wavelength = " << pointsByWl << "" << msg::endl;

  std::pair<int,int> mn(2,0);
  double Rin = 0.3586206896556000; // Inner Turbofan radius
  double L_duct = 0.4; // duct length at fan face 
  ScalarFunction< std::complex<double> > psi;
  std::complex< double > kx; // propagative wavenumber
  double ky;
  getInputMode(-L_duct, mn.first, mn.second, w, 0, kx, ky, psi, Rin);
  // msg::info << "propagative wavenumber kx = " << kx << ", transverse wavenumber ky = " << ky << msg::endl;
  msg::info << "plane wave input " << msg::endl;
  
  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);
  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);
  
  // Choose transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/3.;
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
  ScalarFunction< std::complex< double > > SigmaX = heaviside(x< std::complex< double > >() - D) * Sigma0 / ( (Lpml+D) - abs(x< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > gammaX = 1-(im/w)*SigmaX;
  ScalarFunction< std::complex< double > > detJpml = cStretch * cR * gammaX;
  TensorFunction< std::complex< double > > Dpml = tensor< std::complex <double > >(cR*cStretch/gammaX,0.,0.,
                                                        0.,gammaX*(cStretch / cR * cosT * cosT + cR / cStretch * sinT * sinT),
                                                        gammaX*(cStretch / cR  - cR / cStretch) * cosT * sinT,
                                                        0.,
                                                        gammaX*(cStretch / cR  - cR / cStretch) * cosT * sinT,
                                                        gammaX*(cStretch / cR * sinT * sinT + cR / cStretch * cosT * cosT) );
  
  for(unsigned int i = 0; i < nDom; ++i) {
    // Volume weak form
    // Pml
    //formulation(i).galerkin( Dpml * grad(dof( u(i) )), grad(tf( u(i) )), omega(i), gauss);
    //formulation(i).galerkin(- w * w * detJpml * dof( u(i) ), tf( u(i) ), omega(i), gauss);
    
    formulation(i).galerkin( grad(dof( u(i) )), grad(tf( u(i) )), omega(i), gauss);
    formulation(i).galerkin(- w * w * dof( u(i) ), tf( u(i) ), omega(i), gauss);
    formulation(i).galerkin(formulation.physicalSource(-im*w), tf(u(i)), gammaBC[0](i), gauss);
    //formulation(i).galerkin(formulation.physicalSource(-im*kx*psi), tf(u(i)), gammaBC[0](i), gauss);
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
  double tolerence = 1e-8;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);
  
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
  //monodomain.galerkin( Dpml * grad(dof(uMono)), grad(tf(uMono)), omegaMono, gauss);
  //monodomain.galerkin(- w * w * detJpml * dof(uMono), tf(uMono), omegaMono, gauss);
  // Sommerfeld BC
  monodomain.galerkin( im * w * dof(uMono), tf(uMono), GammaExtMono, gauss);
  //monodomain.galerkin( -im*kx*psi, tf(uMono), fanFaceMono, gauss);
  monodomain.galerkin(-im*w, tf(uMono), fanFaceMono, gauss);
  
  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();

  // ***************************************************************************************
  // Post-pro
  save(+uMono, omegaMono, "uMono");
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    save(+u(i), omega(i),"u_"+std::to_string(i));
    save(u(i)-uMono, omega(i),"errMono_"+std::to_string(i));
  }

  // Monodomain L2 error
  double num = 0., den = 0.;
  for(unsigned int i = 0; i < nDom; ++i) {
    std::complex< double > denLocal = integrate(pow(abs( uMono ), 2), omega(i), gauss);
    std::complex< double > numLocal = integrate(pow(abs(uMono - u(i)), 2), omega(i), gauss);
    num += numLocal.real();
    den += denLocal.real();
  }
  gmshfem::msg::info << "ddm-monodomain L2 error = " << std::sqrt(num/den) << gmshfem::msg::endl;
  
  return 0;
}
