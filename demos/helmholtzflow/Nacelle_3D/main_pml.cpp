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

  double h_near = 0.15;
  double h_far = 0.15;
  gmshDdm.userDefinedParameter(h_far, "h_far");
  gmshDdm.userDefinedParameter(h_near, "h_near");

  // Build geometry and mesh using gmsh API
  int ElemOrder = 2;
  double D = 3;
  double R = 2.5;
  double Lpml = 2*h_far;
  Nacelle(h_near, h_far, D, R, ElemOrder, Lpml);

  int FEMorder = 2;
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+4);
  double pi = 3.14159265358979323846264338327950288;
  // ***************************************************************************************
  // compute mean flow - Poisson problem
  // Mean flow parameters
  ScalarFunction < std::complex<double> > v, c0, rho0, Mx, My, Mz;
  double gamma0 = 1.4;
  double rho_inf = 1.2;
  double c_inf = 340;
  double v_inf = -85;
  double v_face = 182.71;//74.8; // 74.8,153,187,182.71: approach, cutback, sideline, sideline3D
  double Mf = -0.55;
  double rho0f = rho_inf * pow( (1 + (gamma0-1)/2.* (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ), 1/(gamma0-1) );
  double c0f = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ) );
  double c0f2 = abs(v_face/Mf);
  msg::info << "Fan face Mach number = " << Mf << msg::endl;
  msg::info << "Fan face density = " << rho0f << ", fan face speed of sound = " << c0f << ", test 2 = " << c0f2 << msg::endl;
  // Define FEM domains from CAD
  Domain omegaFlow = Domain(3,4) | Domain(3,8);
  Domain Input = Domain(2,1);
  Domain GammaLeft = Domain(2,5);
  Domain GammaInf = Domain(2,7);

  // solve Poisson problem for the velocity potential
  gmshfem::field::Field< std::complex<double>, Form::Form0 > phi("phi", omegaFlow | Input | GammaLeft | GammaInf, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex<double> >  MeanFlow("poisson");
  phi.addConstraint(GammaLeft, 0.); // Dirichlet BC
  // Weak formulation
  MeanFlow.galerkin(-rho_inf * grad(dof(phi)), grad(tf(phi)), omegaFlow , gauss);
  MeanFlow.galerkin(+rho_inf * v_face, tf(phi), Input, gauss); // Neumann BC fan face
  MeanFlow.galerkin(+rho_inf * v_inf, tf(phi), GammaInf, gauss); // Neumann BC
  MeanFlow.pre();
  MeanFlow.assemble();
  MeanFlow.solve();
  save(phi, omegaFlow, "phi_approach_h01");
  v = norm(grad(phi),2);
  // speed of sound
  c0 = real( sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v*v) / (c_inf*c_inf) ) ) );
  Mx = xComp(grad(phi)) / c0;
  My = yComp(grad(phi)) / c0;
  Mz = zComp(grad(phi)) / c0;

  // density
  rho0 = real( rho_inf * pow( (1 + (gamma0-1)/2.* (v_inf*v_inf - v*v) / (c_inf*c_inf) ), 1/(gamma0-1) ) );
  save( rho0 , omegaFlow, "rho0");
  VectorFunction< std::complex< double > > MM = vector< std::complex< double > > (Mx,My,Mz);
  ScalarFunction< std::complex< double > > beta = sqrt(1 - pow(norm(MM),2) );
  ScalarFunction< std::complex< double > > Mn = MM*normal< std::complex< double > >();
  ScalarFunction< std::complex< double > > Mt = MM*tangent< std::complex< double > >();
  save(norm(MM,2), omegaFlow, "Mach");
  // ***************************************************************************************

  // build mesh partition
  unsigned int nDom = 4;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  partitionMetis(nDom);

  Subdomain omega_phy(nDom);
  Subdomain omega_pml(nDom);
  Interface sigma_phy(nDom);
  Interface sigma_pml(nDom);

  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair< int, std::string > > tag_name;
  tag_name.push_back({15,"fanFace"});
  tag_name.push_back({12,"liner"});
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::vector< std::vector< unsigned int > > topologyS(nDom);
  GetTopologyPml(topologyS, omega_phy, omega_pml, sigma_phy, sigma_pml, gammaBC, tag_name, {}, {}, 3);

  Domain omegaPml;
  Domain omegaPhy;
  for (unsigned int i=0; i<nDom; i++) {
    omegaPml |= omega_pml(i);
    omegaPhy |= omega_phy(i);
  }

  Subdomain omega(nDom);
  Interface sigma(nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  for (unsigned int i=0; i<nDom; i++) {
    if(!omega_pml(i).isEmpty()) {
      omega(i) = omega_phy(i) | omega_pml(i);
      gmshfem::msg::info << "set up omega(" << i << ") containing PML" << gmshfem::msg::endl;
    }
    else {
      omega(i) = omega_phy(i);
      gmshfem::msg::info << "set up omega(" << i << ")" << gmshfem::msg::endl;
    }
    for (unsigned int j=0; j<nDom; j++) {
      if( !sigma_phy(i,j).isEmpty() ) {
        if( !sigma_pml(i,j).isEmpty() ) {
          sigma(i,j) = sigma_phy(i,j) | sigma_pml(i,j);
          gmshfem::msg::info << "set up sigma(" << i << "," << j <<") containing PML" << gmshfem::msg::endl;
        }
        else {
          sigma(i,j) = sigma_phy(i,j);
          gmshfem::msg::info << "set up sigma(" << i << "," << j <<")" << gmshfem::msg::endl;
        }
        topology[i].push_back(j);
        topology[j].push_back(i);
      }
    }
  }

  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");

  // Physical parameters
  double frequency = 0.5*1300; // Normalized frequency, 1BPF
  ScalarFunction< std::complex< double > > k0 = 2*pi*frequency/c0;
  std::complex< double > im(0., 1.);
  float pointsByWlFar = c0f*(1-abs(Mf))*FEMorder / frequency / h_far;
  float pointsByWlNear = c0f*(1-abs(Mf))*FEMorder / frequency / h_near;
  msg::info << " - Approximate number of points by wavelength (far) = " << pointsByWlFar << "" << msg::endl;
  msg::info << " - Approximate number of points by wavelength (near) = " << pointsByWlNear << "" << msg::endl;

  // Annular duct mode
  std::complex<double> kz;
  double krmn;
  ScalarFunction< std::complex<double> > psi;
  double L_duct = -0.4; // duct length at fan face
  double z_duct = 0;
  int m = 6; int n = 0;
  getInputMode(z_duct, m, n, 2*pi*frequency/c0f, Mf, kz, krmn, psi, 3);
  msg::info << " - Axial wavenumber kz = " << kz << ", radial wavenumber krmn = " << krmn << msg::endl;

  // Parameters for Inverse Lorentz transformation
  ScalarFunction< std::complex< double > > Alphax = 1 - Mx*Mx/(1+beta);
  ScalarFunction< std::complex< double > > Alphay = 1 - My*My/(1+beta);
  ScalarFunction< std::complex< double > > Alphaz = 1 - Mz*Mz/(1+beta);
  ScalarFunction< std::complex< double > > Kxy = -Mx*My/(1+beta);
  ScalarFunction< std::complex< double > > Kyz = -My*Mz/(1+beta);
  ScalarFunction< std::complex< double > > Kxz = -Mx*Mz/(1+beta);
  // Inverse Lorentz transformation tensor
  TensorFunction< std::complex< double > > Linv = tensor< std::complex <double > > (Alphax, Kxy, Kxz, Kxy, Alphay, Kyz, Kxz, Kyz, Alphaz);

  // PML (Bermudez) - Cylindrical coordinates
  double Sigma0 = 1;
  // r, theta = (y,z)
  ScalarFunction< std::complex< double > > ryz = sqrt( y< std::complex< double > >()*y< std::complex< double > >() + z< std::complex< double > >()*z< std::complex< double > >() );
  ScalarFunction< std::complex< double > > cosT = y< std::complex< double > >() / ryz;
  ScalarFunction< std::complex< double > > sinT = z< std::complex< double > >() / ryz;
  ScalarFunction< std::complex< double > > dampingProfileR = heaviside(ryz - R) * Sigma0 / ( (Lpml+R) - ryz );
  ScalarFunction< std::complex< double > > dampingProfileInt = - heaviside(ryz - R) * Sigma0 *ln( ( (Lpml+R) - ryz) / Lpml);
  ScalarFunction< std::complex< double > > cR = 1. - im * dampingProfileR / k0;
  ScalarFunction< std::complex< double > > cStretch = 1. - im * (1. / ryz) * dampingProfileInt / k0;
  // X
  double L_ductpml = L_duct - Lpml;
  ScalarFunction< std::complex< double > > SigmaX = heaviside(x< std::complex< double > >() - D) * Sigma0 / ( (Lpml+D) - abs(x< std::complex< double > >()) );
    + heaviside(-x< std::complex< double > >() + L_duct ) * Sigma0/(abs(L_ductpml) - abs(x< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > gammaX = 1-(im/k0)*SigmaX;
  ScalarFunction< std::complex< double > > detJpml = cStretch * cR * gammaX;
  TensorFunction< std::complex< double > > J_PML_inv_T = tensor< std::complex <double > >(1./gammaX,0.,0.,
                                                        0., cosT/cR, sinT/cR,
                                                        0., -sinT/cStretch, cosT/cStretch );
  // define Lorentz-PML coupling parameters for the weak form
  VectorFunction< std::complex< double > > J_PML_inv_T_M = J_PML_inv_T * MM;
  TensorFunction< std::complex< double > > J_PML_Linv  = J_PML_inv_T * Linv;

  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0], FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/2.;
  gmshDdm.userDefinedParameter(alpha, "alpha");
  ScalarFunction< std::complex< double > > Si, Sj, Sti, Stj, dS;
  if ( Transmission == "Taylor0" ) {
    msg::info << " - Use Sommerfeld transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*k0*(exp(im*alpha/2.)-Mn); // if alpha=0, we get beta*beta*Si = i*k*(1-Mn)
    Sj = im*k0*(exp(im*alpha/2.)+Mn);
    Sti = -Mn*Mt;
    Stj = +Mn*Mt;
    dS = 0.;
  }
  else if ( Transmission == "Taylor2" ) {
    msg::info << " - Use second order transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*k0*(cos(alpha/2.)-Mn) ;
    Sj = im*k0*(cos(alpha/2.)+Mn) ;
    Sti = ( exp(-im*alpha/2.) - Mn ) * Mt ;
    Stj = ( exp(-im*alpha/2.) + Mn ) * Mt ;
    dS = im*(beta*beta)*exp(-im*alpha/2.) / (2.0*k0);
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    // convected Helmholz weak form with PML
    formulation(i).galerkin(rho0 *  detJpml * J_PML_Linv*grad(dof(u(i))) , J_PML_Linv*grad(tf(u(i))) , omega_pml(i), gauss);
    formulation(i).galerkin(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(u(i)) , J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss);
    formulation(i).galerkin(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(u(i))), J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss);
    formulation(i).galerkin(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(u(i)), J_PML_Linv * grad(tf(u(i))), omega_pml(i), gauss);
    formulation(i).galerkin(-rho0 * k0*k0/(beta*beta) * detJpml * dof(u(i)), tf(u(i)), omega_pml(i), gauss);
    // convected Helmholz weak form
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, -Mx*Mz) * grad(dof(u(i))), vector< std::complex< double > >(1., 0., 0.) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(-Mx*My, 1-My*My, -My*Mz) * grad(dof(u(i))), vector< std::complex< double > >(0., 1., 0.) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(-Mx*Mz, -My*Mz, 1-Mz*Mz) * grad(dof(u(i))), vector< std::complex< double > >(0., 0., 1.) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).galerkin(rho0 * dof(u(i)), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, -im*k0*Mz) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(im*k0*Mx, im*k0*My, im*k0*Mz) * grad(dof(u(i))), tf(u(i)), omega_phy(i), gauss);
    formulation(i).galerkin(-rho0 * k0 * k0 * dof(u(i)), tf(u(i)), omega_phy(i), gauss);

    // Mode BC at the fan face
    formulation(i).galerkin(formulation.physicalSource(-rho0 * im * kz * (beta*beta) * psi ), tf(u(i)), gammaBC[0](i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).galerkin(formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Contribution from the boundary terms
        formulation(i).galerkin(rho0 * (im*k0*Mn) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(rho0 * Mn * Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).galerkin(rho0 * Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(rho0 * Sti * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(-rho0 * dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }
    // Interface terms
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).galerkin(dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).galerkin(-rho0 * (Si+Sj) * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin(-rho0 * (Sti+Stj) * tangent< std::complex< double > >() * grad( u(i) ) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin( 2. *rho0 * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
      }
    }
  }

  // Solve DDM
  double tolerence = 1e-6;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);

  // save solutions
  for(unsigned int i = 0; i < nDom; ++i) {
    save(u(i), omega(i),"u_"+std::to_string(i));
  }
  // ***************************************************************************************
  // monodomain solution
  Domain fanFaceMono;
  Domain omegaMono = omegaPhy | omegaPml;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  monodomain.galerkin(rho0 * detJpml * J_PML_Linv*grad(dof(uMono)) , J_PML_Linv*grad(tf(uMono)) , omegaPml, gauss);
  monodomain.galerkin(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(uMono) , J_PML_inv_T_M * tf(uMono), omegaPml, gauss);
  monodomain.galerkin(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(uMono)), J_PML_inv_T_M * tf(uMono), omegaPml, gauss);
  monodomain.galerkin(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(uMono), J_PML_Linv * grad(tf(uMono)), omegaPml, gauss);
  monodomain.galerkin(-rho0 * k0*k0/(beta*beta) * detJpml * dof(uMono), tf(uMono), omegaPml, gauss);
  // convected Helmholz weak form
  monodomain.galerkin(rho0 * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, -Mx*Mz) * grad(dof(uMono)), vector< std::complex< double > >(1., 0., 0.) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(-Mx*My, 1-My*My, -My*Mz) * grad(dof(uMono)), vector< std::complex< double > >(0., 1., 0.) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(-Mx*Mz, -My*Mz, 1-Mz*Mz) * grad(dof(uMono)), vector< std::complex< double > >(0., 0., 1.) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.galerkin(rho0 * dof(uMono), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, -im*k0*Mz) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(im*k0*Mx, im*k0*My, im*k0*Mz) * grad(dof(uMono)), tf(uMono), omegaPhy, gauss);
  monodomain.galerkin(-rho0 * k0 * k0 * dof(uMono), tf(uMono), omegaPhy, gauss);
  // Mode BC at the fan face
  monodomain.galerkin(-rho0 * im * kz * (beta*beta) * psi, tf(uMono), fanFaceMono, gauss);

  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();

  // ***************************************************************************************
  // Post-pro - small issue petsc seg fault
  save(uMono, omegaMono, "uMono");
  Plane planeXYMono("planeXYmono", -0.4-Lpml, -R-Lpml, 0., D+0.4+Lpml, 0., 0., 0., 2*R+Lpml, 0., 200, 200);
  Plane planeXZMono("planeXZmono", -0.4-Lpml, 0., -R-Lpml, D+0.4+Lpml, 0., 0., 0., 0., 2*R+Lpml, 200, 200);
  Disk planeYZ("planeYZmono", -0.4-Lpml, 0., 0., 1.5, 1., 0., 0., 400);
  save(uMono, planeYZ, "FanFace", "pos");
  save(uMono, planeXYMono, "uMonoXY", "pos");
  save(uMono, planeXZMono, "uMonoXZ", "pos");
  // Monodomain L2 error
  double num = 0., den = 0.;
  double local_err;
  for(unsigned int i = 0; i < nDom; ++i) {
    std::complex< double > denLocal = integrate(pow(abs( uMono ), 2), omega(i), gauss);
    std::complex< double > numLocal = integrate(pow(abs(uMono - u(i)), 2), omega(i), gauss);
    num += numLocal.real();
    den += denLocal.real();
    local_err = sqrt(num / den);
  }
  gmshfem::msg::info << "ddm-monodomain L2 error = " << local_err << msg::endl;

  return 0;
}
