#include <iostream>
#include <fstream>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshfem/Message.h>
#include "gmsh.h"
#include <gmshfem/AnalyticalFunction.h>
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
  GmshDdm gmshDdm(argc, argv);
  
  int ElemOrder = 2; // mesh order
  double h_near = 0.01;
  double h_far = 0.025;
  double Lx = 3.; 
  double Ly = 2.5;
  const double L_duct = -0.3; // fan face position
  // Build geometry and mesh using gmsh API
  // h_near, h_far, Lx, Ly, elemOrder, pml
  Nacelle(h_near, h_far, Lx, Ly, L_duct, ElemOrder, 0);

  int FEMorder = 2; // FEM basis order
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+1);
  double pi = 3.14159265358979323846264338327950288;
  std::complex< double > im(0., 1.);

  // ***************************************************************************************
  // 1 - Compute mean flow properties, Poisson problem
  // Mean flow parameters
  double gamma0 = 1.4;
  double rho_inf = 1.23;
  double c_inf = 340;
  double v_inf = -85;
  double v_face;
  std::string flow = "sideline";
  gmshDdm.userDefinedParameter(flow, "flow");
  if (flow == "approach") {
    v_face = 74.8;
    gmshfem::msg::info << " - approach case " << gmshfem::msg::endl;
  }
  else if (flow == "cutback") {
    v_face = 153;
    gmshfem::msg::info << " - cutback case " << gmshfem::msg::endl;
  }
  else if (flow == "sideline") {
    v_face = 187;
    gmshfem::msg::info << " - sideline case " << gmshfem::msg::endl;
  }
  else {
    gmshfem::msg::error << "- undefined mean flow !" << gmshfem::msg::endl;
    exit(0);
  }

  // Define FEM domains from CAD
  Domain Omega = Domain(2,1000);
  Domain Input = Domain(1,5000);
  Domain GammaInfR = Domain(1,18000);
  Domain GammaInfL = Domain(1,20000);

  gmshfem::field::Field< std::complex<double>, Form::Form0 > phi("phi", Omega | Input | GammaInfR | GammaInfL, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex<double> >  MeanFlow("poisson");
  
  // Apply Dirichlet BC
  phi.addConstraint(GammaInfL, 0.);
  // Weak formulation
  MeanFlow.galerkin(-rho_inf * grad(dof(phi)), grad(tf(phi)), Omega, gauss);
  MeanFlow.galerkin(v_face, tf(phi), Input, gauss);
  // Apply Neumann BC
  MeanFlow.galerkin(v_inf, tf(phi), GammaInfR, gauss); // Apply Neumann BCl
  
  MeanFlow.pre();
  MeanFlow.assemble();
  MeanFlow.solve();
  // Compute mean flow properties
  ScalarFunction < std::complex<double> > v2, c2, c0, rho0, M0x, M0y;
  v2 = xComp(grad(phi))*xComp(grad(phi)) + yComp(grad(phi))*yComp(grad(phi));

  // density
  rho0 = rho_inf * pow( (1 + (gamma0-1)/2.* (v_inf*v_inf - v2) / (c_inf*c_inf) ), 1/(gamma0-1) );
  save( rho0 , Omega, "rho0");
  // speed of sound
  c0 = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v2) / (c_inf*c_inf) ) );
  save(c0 , Omega, "c0");
  
  // Mean flow components
  M0x = xComp(grad(phi)) / c0;
  M0y = yComp(grad(phi)) / c0;
  save(M0x, Omega, "Mx");
  save(M0y, Omega, "My");
  save(sqrt(M0x*M0x+M0y*M0y), Omega, "Mach");
  save(phi, Omega, "phi");
  // ***************************************************************************************

  // ***************************************************************************************
  // 2 - DDM problem
  // a - Set up

  unsigned int nDom = 6;
  // build mesh partition
  partitionMetis(nDom);
  
  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair<int,std::string> > tag_name;
  tag_name.push_back({5,"fanFace"}); // ({int gmshTag, string boundaryName})
  tag_name.push_back({18,"ExtBoundary_Right"});
  tag_name.push_back({19,"ExtBoundary_Top"});
  tag_name.push_back({20,"ExtBoundary_Left"});

  // Define DDM topology
  Subdomain omega(nDom);
  Interface sigma(nDom);
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  GetTopology(topology, omega, sigma, gammaBC, tag_name);
  
  Subdomain gammaExt = gammaBC[1] | gammaBC[2] | gammaBC[3];

  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");
  
  // b - Physical parameters
  double w = 2*pi*1300*1; // frequency - Hz 
  gmshDdm.userDefinedParameter(w, "omega");
  ScalarFunction< std::complex< double > > k0 = w/c0;
  // Mean flow
  double Mf = -v_face/c_inf; // fan face Mach number
  msg::info << "Fan face Mach number = " << abs(Mf) << msg::endl;
  double betaf = sqrt(1-Mf*Mf);
  ScalarFunction< std::complex< double > > Mx = M0x; // Mf
  ScalarFunction< std::complex< double > > My = M0y; // 0

  // Get Input Modal function and wavenumber
  std::complex< double > kx; // propagative wavenumber
  double ky; // transverse wavenumber
  std::pair<int,int> mn(24,0);
  ScalarFunction< std::complex<double> > psi;
  getInputMode(L_duct, mn.first, mn.second, w/c_inf, Mf, kx, ky, psi);
  msg::info << "propagative wavenumber kx = " << kx << ", transverse wavenumber ky = " << ky << msg::endl;
  
  float pointsByWl = ( 2*pi*FEMorder*c_inf*( 1 - abs(Mf) ) ) / (h_far*w);
  msg::info << " - FEM basis order = " << FEMorder << "" << msg::endl;
  msg::info << " - Approx. dofs by wavelength = " << pointsByWl << msg::endl;
  
  ScalarFunction< std::complex< double > > beta = sqrt(1-Mx*Mx-My*My); // Jacobian
  // Mach-velocity vector
  VectorFunction< std::complex< double > > MM = vector< std::complex< double > > (Mx,My,0.);
  ScalarFunction< std::complex< double > > Mn = MM*normal< std::complex< double > >();
  ScalarFunction< std::complex< double > > Mt = MM*tangent< std::complex< double > >();
  // -------------------------------------------------------------------------
  
  // c - weak formulation
  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  // g is field that has to be exchanged between subdomains
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/3.;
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
    // convected Helmholz weak form
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, 0.) * grad(dof(u(i))), vector< std::complex< double > >(1., 0., 0.) * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(-Mx*My, 1-My*My, 0.) * grad(dof(u(i))), vector< std::complex< double > >(0., 1., 0.) * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(rho0 * dof(u(i)), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, 0.) * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(im*k0*Mx, im*k0*My, 0.) * grad(dof(u(i))), tf(u(i)), omega(i), gauss);
    formulation(i).galerkin(-rho0 * k0 * k0 * dof(u(i)), tf(u(i)), omega(i), gauss);
    
    // Sommerfeld ABC on external boundary
    formulation(i).galerkin(rho0 * im * k0 * dof(u(i)), tf(u(i)), gammaExt(i), gauss);

    // Input mode
    // formulation(i).galerkin(formulation.physicalSource(-im * kx * (betaf*betaf) * cos< std::complex< double > >(ky * y< std::complex< double > >() ) ), tf(u(i)), gammaBC[0](i), gauss);
    //formulation(i).galerkin(formulation.physicalSource( cos< std::complex< double > >(ky * y< std::complex< double > >()) ), tf(u(i)), gammaBC[0](i), gauss);
    formulation(i).galerkin(formulation.physicalSource(-rho0 * im * kx * (betaf*betaf) * psi ), tf(u(i)), gammaBC[0](i), gauss);
    
    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).galerkin( formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Contribution from the boundary terms
        formulation(i).galerkin(rho0 * (im*k0*Mn) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(rho0 * Mn * Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).galerkin(rho0 * Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(rho0 * Sti * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(-rho0 * dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).galerkin( dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin( formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).galerkin(-rho0 * (Si+Sj) * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin(-rho0 * (Sti+Stj) * tangent< std::complex< double > >() * grad( u(i) ) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin( 2. *rho0 * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
      }
    }

  }

  // d - Solve the DDM formulation
  double tolerence = 1e-10;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    save(+u(i), omega(i),"u_"+std::to_string(i));
  }
  
  
  // ***************************************************************************************
  // 3 - Compute FEM monodomain solution
  Domain omegaMono;
  Domain fanFace;
  Domain GammaExt;
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    omegaMono |= omega(i);
    fanFace |= gammaBC[0](i);
    GammaExt |= gammaExt(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | fanFace | GammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  monodomain.galerkin(rho0 * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, 0.) * grad(dof(uMono)), vector< std::complex< double > >(1., 0., 0.) * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(-Mx*My, 1-My*My, 0.) * grad(dof(uMono)), vector< std::complex< double > >(0., 1., 0.) * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(rho0 * dof(uMono), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, 0.) * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(im*k0*Mx, im*k0*My, 0.) * grad(dof(uMono)), tf(uMono), omegaMono, gauss);
  monodomain.galerkin(-rho0 * k0 * k0 * dof(uMono), tf(uMono), omegaMono, gauss);
  
  // Sommerfeld ABC on external boundary
  monodomain.galerkin(rho0 * im * k0 * dof(uMono), tf(uMono), GammaExt, gauss);
  
  // source
  monodomain.galerkin( -rho0 * im*kx* (betaf*betaf) * psi, tf(uMono), fanFace, gauss);
    
  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();

  // ***************************************************************************************
  // 4 - Post-pro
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
