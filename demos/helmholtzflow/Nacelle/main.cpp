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
  double h_near = 0.03;
  double h_far = 0.015;
  double Lx = 3.; 
  double Ly = 2.5;
  double L_duct = -0.3; // -0.3 fan face position
  int Npml = 4;
  // Build geometry and mesh using gmsh API
  // h_near, h_far, Lx, Ly, elemOrder, pml
  Nacelle(h_near, h_far, Lx, Ly, L_duct, ElemOrder, Npml);

  int FEMorder = 3; // FEM basis order
  std::string gauss = "Gauss10";
  double pi = 3.14159265358979323846264338327950288;
  std::complex< double > im(0., 1.);

  // ***************************************************************************************
  // 1 - Compute mean flow properties, Poisson problem
  // Mean flow parameters
  double gamma0 = 1.4;
  double rho_inf = 1.23;
  double c_inf = 340;
  double v_inf = -85;
  double v_face = 74.8; // 74.8,153,187
  // Define FEM domains from CAD
  Domain omegaFlow = Domain(2,2000);
  Domain Input = Domain(1,5000);
  Domain GammaInfR = Domain(1,24000);
  Domain GammaInfL = Domain(1,22000);

  gmshfem::field::Field< std::complex<double>, Form::Form0 > phi("phi", omegaFlow | Input | GammaInfR | GammaInfL, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex<double> >  MeanFlow("poisson");
  
  // Apply Dirichlet BC
  phi.addConstraint(GammaInfL, 0.);
  // Weak formulation
  MeanFlow.galerkin(-rho_inf * grad(dof(phi)), grad(tf(phi)), omegaFlow, gauss);
  MeanFlow.galerkin(v_face, tf(phi), Input, gauss);
  // Apply Neumann BC
  MeanFlow.galerkin(v_inf, tf(phi), GammaInfR, gauss); // Apply Neumann BCl
  
  MeanFlow.pre();
  MeanFlow.assemble();
  MeanFlow.solve();
  // Compute mean flow properties
  ScalarFunction < std::complex<double> > v2, c2, c0, rho, M0x, M0y;
  v2 = xComp(grad(phi))*xComp(grad(phi)) + yComp(grad(phi))*yComp(grad(phi));
  
  // density
  rho = rho_inf * pow( (1 + (gamma0-1)/2.* (v_inf*v_inf - v2) / (c_inf*c_inf) ), 1/(gamma0-1) );
  save( rho , omegaFlow, "rho0");
  // speed of sound
  c0 = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v2) / (c_inf*c_inf) ) );
  save(c0 , omegaFlow, "c0");
  
  // Mean flow components
  M0x = xComp(grad(phi)) / c0;
  M0y = yComp(grad(phi)) / c0;
  save(M0x, omegaFlow, "Mx");
  save(M0y, omegaFlow, "My");
  save(sqrt(M0x*M0x+M0y*M0y), omegaFlow, "Mach");
  save(phi, omegaFlow, "phi");
  // ***************************************************************************************

  // ***************************************************************************************
  // 2 - DDM problem
  // a - Set up

  unsigned int nDom = 16;
  // build mesh partition
  partitionMetis(nDom);
  
  //unsigned int nDomX = 2;
  //unsigned int nDomY = 2;
  //partitionChess(nDomX,nDomY);
  //unsigned int nDom = nDomX * nDomY;

  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair<int,std::string> > tag_name;
  tag_name.push_back({5,"fanFace"});
  tag_name.push_back({24,"ExtBoundary_PmlRight"});

  // Define DDM topology
  Subdomain omega(nDom);
  Interface sigma(nDom);
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  
  std::vector< std::vector< unsigned int > > topology(nDom);
  GetTopology(topology, omega, sigma, gammaBC, tag_name);
 
  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");
  
  // b - Physical parameters
  double w = 2*pi*10; // frequency
  gmshDdm.userDefinedParameter(w, "omega");
  double Rin = 0.3586206896556000; // Inner Turbofan radius
  // Mean flow
  double Mf = -0.5;
  msg::info << "Fan face Mach number = " << Mf << msg::endl;
  double betaf = sqrt(1-Mf*Mf);
  double theta = 0.; // mean flow orientation
  double Mx = Mf*std::cos(theta);
  double My = Mf*std::sin(theta);
  //ScalarFunction< std::complex< double > > Mx = M0x;
  //ScalarFunction< std::complex< double > > My = M0y;

  // Get Input Modal function and wavenumber
  std::complex< double > kx; // propagative wavenumber
  double ky; // transverse wavenumber
  std::pair<int,int> mn(24,1);
  ScalarFunction< std::complex<double> > psi;
  getInputMode(L_duct, mn.first, mn.second, w, Mf, kx, ky, psi, Rin);
  msg::info << "propagative wavenumber kx = " << kx << ", transverse wavenumber ky = " << ky << msg::endl;

  // -------------------------------------------------------------------------
  // Parameters for Inverse Lorentz transformation
  ScalarFunction< std::complex< double > > beta = betaf;//sqrt(1-Mx*Mx-My*My); // Jacobian
  ScalarFunction< std::complex< double > > Alphax = 1 + Mx*Mx/(beta*(1+beta));
  ScalarFunction< std::complex< double > > Alphay = 1 + My*My/(beta*(1+beta));
  ScalarFunction< std::complex< double > > K = Mx*My/(beta*(1+beta));
  // Inverse Lorentz transformation tensor
  TensorFunction< std::complex< double > > Linv = tensor< std::complex <double > > (beta*Alphay, -beta*K, 0., -beta*K, beta*Alphax,0.,0.,0.,0.);

  // Mach-velocity vector
  VectorFunction< std::complex< double > > MM = vector< std::complex< double > > (Mx,My,0.);
  ScalarFunction< std::complex< double > > Mn = MM*normal< std::complex< double > >();
  ScalarFunction< std::complex< double > > Mt = MM*tangent< std::complex< double > >();

  // Cartesian PML definition
  ScalarFunction< std::complex< double > > Sigma0 = beta; // use heterogeneous parameter
  double Lxpml = Lx + Npml*h_far;
  double Lypml = Ly + Npml*h_far;
  ScalarFunction< std::complex< double > > SigmaX = heaviside(abs(x< std::complex< double > >()) - Lx ) * Sigma0/(Lxpml - abs(x< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > gammaX = 1-(im/w)*SigmaX;
  ScalarFunction< std::complex< double > > SigmaY = heaviside(abs(y< std::complex< double > >()) - Ly ) * Sigma0/(Lypml - abs(y< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > gammaY = 1-(im/w)*SigmaY;
  ScalarFunction< std::complex< double > > det_J = gammaX * gammaY;
  TensorFunction< std::complex< double > > J_PML_inv_T = tensor< std::complex <double > >(1./gammaX,0.,0.,0.,1./gammaY,0.,0.,0.,0.);
  // define Lorentz-PML coupling parameters for the weak form
  VectorFunction< std::complex< double > > J_PML_inv_T_M = J_PML_inv_T * MM;
  TensorFunction< std::complex< double > > J_PML_Linv  = J_PML_inv_T * Linv;
  // -------------------------------------------------------------------------
  
  // c - weak formulation
  
  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0], FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/3.;
  gmshDdm.userDefinedParameter(alpha, "alpha");
  ScalarFunction< std::complex< double > > Si, Sj, Sti, Stj, dS;
  if ( Transmission == "Taylor0" ) {
    Si = im*w*(exp(im*alpha/2.)-Mn); // if alpha=0, we get beta*beta*Si = i*k*(1-Mn)
    Sj = im*w*(exp(im*alpha/2.)+Mn);
    Sti = -Mn*Mt;
    Stj = +Mn*Mt;
    dS = 0.;
  }
  else if ( Transmission == "Taylor2" ) {
    Si = im*w*(cos(alpha/2.)-Mn) ;
    Sj = im*w*(cos(alpha/2.)+Mn) ;
    Sti = ( exp(-im*alpha/2.) - Mn ) * Mt ; 
    Stj = ( exp(-im*alpha/2.) + Mn ) * Mt ; 
    dS = im*(beta*beta)*exp(-im*alpha/2.) / (2.0*w);
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    // convected Helmholz weak form with PML
    formulation(i).galerkin( det_J * J_PML_Linv*grad(dof(u(i))) , J_PML_Linv*grad(tf(u(i))) , omega(i), gauss);
    formulation(i).galerkin(+ w*w/(beta*beta) * det_J * J_PML_inv_T_M * dof(u(i)) , J_PML_inv_T_M * tf(u(i)), omega(i), gauss);
    formulation(i).galerkin(+ im*w/beta* det_J * J_PML_Linv * grad(dof(u(i))), J_PML_inv_T_M * tf(u(i)), omega(i), gauss);
    formulation(i).galerkin(- im*w/beta* det_J * J_PML_inv_T_M * dof(u(i)), J_PML_Linv * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(- w*w/(beta*beta) * det_J * dof(u(i)), tf(u(i)), omega(i), gauss);
    // ABC on external boundary
    //formulation(i).galerkin(im * w * dof(u(i)), tf(u(i)), gammaExtPml(i), gauss);

    // Input mode
    //formulation(i).galerkin(formulation.physicalSource(-im * kx * (betaf*betaf) * cos< std::complex< double > >(ky * y< std::complex< double > >() ) ), tf(u(i)), gammaBC[0](i), gauss);
    formulation(i).galerkin(formulation.physicalSource(-im * kx * (betaf*betaf) * psi ), tf(u(i)), gammaBC[0](i), gauss);
    
    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).galerkin(formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Contribution from the boundary terms
        formulation(i).galerkin( (im*w*Mn) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(Mn * Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).galerkin( Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin( Sti * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(- dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).galerkin(dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).galerkin(- (Si+Sj) * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin(- (Sti+Stj) * tangent< std::complex< double > >() * grad( u(i) ) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).galerkin( 2. * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
      }
    }

  }

  // d - Solve the DDM formulation
  double tolerence = 1e-12;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);

  // ***************************************************************************************
  // 3 - Compute FEM monodomain solution
  
  Domain fanFaceMono;
  Domain omegaMono;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
    omegaMono |= omega(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  monodomain.galerkin( det_J * J_PML_Linv*grad(dof(uMono)) , J_PML_Linv*grad(tf(uMono)) , omegaMono, gauss);
  monodomain.galerkin(+ w*w/(beta*beta) * det_J * J_PML_inv_T_M * dof(uMono) , J_PML_inv_T_M * tf(uMono), omegaMono, gauss);
  monodomain.galerkin(+ im*w/beta* det_J * J_PML_Linv * grad(dof(uMono)), J_PML_inv_T_M * tf(uMono), omegaMono, gauss);
  monodomain.galerkin(- im*w/beta* det_J * J_PML_inv_T_M * dof(uMono), J_PML_Linv * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(- w*w/(beta*beta) * det_J * dof(uMono), tf(uMono), omegaMono, gauss);
  
  //monodomain.galerkin(formulation.physicalSource(-im*kx* (betaf*betaf) *  cos< std::complex< double > >(ky * y< std::complex< double > >()) ), tf(uMono), fanFaceMono, gauss);
  monodomain.galerkin(formulation.physicalSource(-im*kx* (betaf*betaf) * psi ), tf(uMono), fanFaceMono, gauss);
    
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
