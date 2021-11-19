#include <iostream>
#include <fstream>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshfem/Message.h>
#include "gmsh.h"
#include <gmshfem/AnalyticalFunction.h>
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

  int ElemOrder = 4; // mesh order
  double h_near = 0.03;
  double h_far = 0.04;
  double Lx = 3.;
  double Ly = 2.5;
  double L_duct = -0.4; // fan face position
  bool PML = true;
  int Npml;
  if (PML) {
    Npml = 2;
  }
  else {
    Npml = 0;
  }
  // Build geometry and mesh using gmsh API
  Nacelle2D(h_near, h_far, Lx, Ly, L_duct, ElemOrder, Npml);
  int FEMorder = 4; // FEM basis order
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+1);
  double pi = 3.14159265358979323846264338327950288;
  std::complex< double > im(0., 1.);

  // DDM
  std::string ddm = "Chess";
  gmshDdm.userDefinedParameter(ddm, "ddm");
  unsigned int nDom;
  int Nx=3, Ny=3;
  // initialize parents and partitions
  std::map<std::pair<int, int>, std::pair<int, int>> parents;
  std::map<std::pair<int, int>, std::vector<int>> partitions;
  // build mesh partition
  if (ddm == "Metis") {
    nDom = 9;
    gmshDdm.userDefinedParameter(nDom, "nDom");
    partitionMetis(nDom);
  }
  else if (ddm == "Chess") {
    gmshDdm.userDefinedParameter(Nx, "Nx");
    gmshDdm.userDefinedParameter(Ny, "Ny");
    partitionChess(Nx, Ny, parents, partitions);
    nDom = Nx*Ny;
  }
  msg::info << "Use " << ddm << " partitioning with " << nDom << " partitions ! " << msg::endl;

  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair<int,std::string> > tag_name;
  tag_name.push_back({5,"fanFace"}); // ({int gmshTag, string boundaryName})
  tag_name.push_back({17,"symAxis"});
  tag_name.push_back({2,"liner"});
  tag_name.push_back({18,"ExtBoundary_Right"});
  tag_name.push_back({19,"ExtBoundary_Top"});
  tag_name.push_back({20,"ExtBoundary_Left"});

  // Define DDM topology
  Interface sigma(nDom);
  std::vector<Subdomain> omegaT(2,nDom);
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::pair< gmshddm::domain::Interface, gmshddm::domain::Interface > cornerInterface(nDom,nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  GetTopology(topology, omegaT, sigma, gammaBC, tag_name, cornerInterface, parents, partitions);

  Subdomain gammaExt(nDom);
  gammaExt = gammaBC[3] | gammaBC[4] | gammaBC[5];

  Subdomain omega_phy(nDom);
  Subdomain omega_pml(nDom);
  for (unsigned int i=0; i<nDom; i++) {
    omega_phy(i) = omegaT[0](i);
    if (PML) {
      omega_pml(i) = omegaT[1](i);
    }
  }
  Domain omegaPml;
  Domain omegaPhy;
  for (unsigned int i=0; i<nDom; i++) {
    omegaPhy |= omega_phy(i);
    if (PML) {
      omegaPml |= omega_pml(i);
    }
  }

  Subdomain omega(nDom);
  for (unsigned int i=0; i<nDom; i++) {
    if(!omega_pml(i).isEmpty()) {
      omega(i) = omega_phy(i) | omega_pml(i);
      msg::info << "set up omega(" << i << ") containing PML" << msg::endl;
    }
    else {
      omega(i) = omega_phy(i);
      msg::info << "set up omega(" << i << ")" << msg::endl;
    }
  }

  gmsh::model::occ::synchronize();
  gmsh::model::mesh::generate(2);
  gmsh::model::mesh::setOrder(ElemOrder);
  gmsh::write("nacelle_post.msh");

  bool saveFlow = 0;
  // Compute mean flow properties, Poisson problem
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
  Domain omegaFlow = Domain(2,1000);
  Domain Input = Domain(1,5000);
  Domain GammaInfL, GammaInfR;
  if (PML) {
    GammaInfR = Domain(1,24000);
    GammaInfL = Domain(1,22000);
  }
  else {
    GammaInfR = Domain(1,18000);
    GammaInfL = Domain(1,20000);
  }
  ScalarFunction < std::complex<double> > v, c0, rho0, M0x, M0y;
  gmshfem::field::Field< std::complex<double>, Form::Form0 > phi("phi", omegaFlow | Input | GammaInfR | GammaInfL, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);

  // solve Poisson problem
  gmshfem::problem::Formulation< std::complex<double> >  MeanFlow("poisson");
  // Apply Dirichlet BC
  phi.addConstraint(GammaInfL, 0.);
  // Weak formulation
  MeanFlow.integral(-y<std::complex<double>>() * rho_inf * grad(dof(phi)), grad(tf(phi)), omegaFlow , gauss);
  MeanFlow.integral(y<std::complex<double>>() * rho_inf * v_face, tf(phi), Input, gauss); // Neumann BC fan face
  MeanFlow.integral(y<std::complex<double>>() * rho_inf * v_inf, tf(phi), GammaInfR, gauss); // Neumann BC

  MeanFlow.pre();
  MeanFlow.assemble();
  MeanFlow.solve();
  // Compute mean flow properties
  v = norm(grad(phi),2);
  // speed of sound
  c0 = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v*v) / (c_inf*c_inf) ) );
  // Mach vector
  M0x = xComp(grad(phi)) / c0;
  M0y = yComp(grad(phi)) / c0;
  // density
  rho0 = rho_inf * pow( (1 + (gamma0-1)/2.* (v_inf*v_inf - v*v) / (c_inf*c_inf) ), 1/(gamma0-1) );

  if (saveFlow) {
    save(rho0, omegaFlow, "rho0");
    save(c0, omegaFlow, "c0");
    save(M0x, omegaFlow, "Mx");
    save(M0y, omegaFlow, "My");
  }

  // DDM problem
  // Physical parameters
  double w = 2*pi*1300*1; // frequency - Hz
  gmshDdm.userDefinedParameter(w, "omega");
  ScalarFunction< std::complex< double > > k0 = w/c0;
  // Mean flow
  double cf = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ) );
  msg::info << "speed of sound fan face = " << cf << msg::endl;
  double Mf = v_face/cf; // fan face Mach number
  msg::info << "Fan face Mach number = " << Mf << msg::endl;
  //double betaf = sqrt(1-Mf*Mf);
  ScalarFunction< std::complex< double > > Mx = M0x; // Mf
  ScalarFunction< std::complex< double > > My = M0y; // 0
  // normalized impedance (by rho0*c0) for Myers BC
  int SetLiner = 0;
  double Res = 2, If = 0.020, hh = 0.02286; // resistance,inertance and liner depth
  ScalarFunction< std::complex<double> > Z = Res - im*( k0*If + 1./tan(k0*hh) ); // normalized impedance (by rho0*c0)

  // Get Input Modal function and wavenumber
  std::complex< double > kx; // propagative wavenumber
  double ky; // transverse wavenumber
  int m = 24;
  int n = 0;
  ScalarFunction< std::complex<double> > psi, dy_psi, dz_psi;
  getInputMode(m, n, w/cf, Mf, kx, ky, psi, dy_psi, dz_psi, 2);
  msg::info << "propagative wavenumber kx = " << kx << ", transverse wavenumber ky = " << ky << msg::endl;

  float pointsByWl = ( 2*pi*FEMorder*c_inf*( 1 - abs(Mf) ) ) / (h_far*w);
  msg::info << " - FEM basis order = " << FEMorder << "" << msg::endl;
  msg::info << " - Approx. dofs by wavelength at fan Face = " << pointsByWl << msg::endl;

  // -------------------------------------------------------------------------
  // Parameters for Inverse Lorentz transformation
  ScalarFunction< std::complex< double > > beta = sqrt(1-Mx*Mx-My*My); // Jacobian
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
  double L_ductpml = L_duct - Npml*h_far;
  double Lypml = Ly + Npml*h_far;
  ScalarFunction< std::complex< double > > SigmaX = heaviside(x< std::complex< double > >() - Lx ) * Sigma0/(Lxpml - abs(x< std::complex< double > >()) )
   + heaviside(-x< std::complex< double > >() + L_duct ) * Sigma0/(abs(L_ductpml) - abs(x< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > SigmaY = heaviside(abs(y< std::complex< double > >()) - Ly ) * Sigma0/(Lypml - abs(y< std::complex< double > >()) );

  ScalarFunction< std::complex< double > > gammaX = 1-(c0*im/w)*SigmaX;
  ScalarFunction< std::complex< double > > gammaY = 1-(c0*im/w)*SigmaY;
  ScalarFunction< std::complex< double > > det_J = gammaX * gammaY;

  TensorFunction< std::complex< double > > J_PML_inv_T = tensor< std::complex <double > >(1./gammaX,0.,0.,0.,1./gammaY,0.,0.,0.,0.);
  // define Lorentz-PML coupling parameters for the weak form
  VectorFunction< std::complex< double > > J_PML_inv_T_M = J_PML_inv_T * MM;
  TensorFunction< std::complex< double > > J_PML_Linv  = J_PML_inv_T * Linv;
  // -------------------------------------------------------------------------

  // weak formulation
  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  std::vector< FieldInterface< std::complex< double > > * > fieldBucket;
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega_pml | omega_phy | sigma | gammaBC[0] | gammaBC[1] | gammaBC[2] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  // g is field that has to be exchanged between subdomains
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Pade";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/2.;
  gmshDdm.userDefinedParameter(alpha, "alpha");
  ScalarFunction< std::complex< double > > Si=0., Sj=0., Sti=0., Stj=0., dS=0.;
  if ( Transmission == "Taylor0" ) {
    msg::info << " - Use Sommerfeld transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*k0*(exp(im*alpha/2.)-Mn); // if alpha=0, we get beta*beta*Si = i*k*(1-Mn)
    Sj = im*k0*(exp(im*alpha/2.)+Mn);
    Sti = -Mn*Mt;
    Stj = +Mn*Mt;
  }
  else if ( Transmission == "Taylor2" ) {
    msg::info << " - Use second order transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*k0*(cos(alpha/2.)-Mn) + im*(beta*beta)*exp(-im*alpha/2.)/(2.0*k0) * (-m*m)/(y< std::complex< double > >()*y< std::complex< double > >());
    Sj = im*k0*(cos(alpha/2.)+Mn) + im*(beta*beta)*exp(-im*alpha/2.)/(2.0*k0) * (-m*m)/(y< std::complex< double > >()*y< std::complex< double > >());
    Sti = ( exp(-im*alpha/2.) - Mn ) * Mt ;
    Stj = ( exp(-im*alpha/2.) + Mn ) * Mt ;
    dS = im*(beta*beta)*exp(-im*alpha/2.) / (2.0*k0);
  }

  ScalarFunction< std::complex< double > > rho0S = rho0*y< std::complex< double > >();
  for(unsigned int i = 0; i < nDom; ++i) {
    if (m!=0) {
      u(i).addConstraint(gammaBC[1](i), 0.);
    }
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    if(PML) {
      // stable pml formulation
      formulation(i).integral(rho0S * det_J * J_PML_Linv*grad(dof(u(i))) , J_PML_Linv*grad(tf(u(i))) , omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+ rho0S * k0*k0/(beta*beta) * det_J * J_PML_inv_T_M * dof(u(i)) , J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+ rho0S * im*k0/beta * det_J * J_PML_Linv * grad(dof(u(i))), J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(- rho0S * im*k0/beta * det_J * J_PML_inv_T_M * dof(u(i)), J_PML_Linv * grad(tf(u(i))), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(- rho0S * k0*k0/(beta*beta) * det_J * dof(u(i)), tf(u(i)), omega_pml(i), gauss);
      formulation(i).integral(+ rho0S *(m*m) / ( y< std::complex< double > >()*y< std::complex< double > >() ) * det_J * dof(u(i)), tf(u(i)), omega_pml(i), gauss);
    }
    // convected Helmholz weak form
    formulation(i).integral(rho0S * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, 0.) * grad(dof(u(i))), vector< std::complex< double > >(1., 0., 0.) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(rho0S * vector< std::complex< double > >(-Mx*My, 1-My*My, 0.) * grad(dof(u(i))), vector< std::complex< double > >(0., 1., 0.) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(rho0S * dof(u(i)), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, 0.) * grad(tf(u(i))), omega_phy(i), gauss, term::ProductType::Scalar);
    formulation(i).integral(rho0S * vector< std::complex< double > >(im*k0*Mx, im*k0*My, 0.) * grad(dof(u(i))), tf(u(i)), omega_phy(i), gauss);
    formulation(i).integral(-rho0S * k0 * k0 * dof(u(i)), tf(u(i)), omega_phy(i), gauss);
    formulation(i).integral(+ rho0S *(m*m) / ( y< std::complex< double > >()*y< std::complex< double > >() ) * dof(u(i)), tf(u(i)), omega_phy(i), gauss);

    // Input mode
    formulation(i).integral(formulation.physicalSource(rho0S * im * kx * (Mn*Mn-1) * psi ), tf(u(i)), gammaBC[0](i), gauss);
    formulation(i).integral(rho0S* im * k0 * Mn * dof(u(i)), tf(u(i)), gammaBC[0](i), gauss);

    if (!PML) {
      // Sommerfeld ABC on external boundary
      formulation(i).integral(rho0S * im * k0 * dof(u(i)), tf(u(i)), gammaExt(i), gauss);
    }

    if (SetLiner) {
      // Myer's BC on Liner
      formulation(i).integral( im*rho0S*k0 / Z * dof(u(i)), tf(u(i)), gammaBC[2](i), gauss);
      formulation(i).integral( -rho0S / Z * dof(u(i)), Mt * tangent< std::complex< double > >() * grad(tf(u(i))), gammaBC[2](i), gauss);
      formulation(i).integral( +rho0S / Z * Mt * tangent< std::complex< double > >() * grad(dof(u(i))), tf(u(i)), gammaBC[2](i), gauss);
      formulation(i).integral( im*rho0S / (Z*k0) * Mt * tangent< std::complex< double > >() * grad(dof(u(i))),  Mt * tangent< std::complex< double > >() * grad(tf(u(i))), gammaBC[2](i), gauss);
    }

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).integral( formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Contribution from the boundary terms
        formulation(i).integral(rho0S * (im*k0*Mn) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(rho0S * Mn * Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).integral(rho0S * Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(rho0S * Sti * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        formulation(i).integral(-rho0S * dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).integral( dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral( formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).integral(-rho0S * (Si+Sj) * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral(-rho0S * (Sti+Stj) * tangent< std::complex< double > >() * grad( u(i) ) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral( 2. *rho0S * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
      }
    }

    if ( Transmission == "Pade" ) {
      int padeOrder = 4;
      gmshDdm.userDefinedParameter(padeOrder, "padeOrder");
      msg::info << " - Use Pade transmission condition of order " << padeOrder << " with rotation angle = " << alpha << "" << msg::endl;
      const double Np = 2. * padeOrder + 1.;
      const std::complex< double > exp1 = std::complex<double>(std::cos(alpha),std::sin(alpha));
      const std::complex< double > exp2 = std::complex<double>(std::cos(alpha/2.),std::sin(alpha/2.));
      const std::complex< double > coef = 2./Np;

      for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
        const unsigned int j = topology[i][jj];
        formulation(i).integral( rho0S * im * k0 * exp2 * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- rho0S * (im*Mn*k0) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- rho0S * Mn*Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), tf(u(i)), sigma(i,j), gauss);
        // interface unknowns
        formulation(i,j).integral(-2.* rho0S * (im * k0 * exp2) * u(i), tf(g(i,j)), sigma(i,j), gauss);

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
          formulation(i).integral(rho0S * im * k0 * exp2 * coef * c[l] * dof(*phi[l]), tf(u(i)), sigma(i,j), gauss);
          formulation(i).integral(rho0S * im * k0 * exp2 * coef * c[l] * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
          // coupling of the auxiliary equations
          formulation(i).integral(- rho0S * (beta*beta) * grad(dof(*phi[l])), grad(tf(*phi[l])), sigma(i,j), gauss);
          formulation(i).integral(- rho0S * (beta*beta) * (m*m)/(y< std::complex< double > >()*y< std::complex< double > >()) * dof(*phi[l]), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral(- 2. * rho0S * im * k0 * Mt * tangent< std::complex< double > >() * grad(dof(*phi[l])), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral( rho0S * (k0*k0) * (exp1 * c[l] + 1.) * dof(*phi[l]), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral( rho0S * (k0*k0) * exp1 * (c[l] + 1.) * dof(u(i)), tf(*phi[l]), sigma(i,j), gauss);
        }
        // interfaces unknowns
        for(int l = 0; l < padeOrder; ++l) {
          formulation(i,j).integral(- 2. * rho0S * (im * k0 * exp2) * coef * c[l] * (*phi[l]), tf(g(i,j)), sigma(i,j), gauss);
          formulation(i,j).integral(- 2. * rho0S * (im * k0 * exp2) * coef * c[l] * u(i), tf(g(i,j)), sigma(i,j), gauss);
        }
        // Corner treatment
        int Corner = 1;
        gmshDdm.userDefinedParameter(Corner, "Corner");
        if (Corner) {
          msg::info << "cross-point treatment" << msg::endl;
          if(!cornerInterface.first(i, j).isEmpty()) { // si le point existe
            msg::info << "1st corner" << ", ij: "<< i << j << msg::endl;
            for(int l = 0; l < padeOrder; ++l) {
              formulation(i).integral( -rho0S * im * k0 * dof(*phi[l]), tf(*phi[l]), cornerInterface.first(i, j), gauss); // TC
            }
          }
          if(!cornerInterface.second(i, j).isEmpty()) { // si le point existe
            msg::info << "2nd corner" << ", ij: "<< i << j << msg::endl;
            for(int l = 0; l < padeOrder; ++l) {
              formulation(i).integral( -rho0S * im * k0 * dof(*phi[l]), tf(*phi[l]), cornerInterface.second(i, j), gauss); // TC
            }
          }
        } // end corner treatment
      } // end loop topology j
    } // end condition padé
  }

  // Solve the DDM formulation
  double tolerence = 1e-8;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    save(+u(i), omega(i),"u_"+std::to_string(i));
  }


  // ***************************************************************************************
  // 3 - Compute FEM monodomain solution
  Domain omegaMono;
  Domain fanFaceMono, linerMono, symAxisMono, GammaExtMono;
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    omegaMono |= omega(i);
    fanFaceMono |= gammaBC[0](i);
    symAxisMono |= gammaBC[1](i);
    linerMono |= gammaBC[2](i);
    GammaExtMono |= gammaExt(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaPhy | omegaPml | Input | symAxisMono | linerMono | GammaExtMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");
  if (m!=0) {
    uMono.addConstraint(symAxisMono, 0.);
  }

  if (PML) {
    monodomain.integral(rho0S * det_J * J_PML_Linv*grad(dof(uMono)) , J_PML_Linv*grad(tf(uMono)) , omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0S * k0*k0/(beta*beta) * det_J * J_PML_inv_T_M * dof(uMono) , J_PML_inv_T_M * tf(uMono), omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0S * im*k0/beta* det_J * J_PML_Linv * grad(dof(uMono)), J_PML_inv_T_M * tf(uMono), omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0S * im*k0/beta* det_J * J_PML_inv_T_M * dof(uMono), J_PML_Linv * grad(tf(uMono)), omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0S * k0*k0/(beta*beta) * det_J * dof(uMono), tf(uMono), omegaPml, gauss);
    monodomain.integral(+ rho0S *(m*m) / ( y< std::complex< double > >()*y< std::complex< double > >() ) * det_J * dof(uMono), tf(uMono), omegaPml, gauss);
  }

  monodomain.integral(rho0S * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, 0.) * grad(dof(uMono)), vector< std::complex< double > >(1., 0., 0.) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.integral(rho0S * vector< std::complex< double > >(-Mx*My, 1-My*My, 0.) * grad(dof(uMono)), vector< std::complex< double > >(0., 1., 0.) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.integral(rho0S * dof(uMono), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, 0.) * grad(tf(uMono)), omegaPhy, gauss, term::ProductType::Scalar);
  monodomain.integral(rho0S * vector< std::complex< double > >(im*k0*Mx, im*k0*My, 0.) * grad(dof(uMono)), tf(uMono), omegaPhy, gauss);
  monodomain.integral(-rho0S * k0 * k0 * dof(uMono), tf(uMono), omegaPhy, gauss);
  monodomain.integral(+rho0S *(m*m) / ( y< std::complex< double > >()*y< std::complex< double > >() ) * dof(uMono), tf(uMono), omegaPhy, gauss);

  // source
  monodomain.integral(rho0S * im * kx * (Mn*Mn-1) * psi, tf(uMono), fanFaceMono, gauss);
  monodomain.integral(rho0S * im * k0 * Mn * dof(uMono), tf(uMono), fanFaceMono, gauss);

  if(!PML) {
    // Sommerfeld ABC on external boundary
    monodomain.integral(rho0S * im * k0 * dof(uMono), tf(uMono), GammaExtMono, gauss);
  }

  // Myer's BC on Liner
  if (SetLiner) {
    monodomain.integral( im*rho0S*k0 / Z * dof(uMono), tf(uMono), linerMono, gauss);
    monodomain.integral( -rho0S / Z * dof(uMono), Mt * tangent< std::complex< double > >() * grad(tf(uMono)), linerMono, gauss);
    monodomain.integral( +rho0S / Z * Mt * tangent< std::complex< double > >() * grad(dof(uMono)), tf(uMono), linerMono, gauss);
    monodomain.integral( im*rho0S / (Z*k0) * Mt * tangent< std::complex< double > >() * grad(dof(uMono)),  Mt * tangent< std::complex< double > >() * grad(tf(uMono)), linerMono, gauss);
    //msg::info << " - Applying Myer's boundary condition on Liner with impedance Re(Z)=" << std::real(Z) <<", Im(Z)=" << std::imag(Z) << msg::endl;
  }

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
