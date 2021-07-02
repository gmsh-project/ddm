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
  int ElemOrder = 1;
  double D = 3;//4
  double R = 2.5;//3
  Nacelle(h_near, h_far, D, R, ElemOrder, 0.);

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
  double v_face = 74.8;// 74.8,153,187,182.71: approach, cutback, sideline, sideline3D
  double Mf = -0.25;
  double rho0f = rho_inf * pow( (1 + (gamma0-1)/2.* (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ), 1/(gamma0-1) );
  double c0f = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ) );

  msg::info << "Fan face Mach number = " << Mf << msg::endl;
  msg::info << "Fan face density = " << rho0f << ", fan face speed of sound = " << c0f << msg::endl;
  // Define FEM domains from CAD
  Domain omegaFlow = Domain(3,1);
  Domain Input = Domain(2,2);
  Domain GammaLeft = Domain(2,6);
  Domain GammaInf = Domain(2,4);

  // Option 1 - solve Poisson problem for the velocity potential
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
  save(phi, omegaFlow, "phi");
  exit(1);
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

  std::vector< std::vector< unsigned int > > topology(nDom);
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

  GetTopology(topology, omega, sigma, gammaBC, tag_name, {}, {}, 3);
  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");

  Subdomain gammaExt(nDom);
  gammaExt = gammaBC[2] | gammaBC[3] | gammaBC[4];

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
  double z_duct = 0; // duct length at fan face
  int m = 6; int n = 0;
  getInputMode(z_duct, m, n, 2*pi*frequency/c0f, Mf, kz, krmn, psi, 3);
  msg::info << " - Axial wavenumber kz = " << kz << ", radial wavenumber krmn = " << krmn << msg::endl;

  gmsh::model::setCurrent("Nacelle");
  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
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
    // convected Helmholz weak form
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, -Mx*Mz) * grad(dof(u(i))), vector< std::complex< double > >(1., 0., 0.) * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(-Mx*My, 1-My*My, -My*Mz) * grad(dof(u(i))), vector< std::complex< double > >(0., 1., 0.) * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(-Mx*Mz, -My*Mz, 1-Mz*Mz) * grad(dof(u(i))), vector< std::complex< double > >(0., 0., 1.) * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(rho0 * dof(u(i)), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, -im*k0*Mz) * grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(rho0 * vector< std::complex< double > >(im*k0*Mx, im*k0*My, im*k0*Mz) * grad(dof(u(i))), tf(u(i)), omega(i), gauss);
    formulation(i).galerkin(-rho0 * k0 * k0 * dof(u(i)), tf(u(i)), omega(i), gauss);

    // Sommerfeld ABC on external boundary
    formulation(i).galerkin(rho0 * im * k0 * dof(u(i)), tf(u(i)), gammaExt(i), gauss);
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
  Domain GammaExtMono;
  Domain omegaMono;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
    GammaExtMono |= gammaExt(i);
    omegaMono |= omega(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  // convected Helmholz weak form
  monodomain.galerkin(rho0 * vector< std::complex< double > >(1-Mx*Mx, -Mx*My, -Mx*Mz) * grad(dof(uMono)), vector< std::complex< double > >(1., 0., 0.) * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(-Mx*My, 1-My*My, -My*Mz) * grad(dof(uMono)), vector< std::complex< double > >(0., 1., 0.) * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(-Mx*Mz, -My*Mz, 1-Mz*Mz) * grad(dof(uMono)), vector< std::complex< double > >(0., 0., 1.) * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(rho0 * dof(uMono), vector< std::complex< double > >(-im*k0*Mx,-im*k0*My, -im*k0*Mz) * grad(tf(uMono)), omegaMono, gauss);
  monodomain.galerkin(rho0 * vector< std::complex< double > >(im*k0*Mx, im*k0*My, im*k0*Mz) * grad(dof(uMono)), tf(uMono), omegaMono, gauss);
  monodomain.galerkin(-rho0 * k0 * k0 * dof(uMono), tf(uMono), omegaMono, gauss);
  // Sommerfeld ABC on external boundary
  monodomain.galerkin(rho0 * im * k0 * dof(uMono), tf(uMono), GammaExtMono, gauss);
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
