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

  int FEMorder = 1;
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+2);
  double pi = 3.14159265358979323846264338327950288;
  std::complex< double > im(0., 1.);

  double h_near = 0.1;
  double h_far = 0.1;
  gmshDdm.userDefinedParameter(h_far, "h_far");
  gmshDdm.userDefinedParameter(h_near, "h_near");

  // Build geometry and mesh using gmsh API
  int ElemOrder = 1;
  double D = 3.0;
  double R = 2.5;
  bool PML = true;
  bool PMLactive = false;
  // initialize PML variables
  double Lpml=0., Lpml_a=0.;
  if (PML) {
    Lpml = 2*h_far;
  }
  if (PMLactive) {
    Lpml_a = 2*h_near;
  }

  // geometry and mesh
  double L_duct = -0.4; // duct length at fan face
  Nacelle(h_near, h_far, D, R, L_duct, ElemOrder, Lpml, Lpml_a);
  //gmsh::open("nacelle.msh");

  // initialize ddm - parents and partitions
  std::map<std::pair<int, int>, std::pair<int, int>> parents;
  std::map<std::pair<int, int>, std::vector<int>> partitions;

  std::string ddm = "Metis";
  gmshDdm.userDefinedParameter(ddm, "ddm");
  unsigned int nDom;
  int Nx, Ny, Nz;
  // Choose ddm transmission condition
  std::string Transmission = "Taylor2";
  gmshDdm.userDefinedParameter(Transmission, "TC");
  double alpha = -pi/2.;
  gmshDdm.userDefinedParameter(alpha, "alpha");

  // build mesh partition
  if (ddm == "Metis") {
    nDom = 8;
    gmshDdm.userDefinedParameter(nDom, "nDom");
    partitionMetis(nDom);
  }
  else if (ddm == "Chess") {
    Nx=3, Ny=1, Nz=1;
    gmshDdm.userDefinedParameter(Nx, "Nx");
    gmshDdm.userDefinedParameter(Ny, "Ny");
    gmshDdm.userDefinedParameter(Nz, "Nz");
    partitionChess3D(Nx, Ny, Nz, parents, partitions);
    nDom = Nx*Ny*Nz;
  }
  else {
    msg::error << "partition type does not exist ! " << msg::endl;
    exit(0);
  }
  msg::info << "Use " << ddm << " partitioning with " << nDom << " partitions ! " << msg::endl;

  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair<int,std::string> > tag_name;
  if (PML && !(PMLactive) ) {
    tag_name.push_back({14,"fanFace"});
    tag_name.push_back({11,"liner"});
  }
  if (PMLactive && PML) {
    tag_name.push_back({15,"fanFace"});
    tag_name.push_back({12,"liner"});
  }
  else {
    tag_name.push_back({10,"fanFace"});
    tag_name.push_back({7,"liner"});
    tag_name.push_back({2,"GammaExt_1"});
    tag_name.push_back({3,"GammaExt_2"});
    tag_name.push_back({4,"GammaExt_3"});
  }

  // Define DDM topology
  Interface sigma(nDom);
  std::vector<Subdomain> omegaT(3,nDom);
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::pair< gmshddm::domain::Interface, gmshddm::domain::Interface > cornerInterface(nDom,nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  GetTopology(topology, omegaT, sigma, gammaBC, tag_name, cornerInterface, parents, partitions, 3);

  Subdomain gammaExt(nDom);
  if ( (!PML) && (!PMLactive) ) {
    gammaExt = gammaBC[2] | gammaBC[3] | gammaBC[4];
  }

  Subdomain omega_phy(nDom);
  Subdomain omega_pml(nDom);
  Subdomain omega_apml(nDom);
  for (unsigned int i=0; i<nDom; i++) {
    omega_phy(i) = omegaT[0](i);
    if ( PML && (!PMLactive) ) {
      omega_pml(i) = omegaT[1](i);
    }
    if ( PML && PMLactive ) {
      omega_apml(i) = omegaT[1](i);
      omega_pml(i) = omegaT[2](i);
    }
  }

  Domain omegaPhy, omegaPml, omegaAPml;
  for (unsigned int i=0; i<nDom; i++) {
    omegaPhy |= omega_phy(i);
    if ( PML && (!PMLactive) ) {
      omegaPml |= omega_pml(i);
    }
    if ( PML && PMLactive ) {
      omegaAPml |= omega_apml(i);
      omegaPml |= omega_pml(i);
    }
  }

  Subdomain omega(nDom);
  for (unsigned int i=0; i<nDom; i++) {
    if(!omega_apml(i).isEmpty()) {
      omega(i) = omega_phy(i) | omega_apml(i);
      msg::info << "set up omega(" << i << ") containing active PML" << msg::endl;
    }
    if(!omega_pml(i).isEmpty()) {
      omega(i) = omega_phy(i) | omega_pml(i);
      msg::info << "set up omega(" << i << ") containing PML" << msg::endl;
    }
    else {
      omega(i) = omega_phy(i);
      msg::info << "set up omega(" << i << ")" << msg::endl;
    }
  }

  // generate mesh
  gmsh::model::occ::synchronize();
  // ***************************************************************************************
  // map an external cgns mean flow on the nodes of the acoustic mesh
  // - associate to the acoustic node the shortest distance flow value
  double bpf, v_face;
  ScalarFunction<double> Mx, My, Mz;
  ScalarFunction < double > c0o, rho0o, Vxo, Vyo, Vzo;
  Domain omegaFlow;
  std::string Flowcase = "Approach";
  if (Flowcase == "Sideline") {
    gmsh::open("../Sideline_3D.cgns");
    v_face = -182.71;
    bpf = 650;
  }
  else if (Flowcase == "Approach") {
    gmsh::open("../Approach_3D.cgns");
    v_face = -74.8;
    bpf = 700;
  }
  else {
    msg::error << " did not found mean flow data ! " << msg::endl;
    exit(0);
  }

  rho0o = probeScalarView< double >(0,0,3); // view, step, dim
  c0o = probeScalarView< double >(2,0,3); // view, step, dim
  Vxo = probeScalarView< double >(3,0,3); // view, step, dim
  Vyo = probeScalarView< double >(4,0,3); // view, step, dim
  Vzo = probeScalarView< double >(5,0,3); // view, step, dim
  gmsh::model::setCurrent("Nacelle");
  // mean flow domain
  if ( PML && (!PMLactive) ) {
    omegaFlow = Domain(3,4) | Domain(3,8);
  }
  else if ( PML && PMLactive ) {
    omegaFlow = Domain(3,3) | Domain(3,4) | Domain(3,5);
  }
  else {
    omegaFlow = Domain(3,1);
  }

  Field< double, Form::Form0 > rho("rho", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  rho.addConstraint(omegaFlow, rho0o);
  Field< double, Form::Form0 > c0("c0", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  c0.addConstraint(omegaFlow, c0o);
  Field< double, Form::Form0 > Vx("Vx", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  Vx.addConstraint(omegaFlow, Vxo);
  Field< double, Form::Form0 > Vy("Vy", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  Vy.addConstraint(omegaFlow, Vyo);
  Field< double, Form::Form0 > Vz("Vz", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  Vz.addConstraint(omegaFlow, Vzo);

  gmshfem::problem::Formulation< double > Interp("Interpflow");
  Interp.integral(dof(rho), tf(rho), omegaFlow, "Gauss1");
  Interp.integral(dof(c0), tf(c0), omegaFlow, "Gauss1");
  Interp.integral(dof(Vx), tf(Vx), omegaFlow, "Gauss1");
  Interp.integral(dof(Vy), tf(Vy), omegaFlow, "Gauss1");
  Interp.integral(dof(Vz), tf(Vz), omegaFlow, "Gauss1");
  Interp.pre();

  ScalarFunction<double> rho0d = rho;
  Mx = Vx/c0;
  My = Vy/c0;
  Mz = Vz/c0;
  ScalarFunction<double> Mach = sqrt(Mx*Mx+My*My+Mz*Mz);
  save(Mach, omegaFlow, "Mach", "msh");
  // ***************************************************************************************

  double gamma0 = 1.4;
  double c_inf = 340;
  double v_inf = -85;
  double M_inf = -v_inf/c_inf;
  double c0f = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ) );
  double Mf = -v_face/c0f;
  msg::info << "Fan face Mach number = " << abs(Mf) << msg::endl;
  msg::info << "Exterior Mach number = " << abs(M_inf) << msg::endl;
  // Mach field functions
  VectorFunction< double > MMd = vector< double > (Mx,My,Mz);
  ScalarFunction< double > betad = sqrt(1 - pow(norm(MMd),2) );
  ScalarFunction< double > Mnd = MMd*normal< double >();
  ScalarFunction< double > Mtd = MMd*tangent< double >();

  // complex valued functions for the acoustic formulation
  VectorFunction< std::complex<double> > MM = complex(MMd);
  ScalarFunction< std::complex<double> > rho0 = complex(rho0d);
  ScalarFunction< std::complex<double> > beta = complex(betad);
  ScalarFunction< std::complex<double> > Mn = complex(Mnd);
  ScalarFunction< std::complex<double> > Mt = complex(Mtd);

  // ***************************************************************************************
  // Physical parameters
  double frequency = 1.0*bpf; // Normalized frequency
  ScalarFunction< double > k0d = 2*pi*frequency/c0;
  double k0_inf = 2*pi*frequency/c_inf;
  double k0f = 2*pi*frequency/c0f;
  ScalarFunction< std::complex<double> > k0 = complex(k0d);
  // normalized impedance (by local value of rho0*c0) for Myers BC
  int SetLiner = 0;
  gmshDdm.userDefinedParameter(SetLiner, "SetLiner");
  double Res = 2, If = 0.020, hh = 0.02286; // resistance,inertance and liner depth
  ScalarFunction< std::complex<double> > Z = Res - im*( k0*If + 1./tan(k0*hh) ); // normalized impedance (by rho0*c0)

  float pointsByWlFar = c_inf*(1-abs(M_inf))*FEMorder / frequency / h_far;
  float pointsByWlNear = c0f*(1-abs(Mf))*FEMorder / frequency / h_near;
  if (MPI_Rank == 0) {
    msg::info << " - dof density by wavelength (far) = " << pointsByWlFar << "" << msg::endl;
    msg::info << " - dof density by wavelength (near) = " << pointsByWlNear << "" << msg::endl;
  }
  // Annular duct mode
  std::complex<double> kx;
  double krmn;
  ScalarFunction< std::complex<double> > psi, dy_psi, dz_psi;
  int m = 6; int n = 0;
  getInputMode(m, n, k0f, Mf, kx, krmn, psi, dy_psi, dz_psi, 3);
  VectorFunction< std::complex<double> > grad_psi = vector< std::complex<double> > (-im*kx*psi, dy_psi, dz_psi);
  msg::info << " - Axial wavenumber kx = " << kx << ", radial wavenumber krmn = " << krmn << " , k0inf = " << k0_inf << msg::endl;

  // Parameters for Inverse Lorentz transformation
  ScalarFunction< double > Alphax = 1 - Mx*Mx/(1+betad);
  ScalarFunction< double > Alphay = 1 - My*My/(1+betad);
  ScalarFunction< double > Alphaz = 1 - Mz*Mz/(1+betad);
  ScalarFunction< double > Kxy = -Mx*My/(1+betad);
  ScalarFunction< double > Kyz = -My*Mz/(1+betad);
  ScalarFunction< double > Kxz = -Mx*Mz/(1+betad);
  // Inverse Lorentz transformation tensor
  TensorFunction<double> Linv = tensor<double> (Alphax, Kxy, Kxz, Kxy, Alphay, Kyz, Kxz, Kyz, Alphaz);

  // PML (Bermudez) - Cylindrical coordinates (x,r,theta) <-> (x,y,z)
  double Sigma0 = sqrt(1-M_inf*M_inf);
  // r, theta = (y,z)
  ScalarFunction<double> ryz = sqrt( y<double>()*y<double>() + z<double>()*z<double>() );
  ScalarFunction<double> cosT = y<double>() / ryz;
  ScalarFunction<double> sinT = z<double>() / ryz;
  ScalarFunction<double> dampingProfileR = heaviside(ryz - R) * Sigma0 / ( (Lpml+R) - ryz );
  ScalarFunction<double> dampingProfileInt = - heaviside(ryz - R) * Sigma0 *ln( ( (Lpml+R) - ryz) / Lpml);
  ScalarFunction< std::complex< double > > gammaR = 1. - im * complex(dampingProfileR) / k0_inf;
  ScalarFunction< std::complex< double > > gammaR_hat = 1. - im * (1/complex(ryz)) * complex(dampingProfileInt) / k0_inf;
  // x
  double L_ductpml = L_duct - Lpml;

  ScalarFunction<double> SigmaX = heaviside(x<double>() - D) * Sigma0 / ( (Lpml+D) - abs(x<double>()) );
    + heaviside(-x<double>() + L_duct ) * Sigma0 / ( L_ductpml - abs(x<double>()) );

  ScalarFunction< std::complex< double > > gammaX = 1-im * complex(SigmaX) / k0_inf;
  ScalarFunction< std::complex< double > > detJpml = gammaR_hat * gammaR * gammaX;
  TensorFunction< std::complex< double > > J_PML_inv_T = tensor< std::complex <double > >(1./gammaX,0.,0.,
                                                        0., complex(cosT)/gammaR, complex(sinT)/gammaR,
                                                        0., -complex(sinT)/gammaR_hat, complex(cosT)/gammaR_hat );
  // define Lorentz-PML coupling parameters for the weak form
  VectorFunction< std::complex< double > > J_PML_inv_T_M = J_PML_inv_T * MM;
  TensorFunction< std::complex< double > > J_PML_Linv  = J_PML_inv_T * complex(Linv);

  // Active PML x
  double L_ductpmlA = L_duct - Lpml_a;
  double Sigma0f = sqrt(1-Mf*Mf);
  ScalarFunction<double> SigmaXA = heaviside(-x<double>() + L_duct ) * Sigma0f / ( L_ductpmlA - abs(x<double>()) );
  ScalarFunction< std::complex< double > > gammaXA = 1. - im * complex(SigmaXA) / k0f;
  TensorFunction< std::complex< double > > J_PML_inv_TA = tensor< std::complex <double > >(1./gammaXA,0.,0.,
                                                        0., 1., 0.,
                                                        0., 0., 1.);
  VectorFunction< std::complex< double > > J_PML_inv_T_MA = J_PML_inv_TA * MM;
  TensorFunction< std::complex< double > > J_PML_LinvA  = J_PML_inv_TA * complex(Linv);

  if (PML) {
    msg::info << " - L_ductpml (-x) = " << L_ductpml << " , Rpml (r) = " << (Lpml+R) << " , Dpml (x) = " << (Lpml+D) << msg::endl;
  }
  if (PMLactive) {
    msg::info << " - L_ductpml active (-x) = " << L_ductpmlA << msg::endl;
  }

  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  std::vector< FieldInterface< std::complex< double > > * > fieldBucket;
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega_pml | omega_phy | omega_apml | sigma | gammaBC[0] | gammaBC[1] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  ScalarFunction< std::complex< double > > Si=0., Sj=0., Sti=0., Stj=0., dS=0.;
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

  TensorFunction< double > TFlow = rho0d * tensor< double > (1-Mx*Mx, -Mx*My, -Mx*Mz, -Mx*My, 1-My*My, -My*Mz, -Mx*Mz, -My*Mz, 1-Mz*Mz);
  VectorFunction< double > Mvec = k0d*rho0d*MMd;
  for(unsigned int i = 0; i < nDom; ++i) {
    if (PML) {
      // convected Helmholz weak form with PML
      formulation(i).integral(rho0 *  detJpml * J_PML_Linv*grad(dof(u(i))) , J_PML_Linv*grad(tf(u(i))) , omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(u(i)) , J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(u(i))), J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(u(i)), J_PML_Linv * grad(tf(u(i))), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(-rho0 * k0*k0/(beta*beta) * detJpml * dof(u(i)), tf(u(i)), omega_pml(i), gauss);
    }
    // convected Helmholz weak form
    formulation(i).integral( complex(TFlow) * grad(dof(u(i))), grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(-im * dof(u(i)), complex(Mvec) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(+im * complex(Mvec) * grad(dof(u(i))), tf(u(i)), omega_phy(i), gauss);
    formulation(i).integral(-rho0 * k0 * k0 * dof(u(i)), tf(u(i)), omega_phy(i), gauss);

    if (PMLactive) {
      formulation(i).integral(rho0 * gammaXA * J_PML_LinvA*grad(dof(u(i))) , J_PML_LinvA*grad(tf(u(i))) , omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+rho0 * k0*k0/(beta*beta) * gammaXA * J_PML_inv_T_MA * dof(u(i)) , J_PML_inv_T_MA * tf(u(i)), omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+rho0 * im*k0/beta* gammaXA * J_PML_LinvA * grad(dof(u(i))), J_PML_inv_T_MA * tf(u(i)), omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(-rho0 * im*k0/beta* gammaXA * J_PML_inv_T_MA * dof(u(i)), J_PML_LinvA * grad(tf(u(i))), omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(-rho0 * k0*k0/(beta*beta) * gammaXA * dof(u(i)), tf(u(i)), omega_apml(i), gauss);
      // Active PML - incident field
      formulation(i).integral(formulation.physicalSource( -rho0 * gammaXA * J_PML_LinvA * vector< std::complex< double > >(-im*kx*psi, dy_psi, dz_psi) ), J_PML_LinvA*grad(tf(u(i))) , omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(formulation.physicalSource( -rho0 * k0*k0/(beta*beta) * gammaXA * J_PML_inv_T_MA * psi ), J_PML_inv_T_MA * tf(u(i)), omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(formulation.physicalSource( -rho0 * im*k0/beta* gammaXA * J_PML_LinvA * vector< std::complex< double > >(-im*kx*psi, dy_psi, dz_psi) ), J_PML_inv_T_MA * tf(u(i)), omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(formulation.physicalSource( +rho0 * im*k0/beta* gammaXA * J_PML_inv_T_MA * psi ), J_PML_LinvA * grad(tf(u(i))), omega_apml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(formulation.physicalSource( +rho0 * k0*k0/(beta*beta) * gammaXA * psi ), tf(u(i)), omega_apml(i), gauss);
      // Flux term
      formulation(i).integral(formulation.physicalSource(-rho0 * im * kx * (beta*beta) * psi ), tf(u(i)), gammaBC[0](i), gauss);
      formulation(i).integral(formulation.physicalSource(-rho0 * im * k0 * Mn * psi ), tf(u(i)), gammaBC[0](i), gauss);
    }
    else {
      formulation(i).integral( rho0 * Mn * Mt * tangent< std::complex< double > >() * grad(dof(u(i))), tf(u(i)), gammaBC[0](i), gauss);
      formulation(i).integral( rho0* im * k0 * Mn * dof(u(i)), tf(u(i)), gammaBC[0](i), gauss);
      formulation(i).integral(formulation.physicalSource(rho0 * im * kx * (Mn*Mn-1) * psi ), tf(u(i)), gammaBC[0](i), gauss);
    }

    if(!PML) {
      // Sommerfeld ABC on external boundary
      formulation(i).integral(rho0 * im * k0 * dof(u(i)), tf(u(i)), gammaExt(i), gauss);
    }

    if (SetLiner) {
      // Myer's BC on Liner
      formulation(i).integral( im*rho0*k0 / Z * dof(u(i)), tf(u(i)), gammaBC[1](i), gauss);
      formulation(i).integral( -rho0 / Z * dof(u(i)), Mt * tangent< std::complex< double > >() * grad(tf(u(i))), gammaBC[1](i), gauss);
      formulation(i).integral( +rho0 / Z * Mt * tangent< std::complex< double > >() * grad(dof(u(i))), tf(u(i)), gammaBC[1](i), gauss);
      formulation(i).integral( im*rho0 / (Z*k0) * Mt * tangent< std::complex< double > >() * grad(dof(u(i))),  Mt * tangent< std::complex< double > >() * grad(tf(u(i))), gammaBC[1](i), gauss);
    }

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).integral(formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Contribution from the boundary terms
        formulation(i).integral(rho0 * (im*k0*Mn) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(rho0 * Mn * Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).integral(rho0 * Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(rho0 * Sti * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        formulation(i).integral(-rho0 * dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }
    // Interface terms
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).integral(dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral(formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).integral(-rho0 * (Si+Sj) * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral(-rho0 * (Sti+Stj) * tangent< std::complex< double > >() * grad( u(i) ) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral( 2. *rho0 * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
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
        formulation(i).integral( rho0 * im * k0 * exp2 * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- rho0 * (im*Mn*k0) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- rho0 * Mn*Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), tf(u(i)), sigma(i,j), gauss);
        // interface unknowns
        formulation(i,j).integral(-2. * rho0 * (im * k0 * exp2) * u(i), tf(g(i,j)), sigma(i,j), gauss);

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
          formulation(i).integral(rho0 * im * k0 * exp2 * coef * c[l] * dof(*phi[l]), tf(u(i)), sigma(i,j), gauss);
          formulation(i).integral(rho0 * im * k0 * exp2 * coef * c[l] * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
          // coupling of the auxiliary equations
          formulation(i).integral(- rho0 * (beta*beta) * grad(dof(*phi[l])), grad(tf(*phi[l])), sigma(i,j), gauss);
          formulation(i).integral(- 2. * rho0 * im * k0 * Mt * tangent< std::complex< double > >() * grad(dof(*phi[l])), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral( rho0 * (k0*k0) * (exp1 * c[l] + 1.) * dof(*phi[l]), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral( rho0 * (k0*k0) * exp1 * (c[l] + 1.) * dof(u(i)), tf(*phi[l]), sigma(i,j), gauss);
        }
        // interfaces unknowns
        for(int l = 0; l < padeOrder; ++l) {
          formulation(i,j).integral(- 2. * rho0 * (im * k0 * exp2) * coef * c[l] * (*phi[l]), tf(g(i,j)), sigma(i,j), gauss);
          formulation(i,j).integral(- 2. * rho0 * (im * k0 * exp2) * coef * c[l] * u(i), tf(g(i,j)), sigma(i,j), gauss);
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
  for(unsigned int i = 0; i < nDom; ++i) {
    save(u(i), omega(i),"u_"+std::to_string(i),"msh");
    save(u(i), gammaBC[1](i),"uLined_"+std::to_string(i), "msh");
  }
  // ***************************************************************************************
  // monodomain solution
  Domain fanFaceMono, GammaExtMono, omegaMono, linerMono;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
    linerMono |= gammaBC[1](i);
    omegaMono |= omega(i);
    GammaExtMono |= gammaExt(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaPml | omegaPhy | omegaAPml | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  if (PML) {
    monodomain.integral(rho0 * detJpml * J_PML_Linv*grad(dof(uMono)) , J_PML_Linv*grad(tf(uMono)) , omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(uMono) , J_PML_inv_T_M * tf(uMono), omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(uMono)), J_PML_inv_T_M * tf(uMono), omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(uMono), J_PML_Linv * grad(tf(uMono)), omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0 * k0*k0/(beta*beta) * detJpml * dof(uMono), tf(uMono), omegaPml, gauss);
  }
  // convected Helmholz weak form
  monodomain.integral( complex(TFlow) * grad(dof(uMono)), grad(tf(uMono)), omegaPhy, gauss);
  monodomain.integral(-im * dof(uMono), complex(Mvec) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.integral(+im * complex(Mvec) * grad(dof(uMono)), tf(uMono), omegaPhy, gauss);
  monodomain.integral(-rho0 * k0 * k0 * dof(uMono), tf(uMono), omegaPhy, gauss);

  if (!PML) {
    // Sommerfeld ABC on external boundary
    monodomain.integral(rho0 * im * k0 * dof(uMono), tf(uMono), GammaExtMono, gauss);
  }

  // Myer's BC on Liner
  if (SetLiner) {
    monodomain.integral( im*rho0*k0 / Z * dof(uMono), tf(uMono), linerMono, gauss);
    monodomain.integral( -rho0 / Z * dof(uMono), Mt * tangent< std::complex< double > >() * grad(tf(uMono)), linerMono, gauss);
    monodomain.integral( +rho0 / Z * Mt * tangent< std::complex< double > >() * grad(dof(uMono)), tf(uMono), linerMono, gauss);
    monodomain.integral( im*rho0 / (Z*k0) * Mt * tangent< std::complex< double > >() * grad(dof(uMono)),  Mt * tangent< std::complex< double > >() * grad(tf(uMono)), linerMono, gauss);
  }

  if (PMLactive) {
    monodomain.integral(rho0 * gammaXA * J_PML_LinvA*grad(dof(uMono)) , J_PML_LinvA*grad(tf(uMono)) , omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0 * k0*k0/(beta*beta) * gammaXA * J_PML_inv_T_MA * dof(uMono) , J_PML_inv_T_MA * tf(uMono), omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0 * im*k0/beta* gammaXA * J_PML_LinvA * grad(dof(uMono)), J_PML_inv_T_MA * tf(uMono), omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0 * im*k0/beta* gammaXA * J_PML_inv_T_MA * dof(uMono), J_PML_LinvA * grad(tf(uMono)), omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0 * k0*k0/(beta*beta) * gammaXA * dof(uMono), tf(uMono), omegaAPml, gauss);
    // Active PML - incident field
    monodomain.integral(-rho0 * gammaXA * J_PML_LinvA * vector< std::complex< double > >(-im*kx*psi, dy_psi, dz_psi), J_PML_LinvA*grad(tf(uMono)) , omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0 * k0*k0/(beta*beta) * gammaXA * J_PML_inv_T_MA * psi , J_PML_inv_T_MA * tf(uMono), omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(-rho0 * im*k0/beta* gammaXA * J_PML_LinvA * vector< std::complex< double > >(-im*kx*psi, dy_psi, dz_psi), J_PML_inv_T_MA * tf(uMono), omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0 * im*k0/beta* gammaXA * J_PML_inv_T_MA * psi , J_PML_LinvA * grad(tf(uMono)), omegaAPml, gauss, term::ProductType::Scalar);
    monodomain.integral(+rho0 * k0*k0/(beta*beta) * gammaXA * psi , tf(uMono), omegaAPml, gauss);
    // Flux term
    monodomain.integral(-rho0* (beta*beta) * im*kx*psi, tf(uMono), fanFaceMono, gauss);
    monodomain.integral(-rho0 * im * k0 * Mn * psi, tf(uMono), fanFaceMono, gauss);
  }
  else {
    // Mode BC fan face
    monodomain.integral( rho0 * Mn * Mt * tangent< std::complex< double > >() * grad(dof(uMono)), tf(uMono), fanFaceMono, gauss);
    monodomain.integral( rho0* im * k0 * Mn * dof(uMono), tf(uMono), fanFaceMono, gauss);
    monodomain.integral(formulation.physicalSource(rho0 * im * kx * (Mn*Mn-1) * psi ), tf(uMono), fanFaceMono, gauss);
  }
  monodomain.pre();
  monodomain.assemble();
  msg::info << "Memory usage " << monodomain.getEstimatedFactorizationMemoryUsage() << msg::endl;
  monodomain.solve();

  // Post-pro
  // Monodomain L2 error
  double num = 0., den = 0.;
  double local_err;
  double L2_err=0;
  for(unsigned int i = 0; i < nDom; ++i) {
    //if ( i % MPI_Size == MPI_Rank) {
      std::complex< double > denLocal = integrate(pow(abs( uMono ), 2), omega(i), gauss);
      std::complex< double > numLocal = integrate(pow(abs(uMono - u(i)), 2), omega(i), gauss);
      num += numLocal.real();
      den += denLocal.real();
      local_err = sqrt(num / den);
      L2_err+= local_err;
    //}
  }

  //double L2_err;
  //MPI_Reduce(&local_err, &L2_err, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  gmshfem::msg::info << "ddm-monodomain L2 error = " << local_err << " on rank " << MPI_Rank << msg::endl;
  //if ( MPI_Rank == 0 ) {
    msg::info << "Global ddm-monodomain L2 error = " << L2_err << msg::endl;
  //}

  save(uMono, omegaMono, "uMono", "msh");
  Plane planeXYMono("planeXYmono", -0.4-Lpml, -R-Lpml, 0., D+0.4+2*Lpml, 0., 0., 0., 2*R+2*Lpml, 0., 200, 200);
  Plane planeXZMono("planeXZmono", -0.4-Lpml, 0., -R-Lpml, D+0.4+2*Lpml, 0., 0., 0., 0., 2*R+2*Lpml, 200, 200);
  Disk planeYZ("planeYZmono", -0.4, 0., 0., 1.5, 1., 0., 0., 200);
  save(uMono, planeYZ, "FanFace", "pos");
  save(uMono, planeXYMono, "uMonoXY", "pos");
  save(uMono, planeXZMono, "uMonoXZ", "pos");

  return 0;
}
