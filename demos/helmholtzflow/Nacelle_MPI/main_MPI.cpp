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

void GetCylindricalPMLFlow(double, double, double, double, double, double, VectorFunction< double >, TensorFunction< std::complex< double > > &, VectorFunction< std::complex< double > > &, ScalarFunction< std::complex< double > > &);

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);
  const unsigned int MPI_Size = getMPISize();
  const unsigned int MPI_Rank = getMPIRank();
  const double pi = 3.14159265358979323846264338327950288;
  const std::complex< double > im(0., 1.);

  // computation parameters
  const int FEMorder = 2;
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+2);
  // Read the mesh - use the same specifications as in the mesh file
  const int ElemOrder = 2;
  const double D = 3.0; // Duct length +x
  const double R = 2.5; // Cylinder radius
  const double L_duct = -0.4; // Duct length -x
  const double h_near = 0.06;
  const double h_far = 0.1;
  const double Lpml = 2*h_far; // PML width
  gmsh::open("../nacelle.msh");

  // initialize ddm - parents and partitions
  std::map<std::pair<int, int>, std::pair<int, int>> parents;
  std::map<std::pair<int, int>, std::vector<int>> partitions;

  unsigned int nDom = 6;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  partitionMetis(nDom);  // build mesh partition
  msg::info << "Use Metis partitioning with " << nDom << " partitions ! " << msg::endl;
  // Choose ddm transmission condition
  std::string Transmission = "Taylor2";
  const double alpha = -pi/2.;

  // Specify the CAD boundaries given in the mesh file
  std::vector< std::pair<int,std::string> > tag_name;
  tag_name.push_back({14,"fanFace"});
  tag_name.push_back({11,"liner"});

  // Define DDM topology
  Interface sigma(nDom);
  std::vector<Subdomain> omegaT(2,nDom);
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::pair< gmshddm::domain::Interface, gmshddm::domain::Interface > cornerInterface(nDom,nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  GetTopology(topology, omegaT, sigma, gammaBC, tag_name, cornerInterface, parents, partitions, 3);

  Subdomain omega_phy(nDom); // partitioned physical domain
  Subdomain omega_pml(nDom); // partitioned PML domain
  for (unsigned int i=0; i<nDom; i++) {
    omega_phy(i) = omegaT[0](i);
    omega_pml(i) = omegaT[1](i);
  }

  Domain omegaPhy, omegaPml; // Global physical and PML domains
  for (unsigned int i=0; i<nDom; i++) {
    omegaPhy |= omega_phy(i);
    omegaPml |= omega_pml(i);
  }

  Subdomain omega(nDom); // partitioned global domain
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
  // generate mesh
  gmsh::model::occ::synchronize();

  // ***************************************************************************************
  // map an external cgns mean flow on the nodes of the acoustic mesh
  double bpf, v_face;
  std::string Flowcase = "Approach";
  bool saveFlow = false;
  if (Flowcase == "Sideline") {
    gmsh::open("../Sideline_3D.cgns");
    v_face = -182.71;
    bpf = 500;//1300;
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

  ScalarFunction<double> rho0o, c0o, Vxo, Vyo, Vzo;
  // probe CGNS mean flow fields
  rho0o = probeScalarView< double >(0,0,3); // view, step, dim
  c0o = probeScalarView< double >(2,0,3); // view, step, dim
  Vxo = probeScalarView< double >(3,0,3); // view, step, dim
  Vyo = probeScalarView< double >(4,0,3); // view, step, dim
  Vzo = probeScalarView< double >(5,0,3); // view, step, dim
  gmsh::model::setCurrent("nacelle");
  // mean flow domain
  Domain omegaFlow = Domain(3,4) | Domain(3,8);

  Field< double, Form::Form0 > rho0I("rho0I", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  rho0I.addConstraint(omegaFlow, rho0o);
  Field< double, Form::Form0 > c0I("c0I", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  c0I.addConstraint(omegaFlow, c0o);
  Field< double, Form::Form0 > Vx("Vx", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  Vx.addConstraint(omegaFlow, Vxo);
  Field< double, Form::Form0 > Vy("Vy", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  Vy.addConstraint(omegaFlow, Vyo);
  Field< double, Form::Form0 > Vz("Vz", omegaFlow, FunctionSpaceTypeForm0::Lagrange, ElemOrder);
  Vz.addConstraint(omegaFlow, Vzo);

  gmshfem::problem::Formulation< double > Interp("Interpflow");
  Interp.integral(dof(rho0I), tf(rho0I), omegaFlow, "Gauss1");
  Interp.integral(dof(c0I), tf(c0I), omegaFlow, "Gauss1");
  Interp.integral(dof(Vx), tf(Vx), omegaFlow, "Gauss1");
  Interp.integral(dof(Vy), tf(Vy), omegaFlow, "Gauss1");
  Interp.integral(dof(Vz), tf(Vz), omegaFlow, "Gauss1");
  Interp.pre();

  ScalarFunction<double> Mx, My, Mz, c0, rho0d;
  VectorFunction<double> MMd;
  Mx = Vx/c0I;
  My = Vy/c0I;
  Mz = Vz/c0I;
  c0 = c0I;
  rho0d = rho0I;
  ScalarFunction<double> Mach = sqrt(Mx*Mx+My*My+Mz*Mz);
  MMd = vector< double > (Mx,My,Mz);
  if (saveFlow)
    save(Mach, omegaFlow, "Mach", "pos");
  // ***************************************************************************************

  // additional flow parameters
  const double gamma0 = 1.4, c_inf = 340, v_inf = -85;
  const double M_inf = v_inf/c_inf;
  const double c0f = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ) );
  const double Mf = v_face/c0f;
  msg::info << "Fan face Mach vector (x) = " << Mf << " , speed of sound " << c0f << msg::endl;
  msg::info << "Exterior Mach vector (x) = " << M_inf << " , speed of sound "<< c_inf << msg::endl;
  // Physical parameters
  const double k0_inf = 2*pi*bpf/c_inf;
  const double k0f = 2*pi*bpf/c0f;
  ScalarFunction< std::complex<double> > k0 = complex(2*pi*bpf/c0);
  // normalized impedance (by local value of rho0*c0) for Myers BC
  bool SetLiner = false;
  gmshDdm.userDefinedParameter(SetLiner, "SetLiner");
  const double Res = 2, If = 0.020, hh = 0.02286; // resistance,inertance and liner depth
  ScalarFunction< std::complex<double> > Z = Res - im*( k0*If + 1./tan(k0*hh) ); // normalized impedance (by rho0*c0)

  // Pts per wavelength
  const float pointsByWlFar = c_inf*(1-abs(M_inf))*FEMorder / bpf / h_far;
  const float pointsByWlNear = c0f*(1-abs(Mf))*FEMorder / bpf / h_near;
  if (MPI_Rank == 0) {
    msg::info << " - Approximate number of points by wavelength (far) = " << pointsByWlFar << "" << msg::endl;
    msg::info << " - Approximate number of points by wavelength (near) = " << pointsByWlNear << "" << msg::endl;
    msg::info << " - Min number of points by wavelength (Sideline) = " << 321.0*(1-0.8)*FEMorder / bpf / h_near << "" << msg::endl;
  }

  // complex valued functions for the acoustic formulation
  VectorFunction< std::complex<double> > MM = complex(MMd);
  ScalarFunction< std::complex<double> > rho0 = complex(rho0d);
  ScalarFunction< std::complex<double> > beta = complex( sqrt(1 - pow(norm(MMd),2) ) );
  ScalarFunction< std::complex<double> > Mn = complex(MMd*normal< double >());
  ScalarFunction< std::complex<double> > Mt = complex(MMd*tangent< double >());
  TensorFunction< std::complex<double> > TFlow = complex( tensor< double > (1-Mx*Mx, -Mx*My, -Mx*Mz,
                                                 -Mx*My, 1-My*My, -My*Mz,
                                                 -Mx*Mz, -My*Mz, 1-Mz*Mz) );

  // Annular duct mode - Input BC
  std::complex<double> kx;
  double krmn;
  ScalarFunction< std::complex<double> > psi, dy_psi, dz_psi;
  getInputMode(6, 0, k0f, Mf, kx, krmn, psi, dy_psi, dz_psi, 3);
  VectorFunction< std::complex<double> > gradT_psi = vector< std::complex<double> > (-im*kx*psi, dy_psi, dz_psi);
  if (MPI_Rank == 0) {
    msg::info << " - Axial wavenumber kx = " << kx << ", radial wavenumber krmn = " << krmn << " , k0inf = " << k0_inf << msg::endl;
  }
  // Domain fanFace = Domain(2, 1);
  // save(psi, fanFace, "psi", "pos");
  TensorFunction< std::complex< double > > J_PML_Linv;
  VectorFunction< std::complex< double > > J_PML_inv_T_M;
  ScalarFunction< std::complex< double > > detJpml;
  GetCylindricalPMLFlow(L_duct, Lpml, k0_inf, M_inf, R, D, MMd, J_PML_Linv, J_PML_inv_T_M, detJpml);

  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega_pml | omega_phy | sigma | gammaBC[0] | gammaBC[1], FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  ScalarFunction< std::complex< double > > Si=0., Sj=0., Sti=0., Stj=0., dS=0.;
  if ( Transmission == "Taylor0" ) {
    if (MPI_Rank == 0) {
      msg::info << " - Use Sommerfeld transmission condition with rotation angle = " << alpha << "" << msg::endl;
    }
    Si = im*k0*(exp(im*alpha/2.)-Mn); // if alpha=0, we get beta*beta*Si = i*k*(1-Mn)
    Sj = im*k0*(exp(im*alpha/2.)+Mn);
    Sti = -Mn*Mt;
    Stj = +Mn*Mt;
    dS = 0.;
  }
  else if ( Transmission == "Taylor2" ) {
    if (MPI_Rank == 0) {
      msg::info << " - Use second order transmission condition with rotation angle = " << alpha << "" << msg::endl;
    }
    Si = im*k0*(cos(alpha/2.)-Mn) ;
    Sj = im*k0*(cos(alpha/2.)+Mn) ;
    Sti = ( exp(-im*alpha/2.) - Mn ) * Mt ;
    Stj = ( exp(-im*alpha/2.) + Mn ) * Mt ;
    dS = im*(beta*beta)*exp(-im*alpha/2.) / (2.0*k0);
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    // convected Helmholz weak form with PML
    formulation(i).integral(rho0 *  detJpml * J_PML_Linv*grad(dof(u(i))) , J_PML_Linv*grad(tf(u(i))) , omega_pml(i), gauss, term::ProductType::Scalar);
    formulation(i).integral(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(u(i)) , J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
    formulation(i).integral(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(u(i))), J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
    formulation(i).integral(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(u(i)), J_PML_Linv * grad(tf(u(i))), omega_pml(i), gauss, term::ProductType::Scalar);
    formulation(i).integral(-rho0 * k0*k0/(beta*beta) * detJpml * dof(u(i)), tf(u(i)), omega_pml(i), gauss);
    // convected Helmholz weak form
    formulation(i).integral( rho0 * TFlow * grad(dof(u(i))), grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(-im * rho0 * k0 * dof(u(i)), MM * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(+im * rho0* k0 * MM * grad(dof(u(i))), tf(u(i)), omega_phy(i), gauss);
    formulation(i).integral(-rho0 * k0 * k0 * dof(u(i)), tf(u(i)), omega_phy(i), gauss);

    // Mode BC at the fan face
    formulation(i).integral(formulation.physicalSource(rho0 * im * kx * (Mn*Mn-1) * psi ), tf(u(i)), gammaBC[0](i), gauss);
    formulation(i).integral( rho0 * Mn * Mt * tangent< std::complex< double > >() * grad(dof(u(i))), tf(u(i)), gammaBC[0](i), gauss);
    formulation(i).integral( rho0* im * k0 * Mn * dof(u(i)), tf(u(i)), gammaBC[0](i), gauss);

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
  }

  // Solve DDM
  double tolerence = 1e-7;
  int maxIter = 1000;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);
  // save solutions
  for(unsigned int i = 0; i < nDom; ++i) {
    if ( i % MPI_Size == MPI_Rank) {
      save(u(i), omega(i),"u_"+std::to_string(i),"pos");
    }
  }

  // ***************************************************************************************
  // monodomain solution
  Domain fanFaceMono, GammaExtMono, omegaMono, linerMono;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
    linerMono |= gammaBC[1](i);
    omegaMono |= omega(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaPml | omegaPhy | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  monodomain.integral(rho0 * detJpml * J_PML_Linv*grad(dof(uMono)) , J_PML_Linv*grad(tf(uMono)) , omegaPml, gauss, term::ProductType::Scalar);
  monodomain.integral(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(uMono) , J_PML_inv_T_M * tf(uMono), omegaPml, gauss, term::ProductType::Scalar);
  monodomain.integral(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(uMono)), J_PML_inv_T_M * tf(uMono), omegaPml, gauss, term::ProductType::Scalar);
  monodomain.integral(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(uMono), J_PML_Linv * grad(tf(uMono)), omegaPml, gauss, term::ProductType::Scalar);
  monodomain.integral(-rho0 * k0*k0/(beta*beta) * detJpml * dof(uMono), tf(uMono), omegaPml, gauss);
  // convected Helmholz weak form
  monodomain.integral( rho0 * TFlow * grad(dof(uMono)), grad(tf(uMono)), omegaPhy, gauss);
  monodomain.integral(-im * dof(uMono), rho0 * k0 * MM * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.integral(+im * rho0 * k0 * MM * grad(dof(uMono)), tf(uMono), omegaPhy, gauss);
  monodomain.integral(-rho0 * k0 * k0 * dof(uMono), tf(uMono), omegaPhy, gauss);

  // Myer's BC on Liner
  if (SetLiner) {
    monodomain.integral( im*rho0*k0 / Z * dof(uMono), tf(uMono), linerMono, gauss);
    monodomain.integral( -rho0 / Z * dof(uMono), Mt * tangent< std::complex< double > >() * grad(tf(uMono)), linerMono, gauss);
    monodomain.integral( +rho0 / Z * Mt * tangent< std::complex< double > >() * grad(dof(uMono)), tf(uMono), linerMono, gauss);
    monodomain.integral( im*rho0 / (Z*k0) * Mt * tangent< std::complex< double > >() * grad(dof(uMono)),  Mt * tangent< std::complex< double > >() * grad(tf(uMono)), linerMono, gauss);
  }
  // Mode BC fan face
  monodomain.integral(rho0* (Mn*Mn-1) * im * kx * psi, tf(uMono), fanFaceMono, gauss);
  monodomain.integral(rho0 * Mn * Mt * tangent< std::complex< double > >() * grad(dof(uMono)), tf(uMono), fanFaceMono, gauss);
  monodomain.integral(rho0 * im * k0 * Mn * dof(uMono), tf(uMono), fanFaceMono, gauss);

  monodomain.pre();
  monodomain.assemble();
  msg::info << "Memory usage " << monodomain.getEstimatedFactorizationMemoryUsage() << msg::endl;
  monodomain.solve();

  // Post-pro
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
      msg::info << "Mono L2 err i = " << i << ", L2 = " << sqrt(numLocal.real()/denLocal.real()) << msg::endl;
    }
  }

  double L2_err;
  MPI_Reduce(&local_err, &L2_err, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  gmshfem::msg::info << "ddm-monodomain L2 error = " << local_err << " on rank " << MPI_Rank << msg::endl;
  if ( MPI_Rank == 0 ) {
    msg::info << "Global ddm-monodomain L2 error = " << L2_err << msg::endl;
  }

  save(uMono, omegaMono, "uMono", "pos");
  Plane planeXYMono("planeXYmono", -0.4-Lpml, -R-Lpml, 0., D+0.4+2*Lpml, 0., 0., 0., 2*R+2*Lpml, 0., 200, 200);
  Plane planeXZMono("planeXZmono", -0.4-Lpml, 0., -R-Lpml, D+0.4+2*Lpml, 0., 0., 0., 0., 2*R+2*Lpml, 200, 200);
  Disk planeYZ("planeYZmono", -0.4, 0., 0., 1.5, 1., 0., 0., 200);
  save(uMono, planeYZ, "FanFace", "pos");
  save(uMono, planeXYMono, "uMonoXY", "pos");
  save(uMono, planeXZMono, "uMonoXZ", "pos");

  return 0;
}

void GetCylindricalPMLFlow(double L_duct, double Lpml, double k0_inf, double M_inf, double R, double D, VectorFunction< double > MM, TensorFunction< std::complex< double > > &J_PML_Linv, VectorFunction< std::complex< double > > &J_PML_inv_T_M, ScalarFunction< std::complex< double > > &detJpml)
{
  ScalarFunction< double > Mx = xComp(MM);
  ScalarFunction< double > My = yComp(MM);
  ScalarFunction< double > Mz = zComp(MM);

  const std::complex< double > im(0., 1.);
  ScalarFunction < double > beta = sqrt(1 - pow(norm(MM),2) );
  // Parameters for Inverse Lorentz transformation
  ScalarFunction< double > Alphax = 1 - Mx*Mx/(1+beta);
  ScalarFunction< double > Alphay = 1 - My*My/(1+beta);
  ScalarFunction< double > Alphaz = 1 - Mz*Mz/(1+beta);
  ScalarFunction< double > Kxy = -Mx*My/(1+beta);
  ScalarFunction< double > Kyz = -My*Mz/(1+beta);
  ScalarFunction< double > Kxz = -Mx*Mz/(1+beta);
  // Inverse Lorentz transformation tensor
  TensorFunction<double> Linv = tensor<double> (Alphax, Kxy, Kxz, Kxy, Alphay, Kyz, Kxz, Kyz, Alphaz);

  // PML (Bermudez) - Cylindrical coordinates (x,r,theta) <-> (x,y,z)
  double Sigma0 = sqrt(1-M_inf*M_inf);
  // (r,theta) = (y,z)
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
  TensorFunction< std::complex< double > > J_PML_inv_T = tensor< std::complex <double > >(1./gammaX,0.,0.,
                                                        0., complex(cosT)/gammaR, complex(sinT)/gammaR,
                                                        0., -complex(sinT)/gammaR_hat, complex(cosT)/gammaR_hat );
  // define Lorentz-PML coupling parameters for the weak form
  J_PML_inv_T_M = J_PML_inv_T * complex(MM);
  J_PML_Linv  = J_PML_inv_T * complex(Linv);
  detJpml = gammaR_hat * gammaR * gammaX;
  msg::info << " - L_ductpml (-x) = " << L_ductpml << " , Rpml (r) = " << (Lpml+R) << " , Dpml (x) = " << (Lpml+D) << msg::endl;
}
