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

  double h_near = 0.075;
  double h_far = 0.1;
  gmshDdm.userDefinedParameter(h_far, "h_far");
  gmshDdm.userDefinedParameter(h_near, "h_near");

  // Build geometry and mesh using gmsh API
  int ElemOrder = 1;
  double D = 3.0;
  double R = 2.5;
  bool PML = true;
  bool PMLactive = true;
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
    nDom = 6;
    gmshDdm.userDefinedParameter(nDom, "nDom");
    partitionMetis(nDom);
  }
  else if (ddm == "Chess") {
    Nx=3, Ny=1, Nz=1;
    gmshDdm.userDefinedParameter(Nx, "Nx");
    gmshDdm.userDefinedParameter(Ny, "Ny");
    gmshDdm.userDefinedParameter(Nz, "Nz");
    partitionChess3D(Nx, Ny, Nz, parents, partitions); // not available for boundary curves and points
    nDom = Nx*Ny*Nz;
  }
  else {
      msg::error << "partition type does not exist ! " << msg::endl;
      exit(0);
  }
  msg::info << "Use " << ddm << " partitioning with " << nDom << " partitions ! " << msg::endl;

  // Specify the CAD boundaries where a BC is imposed
  std::vector< std::pair< int, std::string > > tag_name;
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
  std::pair<gmshddm::domain::Interface, gmshddm::domain::Interface > corners(nDom,nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  GetTopology(topology, omegaT, sigma, gammaBC, tag_name, corners, parents, partitions, 3);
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

  gmsh::model::occ::synchronize();
  gmsh::write("nacelle_post.msh");

  // Physical parameters
  double frequency = 500;
  double w = 2*pi*frequency/340.; // Normalized frequency
  int SetLiner = 1;
  gmshDdm.userDefinedParameter(SetLiner, "SetLiner");
  double Res = 2, Mf = 0.020, hh = 0.02286; // resistance,inertance and liner depth
  std::complex< double > Z(0.4, -0.2); // normalized impedance (by rho0*c0)
  //std::complex< double > Z(Res, - (1./std::tan(w*hh)) + w*Mf ); // normalized impedance (by rho0*c0)
  if (MPI_Rank == 0) {
    msg::info << " - Use Myer's boundary condition on Liner with impedance Re(Z)=" << std::real(Z) <<", Im(Z)=" << std::imag(Z) << msg::endl;
  }

  float pointsByWlFar = 2*pi*FEMorder / w / h_far;
  float pointsByWlNear = 2*pi*FEMorder / w / h_near;
  if (MPI_Rank == 0) {
    msg::info << " - Approximate number of points by wavelength (far) = " << pointsByWlFar << "" << msg::endl;
    msg::info << " - Approximate number of points by wavelength (near) = " << pointsByWlNear << "" << msg::endl;
  }
  // get Annular duct mode inputs
  std::complex<double> kx;
  double krmn;
  ScalarFunction< std::complex<double> > psi, dy_psi, dz_psi;
  int m=6, n=0; // azimuthal and radial mode numbers
  getInputMode(m, n, w, 0, kx, krmn, psi, dy_psi, dz_psi, 3);
  if (MPI_Rank == 0) {
    msg::info << " - Axial wavenumber kx = " << kx << ", radial wavenumber krmn = " << krmn << msg::endl;
  }

  // PML (Bermudez) - Cylindrical coordinates (x,r,theta) <-> (x,y,z)
  double Sigma0 = 1.;
  ScalarFunction<double> ryz = sqrt( y<double>()*y<double>() + z<double>()*z<double>() );
  ScalarFunction<double> cosT = y<double>() / ryz;
  ScalarFunction<double> sinT = z<double>() / ryz;
  ScalarFunction<double> dampingProfileR = heaviside(ryz - R) * Sigma0 / ( (Lpml+R) - ryz );
  ScalarFunction<double> dampingProfileInt = - heaviside(ryz - R) * Sigma0 *ln( ( (Lpml+R) - ryz) / Lpml);
  ScalarFunction< std::complex< double > > gammaR = 1. - im * complex(dampingProfileR) / w;
  ScalarFunction< std::complex< double > > gammaR_hat = 1. - im * (1. / complex(ryz)) * complex(dampingProfileInt) / w;
  // x
  double L_ductpml = L_duct - Lpml;
  ScalarFunction<double> SigmaX = heaviside(x<double>() - D) * Sigma0 / ( (Lpml+D) - abs(x<double>()) );
    + heaviside(-x<double>() + L_duct ) * Sigma0 / ( L_ductpml - abs(x<double>()) );
  ScalarFunction< std::complex< double > > gammaX = 1. - im * complex(SigmaX) / w;
  // PML Jacobian
  TensorFunction< std::complex< double > > J_PML_inv = tensor< std::complex <double > >(1./gammaX,0.,0.,
                                                        0., complex(cosT)/gammaR, complex(sinT)/gammaR,
                                                        0., -complex(sinT)/gammaR_hat, complex(cosT)/gammaR_hat );
  ScalarFunction< std::complex< double > > detJpml = gammaR_hat * gammaR * gammaX;

  // Active PML x
  double L_ductpmlA = L_duct - Lpml_a;
  ScalarFunction<double> SigmaXA = heaviside(-x<double>() + L_duct ) * Sigma0 / ( L_ductpmlA - abs(x<double>()) );
  ScalarFunction< std::complex< double > > gammaXA = 1. - im * complex(SigmaXA) / w;

  if (PML) {
    msg::info << " - L_ductpml (-x) = " << L_ductpml << " , Rpml (r) = " << (Lpml+R) << " , Dpml (x) = " << (Lpml+D) << msg::endl;
  }
  if (PMLactive) {
    msg::info << " - L_ductpml active (-x) = " << L_ductpmlA << msg::endl;
  }

  // ddm formulation
  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);
  // Create fields
  std::vector< FieldInterface< std::complex< double > > * > fieldBucket;
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega_pml | omega_phy | omega_apml | sigma | gammaBC[0] | gammaBC[1] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);


  ScalarFunction< std::complex< double > > Si=0., dS=0.;
  if ( Transmission == "Taylor0" ) {
    msg::info << " - Use Sommerfeld transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*w*exp(im*alpha/2.);
    dS = 0.;
  }
  else if ( Transmission == "Taylor2" ) {
    msg::info << " - Use second order transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*w*cos(alpha/2.);
    dS = im*exp(-im*alpha/2.) / (2.0*w);
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    if (PML) {
      // Pml
      formulation(i).integral( detJpml * J_PML_inv*grad(dof( u(i) )), J_PML_inv*grad(tf( u(i) )), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(- w * w * detJpml * dof( u(i) ), tf( u(i) ), omega_pml(i), gauss);
    }
    // Volume weak form
    formulation(i).integral( grad(dof( u(i) )), grad(tf( u(i) )), omega_phy(i), gauss);
    formulation(i).integral(- w * w * dof( u(i) ), tf( u(i) ), omega_phy(i), gauss);

    if (!PML) {
      // Sommerfeld BC
      formulation(i).integral( im*w * dof(u(i)) , tf(u(i)), gammaExt(i), gauss);
    }

    if (PMLactive) {
      formulation(i).integral( (1./gammaXA)*grad(dof(u(i))), grad(tf(u(i))), omega_apml(i), gauss);
      formulation(i).integral( - gammaXA * w * w * dof(u(i)), tf(u(i)), omega_apml(i), gauss);
      // Active PML - incident field
      formulation(i).integral(formulation.physicalSource(- (1./gammaXA) * (-im*kx*psi)), vector< std::complex< double > >(1., 0., 0.) * grad(tf(u(i))), omega_apml(i), gauss);
      formulation(i).integral(formulation.physicalSource(- gammaXA * dy_psi), vector< std::complex< double > >(0., 1., 0.) * grad(tf(u(i))), omega_apml(i), gauss);
      formulation(i).integral(formulation.physicalSource(- gammaXA * dz_psi), vector< std::complex< double > >(0., 0., 1.) * grad(tf(u(i))), omega_apml(i), gauss);
      formulation(i).integral(formulation.physicalSource(+ (w*w) * gammaXA * psi), tf(u(i)), omega_apml(i), gauss);
      // Flux term
      formulation(i).integral(formulation.physicalSource(-im*kx*psi), tf(u(i)), gammaBC[0](i), gauss);
    }
    else {
      // Mode BC at the fan face
      formulation(i).integral(formulation.physicalSource(-im*kx*psi), tf(u(i)), gammaBC[0](i), gauss);
    }

    if (SetLiner) {
      // Myer's BC on Liner
      formulation(i).integral( im*w / Z * dof(u(i)), tf(u(i)), gammaBC[1](i), gauss);
    }

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).integral(formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).integral( Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }
    // Interface terms
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).integral(dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral(formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).integral(- 2. * Si * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral( 2. * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
      }
    }
    if ( Transmission == "Pade" ) {
      int padeOrder = 4;
      gmshDdm.userDefinedParameter(padeOrder, "padeOrder");
      // regularization of the square root
      std::complex<double> weps = w + 0.*im;
      if (MPI_Rank == 0) {
        msg::info << " - Use Pade transmission condition of order " << padeOrder << " with rotation angle = " << alpha << "" << msg::endl;
      }
      const double Np = 2. * padeOrder + 1.;
      const std::complex< double > exp1 = std::complex<double>(std::cos(alpha),std::sin(alpha));
      const std::complex< double > exp2 = std::complex<double>(std::cos(alpha/2.),std::sin(alpha/2.));
      const std::complex< double > coef = 2./Np;
      // Pade coefficients
      std::vector< std::complex< double > > c(padeOrder, 0.);
      for(int l = 0; l < padeOrder; ++l) {
        c[l] = std::tan((l + 1) * pi / Np);
        c[l] *= c[l];
      }

      for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
        const unsigned int j = topology[i][jj];
        formulation(i).integral( im * w * exp2 * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        // interface unknowns
        formulation(i,j).integral(-2. * (im * w * exp2) * u(i), tf(g(i,j)), sigma(i,j), gauss);
        // define the auxiliary fields
        std::vector< Field< std::complex< double >, Form::Form0 >* > phi;
        for(int l = 0; l < padeOrder; ++l) {
          phi.push_back(new Field< std::complex< double >, Form::Form0 >("phi_" + std::to_string(l), sigma(i,j), FunctionSpaceTypeForm0::HierarchicalH1, FEMorder));
          fieldBucket.push_back(phi.back());
        }

        // write the augmented weak form
        for(int l = 0; l < padeOrder; ++l) {
          // boundary integral terms relating the auxiliary fields
          formulation(i).integral(im * w * exp2 * coef * c[l] * dof(*phi[l]), tf(u(i)), sigma(i,j), gauss);
          formulation(i).integral(im * w * exp2 * coef * c[l] * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
          // coupling of the auxiliary equations
          formulation(i).integral(- grad(dof(*phi[l])), grad(tf(*phi[l])), sigma(i,j), gauss);
          formulation(i).integral( (weps*weps) * (exp1 * c[l] + 1.) * dof(*phi[l]), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral( (weps*weps) * exp1 * (c[l] + 1.) * dof(u(i)), tf(*phi[l]), sigma(i,j), gauss);
        }
        // interfaces unknowns
        for(int l = 0; l < padeOrder; ++l) {
          formulation(i,j).integral(- 2. * (im * w * exp2) * coef * c[l] * (*phi[l]), tf(g(i,j)), sigma(i,j), gauss);
          formulation(i,j).integral(- 2. * (im * w * exp2) * coef * c[l] * u(i), tf(g(i,j)), sigma(i,j), gauss);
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
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    if ( i % MPI_Size == MPI_Rank) {
      save(u(i), omega(i) ,"u_"+std::to_string(i), "pos");
      save(u(i), gammaBC[1](i),"uLined_"+std::to_string(i), "msh");
    }
  }

  // monodomain solution
  Domain fanFaceMono, GammaExtMono, omegaMono, linerMono;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
    linerMono |= gammaBC[1](i);
    GammaExtMono |= gammaExt(i);
    omegaMono |= omega(i);
  }

  // monodomain solution
  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaPml | omegaPhy | omegaAPml | fanFaceMono | linerMono | GammaExtMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("Helmholtz");

  if(PML){
    monodomain.integral( detJpml * J_PML_inv*grad(dof(uMono)), J_PML_inv*grad(tf(uMono)), omegaPml, gauss, term::ProductType::Scalar);
    monodomain.integral(- w * w * detJpml * dof(uMono), tf(uMono), omegaPml, gauss);
  }
  monodomain.integral( grad(dof(uMono)), grad(tf(uMono)), omegaPhy, gauss);
  monodomain.integral(- w * w * dof(uMono), tf(uMono), omegaPhy, gauss);

  if (!PML) {
    // Sommerfeld BC
    monodomain.integral( im * w * dof(uMono), tf(uMono), GammaExtMono, gauss);
  }
  // Myer's BC on Liner
  if (SetLiner) {
    monodomain.integral( im*w / Z * dof(uMono), tf(uMono), linerMono, gauss);
  }
  if (PMLactive) {
    monodomain.integral( (1./gammaXA)*grad(dof(uMono)), grad(tf(uMono)), omegaAPml, gauss);
    monodomain.integral( - gammaXA * w * w * dof(uMono), tf(uMono), omegaAPml, gauss);
    // Active PML - incident field
    monodomain.integral(- (1./gammaXA) * (-im*kx*psi), vector< std::complex< double > >(1., 0., 0.) * grad(tf(uMono)), omegaAPml, gauss);
    monodomain.integral(- gammaXA * dy_psi, vector< std::complex< double > >(0., 1., 0.) * grad(tf(uMono)), omegaAPml, gauss);
    monodomain.integral(- gammaXA * dz_psi, vector< std::complex< double > >(0., 0., 1.) * grad(tf(uMono)), omegaAPml, gauss);
    monodomain.integral(+ (w*w) * gammaXA * psi, tf(uMono), omegaAPml, gauss);
    // Flux term
    monodomain.integral(-im*kx*psi, tf(uMono), fanFaceMono, gauss);
  }
  else {
    // Mode BC fan face
    monodomain.integral(-im*kx*psi, tf(uMono), fanFaceMono, gauss);
  }

  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();


  // Post-pro - small issue petsc seg fault
  save(uMono, omegaMono, "uMono", "pos");
  Disk planeYZ("planeYZmono", -0.4-Lpml_a, 0., 0., 1.2, 1., 0., 0., 200);
  save(uMono, planeYZ, "FanFace", "pos");
  Plane planeXYMono("planeXYmono", -0.4, -R-Lpml, 0., D+0.4+2*Lpml, 0., 0., 0., 2*R+2*Lpml, 0., 200, 200);
  save(uMono, planeXYMono, "uMonoXY", "pos");
  Plane planeXZMono("planeXZmono", -0.4, 0., -R-Lpml, D+0.4+2*Lpml, 0., 0., 0., 0., 2*R+2*Lpml, 200, 200);
  save(uMono, planeXZMono, "uMonoXZ", "pos");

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
