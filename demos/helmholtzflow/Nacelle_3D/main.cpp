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
  //const unsigned int MPI_Size = getMPISize();
  //const unsigned int MPI_Rank = getMPIRank();

  // Build geometry and mesh using gmsh API
  double h_near = 0.15;//0.12
  double h_far = 0.15;//0.15
  int ElemOrder = 1;
  double D = 3;
  double R = 2.5;
  bool PML = 1;
  double Lpml;
  if (PML) {
    Lpml = 2*h_far;
  }
  else {
    Lpml = 0.;
  }
  Nacelle(h_near, h_far, D, R, ElemOrder, Lpml);
  // gmsh::open("nacelle.msh");
  int FEMorder = 2;
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+2);
  double pi = 3.14159265358979323846264338327950288;
  std::complex< double > im(0., 1.);

  // DDM
  std::string ddm = "Chess";
  gmshDdm.userDefinedParameter(ddm, "ddm");
  unsigned int nDom;
  int Nx=1, Ny=1, Nz=2;
  // initialize parents and partitions
  std::map<std::pair<int, int>, std::pair<int, int>> parents;
  std::map<std::pair<int, int>, std::vector<int>> partitions;
  // build mesh partition
  if (ddm == "Metis") {
    nDom = 5;
    gmshDdm.userDefinedParameter(nDom, "nDom");
    partitionMetis(nDom);
  }
  else if (ddm == "Chess") {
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
  if (PML) {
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
  std::vector<Subdomain> omegaT(2,nDom);
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::pair< gmshddm::domain::Interface, gmshddm::domain::Interface > cornerInterface(nDom,nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  GetTopology(topology, omegaT, sigma, gammaBC, tag_name, cornerInterface, parents, partitions, 3);

  Subdomain gammaExt(nDom);
  if (!PML) {
    gammaExt = gammaBC[2] | gammaBC[3] | gammaBC[4];
  }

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
  //gmsh::model::mesh::generate(3);
  //gmsh::model::mesh::setOrder(ElemOrder);
  gmsh::write("nacelle_post.msh");
  // ***************************************************************************************
  // compute mean flow - Poisson problem
  // Mean flow parameters
  ScalarFunction <double> v, c0, rho0d, Mx, My, Mz;
  double gamma0 = 1.4;
  double rho_inf = 1.2;
  double c_inf = 340;
  double v_inf = -85;
  double M_inf = v_inf/c_inf;
  double v_face = 74.8; // 74.8,153,187,182.71: approach, cutback, sideline, sideline3D
  double Mf = -0.25;
  double c0f = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v_face*v_face) / (c_inf*c_inf) ) );
  msg::info << "Fan face Mach number = " << (v_face/c0f) << msg::endl;
  // Define FEM domains from CAD
  Domain omegaFlow, GammaLeft, GammaInf, Input;
  if (PML) {
    omegaFlow = Domain(3,4) | Domain(3,8);
    Input = Domain(2,1);
    GammaLeft = Domain(2,5);
    GammaInf = Domain(2,7);
  }
  else {
    omegaFlow = Domain(3,1);
    Input = Domain(2,2);
    GammaLeft = Domain(2,6);
    GammaInf = Domain(2,4);
  }

  // solve Poisson problem for the velocity potential
  gmshfem::field::Field< double, Form::Form0 > phi("phi", omegaFlow | Input | GammaLeft | GammaInf, FunctionSpaceTypeForm0::HierarchicalH1, 1);
  gmshfem::problem::Formulation< double >  MeanFlow("poisson");
  phi.addConstraint(GammaLeft, 0.); // Dirichlet BC
  // Weak formulation
  MeanFlow.galerkin(-rho_inf * grad(dof(phi)), grad(tf(phi)), omegaFlow , gauss);
  MeanFlow.galerkin(+rho_inf * v_face, tf(phi), Input, gauss); // Neumann BC fan face
  MeanFlow.galerkin(+rho_inf * v_inf, tf(phi), GammaInf, gauss); // Neumann BC
  MeanFlow.pre();
  MeanFlow.assemble();
  MeanFlow.solve();
  v = norm(grad(phi),2);
  // speed of sound
  c0 = sqrt( c_inf*c_inf* ( 1 + (gamma0-1)/2. * (v_inf*v_inf - v*v) / (c_inf*c_inf) ) );
  Mx = xComp(grad(phi)) / c0;
  My = yComp(grad(phi)) / c0;
  Mz = zComp(grad(phi)) / c0;

  // density
  rho0d = rho_inf * pow( (1 + (gamma0-1)/2.* (v_inf*v_inf - v*v) / (c_inf*c_inf) ), 1/(gamma0-1) );
  VectorFunction< double > MMd = vector< double > (Mx,My,Mz);
  ScalarFunction< double > betad = sqrt(1 - pow(norm(MMd),2) );
  ScalarFunction< double > Mnd = MMd*normal< double >();
  ScalarFunction< double > Mtd = MMd*tangent< double >();

  VectorFunction< std::complex<double> > MM = complex(MMd);
  ScalarFunction< std::complex<double> > rho0 = complex(rho0d);
  ScalarFunction< std::complex<double> > beta = complex(betad);
  ScalarFunction< std::complex<double> > Mn = complex(Mnd);
  ScalarFunction< std::complex<double> > Mt = complex(Mtd);

  save(norm(MM,2), omegaFlow, "Mach");
  // ***************************************************************************************

  // Physical parameters
  double frequency = 0.5*1300; // Normalized frequency, 1BPF
  ScalarFunction< double > k0d = 2*pi*frequency/c0;
  ScalarFunction< std::complex<double> > k0 = complex(k0d);
  float pointsByWlFar = c_inf*(1-abs(M_inf))*FEMorder / frequency / h_far;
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
  ScalarFunction< double > Alphax = 1 - Mx*Mx/(1+betad);
  ScalarFunction< double > Alphay = 1 - My*My/(1+betad);
  ScalarFunction< double > Alphaz = 1 - Mz*Mz/(1+betad);
  ScalarFunction< double > Kxy = -Mx*My/(1+betad);
  ScalarFunction< double > Kyz = -My*Mz/(1+betad);
  ScalarFunction< double > Kxz = -Mx*Mz/(1+betad);
  // Inverse Lorentz transformation tensor
  TensorFunction<double> Linv = tensor<double> (Alphax, Kxy, Kxz, Kxy, Alphay, Kyz, Kxz, Kyz, Alphaz);

  // PML (Bermudez) - Cylindrical coordinates
  double Sigma0 = 1;
  // r, theta = (y,z)
  ScalarFunction<std::complex< double >> ryz = sqrt( y<std::complex< double >>()*y<std::complex< double >>() + z<std::complex< double >>()*z<std::complex< double >>() );
  ScalarFunction<std::complex< double >> cosT = y<std::complex< double >>() / ryz;
  ScalarFunction<std::complex< double >> sinT = z<std::complex< double >>() / ryz;
  ScalarFunction<std::complex< double >> dampingProfileR = heaviside(ryz - R) * Sigma0 / ( (Lpml+R) - ryz );
  ScalarFunction<std::complex< double >> dampingProfileInt = - heaviside(ryz - R) * Sigma0 *ln( ( (Lpml+R) - ryz) / Lpml);
  ScalarFunction< std::complex< double > > cR = 1. - im * dampingProfileR / k0;
  ScalarFunction< std::complex< double > > cStretch = 1. - im * (1/ryz) * dampingProfileInt / k0;
  // X
  double L_ductpml = L_duct - Lpml;
  ScalarFunction<double> SigmaX = heaviside(x<double>() - D) * Sigma0 / ( (Lpml+D) - abs(x<double>()) );
    + heaviside(-x<double>() + L_duct ) * Sigma0/(abs(L_ductpml) - abs(x<double>()) );
  ScalarFunction< std::complex< double > > gammaX = 1-(im/k0)*complex(SigmaX);
  ScalarFunction< std::complex< double > > detJpml = cStretch * cR * gammaX;
  TensorFunction< std::complex< double > > J_PML_inv_T = tensor< std::complex <double > >(1./gammaX,0.,0.,
                                                        0., cosT/cR, sinT/cR,
                                                        0., -sinT/cStretch, cosT/cStretch );
  // define Lorentz-PML coupling parameters for the weak form
  VectorFunction< std::complex< double > > J_PML_inv_T_M = J_PML_inv_T * MM;
  TensorFunction< std::complex< double > > J_PML_Linv  = J_PML_inv_T * complex(Linv);

  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  std::vector< FieldInterface< std::complex< double > > * > fieldBucket;
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | sigma | gammaBC[0] | gammaExt, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  // Choose transmission condition
  std::string Transmission = "Taylor2";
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
      formulation(i).galerkin(rho0 *  detJpml * J_PML_Linv*grad(dof(u(i))) , J_PML_Linv*grad(tf(u(i))) , omega_pml(i), gauss);
      formulation(i).galerkin(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(u(i)) , J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss);
      formulation(i).galerkin(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(u(i))), J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss);
      formulation(i).galerkin(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(u(i)), J_PML_Linv * grad(tf(u(i))), omega_pml(i), gauss);
      formulation(i).galerkin(-rho0 * k0*k0/(beta*beta) * detJpml * dof(u(i)), tf(u(i)), omega_pml(i), gauss);
    }
    // convected Helmholz weak form
    formulation(i).galerkin( complex(TFlow) * grad(dof(u(i))), grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).galerkin(-im * dof(u(i)), complex(Mvec) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).galerkin(+im * complex(Mvec) * grad(dof(u(i))), tf(u(i)), omega_phy(i), gauss);
    formulation(i).galerkin(-rho0 * k0 * k0 * dof(u(i)), tf(u(i)), omega_phy(i), gauss);

    // Mode BC at the fan face
    formulation(i).galerkin(formulation.physicalSource(-rho0 * im * kz * (beta*beta) * psi ), tf(u(i)), gammaBC[0](i), gauss);

    if(!PML) {
      // Sommerfeld ABC on external boundary
      formulation(i).galerkin(rho0 * im * k0 * dof(u(i)), tf(u(i)), gammaExt(i), gauss);
    }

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
    if ( Transmission == "Pade" ) {
      int padeOrder = 4;
      gmshDdm.userDefinedParameter(padeOrder, "padeOrder");
      const double Np = 2. * padeOrder + 1.;
      const std::complex< double > exp1 = std::complex<double>(std::cos(alpha),std::sin(alpha));
      const std::complex< double > exp2 = std::complex<double>(std::cos(alpha/2.),std::sin(alpha/2.));
      const std::complex< double > coef = 2./Np;

      for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
        const unsigned int j = topology[i][jj];
        formulation(i).galerkin( rho0 * im * k0 * exp2 * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(- rho0 * (im*Mn*k0) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).galerkin(- rho0 * Mn*Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), tf(u(i)), sigma(i,j), gauss);
        // interface unknowns
        formulation(i,j).galerkin(-2. * rho0 * (im * k0 * exp2) * u(i), tf(g(i,j)), sigma(i,j), gauss);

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
          formulation(i).galerkin(rho0 * im * k0 * exp2 * coef * c[l] * dof(*phi[l]), tf(u(i)), sigma(i,j), gauss);
          formulation(i).galerkin(rho0 * im * k0 * exp2 * coef * c[l] * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
          // coupling of the auxiliary equations
          formulation(i).galerkin(- rho0 * (beta*beta) * grad(dof(*phi[l])), grad(tf(*phi[l])), sigma(i,j), gauss);
          formulation(i).galerkin(- 2. * rho0 * im * k0 * Mt * tangent< std::complex< double > >() * grad(dof(*phi[l])), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).galerkin( rho0 * (k0*k0) * (exp1 * c[l] + 1.) * dof(*phi[l]), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).galerkin( rho0 * (k0*k0) * exp1 * (c[l] + 1.) * dof(u(i)), tf(*phi[l]), sigma(i,j), gauss);
        }
        // interfaces unknowns
        for(int l = 0; l < padeOrder; ++l) {
          formulation(i,j).galerkin(- 2. * rho0 * (im * k0 * exp2) * coef * c[l] * (*phi[l]), tf(g(i,j)), sigma(i,j), gauss);
          formulation(i,j).galerkin(- 2. * rho0 * (im * k0 * exp2) * coef * c[l] * u(i), tf(g(i,j)), sigma(i,j), gauss);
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
    save(u(i), omega(i),"u_"+std::to_string(i),"pos");
  }
  // ***************************************************************************************
  // monodomain solution
  Domain fanFaceMono, GammaExtMono, omegaMono;
  for(unsigned int i = 0; i < nDom; ++i) {
    fanFaceMono |= gammaBC[0](i);
    omegaMono |= omega(i);
    GammaExtMono |= gammaExt(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | fanFaceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  if (PML) {
    monodomain.galerkin(rho0 * detJpml * J_PML_Linv*grad(dof(uMono)) , J_PML_Linv*grad(tf(uMono)) , omegaPml, gauss);
    monodomain.galerkin(+rho0 * k0*k0/(beta*beta) * detJpml * J_PML_inv_T_M * dof(uMono) , J_PML_inv_T_M * tf(uMono), omegaPml, gauss);
    monodomain.galerkin(+rho0 * im*k0/beta* detJpml * J_PML_Linv * grad(dof(uMono)), J_PML_inv_T_M * tf(uMono), omegaPml, gauss);
    monodomain.galerkin(-rho0 * im*k0/beta* detJpml * J_PML_inv_T_M * dof(uMono), J_PML_Linv * grad(tf(uMono)), omegaPml, gauss);
    monodomain.galerkin(-rho0 * k0*k0/(beta*beta) * detJpml * dof(uMono), tf(uMono), omegaPml, gauss);
  }
  // convected Helmholz weak form
  monodomain.galerkin( complex(TFlow) * grad(dof(uMono)), grad(tf(uMono)), omegaPhy, gauss);
  monodomain.galerkin(-im * dof(uMono), complex(Mvec) * grad(tf(uMono)), omegaPhy, gauss);
  monodomain.galerkin(+im * complex(Mvec) * grad(dof(uMono)), tf(uMono), omegaPhy, gauss);
  monodomain.galerkin(-rho0 * k0 * k0 * dof(uMono), tf(uMono), omegaPhy, gauss);

  // Mode BC at the fan face
  monodomain.galerkin(-rho0 * im * kz * (beta*beta) * psi, tf(uMono), fanFaceMono, gauss);
  if (!PML) {
    // Sommerfeld ABC on external boundary
    monodomain.galerkin(rho0 * im * k0 * dof(uMono), tf(uMono), GammaExtMono, gauss);
  }

  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();

  // Post-pro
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
