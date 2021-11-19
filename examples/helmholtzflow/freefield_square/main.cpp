#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshfem/Message.h>
#include <gmsh.h>
#include <gmshfem/AnalyticalFunction.h>
#include "../../common/Topology.h"

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;

using namespace gmshfem;
using namespace gmshfem::common;
using namespace gmshfem::problem;
using namespace gmshfem::domain;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::analytics;
using namespace gmshfem::post;
using namespace gmshfem::equation;

void meshSquare(const double L, const double Lpml, const double xs, const double ys, const double lc, const int ElemOrder, bool withPml)
{
  gmsh::model::add("geometry");
  gmsh::option::setNumber("Mesh.CharacteristicLengthMax", lc);
  gmsh::model::occ::addPoint(xs, ys, 0., lc/5., 99); // Source point

  // points
  int p[4];
  p[0] = gmsh::model::occ::addPoint(-L, -L, 0., lc);
  p[1] = gmsh::model::occ::addPoint(L, -L, 0., lc);
  p[2] = gmsh::model::occ::addPoint(L, L, 0., lc);
  p[3] = gmsh::model::occ::addPoint(-L, L, 0., lc);
  // line
  int l[4];
  l[0] = gmsh::model::occ::addLine(p[0], p[1]);
  l[1] = gmsh::model::occ::addLine(p[1], p[2]);
  l[2] = gmsh::model::occ::addLine(p[2], p[3]);
  l[3] = gmsh::model::occ::addLine(p[3], p[0]);
  // surface
  int ll = gmsh::model::occ::addCurveLoop({l[0], l[1], l[2], l[3]});
  gmsh::model::occ::addPlaneSurface({ll}, 1);

  if(withPml) {
    int q[4];
    q[0] = gmsh::model::occ::addPoint(-Lpml, -Lpml, 0., lc);
    q[2] = gmsh::model::occ::addPoint(Lpml, Lpml, 0., lc);
    q[1] = gmsh::model::occ::addPoint(Lpml, -Lpml, 0., lc);
    q[3] = gmsh::model::occ::addPoint(-Lpml, Lpml, 0., lc);
    int m[4];
    m[0] = gmsh::model::occ::addLine(q[0], q[1]);
    m[1] = gmsh::model::occ::addLine(q[1], q[2]);
    m[2] = gmsh::model::occ::addLine(q[2], q[3]);
    m[3] = gmsh::model::occ::addLine(q[3], q[0]);
    int mm = gmsh::model::occ::addCurveLoop({m[0], m[1], m[2], m[3]});
    gmsh::model::occ::addPlaneSurface({mm,ll}, 2);

    gmsh::model::addPhysicalGroup(2, {2}, 2);
    gmsh::model::setPhysicalName(2, 2, "omegaPml");
    gmsh::model::addPhysicalGroup(1, {m[0], m[1], m[2], m[3]}, 2);
    gmsh::model::setPhysicalName(1, 2, "GammaPml");
  }

  gmsh::model::occ::synchronize();
  gmsh::model::mesh::embed(0,{99},2,1);
  gmsh::model::addPhysicalGroup(0, {99}, 999);
  gmsh::model::setPhysicalName(0, 999, "source");

  gmsh::model::addPhysicalGroup(2, {1}, 100);
  gmsh::model::setPhysicalName(2, 100, "omega");

  /*gmsh::model::addPhysicalGroup(0, {p[0]}, p[0]);
  gmsh::model::setPhysicalName(0, p[0], "UpRightCorner");
  gmsh::model::addPhysicalGroup(0, {p[1]}, p[1]);
  gmsh::model::setPhysicalName(0, p[1], "UpLeftCorner");
  gmsh::model::addPhysicalGroup(0, {p[2]}, p[2]);
  gmsh::model::setPhysicalName(0, p[2], "BottomLeftCorner");
  gmsh::model::addPhysicalGroup(0, {p[3]}, p[3]);
  gmsh::model::setPhysicalName(0, p[3], "BottomRightCorner");*/

  // generate mesh
  gmsh::model::occ::synchronize();
  gmsh::model::mesh::generate(2);
  gmsh::model::mesh::setOrder(ElemOrder); // T6 elem
  gmsh::write("mesh.msh");
}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  double pi = 3.14159265358979323846264338327950288;
  std::complex< double > im(0., 1.);
  int FEMorder = 4; // FEM basis order
  std::string gauss = "Gauss"+std::to_string(2*FEMorder+1);

  double L = 1.0;
  double xs = 0.; double ys = 0.;
  double lc = 0.05; int ElemOrder = 1;
  bool PML = true;
  gmshDdm.userDefinedParameter(PML, "PML");
  int Npml = 4;
  double Lpml = L+Npml*lc;
  meshSquare(L, Lpml, xs, ys, lc, ElemOrder, PML);

  std::map<std::pair<int, int>, std::pair<int, int>> parents;
  std::map<std::pair<int, int>, std::vector<int>> partitions;
  std::vector< std::pair<int,std::string> > tag_name;

  std::string ddm = "Chess";
  gmshDdm.userDefinedParameter(ddm, "ddm");
  unsigned int nDom;
  int Nx=3, Ny=3;
  // build mesh partition
  if (ddm == "Metis") {
    nDom = 4;
    gmshDdm.userDefinedParameter(nDom, "nDom");
    partitionMetis(nDom);
    if (PML) {
      tag_name.push_back({108,"Source"});
    }
    else {
      tag_name.push_back({104,"Source"});
    }
  }
  else if (ddm == "Chess") {
    gmshDdm.userDefinedParameter(Nx, "Nx");
    gmshDdm.userDefinedParameter(Ny, "Ny");
    partitionChess(Nx, Ny, parents, partitions, 1);
    nDom = Nx*Ny;
    tag_name.push_back({99,"Source"});
  }

  msg::info << "Use " << ddm << " partitioning with " << nDom << " partitions ! " << msg::endl;
  Subdomain source(nDom);
  Subdomain gammaExt(nDom);
  // Define DDM topology
  tag_name.push_back({1,"Bottom"});
  tag_name.push_back({2,"Right"});
  tag_name.push_back({3,"Top"});
  tag_name.push_back({4,"Left"});
  std::vector<Subdomain> omegaT(2,nDom);
  Interface sigma(nDom);
  std::vector< Subdomain > gammaBC(tag_name.size(), nDom);
  std::vector< std::vector< unsigned int > > topology(nDom);
  std::pair< Interface, Interface > cornerInterface(nDom,nDom);

  GetTopology(topology, omegaT, sigma, gammaBC, tag_name, cornerInterface, parents, partitions, 2);
  source = gammaBC[0];
  gammaExt = gammaBC[1] | gammaBC[2] | gammaBC[3] | gammaBC[4];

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

  // generate mesh
  gmsh::model::occ::synchronize();
  gmsh::model::mesh::generate(2);
  gmsh::model::mesh::setOrder(ElemOrder);
  gmsh::write("square_post.msh");

  // physical parameters
  double k = 3 * pi; // free field wavenumber
  double M = 0.8; // Mach number
  double theta = pi/3.; // mean flow orientation
  msg::info << "Mach number " << M << " theta " << theta << msg::endl;
  double Mx = M*std::cos(theta);
  double My = M*std::sin(theta);
  double beta = sqrt(1-Mx*Mx-My*My);
  // Parameters for Inverse Lorentz transformation
  double Alphax = 1 + Mx*Mx/(beta*(1+beta));
  double Alphay = 1 + My*My/(beta*(1+beta));
  double K = Mx*My/(beta*(1+beta));
  // Inverse Lorentz transformation
  TensorFunction< std::complex< double > > Linv = tensor< std::complex <double > > (beta*Alphay, -beta*K, 0., -beta*K, beta*Alphax,0.,0.,0.,0.);
  // Mach-velocity vector
  VectorFunction< std::complex< double > > MM = vector< std::complex< double > > (Mx,My,0.);
  ScalarFunction< std::complex< double > > Mn = MM*normal< std::complex< double > >();
  ScalarFunction< std::complex< double > > Mt = MM*tangent< std::complex< double > >();

  // Cartesian PML definition
  double Sigma0 = beta; // use heterogeneous parameter
  ScalarFunction< std::complex< double > > SigmaX = heaviside(abs(x< std::complex< double > >()) - L ) * Sigma0/(Lpml - abs(x< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > gammaX = 1-(im/k)*SigmaX;
  ScalarFunction< std::complex< double > > SigmaY = heaviside(abs(y< std::complex< double > >()) - L ) * Sigma0/(Lpml - abs(y< std::complex< double > >()) );
  ScalarFunction< std::complex< double > > gammaY = 1-(im/k)*SigmaY;
  ScalarFunction< std::complex< double > > det_J = gammaX * gammaY;

  TensorFunction< std::complex< double > > J_PML_inv_T = tensor< std::complex <double > >(1./gammaX,0.,0.,0.,1./gammaY,0.,0.,0.,0.);
  // define Lorentz-PML coupling parameters for the weak form
  VectorFunction< std::complex< double > > J_PML_inv_T_M = J_PML_inv_T * MM;
  TensorFunction< std::complex< double > > J_PML_Linv  = J_PML_inv_T * Linv;

  // Transmission condition
  ScalarFunction< std::complex< double > > Si=0., Sj=0., Sti=0., Stj=0., dS=0.;
  std::string Transmission = "Pade";
  gmshDdm.userDefinedParameter(Transmission, "Transmission");
  double alpha = -pi/2.;
  unsigned int padeOrder = 4;
  gmshDdm.userDefinedParameter(padeOrder, "padeOrder");

  if ( Transmission == "Taylor0" ) {
    msg::info << " - Use Sommerfeld transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*k*(exp(im*alpha/2.)-Mn); // if alpha=0, we get beta*beta*Si = i*k*(1-Mn)
    Sj = im*k*(exp(im*alpha/2.)+Mn);
    Sti = -Mn*Mt;
    Stj = +Mn*Mt;
  }
  else if ( Transmission == "Taylor2" ) {
    msg::info << " - Use second order transmission condition with rotation angle = " << alpha << "" << msg::endl;
    Si = im*k*(cos(alpha/2.)-Mn);
    Sj = im*k*(cos(alpha/2.)+Mn);
    Sti = ( exp(-im*alpha/2.) - Mn ) * Mt;
    Stj = ( exp(-im*alpha/2.) + Mn ) * Mt;
    dS = im*(beta*beta)*exp(-im*alpha/2.) / (2.0*k);
  }

  float pointsByWl = ( 2*pi*FEMorder*( 1 - abs(M) ) ) / (lc*k);
  msg::info << " - FEM basis order = " << FEMorder << "" << msg::endl;
  msg::info << " - Minimum number of dofs by wavelength = " << pointsByWl << msg::endl;

  // Create DDM formulation
  std::vector< FieldInterface< std::complex< double > > * > fieldBucket;
  gmshddm::problem::Formulation< std::complex< double > > formulation("HelmholtzFlow", topology);
  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega_pml | omega_phy | source | gammaExt | sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  formulation.addInterfaceField(g);

  std::vector< std::pair< InterfaceField< std::complex< double >, Form::Form0 > *, InterfaceField< std::complex< double >, Form::Form0 > * > > gCornerHABC(padeOrder);
  for(unsigned int l = 0; l < padeOrder; ++l) {
    gCornerHABC[l] = std::make_pair(
      new InterfaceField< std::complex< double >, Form::Form0 >("gCornerHABC_" + std::to_string(l) + "_first", cornerInterface.first, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder),
      new InterfaceField< std::complex< double >, Form::Form0 >("gCornerHABC_" + std::to_string(l) + "_second", cornerInterface.second, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder)
    );
    formulation.addInterfaceField(*gCornerHABC[l].first);
    formulation.addInterfaceField(*gCornerHABC[l].second);
  }

  // Define analytical solution
  Function< std::complex< double >, Degree::Degree0 > *solution = nullptr;
  solution = new AnalyticalFunction< helmholtz2D::MonopoleFreeField< std::complex< double > > >(k, M, theta, 1., xs, ys, 0., 0.);
  solution->activateMemorization();

  for(unsigned int i = 0; i < nDom; ++i) {
    // stable pml formulation
    if (PML) {
      formulation(i).integral(det_J * J_PML_Linv*grad(dof(u(i))) , J_PML_Linv*grad(tf(u(i))) , omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+ k*k/(beta*beta) * det_J * J_PML_inv_T_M * dof(u(i)) , J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(+ im*k/beta * det_J * J_PML_Linv * grad(dof(u(i))), J_PML_inv_T_M * tf(u(i)), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(- im*k/beta * det_J * J_PML_inv_T_M * dof(u(i)), J_PML_Linv * grad(tf(u(i))), omega_pml(i), gauss, term::ProductType::Scalar);
      formulation(i).integral(- k*k/(beta*beta) * det_J * dof(u(i)), tf(u(i)), omega_pml(i), gauss);
    }
    // convected Helmholtz <-> pml formulation with gammaX=gammaY=1
    formulation(i).integral(vector< std::complex< double > >(1-Mx*Mx, -Mx*My, 0.) * grad(dof(u(i))), vector< std::complex< double > >(1., 0., 0.) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(vector< std::complex< double > >(-Mx*My, 1-My*My, 0.) * grad(dof(u(i))), vector< std::complex< double > >(0., 1., 0.) * grad(tf(u(i))), omega_phy(i), gauss);
    formulation(i).integral(dof(u(i)), vector< std::complex< double > >(-im*k*Mx,-im*k*My, 0.) * grad(tf(u(i))), omega_phy(i), gauss, term::ProductType::Scalar);
    formulation(i).integral(vector< std::complex< double > >(im*k*Mx, im*k*My, 0.) * grad(dof(u(i))), tf(u(i)), omega_phy(i), gauss);
    formulation(i).integral(- k * k * dof(u(i)), tf(u(i)), omega_phy(i), gauss);

    // point source
    formulation(i).integral(formulation.physicalSource(-1.), tf(u(i)), source(i), gauss);

    if(!PML) {
      // Sommerfeld BC
      msg::info << " - Use Sommerfeld condition as exterior ABC" << msg::endl;
      formulation(i).integral(im * k * dof(u(i)), tf(u(i)), gammaExt(i), gauss);
    }

    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i).integral( formulation.artificialSource( -g(j,i) ), tf(u(i)), sigma(i,j), gauss);
        // Contribution from the boundary terms
        formulation(i).integral( (im*k*Mn) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral( Mn * Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i).integral( Si * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral( Sti * tangent< std::complex< double > >() * grad( dof(u(i)) ), dof(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- dS * grad( dof(u(i)) ), grad( tf(u(i)) ), sigma(i,j), gauss);
      }
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigma(i,j).isEmpty()) {
        formulation(i,j).integral( dof(g(i,j)), tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral( formulation.artificialSource( g(j,i) ), tf(g(i,j)), sigma(i,j), gauss);
        // Transmission conditions terms
        formulation(i,j).integral(- (Si+Sj) * u(i) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral(- (Sti+Stj) * tangent< std::complex< double > >() * grad( u(i) ) , tf(g(i,j)), sigma(i,j), gauss);
        formulation(i,j).integral( 2. * dS * grad( u(i) ), grad( tf(g(i,j)) ), sigma(i,j), gauss);
      }
    }

    if ( Transmission == "Pade" ) {
      msg::info << " - Use Pade transmission condition of order " << padeOrder << " with rotation angle = " << alpha << "" << msg::endl;
      const double Np = 2. * padeOrder + 1.;
      const std::complex< double > exp1 = std::complex<double>(std::cos(alpha),std::sin(alpha));
      const std::complex< double > exp2 = std::complex<double>(std::cos(alpha/2.),std::sin(alpha/2.));
      const std::complex< double > expM = std::complex<double>(std::cos(-alpha), std::sin(-alpha));
      const std::complex< double > coef = 2./Np;

      for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
        const unsigned int j = topology[i][jj];

        formulation(i).integral( im * k * exp2 * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- (im*Mn*k) * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
        formulation(i).integral(- Mn*Mt * tangent< std::complex< double > >() * grad( dof(u(i)) ), tf(u(i)), sigma(i,j), gauss);
        // interface unknowns
        formulation(i,j).integral(-2.*(im * k * exp2) * u(i), tf(g(i,j)), sigma(i,j), gauss);

        // define Pade coefficients
        std::vector< std::complex< double > > c(padeOrder, 0.);
        for(unsigned int l = 0; l < padeOrder; ++l) {
          c[l] = std::tan((l + 1) * pi / Np);
          c[l] *= c[l];
        }

        // define the auxiliary fields
        std::vector< Field< std::complex< double >, Form::Form0 >* > phi;
        for(unsigned int l = 0; l < padeOrder; ++l) {
          phi.push_back(new Field< std::complex< double >, Form::Form0 >("phi_" + std::to_string(l), sigma(i,j), FunctionSpaceTypeForm0::HierarchicalH1, FEMorder));
          fieldBucket.push_back(phi.back());
        }

        // write the augmented weak form
        for(unsigned int l = 0; l < padeOrder; ++l) {
          // boundary integral terms relating the auxiliary fields
          formulation(i).integral(im * k * exp2 * coef * c[l] * dof(*phi[l]), tf(u(i)), sigma(i,j), gauss);
          formulation(i).integral(im * k * exp2 * coef * c[l] * dof(u(i)), tf(u(i)), sigma(i,j), gauss);
          // coupling of the auxiliary equations
          double epsi = 0.4*pow(k/beta,(1/3.))*pow((beta/L),2/3.);
          gmshDdm.userDefinedParameter(epsi, "epsi");
          std::complex<double> k_eps = k-im*epsi;
          //msg::info << "eps = " << std::imag(k_eps) << msg::endl;
          formulation(i).integral(- (beta*beta) * grad(dof(*phi[l])), grad(tf(*phi[l])), sigma(i,j), gauss);
          formulation(i).integral(- 2. * im * k_eps * Mt * tangent< std::complex< double > >() * grad(dof(*phi[l])), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral( (k_eps*k_eps) * (exp1 * c[l] + 1.) * dof(*phi[l]), tf(*phi[l]), sigma(i,j), gauss);
          formulation(i).integral( (k_eps*k_eps) * exp1 * (c[l] + 1.) * dof(u(i)), tf(*phi[l]), sigma(i,j), gauss);
        }
        // interfaces unknowns
        for(unsigned int l = 0; l < padeOrder; ++l) {
          formulation(i,j).integral(- 2. * (im * k * exp2) * coef * c[l] * (*phi[l]), tf(g(i,j)), sigma(i,j), gauss);
          formulation(i,j).integral(- 2. * (im * k * exp2) * coef * c[l] * u(i), tf(g(i,j)), sigma(i,j), gauss);
        }
        int Corner = 0;
        gmshDdm.userDefinedParameter(Corner, "Corner");
        if (Corner) {
          msg::info << "cross-point treatment" << msg::endl;
          if(!cornerInterface.first(i, j).isEmpty()) {
            for(unsigned int l = 0; l < padeOrder; ++l) {
              /*formulation(i,j).integral( dof( (*gCornerHABC[l].first)(i,j) ), tf( (*gCornerHABC[l].first) (i,j) ), cornerInterface.first(i, j), gauss);
              formulation(i,j).integral( formulation.artificialSource( (*gCornerHABC[l].second)(j,i) ), tf( (*gCornerHABC[l].first)(i,j) ), cornerInterface.first(i, j), gauss);
              // Corner TC
              formulation(i,j).integral(- 2.*im * k * (*phi[l]) , tf( (*gCornerHABC[l].first)(i,j) ), cornerInterface.first(i, j), gauss);

              formulation(i).integral( formulation.artificialSource( -(*gCornerHABC[l].second)(j,i) ), tf(*phi[l]), cornerInterface.first(i, j), gauss);*/
              // Boundary TC
              formulation(i).integral(- im * k * dof(*phi[l]), tf(*phi[l]), cornerInterface.first(i, j), gauss);
            }
          }
          if(!cornerInterface.second(i, j).isEmpty()) {
            for(unsigned int l = 0; l < padeOrder; ++l) {
              /*formulation(i,j).integral( dof( (*gCornerHABC[l].second)(i,j) ), tf( (*gCornerHABC[l].second)(i,j) ), cornerInterface.second(i, j), gauss);
              formulation(i,j).integral( formulation.artificialSource( (*gCornerHABC[l].first)(j,i) ), tf( (*gCornerHABC[l].second)(i,j) ), cornerInterface.second(i, j), gauss);
              // Corner TC
              formulation(i,j).integral(- 2.*im * k * (*phi[l]) , tf( (*gCornerHABC[l].second)(i,j) ), cornerInterface.second(i, j), gauss);

              formulation(i).integral( formulation.artificialSource( -(*gCornerHABC[l].first)(j,i) ), tf(*phi[l]), cornerInterface.second(i, j), gauss);*/
              // Boundary TC
              formulation(i).integral(- im * k * dof(*phi[l]), tf(*phi[l]), cornerInterface.second(i, j), gauss);
            }
          }
        } // end corner treatment
      } // end loop topology j
    } // end formulation
  } // end loop subdomains

  // Solve DDM
  double tolerence = 1e-8;
  int maxIter = 200;
  formulation.pre();
  formulation.solve("gmres", tolerence, maxIter);
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    save(+u(i), omega(i),"u_"+std::to_string(i));
  }

  // monodomain solution
  Domain omegaMono, gammaExtMono;
  Domain sourceMono = Domain(0,999);
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    omegaMono |= omega(i);
    gammaExtMono |= gammaExt(i);
  }

  gmshfem::field::Field< std::complex< double >, Form::Form0 > uMono("uMono", omegaMono | sourceMono, FunctionSpaceTypeForm0::HierarchicalH1, FEMorder);
  gmshfem::problem::Formulation< std::complex< double > > monodomain("HelmholtzFlow");

  monodomain.integral(det_J * J_PML_Linv*grad(dof(uMono)) , J_PML_Linv*grad(tf(uMono)) , omegaMono, gauss, term::ProductType::Scalar);
  monodomain.integral(+ k*k/(beta*beta) * det_J * J_PML_inv_T_M * dof(uMono) , J_PML_inv_T_M * tf(uMono), omegaMono, gauss, term::ProductType::Scalar);
  monodomain.integral(+ im*k/beta * det_J * J_PML_Linv * grad(dof(uMono)), J_PML_inv_T_M * tf(uMono), omegaMono, gauss, term::ProductType::Scalar);
  monodomain.integral(- im*k/beta * det_J * J_PML_inv_T_M * dof(uMono), J_PML_Linv * grad(tf(uMono)), omegaMono, gauss, term::ProductType::Scalar);
  monodomain.integral(- k*k/(beta*beta) * det_J * dof(uMono), tf(uMono), omegaMono, gauss);
  // point source
  monodomain.integral(-1., tf(uMono), sourceMono, gauss);
  if (!PML) {
    // Sommerfeld BC
    msg::info << " - Use Sommerfeld condition as exterior ABC" << msg::endl;
    monodomain.integral(im * k * dof(uMono), tf(uMono), gammaExtMono, gauss);
  }

  monodomain.pre();
  monodomain.assemble();
  monodomain.solve();
  save(uMono, omegaMono,"uMono");

  // Monodomain L2 error
  double numMono = 0., denMono = 0.;
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    std::complex< double > denLocal = integrate(pow(abs(uMono), 2), omega_phy(i), gauss);
    std::complex< double > numLocal = integrate(pow(abs(uMono - u(i)), 2), omega_phy(i), gauss);
    numMono += numLocal.real();
    denMono += denLocal.real();
    msg::info << "Local monodomain L2 error = " << sqrt(numLocal.real() / denLocal.real()) << " on subdomain " << i << msg::endl;
  }
  gmshfem::msg::info << "ddm-monodomain L2 error = " << std::sqrt(numMono/denMono) << gmshfem::msg::endl;

  // L2 error
  double num = 0., den = 0.;
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
    std::complex< double > denLocal = integrate(pow(abs(*solution), 2), omega_phy(i), gauss);
    std::complex< double > numLocal = integrate(pow(abs(*solution - u(i)), 2), omega_phy(i), gauss);
    num += numLocal.real();
    den += denLocal.real();
    msg::info << "Local analytic L2 error = " << std::sqrt(numLocal.real() / denLocal.real()) << " on subdomain " << i << msg::endl;
  }
  gmshfem::msg::info << "ddm-analytic L2 error = " << std::sqrt(num / den) << gmshfem::msg::endl;

  std::complex< double > denmono = integrate(pow(abs(*solution), 2), omegaPhy, gauss);
  std::complex< double > nummono = integrate(pow(abs(*solution - uMono), 2), omegaPhy, gauss);
  gmshfem::msg::info << "monodomain-analytic L2 error = " << std::sqrt(nummono / denmono) << gmshfem::msg::endl;
  msg::warning << "TODO: the computation of the error should remove the one-ring neighbourhood to the source ! " << msg::endl;

  return 0;
}
