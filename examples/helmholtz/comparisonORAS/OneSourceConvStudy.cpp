#include "OneSourceConvStudy.h"
#include "Monitors.h"
#include "gmshddm/MPIInterface.h"

using namespace gmshfem;
using namespace gmshfem::domain;
using namespace gmshfem::equation;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;
using namespace gmshddm;

using example::DIR;

static const PetscScalar im(0, 1);
static const std::string gauss = "Gauss10";

std::optional< gmshfem::field::DistributedField< PetscScalar, Form::Form0 > > solveSingleORAS(const example::AbstractMesh &myMesh, gmshfem::function::ScalarFunction< PetscScalar > k, std::string name, bool taylor2,  double alpha, int order, std::optional< gmshfem::function::ScalarFunction< PetscScalar > > sol)
{
  // ORAS for one RHS, compare L² with direct solve
  auto rank = mpi::getMPIRank();

  auto omega = myMesh.getOmega(rank);
  auto overlap = myMesh.getOmegaOverlap(rank);
  auto gamma = myMesh.getGamma(rank);
  auto overlapBnd = myMesh.getOverlapBoundary(rank);
  auto gammaOvlp = myMesh.getGammaOverlap(rank);
  gmshfem::field::DistributedField< PetscScalar, Form::Form0 > u_oras("u", omega | gamma, overlap | overlapBnd | gammaOvlp, FunctionSpaceTypeForm0::HierarchicalH1, order);
  gmshfem::problem::Formulation< PetscScalar > formulation("helmholtzORAS");

  gmshfem::post::save(ScalarFunction< PetscScalar >(1.0), gamma, "gamma_" + std::to_string(rank));
  gmshfem::post::save(ScalarFunction< PetscScalar >(1.0), gammaOvlp, "gammaOvlp_" + std::to_string(rank));
  gmshfem::post::save(ScalarFunction< PetscScalar >(1.0), overlapBnd, "overlapBnd_" + std::to_string(rank));

  //auto coefs = config.coefs(k);
  /*const auto& S = config.coefs(k).S;
  const auto dS = config.coefs(k).dS;
  double _alpha = 0.5 * 3.1415;
  auto myDs = im / (2.0 * k) * PetscScalar(cos(_alpha / 2), +sin(-_alpha / 2));*/
  ScalarFunction< PetscScalar > S, dS;
  if (taylor2) {
    S = im * k * cos(alpha / 2);
    dS = 0.5 * im / k * (cos(alpha/2) - sin(alpha / 2));
  }
  else {
    S = im * k * (cos(alpha/2) + im * sin(-alpha/2));
    dS = 0.0;
  }

  formulation.integral(grad(dof(u_oras)), grad(tf(u_oras)), omega | overlap, gauss);
  formulation.integral(-k * k * dof(u_oras), tf(u_oras), omega | overlap, gauss);
  formulation.integral(-im * k * dof(u_oras), tf(u_oras), gamma | gammaOvlp, gauss); // ABC
  //formulation.integral(-S * dof(u_oras), tf(u_oras), overlapBnd, gauss); // ABC as transmission condition
  if (taylor2) {
    formulation.integral(-im * k * cos(alpha/2) * dof(u_oras), tf(u_oras), overlapBnd, gauss);
    PetscScalar eia2(cos(alpha/2), -sin(alpha/2));
    formulation.integral((0.5 * eia2 * im / k) * grad(dof(u_oras)), grad(tf(u_oras)), overlapBnd, gauss); // ABC as transmission condition
  }
  else {
    PetscScalar eia2(cos(alpha/2), +sin(alpha/2));
    formulation.integral(-im * k * eia2 * dof(u_oras), tf(u_oras), overlapBnd, gauss);
  }

  int srcIdx = 0;
  for(const auto &src : myMesh.getAllSources()) {
    formulation.setCurrentRHS(srcIdx);
    formulation.integral(-1, tf(u_oras), src, gauss);
    srcIdx++;
  }

  formulation.pre();
  formulation.preDistributed();
  formulation.assemble();
  formulation.infoMemoryDistributed(false);
  formulation.infoMemoryDistributed(true);

  decltype(u_oras) sol_direct;
  bool hasSolvedDirectly = false;
  if(!sol.has_value()) {
    gmshfem::msg::print << "Enforcing rtol" << gmshfem::msg::endl;
    formulation.solverEnforceRtol(1e-8);
    formulation.solveDistributed(gmshfem::system::DISTRIBUTED_SOLVE_TYPE::ORAS, false);
    hasSolvedDirectly = true;
    sol_direct = u_oras; // Deep copy
    sol = sol_direct;
  }


  std::unique_ptr< system::AbstractMonitor > monitor = std::make_unique< MonitorL2Error >("oras_" + name, omega, sol.value(), u_oras, formulation);
  formulation.setMonitor(std::move(monitor));
  formulation.solveDistributed(gmshfem::system::DISTRIBUTED_SOLVE_TYPE::ORAS, false);
  gmshfem::post::save(u_oras, omega, "sol_oras_" + std::to_string(rank));
  gmshfem::post::save(sol.value(), omega, "ref_oras_" + std::to_string(rank));
  gmshfem::post::save(abs(u_oras - sol.value()), omega | overlap, "delta_oras_" + std::to_string(rank));

  if(!hasSolvedDirectly) {
    return std::nullopt;
  }
  else {
    return sol_direct;
  }
}


static example::DIR negateDir(example::DIR dir)
{
  switch(dir) {
    case example::DIR::NORTH:
      return example::DIR::SOUTH;
    case example::DIR::SOUTH:
      return example::DIR::NORTH;
    case example::DIR::EAST:
      return example::DIR::WEST;
    case example::DIR::WEST:
      return example::DIR::EAST;
    case example::DIR::TOP:
      return example::DIR::BOTTOM;
    case example::DIR::BOTTOM:
      return example::DIR::TOP;
  }
  throw gmshfem::common::Exception("Invalid direction");
}

void solveOSMOnce(const example::AbstractMesh &myMesh, gmshfem::function::ScalarFunction< PetscScalar > k, 
                  std::string name,
                  bool taylor2,
                  double alpha, int order, int gorder, gmshfem::function::ScalarFunction< PetscScalar > sol)
{

  using namespace gmshddm;
  using namespace gmshddm::domain;
  using namespace gmshddm::field;


  auto ndom = myMesh.nDom();
  Subdomain omega(ndom);
  Subdomain gammaOut(ndom);
  Interface sigma(ndom);

  auto rank = gmshddm::mpi::getMPIRank();
  auto gamma = myMesh.getGamma(rank);

  for(unsigned d = 0; d < ndom; ++d) {
    omega(d) = myMesh.getOmega(d);
    gammaOut(d) = myMesh.getGamma(d);
    for(auto pair : myMesh.getNonOverlappingInterfaces(d)) {
      gmshfem::msg::debug << "Adding interface " << d << " -> " << pair.first << gmshfem::msg::endl;
      sigma(d, pair.first) = pair.second;
    }
  }

  auto topology = myMesh.genTopology();
  SubdomainField< PetscScalar, Form::Form0 > u("u", omega | gammaOut, FunctionSpaceTypeForm0::HierarchicalH1, order);
  InterfaceField< PetscScalar, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, gorder);

  gmshddm::problem::Formulation< PetscScalar > formulation("Helmholtz", topology);
  formulation.addInterfaceField(g);

  //auto S = config.coefs(k).S;
  //auto dS = config.coefs(k).dS;

  for(unsigned int i = 0; i < ndom; ++i) {
    // VOLUME TERMS
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), gammaOut(i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      
      formulation.algebraicArtificialSourceTerm(formulation(i).integral(-dof(g(i, j)), tf(u(i)), sigma(i, j), gauss));

      // Taylor 0
      //formulation(i).integral(-S * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      //formulation(i).integral(dS * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);
      if(!taylor2) {
        PetscScalar eia2 = PetscScalar(cos(alpha / 2), sin(+alpha / 2));
        formulation(i).integral(-im * k * eia2 * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      }
      {
        PetscScalar eia2 = PetscScalar(cos(alpha / 2), sin(-alpha / 2));
        formulation(i).integral(im * k * cos(alpha / 2) * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
        formulation(i).integral((0.5 * eia2 * im / k) * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);
      }
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation.algebraicArtificialSourceTerm(formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss));
      //formulation(i).integral(2. * S * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
      //formulation(i).integral(-2.0 * dS * grad(dof(u(i))), grad(tf(g(i, j))), sigma(i, j), gauss);
      if(!taylor2) {
        PetscScalar eia2 = PetscScalar(cos(alpha / 2), sin(+alpha / 2));
        formulation(i).integral(2. * im * k * eia2 * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
      }
      else {
        PetscScalar eia2 = PetscScalar(cos(alpha / 2), sin(-alpha / 2));
        formulation(i).integral(2. * im * k * cos(alpha / 2) * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
        formulation(i).integral(-2.0 * (0.5 * eia2 * im / k) * grad(dof(u(i))), grad(tf(g(i, j))), sigma(i, j), gauss);
      }
    }
  }



  int srcIdx = 0;
  for(const auto &src : myMesh.getAllSources()) {
    for(unsigned int i = 0; i < ndom; ++i) {
      formulation(i).setCurrentRHS(srcIdx);
      formulation.physicalSourceTerm(formulation(i).integral(-1, tf(u(i)), src, gauss));
      for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
        const unsigned int j = topology[i][jj];
      }
    }

    srcIdx++;
  }


  formulation.pre(false);
  formulation.assemble();

  for(unsigned d = 0; d < ndom; ++d) {
    if(mpi::isItMySubdomain(d))
      gmshfem::msg::print << "Memory in domain " << d << ": " << formulation(d).getEstimatedFactorizationMemoryUsage() << gmshfem::msg::endl;
  }

  auto solver = gmshddm::problem::KSPIterativeSolver< PetscScalar >("gmres");
  std::unique_ptr< gmshfem::system::AbstractMonitor > monitor = std::make_unique< MonitorL2ErrorOSM >("ddm_field_" + std::to_string(order) + "_g_" + std::to_string(gorder) + "_" + name, omega(rank), sol, u(rank), formulation, u);
  //gmshfem::post::save(sol, omega(rank), "sol_" + std::to_string(rank));
  formulation._monitor = (std::move(monitor));
  formulation.solve(solver, 1e-6, 100, true, true);

  //save(u.buildUnifiedField(), u.getLocalDomain(), "sol_osm_rank_" + std::to_string(mpi::getMPIRank()));
  //save(abs(u.buildUnifiedField() - sol), u.getLocalDomain(), "delta_osm_" + std::to_string(rank));
}
/*
void solveOSMOncePade(const example::Mesh &myMesh, gmshfem::function::ScalarFunction< PetscScalar > k, const PadeCoefs &config, int order, int gorder, gmshfem::function::ScalarFunction< PetscScalar > sol)
{
  using namespace gmshddm;
  using namespace gmshddm::domain;
  using namespace gmshddm::field;



  auto ndom = myMesh.getGeometry().nDoms();
  Subdomain omega(ndom);
  Subdomain gammaOut(ndom);
  Interface sigma(ndom);

  auto rank = gmshddm::mpi::getMPIRank();


  for(unsigned d = 0; d < ndom; ++d) {
    omega(d) = myMesh.subdomain(d).getVolume();
    gammaOut(d) = myMesh.subdomain(d).getPhysicalBoundary();
    for(auto pair : myMesh.subdomain(d).getCoupling()) {
      sigma(d, pair.first) = pair.second;
    }
  }

  auto topology = myMesh.genTopology();
  SubdomainField< PetscScalar, Form::Form0 > u("u", omega | gammaOut, FunctionSpaceTypeForm0::HierarchicalH1, order);
  InterfaceField< PetscScalar, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, gorder);

  gmshddm::problem::Formulation< PetscScalar > formulation("Helmholtz", topology);
  formulation.addInterfaceField(g);

  auto IdxToDir = [&myMesh](unsigned i, unsigned j) {
    int xi = myMesh.getGeometry().getIndexX(i);
    int yi = myMesh.getGeometry().getIndexY(i);
    int zi = myMesh.getGeometry().getIndexZ(i);
    int xj = myMesh.getGeometry().getIndexX(j);
    int yj = myMesh.getGeometry().getIndexY(j);
    int zj = myMesh.getGeometry().getIndexZ(j);
    if(xi == xj) {
      if(yi == yj) {
        if(zi == zj + 1) {
          return DIR::BOTTOM;
        }
        else if(zi == zj - 1) {
          return DIR::TOP;
        }
      }
      else if(zi == zj) {
        if(yi == yj + 1) {
          return DIR::SOUTH;
        }
        else if(yi == yj - 1) {
          return DIR::NORTH;
        }
      }
    }
    else if(yi == yj) {
      if(zi == zj) {
        if(xi == xj + 1) {
          return DIR::WEST;
        }
        else if(xi == xj - 1) {
          return DIR::EAST;
        }
      }
    }

    throw gmshfem::common::Exception("Invalid domain pair " + std::to_string(i) + " " + std::to_string(j));
  };

  using FieldT = gmshfem::field::Field< PetscScalar, Form::Form0 >;
  std::vector<std::map<DIR, std::unique_ptr<FieldT>>> bu(ndom); // Lagrange multiplier Bu with B the HABC
  std::vector<std::map<DIR, std::vector<std::unique_ptr<FieldT>>>> uHABC(ndom); // Lagrange multiplier Bu with B the HABC

  for(unsigned int i = 0; i < ndom; ++i) {
    // VOLUME TERMS
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), gammaOut(i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      auto dir = IdxToDir(i, j);
      bu[i][dir] = std::make_unique<FieldT>("Bu", sigma(i, j), FunctionSpaceTypeForm0::HierarchicalH1, order);
      auto& v = *bu[i][dir];
      // Add the LM as normal derivative
      formulation(i).integral(-dof(v), tf(u(i)), sigma(i, j), gauss);

      formulation(i).integral(dof(v), tf(v), sigma(i, j), gauss);
      formulation(i).integral(-im * k * config.eitheta2 *  dof(u(i)), tf(v), sigma(i, j), gauss);

      // Add Auxiliary fields
      for(unsigned int m = 0; m < config.N; ++m) {
        uHABC[i][dir].push_back(std::make_unique<FieldT>("uHABC" + std::to_string(m), sigma(i, j), FunctionSpaceTypeForm0::HierarchicalH1, order));
        auto& uH = *uHABC[i][dir].back();
        // CHECK COEFFICIENTS
        formulation(i).integral(im * k * config.eitheta2 * 2. / config.M * config.c[m] * dof(u(i)), tf(v), sigma(i,j), gauss);
        formulation(i).integral(im * k * config.eitheta2 * 2. / config.M * config.c[m] * dof(uH), tf(v), sigma(i,j), gauss);

        formulation(i).integral(grad(dof(uH)), grad(tf(uH)), sigma(i,j), gauss);
        formulation(i).integral(-k * k * (config.eitheta * config.c[m] + 1.) * dof(uH), tf(uH), sigma(i, j), gauss);
        formulation(i).integral(-k * k * config.eitheta * (config.c[m] + 1.) * dof(u(i)), tf(uH), sigma(i, j), gauss);

        for (const auto& dom: myMesh.subdomain(i).getEdges(dir)) {
          //formulation(i).integral(im * k * config.eitheta2 * dof(uH), tf(uH), dom, gauss);
          formulation(i).integral(im * k * dof(uH), tf(uH), dom, gauss);
          //gmshfem::post::save(x<double>(), dom, "edge_" + std::to_string(counter++) + "_rank_" + std::to_string(rank));
        }
        
      }
      
      // Artificial source
      formulation.artificialSourceTerm(formulation(i).integral(-g(j, i), tf(u(i)), sigma(i, j), gauss));

    // INTERFACE TERMS
      formulation(i, j).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation.artificialSourceTerm(formulation(i, j).integral(g(j, i), tf(g(i, j)), sigma(i, j), gauss));
      formulation.universalSourceTerm(formulation(i, j).integral(2. * v, tf(g(i, j)), sigma(i, j), gauss));
    }
  }

  int srcIdx = 0;
  const auto &src = myMesh.getSrc()[0];
  for(unsigned int i = 0; i < ndom; ++i) {
    formulation(i).setCurrentRHS(srcIdx);
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i, j).setCurrentRHS(srcIdx);
    }
  }
  // Physical source
  if(mpi::isItMySubdomain(src.first)) {
    formulation(src.first).setCurrentRHS(srcIdx);
    formulation.physicalSourceTerm(formulation(src.first).integral(-1, tf(u(src.first)), src.second, gauss));
  }


  formulation.pre(false);
  formulation.assemble();

  for(unsigned d = 0; d < ndom; ++d) {
    if(mpi::isItMySubdomain(d))
      gmshfem::msg::print << "Memory in domain " << d << ": " << formulation(d).getEstimatedFactorizationMemoryUsage() << gmshfem::msg::endl;
  }

  auto solver = gmshddm::problem::KSPIterativeSolver< PetscScalar >("gmres");
  std::unique_ptr< gmshfem::system::AbstractMonitor > monitor = std::make_unique< MonitorL2ErrorOSM >("ddm_pade_" + std::to_string(config.N), omega(rank), sol, u(rank), formulation);
  gmshfem::post::save(sol, omega(rank), "sol_" + std::to_string(rank));
  solver.setMonitor(std::move(monitor));
  formulation.solve(solver, 1e-4, 100, true, false);
  //gmshfem::post::save(u(rank), omega(rank), "solddm_" + std::to_string(rank));

  bool shouldSave = true;
  if(shouldSave) {
    save(u.buildUnifiedField(), u.getLocalDomain(), "sol_rank_" + std::to_string(mpi::getMPIRank()));
  }
}
*/