#include "CompleteMesh.h"
#include "Crustal.h"
#include "Mesh.h"

#include "gmsh.h"

#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/DistributedField.h>
#include <gmshfem/GmshFem.h>
#include <gmshfem/Message.h>

#include <optional>

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;
using namespace gmshddm::mpi;

using namespace gmshfem;
using namespace gmshfem::domain;
using namespace gmshfem::equation;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;

#include <cstring>
#include <fstream>
#include <sstream>

#include "Monitors.h"
#include "OO2Configs.h"
#include "MonoDomain.h"
#include "OneSourceConvStudy.h"

std::string gauss = "Gauss8";
PetscScalar im(0, 1);


static gmshfem::field::DistributedField< PetscScalar, Form::Form0 > projectCrustalSlowness(const example::AbstractMesh &myMesh, std::optional<std::pair<int, int>> saveLocation = std::nullopt)
{
  auto rank = mpi::getMPIRank();
  auto omega = myMesh.getOmega(rank);
  auto overlap = myMesh.getOmegaOverlap(rank);
  gmshfem::field::DistributedField< PetscScalar, Form::Form0 > slowness("s", omega, overlap, FunctionSpaceTypeForm0::HierarchicalH1, 1);

  gmshfem::problem::Formulation< PetscScalar > formulation("slownessProj");
  auto vCrustal = example::OBS_Crustal::getInterpolation();

  formulation.integral(dof(slowness), tf(slowness), omega | overlap, gauss);
  formulation.integral(-static_cast<PetscReal> (1.0) / vCrustal, tf(slowness), omega | overlap, gauss);
  formulation.pre();
  formulation.preDistributed();
  formulation.assemble();
  formulation.solveDistributed(gmshfem::system::DISTRIBUTED_SOLVE_TYPE::RAS, false);

  if (saveLocation.has_value()) {
    // Serialize
    std::string path = "slowness_" + std::to_string(saveLocation->first) + "_" + std::to_string(saveLocation->second) + ".bin";
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
      gmshfem::msg::error << "Could not open file " << path << gmshfem::msg::endl;
    }
    else {
      for (auto& [_, val]: slowness) {
        file.write(reinterpret_cast<const char*>(&val), sizeof(PetscReal));
      }
    }
  }

  return slowness;
}

void logDofSplit(const example::AbstractMesh& mesh, int rank, std::string name, int order) {
  auto omega = mesh.getOmega(rank);
  auto overlap = mesh.getOmegaOverlap(rank);
  gmshfem::field::DistributedField< PetscScalar, Form::Form0 > dummyField("dummy", omega, overlap, FunctionSpaceTypeForm0::HierarchicalH1, order);
  gmshfem::problem::Formulation< PetscScalar > formulation("dummyProj");
  formulation.integral(dof(dummyField), tf(dummyField), omega | overlap, gauss);
  formulation.pre();
  auto [owned, interface, shared, _] = dummyField.computeDofsSubsets();

  gmshfem::common::CSVio outOwned(name + "_owned");
  gmshfem::common::CSVio outInterface(name + "_interface");
  gmshfem::common::CSVio outShared(name + "_shared");

  for (auto dof: owned) {
    outOwned << dof->numType() << dof->entity() << gmshfem::csv::endl;
  }
  for (auto dof: interface) {
    outInterface << dof->numType() << dof->entity() << gmshfem::csv::endl;
  }
  for (auto dof: shared) {
    outShared << dof->numType() << dof->entity() << gmshfem::csv::endl;
  }
 
}

static gmshfem::field::DistributedField< PetscScalar, Form::Form0 > deserializeSlowness(const example::AbstractMesh &myMesh, std::pair<int, int> saveLocation)
{
  auto rank = mpi::getMPIRank();
  auto omega = myMesh.getOmega(rank);
  auto overlap = myMesh.getOmegaOverlap(rank);
  gmshfem::field::DistributedField< PetscScalar, Form::Form0 > slowness("s", omega, overlap, FunctionSpaceTypeForm0::HierarchicalH1, 1);
  gmshfem::problem::Formulation< PetscScalar > formulation("slownessProj");

  // Dummy integral to get prepro
  formulation.integral(dof(slowness), tf(slowness), omega | overlap, gauss);
  formulation.pre();
  //formulation.preDistributed();
  std::string path = "slowness_" + std::to_string(saveLocation.first) + "_" + std::to_string(saveLocation.second) + ".bin";
  std::ifstream file(path, std::ios::binary);
  for (auto& [dof, val]: slowness) {
    PetscReal realVal;
    file.read(reinterpret_cast<char*>(&realVal), sizeof(PetscReal));
    val = realVal;
  }


  return slowness;
}

void solveORAS(const example::AbstractMesh &myMesh, const AbstractOO2Config& config, gmshfem::function::ScalarFunction< PetscScalar > k, int order, gmshfem::system::DISTRIBUTED_SOLVE_TYPE type = gmshfem::system::DISTRIBUTED_SOLVE_TYPE::ORAS)
{
  // ORAS
  auto rank = mpi::getMPIRank();
  auto omega = myMesh.getOmega(rank);
  auto overlap = myMesh.getOmegaOverlap(rank);
  auto gamma = myMesh.getGamma(rank);
  auto overlapBnd = myMesh.getOverlapBoundary(rank);
  auto gammaOvlp = myMesh.getGammaOverlap(rank);
  auto topology = myMesh.getOverlappingTopologyOnPartition(rank);

  /*std::vector<int> fakeTopology;
  for (size_t r = 0; r < mpi::getMPISize(); ++r) {
    if (r != rank) {
      fakeTopology.push_back(r);
    }
  }*/

  for(unsigned r = 0; r < mpi::getMPISize(); ++r) {
    if(r == rank && topology) {
      gmshfem::msg::info << "Topology on rank " << rank << " : " << gmshfem::msg::endl;
      for(auto t : *topology) {
        gmshfem::msg::info << " - " << t << gmshfem::msg::endl;
      }
    }
    gmshddm::mpi::barrier();
  }

  gmshfem::field::DistributedField< PetscScalar, Form::Form0 > u_oras("u", omega, overlap, FunctionSpaceTypeForm0::HierarchicalH1, order);
  gmshfem::problem::Formulation< PetscScalar > formulation("helmholtzORAS");

  auto S = config.coefs(k).S;
  auto dS = config.coefs(k).dS;


  formulation.integral(grad(dof(u_oras)), grad(tf(u_oras)), omega | overlap, gauss);
  formulation.integral(-k * k * dof(u_oras), tf(u_oras), omega | overlap, gauss);
  formulation.integral(-im * k * dof(u_oras), tf(u_oras), gamma | gammaOvlp, gauss); // ABC
  formulation.integral(-S * dof(u_oras), tf(u_oras), overlapBnd, gauss); // ABC as transmission condition
  formulation.integral(+dS * grad(dof(u_oras)), grad(tf(u_oras)), overlapBnd, gauss); // ABC as transmission condition
  int srcIdx = 0;
  for(const auto &src : myMesh.getAllSources()) {
    formulation.setCurrentRHS(srcIdx);
    // Physical source
    //if(rank == src.first) {
      formulation.integral(-1, tf(u_oras), src, gauss);
    //}
    srcIdx++;
  }
  const auto verbosity = gmshfem::common::Options::instance()->verbose;
  gmshfem::common::Options::instance()->verbose = 0;
  formulation.pre();
  gmshfem::common::Options::instance()->verbose = verbosity;
  formulation.preDistributed(topology);
  gmshfem::common::Options::instance()->verbose = 0;
  formulation.assemble();
  gmshfem::common::Options::instance()->verbose = verbosity;
  formulation.forceCholesky(true);

  //formulation.infoMemoryDistributed(false);
  //formulation.infoMemoryDistributed(true);
  formulation.solveAllDistributed(type, false);
  formulation.loadSolution(0);
  //save(u_oras, omega, "sol_oras_" + std::to_string(rank));
}




void solveOSM(const example::AbstractMesh &myMesh, gmshfem::function::ScalarFunction<PetscScalar> k, const AbstractOO2Config& config, int order, bool preOnly = false)
{
  auto ndom = myMesh.nDom();
  Subdomain omega(ndom);
  Subdomain gammaOut(ndom);
  Interface sigma(ndom);
  auto rank = mpi::getMPIRank();

  for(unsigned d = 0; d < ndom; ++d) {
    omega(d) = myMesh.getOmega(d);
    gammaOut(d) = myMesh.getGamma(d);
    for(auto pair : myMesh.getNonOverlappingInterfaces(d)) {
      gmshfem::msg::debug << "Adding interface " << d << " -> " << pair.first << gmshfem::msg::endl;
      sigma(d, pair.first) = pair.second;
    }
  }

    //gmshfem::post::save(ScalarFunction<double>(2.0), gammaOut(rank), "border_" + std::to_string(rank), "msh");
    //gmshfem::post::save(ScalarFunction<double>(1.0), sigma(rank, 1-rank), "one_" + std::to_string(rank), "msh");
    //gmshfem::post::save(ScalarFunction<double>(1.0), sigma(1-rank, rank), "two_" + std::to_string(rank), "msh");

  auto topology = myMesh.genTopology();
  mpi::barrier();
  if (rank == 0)
    gmshfem::msg::info << "Starting OSM." << gmshfem::msg::endl;
  mpi::barrier();
  SubdomainField< PetscScalar, Form::Form0 > u("u", omega | gammaOut, FunctionSpaceTypeForm0::HierarchicalH1, order);
  InterfaceField< PetscScalar, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);

  gmshddm::problem::Formulation< PetscScalar > formulation("Helmholtz", topology);
  formulation.addInterfaceField(g);

  auto S = config.coefs(k).S;
  auto dS = config.coefs(k).dS;

  for(unsigned int i = 0; i < ndom; ++i) {
    /*if (!mpi::isItMySubdomain(i)) {
      continue;
    }*/
    // VOLUME TERMS
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), gammaOut(i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(-S * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      formulation(i).integral(dS * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);
      //formulation(i).integral(beta / k * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);
      //formulation.artificialSourceTerm(formulation(i).integral(-g(j, i), tf(u(i)), sigma(i, j), gauss));
            formulation.algebraicArtificialSourceTerm(formulation(i).integral(-dof(g(i, j)), tf(u(i)), sigma(i, j), gauss));

    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      //formulation.artificialSourceTerm(formulation(i, j).integral(g(j, i), tf(g(i, j)), sigma(i, j), gauss));
      formulation.algebraicArtificialSourceTerm(formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss));


      formulation(i).integral(2. * S * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(-2. * dS * grad(dof(u(i))), grad(tf(g(i, j))), sigma(i, j), gauss);
      //formulation.universalSourceTerm(formulation(i, j).integral(-2.0 * beta/k * grad(u(i)), grad(tf(g(i, j))), sigma(i, j), gauss));

    }
  }


  int srcIdx = 0;
  for(const auto &src : myMesh.getAllSources()) {
    for(unsigned int i = 0; i < ndom; ++i) {
      formulation(i).setCurrentRHS(srcIdx);
      formulation.physicalSourceTerm(formulation(i).integral(-1, tf(u(i)), src, gauss));
    }
    srcIdx++;
  }


  formulation.pre(false);
  if (preOnly) {
    return;
  }
  formulation.assemble();

  formulation.solveAllAlgebraically(1e-4, 500, true, false);


  auto [nnz, numInt, MBtot] = formulation.getNumNNZandIntegers(rank);
  double MB = (double)nnz * sizeof(PetscScalar) / 1e6;
  gmshfem::common::Memory mem(nnz * sizeof(PetscScalar) + numInt * sizeof(PetscInt));
  gmshfem::msg::info << "Rank " << rank << " has " << nnz << " nonzeros and " << numInt << " integers. That's a memory of " << mem << "."<< gmshfem::msg::endl;
  bool shouldSave = false;
  formulation.loadSolution(0);
  if(shouldSave) {
    save(u(rank), omega(rank), "sol_osm_rank_" + std::to_string(mpi::getMPIRank()));
  }
  /*if(shouldSave) {
    save(u.buildUnifiedField(), u.getLocalDomain(), "sol_rank_" + std::to_string(mpi::getMPIRank()));
  }*/
}


struct AbstractSourceFiller {
  virtual ~AbstractSourceFiller() = default;
  virtual void fill(std::vector< std::tuple< double, double, double > >& src, double Lx, double Ly, double Lz, double lcWater, int numLc) = 0;
};

struct DefaultSourceFiller : public AbstractSourceFiller {
  void fill(std::vector< std::tuple< double, double, double > >& src, double Lx, double Ly, double Lz, double lcWater, int numLc) override {
    src.clear();
    std::vector<double> xs = {0.175, 0.275, 0.395, 0.475, 0.575, 0.675, 0.775, 0.855};
    std::vector<double> ys = {0.175, 0.275, 0.395, 0.475, 0.575, 0.675, 0.775, 0.855};
    for (unsigned i = 0; i < xs.size(); ++i) {
      xs[i] = xs[i] * Lx;
      ys[i] = ys[i] * Ly;
    }
    for (int i = 0; i < xs.size(); ++i) {
      for (int j = 0; j < ys.size(); ++j) {
        src.push_back({xs[i], ys[j], Lz - 100});
      }
    }

  }
};

struct CloseSourcesFiller : public AbstractSourceFiller {
  void fill(std::vector< std::tuple< double, double, double > >& src, double Lx, double Ly, double Lz, double lcWater, int numLc) override {
    src.clear();
    double xmid = Lx / 2;
    double ymid = Ly / 2;
    std::vector< double > xs;
    std::vector< double > ys;
    for(int i = -4; i < 3; ++i) {
      xs.push_back(xmid + (i + 0.5) * lcWater * numLc);
      ys.push_back(ymid + (i + 0.5) * lcWater * numLc);
    }
    for (int i = 0; i < xs.size(); ++i) {
      for (int j = 0; j < ys.size(); ++j) {
        src.push_back({xs[i], ys[j], Lz - 100});
      }
    }
  }
};

struct LineSourceFiller : public AbstractSourceFiller {
  void fill(std::vector< std::tuple< double, double, double > >& src, double Lx, double Ly, double Lz, double lcWater, int numLc) override {
    src.clear();
    const int maxSrc = 64;
    double step = lcWater * numLc;
    for (int i = 0; i < maxSrc; ++i) {
      double y = Ly * 0.5 + (i - maxSrc / 2) * step;
      if (y < 0 || y > Ly) {
        throw std::runtime_error("Source y out of bounds at i = " + std::to_string(i) + " y = " + std::to_string(y));
      }
      src.push_back({Lx / 2, y, Lz - 100});
    }
  }
};


int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);
  auto rank = mpi::getMPIRank();

  double lambda = 0.2;
  gmshDdm.userDefinedParameter(lambda, "lambda");
  double G = 5;
  gmshDdm.userDefinedParameter(G, "G");
  double freq = 0.5;
  constexpr double pi = 3.14159265358979323846;
  gmshDdm.userDefinedParameter(freq, "freq");

  example::Geometry geo;

  int order = 1;
  double v0 = 1500; // Water in m/s
  gmshDdm.userDefinedParameter(order, "order");

  geo.nx = 2;
  geo.ny = 2;
  geo.nz = 2;
  geo.Lx = 20.0e3;
  geo.Ly = 102e3;
  geo.Lz = 28.3e3;
  gmshDdm.userDefinedParameter(geo.nx, "nx");
  gmshDdm.userDefinedParameter(geo.ny, "ny");
  gmshDdm.userDefinedParameter(geo.nz, "nz");
  unsigned ndom = geo.nx * geo.ny * geo.nz;
  gmshDdm.userDefinedParameter(ndom, "ndom");

  const double lcwater = v0 / (freq * G);
  bool closeSources = false;
  int numLc = 1;
  gmshDdm.userDefinedParameter(closeSources, "closeSources");
  gmshDdm.userDefinedParameter(numLc, "numLc");

  std::vector< double > xs = {0.175, 0.275, 0.395, 0.475, 0.575, 0.675, 0.775, 0.855};
  std::vector< double > ys = {0.175, 0.275, 0.395, 0.475, 0.575, 0.675, 0.775, 0.855};
  for (unsigned i = 0; i < xs.size(); ++i) {
    xs[i] = xs[i] * geo.Lx;
    ys[i] = ys[i] * geo.Ly;
  }

  if (closeSources) {
    xs.clear();
    ys.clear();
    double xmid = geo.Lx / 2;
    double ymid = geo.Ly / 2;
    for(int i = -4; i < 3; ++i) {
      xs.push_back(xmid + (i + 0.5) * lcwater * numLc);
      ys.push_back(ymid + (i + 0.5) * lcwater * numLc);

      if(xs.back() < 0 || xs.back() > geo.Lx) {
        throw std::runtime_error("Source x out of bounds");
      }
      if(ys.back() < 0 || ys.back() > geo.Ly) {
        throw std::runtime_error("Source y out of bounds");
      }
    }
  }

  std::vector< std::tuple< double, double, double > > sources;
  for(double x : xs) {
    for(double y : ys) {
      sources.push_back({x, y, geo.Lz - 100});
    }
  }


  gmshfem::msg::print << "xs and ys size after : " << xs.size() << " " << ys.size() << gmshfem::msg::endl;
  std::unique_ptr<AbstractSourceFiller> sourceFiller;
  std::string sourceType = "default";
  gmshDdm.userDefinedParameter(sourceType, "sourceType");
  if (sourceType == "default") {
    sourceFiller = std::make_unique<DefaultSourceFiller>();
  } else if (sourceType == "close") {
    sourceFiller = std::make_unique<CloseSourcesFiller>();
  } else if (sourceType == "line") {
    sourceFiller = std::make_unique<LineSourceFiller>();
  } else {
    gmshfem::msg::error << "Unknown source type: " << sourceType << gmshfem::msg::endl;
    return 1;
  }
  xs.clear();

  sourceFiller->fill(sources, geo.Lx, geo.Ly, geo.Lz, lcwater, numLc);


  if (rank == 0) gmshfem::msg::info << "Number of sources: " << sources.size() << gmshfem::msg::endl;
  mpi::barrier();

  std::string meshName = "mesh";
  bool saveMesh = false;
  gmshDdm.userDefinedParameter(saveMesh, "saveMesh");
  // Hack: gmshDdm doesn't return bool for userDefinedParameter
  auto& gmshFem = *gmshfem::common::GmshFem::currentInstance();

  std::string meshType = "box";
  gmshDdm.userDefinedParameter(meshType, "meshType");
  bool useAdaptive = false;
  gmshDdm.userDefinedParameter(useAdaptive, "useAdaptive");

  std::unique_ptr< example::AbstractMesh > mesh;
  bool mustGenerate = true;
  bool loadMesh = false;
  gmshDdm.userDefinedParameter(loadMesh, "loadMesh");

  std::string mode = "oras";
  gmshDdm.userDefinedParameter(mode, "mode");

  bool coarseBeforePartition = false;
  gmshDdm.userDefinedParameter(coarseBeforePartition, "coarseBeforePartition");

  if(loadMesh) {
    mustGenerate = false;
    if (rank == 0) gmshfem::msg::info << "Loading mesh" << gmshfem::msg::endl;
  }
  if(mustGenerate && rank == 0) {
    // Define mesh step, independantly of the partition type
    std::variant< double, example::AbstractMesh::DensityCallback > lc = v0 / (freq * G);
    if(rank == 0) gmshfem::msg::info << "Default lc is set to " << v0 / (freq * G) << gmshfem::msg::endl;
    if(useAdaptive) {
      example::OBS_Crustal::setFrequencyAndG(freq, G);
      lc = example::OBS_Crustal::callback;
    }
    if(meshType == "box") {
      if (coarseBeforePartition)
        gmshfem::msg::warning << "Coarse before partitioning is not implemented yet for box mesh, using default lc" << gmshfem::msg::endl;
      gmshfem::msg::info << "Creating Box mesh with adaptive meshing set to: " << (useAdaptive ? "yes (crustal)" : "no") << gmshfem::msg::endl;
      example::CartesianBoxesMesh myMesh(geo, lc, 1, sources, meshName);
      gmshfem::msg::info << "Creating Box - Done" << gmshfem::msg::endl;
      myMesh.serialize(meshName + ".txt");
      myMesh.saveSplittedMesh(meshName + "_splitted");
    }
    else if(meshType == "crustal") {
      gmshfem::msg::info << "Creating Crustal with adaptive meshing set to: " << (useAdaptive ? "yes (crustal)" : "no") << gmshfem::msg::endl;
      example::CompleteMesh::generate("crustal", lc, sources, ndom, coarseBeforePartition);
      gmshfem::msg::info << "Creating Crustal mesh - Done" << gmshfem::msg::endl;
    }
    else {
      gmshfem::msg::error << "Unknown mesh type: " << meshType << gmshfem::msg::endl;
      return 1;
    }
  }
  mpi::barrier();
  

  // Load mesh
  if(meshType == "box") {
    std::string meshFullPath;
    std::string meshMshPath;
    std::string meshTxtPath;
    gmshDdm.userDefinedParameter(meshFullPath, "meshFullPath");

    meshMshPath = meshFullPath + meshName + ".msh";
    meshTxtPath = meshFullPath + meshName + ".txt";

    meshMshPath = meshFullPath + meshName + "_splitted_" + std::to_string(mpi::getMPIRank()) + ".msh";
    for(unsigned i = 0; i < mpi::getMPISize(); ++i) {
      if(mpi::isItMySubdomain(i)) {
        gmsh::merge(meshMshPath);
      }
    }

    mesh = std::make_unique< example::CartesianBoxesMesh >(meshTxtPath);
  }
  else if(meshType == "crustal") {
    mesh = std::make_unique< example::CompleteMesh >("crustal", ndom, std::nullopt, false);
  }
  else {
    gmshfem::msg::error << "Unknown mesh type: " << meshType << gmshfem::msg::endl;
    return 1;
  }

  if(ndom != mpi::getMPISize()) {
    if (mode == "log_one_rank") {
      int rankToLog;
      gmshDdm.userDefinedParameter(rankToLog, "rankToLog");
      gmshfem::msg::info << "Doing log of rank " << rankToLog << gmshfem::msg::endl;
      gmsh::clear();
      mesh = std::make_unique< example::CompleteMesh >("crustal", ndom, rankToLog, false);
      logDofSplit(*mesh, rankToLog, "low_order_rank_" + std::to_string(rankToLog), order);
      return 0;
    }
    gmshfem::msg::info << "Number of domains does not match the number of MPI processes, returning." << gmshfem::msg::endl;
    return 0;
  }

  std::vector< std::unique_ptr< AbstractOO2Config > > configs;
  configs.push_back(std::make_unique< TaylorOrderTwo >("oo2_alpha_pi_2", 3.1415 / 2));
  configs.push_back(std::make_unique< TaylorOrderTwo >("oo2_alpha_pi_2_90p", 0.9 * 3.1415 / 2));
  configs.push_back(std::make_unique< TaylorOrderTwo >("oo2_alpha_pi_2_80p", 0.8 * 3.1415 / 2));
  configs.push_back(std::make_unique< TaylorOrderTwo >("oo2_alpha_pi_2_50p", 0.5 * 3.1415 / 2));
  configs.push_back(std::make_unique< TaylorOrderTwo >("oo2_alpha_pi_2_110p", 1.1 * 3.1415 / 2));
  configs.push_back(std::make_unique< TaylorOrderTwo >("oo2_alpha_0", 0));

  if(mpi::getMPIRank() == 0)
    gmshfem::msg::info << "Mode: " << mode << gmshfem::msg::endl;

  gmshfem::field::DistributedField< PetscScalar, Form::Form0 > slowness;
  ScalarFunction< PetscScalar > k;
  bool heterogenous = false;
  gmshDdm.userDefinedParameter(heterogenous, "heterogenous");
  if(heterogenous) {
    bool loadSerialized = false;
    gmshDdm.userDefinedParameter(loadSerialized, "loadSerialized");
    if (!loadSerialized) {
      slowness = projectCrustalSlowness(*mesh, std::make_pair<int,int>(rank, ndom));
    }
    else {
      slowness = deserializeSlowness(*mesh, std::make_pair<int,int>(rank, ndom));
    }
    k = freq * 2 * 3.1415 * slowness;
  }
  else {
    k = freq * 2 * 3.1415 / v0;
  }

  if(mode == "oras") {
    solveORAS(*mesh, TaylorOrderTwo("oo2_basic", pi*0.5), k, order, system::DISTRIBUTED_SOLVE_TYPE::ORAS);
  }
  else if(mode == "direct") {
    solveORAS(*mesh, TaylorOrderZero("oo0_basic", 0.0), k, order, gmshfem::system::DISTRIBUTED_SOLVE_TYPE::DIRECT);
  }
  else if(mode == "osm") {
    //auto k = 0.5 * 2 * 3.1415 / example::OBS_Crustal::getInterpolation();
    bool preOnly = false;
    gmshDdm.userDefinedParameter(preOnly, "preOnly");
    solveOSM(*mesh, k, TaylorOrderTwo("oo2_alpha_pi_2", 3.1415 / 2), order, preOnly);
  }
  /*else if(mode == "pade_test") {
    auto solBasic = solveSingleMonoDomain(myMesh, k, order);
    auto solPade = solveSingleMonoDomainHABC(myMesh, k, order, PadeCoefs(4, 0.8, order));
    if (mpi::getMPIRank() == 0)
      save(solBasic - solPade, myMesh.getOmegaAll(), "deltaPade");
  }*/
  else if(mode == "oras_conv") {
    std::string postfix = "_ndom_" + std::to_string(ndom);
    //auto monoSol = solveSingleMonoDomain(*mesh, k, order);
    //auto directSol = solveSingleORAS(*mesh, k, TaylorOrderZero("oo0_alpha_0" + postfix, 0.0), order, std::nullopt);
    //solveSingleORAS(*mesh, k, TaylorOrderZero("oo0_alpha_pi_2" + postfix, 3.1415/2), order, directSol);
    //solveSingleORAS(*mesh, k, TaylorOrderTwo("oo2_alpha_pi_2" + postfix, 3.1415/2), order, directSol);
    //solveSingleORAS(*mesh, k, TaylorOrderTwo("oo2_alpha_0" + postfix, 0), order, directSol);
    //solveOSMOnce(*mesh, k, TaylorOrderTwo("oo2_alpha_pi_2" + postfix, 3.1415 / 2), order, order, directSol.value());
    //solveOSMOnce(*mesh, k, TaylorOrderTwo("oo2_alpha_0" + postfix, 0), order, order, directSol.value());
    //solveOSMOnce(*mesh, k, TaylorOrderZero("oo0_alpha_pi_2" + postfix, 3.1415 / 2), order, order, directSol.value());
    //solveOSMOnce(*mesh, k, TaylorOrderZero("oo0_alpha_0" + postfix, 0), order, order, directSol.value());
  }
  else if (mode == "angle_optimization_oras" || mode == "angle_optimization_osm") {
    std::string postfix = "_ndom_" + std::to_string(ndom);
    auto sol = solveSingleORAS(*mesh, k, TaylorOrderZero("ref", 0.0), order, std::nullopt);
    std::string angle_names[] = {
      "0.0_pi",
      "0.1_pi",
      "0.2_pi",
      "0.3_pi",
      "0.4_pi",
      "0.5_pi"
      /*"2.5_pi",
      //"0.1_pi_neg",
      "0.2_pi_neg",
      //"0.3_pi_neg",
      //"0.4_pi_neg",
      "0.5_pi_neg",*/
    };
    constexpr double angles[] = {
      0.0 * pi,
      0.1 * pi,
      0.2 * pi,
      0.3 * pi,
      0.4 * pi,
      0.5 * pi/*
      2.5 * pi,
      //-0.1 * pi,
      -0.2 * pi,
      //-0.3 * pi
      //-0.4 * pi,
      -0.5 * pi*/
    };
    for (int i = 0; i < sizeof(angles)/sizeof(double); ++i) {
      if(mode == "angle_optimization_oras") {
        solveSingleORAS(*mesh, k, TaylorOrderZero("oo0_alpha_" + angle_names[i] + postfix, angles[i]), order, sol);
        solveSingleORAS(*mesh, k, TaylorOrderZeroReal("oo0_real_alpha_" + angle_names[i] + postfix, angles[i]), order, sol);
        solveSingleORAS(*mesh, k, TaylorOrderTwo("oo2_alpha_" + angle_names[i] + postfix, angles[i]), order, sol);
      }
      else {
        //solveOSMOnce(*mesh, k, "oo2_alpha_" + angle_names[i] + postfix, angles[i], true, order, order, sol.value());
        solveOSMOnce(*mesh, k, TaylorOrderTwo("oo2_alpha_" + angle_names[i] + postfix, angles[i]), order, order, sol.value());
        solveOSMOnce(*mesh, k, TaylorOrderZero("oo0_alpha_" + angle_names[i] + postfix, angles[i]), order, order, sol.value());
      }
    }
  }

  else if(mode == "osm_conv") {
    //auto sol = solveSingleORAS(myMesh, k, order, std::nullopt);
    //for(unsigned nhabc = 1; nhabc <= 8; ++nhabc)
    //  solveOSMOncePade(myMesh, k, PadeCoefs(nhabc, 0.5, order), order, order, sol.value());

    for(auto &confPtr : configs) {
      for(int gorder = order; gorder <= order; ++gorder) {
        //solveOSMOnce(myMesh, k, *confPtr, order, gorder, sol.value());
      }
    }
  }
  else if(mode == "do_nothing") {
    logDofSplit(*mesh, rank, "low_order_rank_" + std::to_string(rank), order);
    if(mpi::getMPIRank() == 0)
      gmshfem::msg::info << "Doing nothing" << gmshfem::msg::endl;
  }
  else
    throw gmshfem::common::Exception("Invalid mode : " + mode);


  return 0;
}
