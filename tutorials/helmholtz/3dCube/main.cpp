#include "gmsh.h"
#include "CompleteMesh.h"

#include <sys/stat.h>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <mpi.h>

#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshddm/Options.h>
#include <gmshfem/Message.h>
#include <gmshfem/gmshfemDefines.h>
#include <gmshfem/Timer.h>

#ifdef HAVE_OPENMP
#include <omp.h>
#endif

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

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);
  double pi = 3.14159265359;

  unsigned int nDom = 3;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  double Lx = 5;
  double Ly = 5;
  double Lz = 5;
  double lc = 0.2;
  double k = 2 * pi;
  int order = 1;
  int savesolution = 1;
  int bSaveFunct = 0;
  int fullmesh = 0;
  std::string iopath = ".";
  std::string backend = "none";
  gmshDdm.userDefinedParameter(Lx, "Lx");
  gmshDdm.userDefinedParameter(Ly, "Ly");
  gmshDdm.userDefinedParameter(Lz, "Lz");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(order, "order");
  std::string gauss = "Gauss" + std::to_string(2 * order + 1);
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(backend, "backend");
  gmshDdm.userDefinedParameter(savesolution, "saveSolution");
  gmshDdm.userDefinedParameter(iopath, "iopath");
  gmshDdm.userDefinedParameter(bSaveFunct, "saveFunction");
  gmshDdm.userDefinedParameter(fullmesh, "fullmesh");

  const bool saveSolution = (savesolution != 0);
  const bool saveFunction = (bSaveFunct != 0);
  const bool fullMesh = (fullmesh != 0);

  GPUBackendType selectedBackend;
  if (backendMap.find(backend) != backendMap.end()) {
    selectedBackend = backendMap.at(backend);
    gmshfem::msg::info << "Using backend: " << backend << gmshfem::msg::endl;
  } else {
    gmshfem::msg::error << "Unknown backend: " << backend << gmshfem::msg::endl;
    return 1;
  }

  struct stat sb;
  if (iopath != "." && stat(iopath.c_str(), &sb) != 0)
    iopath = ".";

  // Mesh files are named <iopath>/crustal_<Lx>[_ns<N>][_rb][_2lvl][_np<ranks>]_<nDom>_<order>[_rank<r>].msh
  std::string meshName = iopath + "/crustal_" + std::to_string(Lx);

  // -numSources N puts N point sources in the mesh (default 1: the source of the single-GPU runs).
  // N > 1: first N points of a n x n x n lattice (n = ceil(cbrt N)), mesh named _ns<N>
  int numSources = 1;
  gmshDdm.userDefinedParameter(numSources, "numSources");
  // -numRhs n keeps only the first n sources of the mesh as right-hand sides (default: all), so every n runs on the same mesh
  int numRhs = 0;
  gmshDdm.userDefinedParameter(numRhs, "numRhs");
  // -blockSolve also sends a single RHS through the multi-RHS solver (gpugmres), so n = 1 is comparable to n >= 2
  int blockSolve = 0;
  gmshDdm.userDefinedParameter(blockSolve, "blockSolve");
  if(numSources < 1 || numRhs < 0 || numRhs > numSources)
    throw std::runtime_error("need 1 <= numSources and 0 <= numRhs <= numSources");
  std::vector< std::tuple< double, double, double > > sources;
  if(numSources == 1)
    sources.emplace_back(Lx * 0.5, Ly * 0.5, 0.1);
  else {
    int n = 1;
    while(n * n * n < numSources)
      ++n;
    for(int i = 0; i < n && (int)sources.size() < numSources; ++i)
      for(int j = 0; j < n && (int)sources.size() < numSources; ++j)
        for(int l = 0; l < n && (int)sources.size() < numSources; ++l)
          sources.emplace_back(Lx * (i + 0.5) / n, Ly * (j + 0.5) / n, Lz * (l + 0.5) / n);
    meshName += "_ns" + std::to_string(numSources);
  }
  bool genMeshOnly = false;
  gmshDdm.userDefinedParameter(genMeshOnly, "genMeshOnly");

  bool loadMesh = false;
  gmshDdm.userDefinedParameter(loadMesh, "loadMesh");

  // METIS algorithm (gmsh Mesh.MetisAlgorithm): 1 = recursive bisection, 2 = K-way.
  // K-way leaves many empty subdomains and uneven interfaces when there are few elements per subdomain.
  int metisAlgorithm = 1;
  gmshDdm.userDefinedParameter(metisAlgorithm, "metisAlgorithm");
  // Keep K-way meshes under their old name, never reload one partitioned with the other algorithm
  if(metisAlgorithm == 1)
    meshName += "_rb";
  // -twoLevel 1: rank 0 splits the mesh into one part per rank, each rank splits its part into its subdomains
  int twoLevel = 0;
  gmshDdm.userDefinedParameter(twoLevel, "twoLevel");
  if(twoLevel)
    meshName += "_2lvl";
  // Also used by the ranks for the second level
  gmsh::option::setNumber("Mesh.MetisAlgorithm", metisAlgorithm);

  auto rank = mpi::getMPIRank();

  // Partitioned files are distributed according to the number of MPI processes,
  // so it must be part of the name to avoid reloading a mesh made for another -np
  const int mpiSize = mpi::getMPISize();
  if(!fullMesh)
    meshName += "_np" + std::to_string(mpiSize);

  bool mustGenerate = true;
  if(loadMesh) {
    std::string base = meshName + "_" + std::to_string(nDom) + "_" + std::to_string(order);
    int found = 1;
    if(rank == 0) {
      std::vector< std::string > missing;
      if(fullMesh) {
        if(stat((base + ".msh").c_str(), &sb) != 0)
          missing.push_back(base + ".msh (full mesh)");
      }
      else {
        for(int i = 0; i < mpiSize; ++i) {
          std::string file = base + "_rank" + std::to_string(i) + ".msh";
          if(stat(file.c_str(), &sb) != 0)
            missing.push_back(file + " (rank " + std::to_string(i) + ")");
        }
      }
      found = missing.empty();

      if(found) {
        gmshfem::msg::info << "Loading " << (fullMesh ? "full mesh " : "partitioned mesh ") << base
                           << (fullMesh ? ".msh" : "_rank*.msh (" + std::to_string(mpiSize) + " files)") << gmshfem::msg::endl;
      }
      else {
        gmshfem::msg::warning << "Cannot load mesh: " << missing.size() << " file(s) missing:" << gmshfem::msg::endl;
        for(const auto &m : missing)
          gmshfem::msg::warning << "  - " << m << gmshfem::msg::endl;
        gmshfem::msg::warning << "The mesh will be regenerated" << gmshfem::msg::endl;
      }
    }
    MPI_Bcast(&found, 1, MPI_INT, 0, MPI_COMM_WORLD); // rank 0 decides for everyone
    mustGenerate = !found;
  }
  else if(rank == 0) {
    gmshfem::msg::info << "loadMesh = 0: the mesh will be generated" << gmshfem::msg::endl;
  }

  gmshddm::common::Options::instance()->processAffinity = gmshddm::problem::ProcessAffinity::GROUPED;
  gmshddm::common::Options::instance()->nDom = nDom;

  if(mustGenerate && rank == 0) {
    example::CompleteMesh::generate(meshName, lc, std::tuple< double, double, double >(Lx, Ly, Lz), sources, nDom, order, fullMesh, twoLevel);
    gmshfem::msg::info << "Mesh generated" << gmshfem::msg::endl;
  }
  if(genMeshOnly) {
    mpi::barrier();
    return 0;
  }
  mpi::barrier();

  auto mesh = std::make_unique< example::CompleteMesh >(meshName, nDom, order, std::nullopt, fullMesh, twoLevel);
  std::vector< gmshfem::domain::Domain > rhsSources = mesh->getAllSources();
  if(numRhs > 0 && (size_t)numRhs < rhsSources.size())
    rhsSources.resize(numRhs);
  const size_t nRhs = rhsSources.size();
  if (rank == 0)
    gmshfem::msg::info << "Number of sources: " << nRhs << " (" << mesh->getAllSources().size() << " in the mesh)" << gmshfem::msg::endl;

#ifdef HAVE_OPENMP
  if(const char *nThreads = std::getenv("OMP_NUM_THREADS"))
    omp_set_num_threads(std::atoi(nThreads));
  gmshfem::msg::info << "Using " << omp_get_max_threads() << " threads" << gmshfem::msg::endl;
#endif

  gmshfem::common::Timer prePreProTimer;
  mpi::barrier();
  prePreProTimer.tick();

  Subdomain omega(nDom);
  Subdomain gammaOut(nDom);
  Interface sigma(nDom);

  for(unsigned d = 0; d < nDom; ++d) {
    omega(d) = mesh->getOmega(d);
    gammaOut(d) = mesh->getGamma(d);
    for(auto pair : mesh->getNonOverlappingInterfaces(d))
      sigma(d, pair.first) = pair.second;
  }

  auto topology = mesh->genTopology();

  mpi::barrier();

#ifdef PETSC_USE_REAL_DOUBLE
  using ScalarType = std::complex< double >;
  gmshfem::msg::info << "Using double precision" << gmshfem::msg::endl;
#else
  using ScalarType = std::complex< float >;
  gmshfem::msg::info << "Using single precision" << gmshfem::msg::endl;
#endif
  SubdomainField< ScalarType, Form::Form0 > u("u", omega | gammaOut, FunctionSpaceTypeForm0::Lagrange, order);
  InterfaceField< ScalarType, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::Lagrange, order);

  gmshddm::problem::Formulation< ScalarType > formulation("Helmholtz", topology, selectedBackend);

  ScalarType im(0., 1.);

  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);

  // 2: second-order condition below; 0: S = -ik only (harder case, more iterations)
  int tcOrder = 2;
  gmshDdm.userDefinedParameter(tcOrder, "tcOrder");
  auto alphaS = tcOrder == 0 ? ScalarType(1., 0.) : ScalarType(cos(M_PI / 4), 0.0); // 1/sqrt(2), as in section 5 of the GPU paper
  auto alphadS = ScalarType(cos(M_PI / 4), -sin(M_PI / 4));

  // k is a double; mixed complex<float> * double arithmetic is ill-formed,
  // so promote it to ScalarType before combining with the complex factors.
  const ScalarType kS(k, 0.);
  auto S = im * kS * alphaS;
  auto dS = im / (kS * ScalarType(2., 0.)) * alphadS;

  for(unsigned int i = 0; i < nDom; ++i) {
    // Volume terms
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * kS * dof(u(i)), tf(u(i)), gammaOut(i), gauss);

    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(-S * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      if(tcOrder != 0)
        formulation(i).integral(dS * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);

      formulation.algebraicArtificialSourceTerm(formulation(i).integral(-dof(g(i, j)), tf(u(i)), sigma(i, j), gauss));
    }

    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(ScalarType(2., 0.) * S * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
      if(tcOrder != 0)
        formulation(i).integral(ScalarType(-2., 0.) * dS * grad(dof(u(i))), grad(tf(g(i, j))), sigma(i, j), gauss);

      formulation.algebraicArtificialSourceTerm(formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss));
    }
  }

  int srcIdx = 0;
  for(const auto &src : rhsSources) {
    for(unsigned int i = 0; i < nDom; ++i) {
      formulation(i).setCurrentRHS(srcIdx);
      formulation.physicalSourceTerm(formulation(i).integral(-1, tf(u(i)), src, gauss));
    }
    srcIdx++;
  }

  formulation.pre();

  int iterMax = 1000000;
  gmshDdm.userDefinedParameter(iterMax, "iter");
  prePreProTimer.tock();
  double preProTime = prePreProTimer.time();
  MPI_Allreduce(MPI_IN_PLACE, &preProTime, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0)
    gmshfem::msg::info << "Prepro time: " << preProTime << " s" << gmshfem::msg::endl;

  // Unknowns of the subdomains owned by this rank, each interface dof counted once
  size_t physDofs = 0;
  for (size_t i = 0; i < nDom; ++i) {
    if (!isItMySubdomain(i))
      continue;
    physDofs += u(i).numberOfUnknownDofs();
    for (size_t j : topology[i]) {
      physDofs -= 0.5 * g(i, j).numberOfUnknownDofs();
    }
  }
  gmshfem::msg::info << "Number of physical DOFs: " << physDofs << gmshfem::msg::endl;

  // Single RHS solver (e.g. bcgs). The multi-RHS one is chosen with -ddm_ksp_type (gpugmres, gpubcgs, hpddm)
  std::string solver = "gmres";
  gmshDdm.userDefinedParameter(solver, "solver");
  if (nRhs > 1 || blockSolve)
    formulation.solveAllAlgebraically(1e-4, iterMax, true, false);
  else
    formulation.solve(solver, 1e-4, iterMax, true);

  if (saveSolution){
    auto time = std::chrono::high_resolution_clock::now();
    std::string name = iopath + "/u_" + std::to_string(mpi::getMPIRank());
    if (saveFunction){
      for(size_t src = 0; src < nRhs; ++src) {
        if (nRhs > 1 || blockSolve)
          formulation.loadSolution(src); // one column of the multi-RHS solution per source
        save(u.buildUnifiedField(), u.getLocalDomain(), nRhs > 1 ? name + "_src" + std::to_string(src) : name);
      }
    } else if (nRhs > 1 || blockSolve) { // -blockSolve keeps the solution per source, even for one
      // A single file, one source per step
      u.save(omega, name, nRhs, [&](unsigned src) { formulation.loadSolution(src); });
    } else {
      u.save(omega, name);
    }
    auto time2 = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(time2 - time).count();
    gmshfem::msg::info << "Time to save solution: " << duration << " ms" << gmshfem::msg::endl;
  }

  bool save_matrix = false;
  gmshDdm.userDefinedParameter(save_matrix, "save_iteration_matrix");
  if (save_matrix) {
    auto mat = formulation.computeMatrix();
    msg::info << "nnz = " << mat.numberOfNonZero() << ", symmetric = " << mat.isSymmetric() << ", hermitian = " << mat.isHermitian() << msg::endl;
    mat.save("Mymatrix");
    mat.saveSpyPlot("Mymatrix");
  }

  return 0;
}
