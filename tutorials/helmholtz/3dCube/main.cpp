#include "gmsh.h"
#include "CompleteMesh.h"

#include <cstdio>
#include <fstream>
#include <sys/stat.h>
#include <chrono>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>
#include <mpi.h>

#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include <gmshfem/gmshfemDefines.h>
#include <gmshfem/Timer.h>
#include <gmshfem/Message.h>
#include <gmshddm/Options.h>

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
  double kIn = 1.;
  int order = 1;
  int gpumres = 1;
  int sparseMult = 1;
  int savesolution = 1;
  int fullmesh = 0;
  std::string iopath = ".";
  std::string backend = "none";
  int bSaveFunct = 0;
  gmshDdm.userDefinedParameter(Lx, "Lx");
  gmshDdm.userDefinedParameter(Ly, "Ly");
  gmshDdm.userDefinedParameter(Lz, "Lz");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(kIn, "kIn");
  gmshDdm.userDefinedParameter(order, "order");
  std::string gauss = "Gauss10";
  gauss = "Gauss" + std::to_string(2*order + 1);
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(backend, "backend");
  gmshDdm.userDefinedParameter(gpumres, "gpumres");
  gmshDdm.userDefinedParameter(savesolution, "saveSolution");
  gmshDdm.userDefinedParameter(iopath, "iopath");
  gmshDdm.userDefinedParameter(bSaveFunct, "saveFunction");
  gmshDdm.userDefinedParameter(sparseMult, "sparseMult");
  gmshDdm.userDefinedParameter(fullmesh, "fullmesh");

  bool useGPUMRES;
  bool useSparseMult;
  bool saveSolution;
  bool saveFunction;
  bool fullMesh;

  GPUBackendType selectedBackend;
  if (backendMap.find(backend) != backendMap.end()) {
    selectedBackend = backendMap.at(backend);
    gmshfem::msg::info << "Using backend: " << backend << gmshfem::msg::endl;
  } else {
    gmshfem::msg::error << "Unknown backend: " << backend << gmshfem::msg::endl;
    return 1;
  }

  saveSolution = (savesolution != 0);

  if (selectedBackend != GPUBackendType::NONE) {
    useGPUMRES = (gpumres != 0);
    useSparseMult = (sparseMult != 0);
    saveFunction = (bSaveFunct != 0);
  } else {
    useGPUMRES = false;
    useSparseMult = false;
    saveFunction = false;
  }

  fullMesh = (fullmesh != 0);

  // test iopath existance
  struct stat sb;
  if (iopath != ".") {
    if (!stat(iopath.c_str(), &sb) == 0)
      iopath = ".";
  }

  // // Build geometry and mesh using gmsh API
  std::string meshName = iopath + "/crustal";
  // Temp fix for batch jobs -- TODO Make mesh reading not suck
  meshName += "_";
  meshName += std::to_string(Lx);
  // meshName += std::to_string(nDom);
  // meshName += "-";
  // meshName += std::to_string(l);
  // meshName += "-";
  // meshName += std::to_string(L);
  // meshName += "-";
  // meshName += std::to_string(lc);
  // meshName += "-";
  // meshName += std::to_string(order);
  // std::ifstream file(meshName + ".msh");
  // if (file.fail()){
  //   waveguide(nDom, l, L, lc, meshName, order);
  // } else {
  //   gmsh::open(meshName + ".msh");
  // }

  // -numSources N puts N point sources in the mesh (default 1: the source of the single-GPU runs).
  // N > 1: first N points of a k x k x k lattice (k = ceil(cbrt N)), mesh named _ns<N>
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
    sources.emplace_back(Lx*0.5, Ly*0.5, 0.1);
  else {
    int k = 1;
    while(k * k * k < numSources)
      ++k;
    for(int i = 0; i < k && (int)sources.size() < numSources; ++i)
      for(int j = 0; j < k && (int)sources.size() < numSources; ++j)
        for(int l = 0; l < k && (int)sources.size() < numSources; ++l)
          sources.emplace_back(Lx * (i + 0.5) / k, Ly * (j + 0.5) / k, Lz * (l + 0.5) / k);
    meshName += "_ns" + std::to_string(numSources);
  }
  bool genMeshOnly = false;
  gmshDdm.userDefinedParameter(genMeshOnly, "genMeshOnly");

  std::unique_ptr< example::AbstractMesh > mesh;
  bool mustGenerate = true;
  
  bool loadMesh = false;
  gmshDdm.userDefinedParameter(loadMesh, "loadMesh");

  // METIS algorithm (gmsh Mesh.MetisAlgorithm): 1 = recursive bisection, 2 = K-way.
  // K-way leaves many empty subdomains and uneven interfaces when there are few elements per subdomain.
  int metisAlgorithm = 1;
  gmshDdm.userDefinedParameter(metisAlgorithm, "metisAlgorithm");
  // Keep K-way meshes under their old name, never reload one partitioned with the other algorithm
  if(metisAlgorithm == 1)
    meshName += "_rb";

  auto rank = mpi::getMPIRank();

  // Partitioned files are distributed according to the number of MPI processes,
  // so it must be part of the name to avoid reloading a mesh made for another -np
  const int mpiSize = mpi::getMPISize();
  if(!fullMesh)
    meshName += "_np" + std::to_string(mpiSize);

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
    gmsh::option::setNumber("Mesh.MetisAlgorithm", metisAlgorithm);
    // Define mesh step, independantly of the partition type
    example::CompleteMesh::generate(meshName, lc, std::tuple<double, double, double>(Lx, Ly, Lz), sources, nDom, order, fullMesh, false); //false -> Coarse before partition idk what it does
    std::cout << "Rank " << rank << " has finished generating mesh" << std::endl;
  }
  if(genMeshOnly) {
    mpi::barrier();
    return 0;
  }

    
  mpi::barrier();
  
  
  mesh = std::make_unique< example::CompleteMesh >(meshName, nDom, order, std::nullopt, fullMesh);
  std::vector< gmshfem::domain::Domain > rhsSources = mesh->getAllSources();
  if(numRhs > 0 && (size_t)numRhs < rhsSources.size())
    rhsSources.resize(numRhs);
  const size_t nRhs = rhsSources.size();
  if (rank == 0)
    gmshfem::msg::info << "Number of sources: " << nRhs << " (" << mesh->getAllSources().size() << " in the mesh)" << gmshfem::msg::endl;

  // Debut préprépro timer

  omp_set_num_threads(std::stoi(std::getenv("OMP_NUM_THREADS"))); // Hardcoded but idk wtf is happening

  std::cout << "Using " << omp_get_max_threads() << " threads" << std::endl;

  gmshfem::common::Timer prePreProTimer;
  mpi::barrier();
  prePreProTimer.tick();

  Subdomain omega(nDom);
  Subdomain gammaOut(nDom);
  Interface sigma(nDom);

  for(unsigned d = 0; d < nDom; ++d) {
    omega(d) = mesh->getOmega(d);
    gammaOut(d) = mesh->getGamma(d);
    for(auto pair : mesh->getNonOverlappingInterfaces(d)) {
      gmshfem::msg::debug << "Adding interface " << d << " -> " << pair.first << gmshfem::msg::endl;
      sigma(d, pair.first) = pair.second;
    }
  }

  auto topology = mesh->genTopology();

  mpi::barrier();

  std::cout << "Topology constructed" << std::endl;

  // Create fields
  // TODO : Why is it HierarchicalH1 broken ???
  #ifdef PETSC_USE_REAL_DOUBLE
  using ScalarType = std::complex< double >;
  std::cout << "Using double precision" << std::endl;
  #else
  using ScalarType = std::complex< float >;
  std::cout << "Using single precision" << std::endl;
  #endif
  //SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | gammaDir | gammaInf | border | sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  
  //SubdomainField< ScalarType, Form::Form0 > u("u", omega | gammaOut, FunctionSpaceTypeForm0::HierarchicalH1, order);
  SubdomainField< ScalarType, Form::Form0 > u("u", omega | gammaOut, FunctionSpaceTypeForm0::Lagrange, order); // Takes time
  std::cout << "SubdomainField constructor done" << std::endl;

  //InterfaceField< ScalarType, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order); // Ultra lent
  InterfaceField< ScalarType, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::Lagrange, order); // Ultra lent
  std::cout << "InterfaceField constructor done" << std::endl;

  // Create DDM formulation
  gmshddm::problem::Formulation< ScalarType > formulation("Helmholtz", topology, selectedBackend);

  ScalarType im(0., 1.);

  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);

  auto alphaS = ScalarType(cos(M_PI / 4), 0.0); // 1/sqrt(2), as in section 5 of the GPU paper (was 0.7)
  auto alphadS = ScalarType(cos(M_PI / 4), -sin(M_PI / 4));

  // k is a double; mixed complex<float> * double arithmetic is ill-formed,
  // so promote it to ScalarType before combining with the complex factors.
  const ScalarType kS(k, 0.);
  auto S = im * kS * alphaS;
  auto dS = im / (kS * ScalarType(2., 0.)) * alphadS;

  // Add terms to the formulation
//#pragma omp parallel for
  for(unsigned int i = 0; i < nDom; ++i) {
    // VOLUME TERMS
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * kS * dof(u(i)), tf(u(i)), gammaOut(i), gauss);

    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(-S * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      formulation(i).integral(dS * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);

      formulation.algebraicArtificialSourceTerm(formulation(i).integral(-dof(g(i, j)), tf(u(i)), sigma(i, j), gauss));
    }

    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(ScalarType(2., 0.) * S * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);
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
  
  std::cout << "Terms added to the formulation" << std::endl; // Suprisingly fast

  // Solve the DDM formulation
  formulation.pre();
  /*if (!formulation.checkSameMVPonOnes(1)) {
    gmshfem::msg::error << "The MVPs are not the same on both MVPs." << gmshfem::msg::endl;
    //auto mat = formulation.computeMatrix();
    //mat.save("Mymatrix");
    exit(0);
  }
  if (!formulation.checkCorrectMMP(1)) {
    gmshfem::msg::error << "The MMPs are not the same on both MVPs." << gmshfem::msg::endl;
    //auto mat = formulation.computeMatrix();
    //mat.save("Mymatrix");
    exit(0);
  }*/

  /*gmshfem::msg::print << "Printing key" << gmshfem::msg::endl;
  for (unsigned int i = 0; i < nDom; ++i) {
    for (unsigned j : topology[i]) {
      gmshfem::msg::print << "i = " << i << ", j = " << j << gmshfem::msg::endl;
      for (auto [dofptr, val]: g(i,j))
        gmshfem::msg::print << "dof " << dofptr->numDof() << " has type " << dofptr->numType() % GMSHFEM_DOF_FIELD_OFFSET << " and entity " << dofptr->entity() << gmshfem::msg::endl;
    }
    gmshfem::msg::print << "-------" << gmshfem::msg::endl;
  }*/
  int iterMax = 1000000;
  gmshDdm.userDefinedParameter(iterMax, "iter");
  prePreProTimer.tock();
  double preProTime = prePreProTimer.time();
  MPI_Allreduce(MPI_IN_PLACE, &preProTime, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0)
    gmshfem::msg::info << "Prepro time: " << preProTime << " s" << gmshfem::msg::endl;

  // Stuff to get number of DOFs
  size_t physDofs = 0;
  for (size_t i = 0; i < nDom; ++i) {
    if (!isItMySubdomain(i))
      continue;
    physDofs += u(i).numberOfUnknownDofs();
    for (size_t j : topology[i]) {
      physDofs -= 0.5* g(i, j).numberOfUnknownDofs();
    }
  }

   //MPI_Allreduce(MPI_IN_PLACE, &physDofs, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  gmshfem::msg::info << "Number of physical DOFs: " << physDofs << gmshfem::msg::endl;

  if (nRhs > 1 || blockSolve)
    formulation.solveAllAlgebraically(1e-4, iterMax, true, false);
  else
    formulation.solve("gmres", 1e-4, iterMax, true);

  if (saveSolution){
    // gmsh::option::setNumber("PostProcessing.SaveMesh", 0.);
    // gmsh::write(iopath + "/mesh.msh");
  //   int mid = nDom / 2;
  //   int array[15] = {0, 1, 2, 3, 4, mid - 2, mid - 1, mid, mid + 1, mid + 2, nDom - 5, nDom - 4, nDom - 3, nDom - 2, nDom - 1};
  // for(unsigned int i = 0; i < 15; ++i) {
  //   if(isItMySubdomain(array[i])) {
  //     save(u(array[i]), omega(array[i]), "u_" + std::to_string(array[i]));
  //     }
  //   }
    auto time = std::chrono::high_resolution_clock::now();
    std::string name = iopath + "/u_" + std::to_string(mpi::getMPIRank());
    if (saveFunction){
      for(size_t src = 0; src < nRhs; ++src) {
        if (nRhs > 1 || blockSolve)
          formulation.loadSolution(src); // Une colonne de _volumeSols par source
        save(u.buildUnifiedField(), u.getLocalDomain(), nRhs > 1 ? name + "_src" + std::to_string(src) : name);
      }
    } else if (nRhs > 1 || blockSolve) { // -blockSolve keeps the solution per source, even for one
      // Un seul fichier, une source par step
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
