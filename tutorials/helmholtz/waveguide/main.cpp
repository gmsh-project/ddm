#include "gmsh.h"

#include <fstream>
#include <sys/stat.h>
#include <chrono>

#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include <gmshfem/gmshfemDefines.h>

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

void waveguide(const unsigned int nDom, const double l, const double L, const double lc, std::string meshName, int order = 1)
{
  if(nDom < 2) {
    gmshfem::msg::warning << "nDom should be at least equal to 2." << gmshfem::msg::endl;
    //exit(0);
  }
  gmsh::model::add("waveguide");

  const double domainSize = L / nDom;

  std::vector< std::vector< int > > borders(nDom);
  std::vector< std::vector< int > > corners(nDom);
  std::vector< int > omegas(nDom);
  std::vector< int > sigmas(nDom);

  int p[2];

  p[0] = gmsh::model::geo::addPoint(0., l, 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 0., 0., lc);

  int line = gmsh::model::geo::addLine(p[0], p[1]);
  gmsh::model::geo::addPhysicalGroup(1, {line}, 1);
  gmsh::model::setPhysicalName(1, 1, "gammaDir");

  gmsh::option::setNumber("Geometry.AutoCoherence", 0);

  for(unsigned int i = 0; i < nDom; ++i) {
    std::vector< std::pair< int, int > > extrudeEntities;
    gmsh::model::geo::extrude({std::make_pair(1, line)}, domainSize, 0., 0., extrudeEntities, {static_cast< int >((domainSize) / lc)}, std::vector< double >(), true);
    line = extrudeEntities[0].second;
    omegas[i] = extrudeEntities[1].second;
    borders[i].push_back(extrudeEntities[2].second);
    borders[i].push_back(extrudeEntities[3].second);
    sigmas[i] = line;
    if (i == 0){
      corners[i].push_back(3);
      corners[i].push_back(4);
    }
    if (i == nDom - 1){
      corners[i].push_back(corners[i - 1][2]);
      corners[i].push_back(corners[i - 1][3]);
    }
    if(i != nDom - 1 && i != 0) {
      // Special case for the second domain
      int p1;
      int p2;
      if (i == 1) {
        p1 = corners[i - 1][0];
        p2 = corners[i - 1][1];
      }
      else {
        p1 = corners[i - 1][0];
        p2 = corners[i - 1][1];
      }
      corners[i].push_back(p1);
      corners[i].push_back(p2);
      corners[i].push_back(p1 + 2);
      corners[i].push_back(p2 + 2);
    }
    
  }

  gmsh::model::geo::addPhysicalGroup(1, {line}, 2);
  gmsh::model::setPhysicalName(1, 2, "gammaInf");

  for(unsigned int i = 0; i < borders.size(); ++i) {
    gmsh::model::geo::addPhysicalGroup(1, borders[i], 100 + i);
    gmsh::model::setPhysicalName(1, 100 + i, "border_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < omegas.size(); ++i) {
    gmsh::model::geo::addPhysicalGroup(2, {omegas[i]}, i + 1);
    gmsh::model::setPhysicalName(2, i + 1, "omega_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < sigmas.size(); ++i) {
    gmsh::model::geo::addPhysicalGroup(1, {sigmas[i]}, 100000 + i);
    gmsh::model::setPhysicalName(1, 100000 + i, "sigma_" + std::to_string(i) + "_" + std::to_string(i + 1));
  }

  for(unsigned int i = 0; i < corners.size(); ++i) {
    gmsh::model::geo::addPhysicalGroup(0, corners[i], 1000000 + i);
    gmsh::model::setPhysicalName(0, 1000000 + i, "corner_" + std::to_string(i) + "_" + std::to_string(i + 1));
  }

  std::cout << "Order : " << order << std::endl;
  
  gmsh::model::geo::removeAllDuplicates();
  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
  //gmsh::model::mesh::setOrder(order);
  
  gmsh::write(meshName + ".msh");
}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  double pi = 3.14159265359;

  unsigned int nDom = 3;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  double L = 5;
  double l = 1;
  double lc = 0.02;
  double k = 2 * pi;
  double kIn = 1.;
  int order = 1;
  int gpumres = 1;
  int sparseMult = 1;
  int savesolution = 1;
  std::string iopath = ".";
  std::string backend = "none";
  int bSaveFunct = 0;
  gmshDdm.userDefinedParameter(L, "L");
  gmshDdm.userDefinedParameter(l, "l");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(kIn, "kIn");
  gmshDdm.userDefinedParameter(order, "order");
  std::string gauss = "Gauss10";
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(backend, "backend");
  gmshDdm.userDefinedParameter(gpumres, "gpumres");
  gmshDdm.userDefinedParameter(savesolution, "saveSolution");
  gmshDdm.userDefinedParameter(iopath, "iopath");
  gmshDdm.userDefinedParameter(bSaveFunct, "saveFunction");
  gmshDdm.userDefinedParameter(sparseMult, "sparseMult");

  bool useGPUMRES;
  bool useSparseMult;
  bool saveSolution;
  bool saveFunction;

  GPUBackendType selectedBackend;
  if (backendMap.find(backend) != backendMap.end()) {
    selectedBackend = backendMap.at(backend);
    gmshfem::msg::info << "Using backend: " << backend << gmshfem::msg::endl;
  } else {
    gmshfem::msg::error << "Unknown backend: " << backend << gmshfem::msg::endl;
    return 1;
  }

  if (selectedBackend != GPUBackendType::NONE) {
    useGPUMRES = (gpumres != 0);
    useSparseMult = (sparseMult != 0);
    saveSolution = (savesolution != 0);
    saveFunction = (bSaveFunct != 0);
  } else {
    useGPUMRES = false;
    useSparseMult = false;
    saveSolution = true;
    saveFunction = false;
  }

  // test iopath existance
  struct stat sb;
  if (iopath != ".") {
    if (!stat(iopath.c_str(), &sb) == 0)
      iopath = ".";
  }

  // Build geometry and mesh using gmsh API
  std::string meshName = iopath + "/WaveguideMesh";
  meshName += std::to_string(nDom);
  meshName += "-";
  meshName += std::to_string(l);
  meshName += "-";
  meshName += std::to_string(L);
  meshName += "-";
  meshName += std::to_string(lc);
  meshName += "-";
  meshName += std::to_string(order);
  std::ifstream file(meshName + ".msh");
  std::cout << "Mesh name : " << meshName << std::endl;
  if (file.fail()){
    waveguide(nDom, l, L, lc, meshName, order);
  } else {
    gmsh::open(meshName + ".msh");
  }

  //Fix ? HierarchicalH1 (didn't work)
  // gmsh::model::mesh::createEdges();
  // gmsh::model::mesh::createFaces();

  // Debut préprépro timer
  auto start = std::chrono::high_resolution_clock::now();

  // DUMP EDGE TAGS
  //gmsh::model::mesh::createEdges();

  // Define domain
  Subdomain omega(nDom);
  Subdomain gammaInf(nDom);
  Subdomain gammaDir(nDom);
  Subdomain border(nDom);
  Interface sigma(nDom);
  Subdomain corner(nDom);

  std::map< std::pair< int, int >, std::vector< std::pair<int, int> > > groupsMap;
  std::vector< std::pair<int, int> > physGroups;
  std::vector< std::vector < std::pair<int, int> > > entities;

  gmsh::model::getPhysicalGroupsEntities(physGroups, entities);

  for(unsigned int i = 0; i < physGroups.size(); ++i) {
    groupsMap[physGroups[i]] = entities[i];
  }

//#pragma omp parallel for
  for(unsigned int i = 0; i < nDom; ++i) {
    omega(i) = Domain(groupsMap[std::make_pair(2, i + 1)]);

    if(i == nDom - 1) {
      gammaInf(i) = Domain(groupsMap[std::make_pair(1, 2)]);
    }

    if(i == 0) {
      gammaDir(i) = Domain(groupsMap[std::make_pair(1, 1)]);
    }

    border(i) = Domain(groupsMap[std::make_pair(1, 100 + i)]);

    corner(i) = Domain(groupsMap[std::make_pair(0, 1000000 + i)]);

    if(i != 0) {
      sigma(i, i - 1) = Domain(groupsMap[std::make_pair(1, 100000 + i - 1)]);
    }
    if(i != nDom - 1) {
      sigma(i, i + 1) = Domain(groupsMap[std::make_pair(1, 100000 + i)]);
    }
  }

  // for(unsigned int i = 0; i < nDom; ++i) {
  //   omega(i) = Domain(2, i + 1);

  //   if(i == nDom - 1) {
  //     gammaInf(i) = Domain(1, 2);
  //   }

  //   if(i == 0) {
  //     gammaDir(i) = Domain(1, 1);
  //   }

  //   border(i) = Domain(1, 100 + i);

  //   if(i != 0) {
  //     sigma(i, i - 1) = Domain(1, 10000 + i - 1);
  //   }
  //   if(i != nDom - 1) {
  //     sigma(i, i + 1) = Domain(1, 10000 + i);
  //   }
  // }

  std::cout << "Subdomains constructed" << std::endl;

  // Define topology
  std::vector< std::vector< unsigned int > > topology(nDom);

  topology.resize(nDom);
  for(unsigned int i = 0; i < nDom; ++i) {
    if(i != 0) {
      topology[i].push_back(i - 1);
    }
    if(i != nDom - 1) {
      topology[i].push_back(i + 1);
    }
  }

  std::cout << "Topology constructed" << std::endl;

  #ifdef PETSC_USE_REAL_DOUBLE
  using ScalarType = std::complex< double >;
  std::cout << "Using double precision" << std::endl;
  #else
  using ScalarType = std::complex< float >;
  std::cout << "Using single precision" << std::endl;
  #endif
  // Create DDM formulation
  gmshddm::problem::Formulation< ScalarType > formulation("Helmholtz", topology, selectedBackend);

  // Create fields
  // TODO : Why is it HierarchicalH1 broken ???
  SubdomainField< ScalarType, Form::Form0 > u("u", omega | gammaDir | gammaInf | border | sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  //SubdomainField< ScalarType, Form::Form0 > u("u", omega | gammaDir | gammaInf | border | sigma, FunctionSpaceTypeForm0::Lagrange, order); // Takes time
  std::cout << "SubdomainField constructor done" << std::endl;
//#pragma omp parallel for
  for(unsigned int i = 0; i < nDom; ++i) {
    u(i).addConstraint(border(i), 0.);
  }
  u(0).addConstraint(gammaDir(0), sin< ScalarType >(pi * y< ScalarType >() / l));

  std::cout << "u constraints done" << std::endl;
  InterfaceField< ScalarType, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  //InterfaceField< ScalarType, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::Lagrange, order); // Ultra lent
  std::cout << "InterfaceField constructor done" << std::endl;
//#pragma omp parallel for
  for(unsigned int i = 0; i < nDom; ++i) { // Takes a lot of RAM ... ?
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      g(i, j).addConstraint(corner(i), 0.);
    }
  } // Un peu lent

  std::cout << "Corner constraint done" << std::endl;

  ScalarType im(0., 1.);

  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);

  std::cout << "Interface field constructed" << std::endl;

  // Add terms to the formulation
#pragma omp parallel for
  for(unsigned int i = 0; i < nDom; ++i) {
    // VOLUME TERMS
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), gammaInf(i), gauss);

    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      formulation(i).integral(formulation.artificialSource(-g(j, i)), tf(u(i)), sigma(i, j), gauss);

      formulation.algebraicArtificialSourceTerm(formulation(i).integral(-dof(g(i, j)), tf(u(i)), sigma(i, j), gauss));
    }

    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(formulation.artificialSource(g(j, i)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i).integral(2. * im * k * dof(u(i)), tf(g(i, j)), sigma(i, j), gauss);

      formulation.algebraicArtificialSourceTerm(formulation(i).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss));
    }
  }
  
  std::cout << "Terms added to the formulation" << std::endl; // Suprisingly fast

  auto time = std::chrono::high_resolution_clock::now();
  std::cout << "Pre-prepro time: " << std::chrono::duration_cast<std::chrono::milliseconds>(time - start).count() << " ms" << std::endl;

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

    // Stuff to get number of DOFs
  size_t physDofs = 0;
  size_t interfDofs = 0;
  for (size_t i = 0; i < nDom; ++i) {
    if (!isItMySubdomain(i))
      continue;
    physDofs += u(i).numberOfUnknownDofs();
    for (size_t j : topology[i]) {
      interfDofs += g(i, j).numberOfUnknownDofs();
    }
  }

  std::cout << "interfDofs before reduction: " << interfDofs << std::endl;
  std::cout << "physDofs before reduction: " << physDofs << std::endl;

  physDofs -= interfDofs/2;

  MPI_Allreduce(MPI_IN_PLACE, &physDofs, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  gmshfem::msg::info << "Number of physical DOFs: " << physDofs << gmshfem::msg::endl;

  formulation.solve("gmres", 1e-6, iterMax, true);

  if (saveSolution){
    gmsh::option::setNumber("PostProcessing.SaveMesh", 0.);
    gmsh::write(iopath + "/mesh.msh");
  //   int mid = nDom / 2;
  //   int array[15] = {0, 1, 2, 3, 4, mid - 2, mid - 1, mid, mid + 1, mid + 2, nDom - 5, nDom - 4, nDom - 3, nDom - 2, nDom - 1};
  // for(unsigned int i = 0; i < 15; ++i) {
  //   if(isItMySubdomain(array[i])) {
  //     save(u(array[i]), omega(array[i]), "u_" + std::to_string(array[i]));
  //     }
  //   }
    auto time = std::chrono::high_resolution_clock::now();
    if (saveFunction){
      save(u.buildUnifiedField(), u.getLocalDomain(), iopath + "/u_" + std::to_string(mpi::getMPIRank()));
    } else {
      u.save(omega, iopath + "/u_" + std::to_string(mpi::getMPIRank()));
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