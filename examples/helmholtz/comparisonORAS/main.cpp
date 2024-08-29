#include "Mesh.h"

#include "gmsh.h"

#include <gmshddm/Formulation.h>
#include <gmshddm/FormulationTester.h>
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

std::string gauss = "Gauss10";
std::complex< double > im(0, 1);

struct TrilinearDataField {
  std::vector< double > x, y, z;
  std::vector< std::vector< std::vector< std::complex< double > > > > data;
  ScalarFunction<std::complex<double>> velocity;
};

static TrilinearDataField readSalt(const std::string &filename = "../salt.dat")
{
  // Read the velocity map
  std::ifstream file("../salt.dat", std::ios::binary);
  TrilinearDataField field;
  auto& x = field.x;
  auto& y = field.y;
  auto& z = field.z;
  auto& data = field.data;

  unsigned int Nx = 0, Ny = 0, Nz = 0;
  file.read((char *)&Nx, sizeof(unsigned int));
  file.read((char *)&Ny, sizeof(unsigned int));
  file.read((char *)&Nz, sizeof(unsigned int));
  if(gmshddm::mpi::getMPIRank() == 0) {
    gmshfem::msg::info << "Reading: Nx = " << Nx << ", Ny = " << Ny << ", Nz = " << Nz << "." << gmshfem::msg::endl;
  }

  x.resize(Nx);
  y.resize(Ny);
  z.resize(Nz);
  file.read((char *)&x[0], Nx * sizeof(double));
  file.read((char *)&y[0], Ny * sizeof(double));
  file.read((char *)&z[0], Nz * sizeof(double));
  for(unsigned int i = 0; i < Nz; ++i) {
    z[i] += 4180.;
  }

  // Hack to avoid problem at the boundaries
  x[0] -= 1e-3;
  y[0] -= 1e-3;
  z[0] -= 1e-3;
  x[Nx - 1] += 1e-3;
  y[Ny - 1] += 1e-3;
  z[Nz - 1] += 1e-3;

  data.resize(Nx, std::vector< std::vector< std::complex< double > > >(Ny, std::vector< std::complex< double > >(Nz)));
  std::vector< double > dataRaw(Nx * Ny * Nz);
  file.read((char *)&dataRaw[0], Nx * Ny * Nz * sizeof(double));

  for(unsigned int k = 0; k < Nz; ++k) {
    for(unsigned int j = 0; j < Ny; ++j) {
      for(unsigned int i = 0; i < Nx; ++i) {
        data[i][j][k] = dataRaw[k * Nx * Ny + j * Nx + i];
      }
    }
  }
  file.close();

  const double min = *std::min_element(dataRaw.begin(), dataRaw.end());
  const double max = *std::max_element(dataRaw.begin(), dataRaw.end());
  const double xMin = *std::min_element(x.begin(), x.end());
  const double xMax = *std::max_element(x.begin(), x.end());
  const double yMin = *std::min_element(y.begin(), y.end());
  const double yMax = *std::max_element(y.begin(), y.end());
  const double zMin = *std::min_element(z.begin(), z.end());
  const double zMax = *std::max_element(z.begin(), z.end());
  if(gmshddm::mpi::getMPIRank() == 0) {
    gmshfem::msg::info << "min = " << min << ", max = " << max << gmshfem::msg::endl;
    gmshfem::msg::info << "xMin = " << xMin << ", xMax = " << xMax << gmshfem::msg::endl;
    gmshfem::msg::info << "yMin = " << yMin << ", yMax = " << yMax << gmshfem::msg::endl;
    gmshfem::msg::info << "zMin = " << zMin << ", zMax = " << zMax << gmshfem::msg::endl;
  }

  field.velocity = gmshfem::function::trilinearInterpolation< std::complex< double > >(&x, &y, &z, &data);

  return field;
}

void solveORAS(const example::Mesh &myMesh, gmshfem::function::ScalarFunction<std::complex<double>> k, int order, gmshfem::system::DISTRIBUTED_SOLVE_TYPE type = gmshfem::system::DISTRIBUTED_SOLVE_TYPE::ORAS)
{
  // ORAS
  auto rank = mpi::getMPIRank();
  auto omega = myMesh.subdomain(rank).getVolume();
  auto overlap = myMesh.subdomain(rank).getOverlapVolume();
  auto gamma = myMesh.subdomain(rank).getPhysicalBoundary();
  auto overlapBnd = myMesh.subdomain(rank).getOverlapVolumeBoundary();
  gmshfem::field::DistributedField< std::complex< double >, Form::Form0 > u_oras("u", omega, overlap, FunctionSpaceTypeForm0::HierarchicalH1, order);
  gmshfem::problem::Formulation< std::complex< double > > formulation("helmholtzORAS");


  formulation.integral(grad(dof(u_oras)), grad(tf(u_oras)), omega | overlap, gauss);
  formulation.integral(-k * k * dof(u_oras), tf(u_oras), omega | overlap, gauss);
  formulation.integral(-im * k * dof(u_oras), tf(u_oras), gamma, gauss); // ABC
  formulation.integral(-im * k * dof(u_oras), tf(u_oras), overlapBnd, gauss); // ABC as transmission condition
  int srcIdx = 0;
  for(const auto &src : myMesh.getSrc()) {
    formulation.setCurrentRHS(srcIdx);
    // Physical source
    if(rank == src.first) {
      formulation.integral(-1, tf(u_oras), src.second, gauss);
    }
    srcIdx++;
  }

  formulation.pre();
  formulation.preDistributed();
  formulation.assemble();
  formulation.solveAllDistributed(type, false);
}




void solveOSM(const example::Mesh &myMesh, gmshfem::function::ScalarFunction<std::complex<double>> k, const AbstractOO2Config& config, int order)
{
  auto ndom = myMesh.getGeometry().nDoms();
  Subdomain omega(ndom);
  Subdomain gammaOut(ndom);
  Interface sigma(ndom);

  for(unsigned d = 0; d < ndom; ++d) {
    omega(d) = myMesh.subdomain(d).getVolume();
    gammaOut(d) = myMesh.subdomain(d).getPhysicalBoundary();
    for(auto pair : myMesh.subdomain(d).getCoupling()) {
      sigma(d, pair.first) = pair.second;
    }
  }

  auto topology = myMesh.genTopology();
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | gammaOut, FunctionSpaceTypeForm0::HierarchicalH1, order);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);

  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);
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
  for(const auto &src : myMesh.getSrc()) {
    for(unsigned int i = 0; i < ndom; ++i) {
      formulation(i).setCurrentRHS(srcIdx);
      for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
        const unsigned int j = topology[i][jj];
        //formulation(i, j).setCurrentRHS(srcIdx);
      }
    }
    // Physical source
    if(mpi::isItMySubdomain(src.first)) {
      formulation(src.first).setCurrentRHS(srcIdx);
      formulation.physicalSourceTerm(formulation(src.first).integral(-1, tf(u(src.first)), src.second, gauss));
    }
    srcIdx++;
  }


  formulation.pre(true);

  for(unsigned d = 0; d < ndom; ++d) {
    if(mpi::isItMySubdomain(d))
      gmshfem::msg::print << "Memory in domain " << d << ": " << formulation(d).getEstimatedFactorizationMemoryUsage() << gmshfem::msg::endl;
  }

  formulation.solveAllAlgebraically(1e-4, 500, true, false);
  bool shouldSave = true;
  /*if(shouldSave) {
    save(u.buildUnifiedField(), u.getLocalDomain(), "sol_rank_" + std::to_string(mpi::getMPIRank()));
  }*/
}



int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);

  double lambda = 0.2;
  gmshDdm.userDefinedParameter(lambda, "lambda");
  double G = 5;
  gmshDdm.userDefinedParameter(G, "G");
  double lc = lambda / G;
  gmshDdm.userDefinedParameter(lc, "lc");

  example::Geometry geo;

  int order = 1;
  gmshDdm.userDefinedParameter(order, "order");
  gmshfem::function::ScalarFunction<std::complex<double>> rc2 = pow(x<std::complex<double>>() - 0.5, 2) + pow(y<std::complex<double>>() - 0.5, 2);
  double d = 0.1;
  double deltak = 1;
  gmshDdm.userDefinedParameter(d, "d");
  gmshDdm.userDefinedParameter(deltak, "deltak");
  //gmshfem::function::ScalarFunction<std::complex<double>> k = 2 * 3.1415 / lambda * (1.0 + deltak * exp(-rc2 / (d * d)));
  //gmshfem::function::ScalarFunction<std::complex<double>> k = 2 * 3.1415 / lambda * (1.0 + deltak * z<std::complex<double>>() + exp(-rc2 / (d * d)));

  //gmshfem::function::ScalarFunction<std::complex<double>> k = 2 * 3.1415 / lambda * (1.0 + deltak * sin (3.1415 * 8 * z<std::complex<double>>()));


  geo.nx = 2;
  geo.ny = 2;
  geo.nz = 2;
  geo.Lx = 13500;
  geo.Ly = 13500;
  geo.Lz = 4180;
  lc = 100;
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(geo.nx, "nx");
  gmshDdm.userDefinedParameter(geo.ny, "ny");
  gmshDdm.userDefinedParameter(geo.nz, "nz");

  std::vector< double > xs = {0.175, 0.275, 0.395, 0.475, 0.575, 0.675, 0.775, 0.855};
  std::vector< double > ys = {0.175, 0.275, 0.395, 0.475, 0.575, 0.675, 0.775, 0.855};  
  for (unsigned i = 0; i < xs.size(); ++i) {
    xs[i] = xs[i] * geo.Lx;
    ys[i] = ys[i] * geo.Ly;
  }
  std::vector< std::tuple< double, double, double > > sources;
  for(double x : xs) {
    for(double y : ys) {
      sources.push_back({x, y, geo.Lz - 100});
    }
  }
  //sources.resize(1);

  gmshfem::msg::print << "Number of sources: " << sources.size() << gmshfem::msg::endl;
  std::string meshName = "mesh";
  bool saveMesh = false;
  gmshDdm.userDefinedParameter(saveMesh, "saveMesh");

  // Hack: gmshDdm doesn't return bool for userDefinedParameter
  auto& gmshFem = *gmshfem::common::GmshFem::currentInstance();
  // Create mesh if no mesh to read OR explicitly asked to save it
  if (!gmshFem.userDefinedParameter(meshName, "meshName") || saveMesh)
  {
    if(mpi::getMPIRank() == 0) {
      gmshfem::msg::print << "Creating mesh" << gmshfem::msg::endl;
      example::Mesh myMesh(geo, lc, 1, sources, meshName);
      gmshfem::msg::print << "Creating mesh - Done" << gmshfem::msg::endl;

      myMesh.serialize(meshName + ".txt");
      myMesh.saveSplittedMesh(meshName + "_splitted");
      //gmshfem::post::save(k, myMesh.getOmegaAll(), "k");

      /*for (unsigned i = 0; i < myMesh.getGeometry().nDoms(); ++i) {
        gmshfem::post::save(salt.velocity, myMesh.subdomain(i).getVolume(), "velocity_" + std::to_string(i), "pos");
      }*/
    }
    mpi::barrier();
  }
  //auto salt = readSalt();

  double freq = 2;
  gmshDdm.userDefinedParameter(freq, "freq");
  //auto k = freq * 2 * 3.1415 / salt.velocity;
  gmshfem::function::ScalarFunction<std::complex<double>> k = freq * 2 * 3.1415 / 2000;
  bool usesalt = false;
  gmshDdm.userDefinedParameter(usesalt, "salt");
  gmshfem::msg::info << "Using Salt model ? " << usesalt << gmshfem::msg::endl;
  if(!usesalt)
    k = freq * 2 * 3.1415 / 2000;

  double v0 = 2000;
  double alpha = 0.5;
  double beta = 3 * 3.1415 / geo.Lz;
  gmshDdm.userDefinedParameter(v0, "v0");
  gmshDdm.userDefinedParameter(alpha, "alpha");
  gmshDdm.userDefinedParameter(beta, "beta");
  auto v = v0 * (1 + alpha * pow(sin(beta * z<std::complex<double>>()), 2));
  k = freq * 2 * 3.1415 / v;

  std::string meshFullPath;
  std::string meshMshPath;
  std::string meshTxtPath;

  bool useSplitted = false;
  gmshDdm.userDefinedParameter(useSplitted, "useSplitted");

  if (gmshFem.userDefinedParameter(meshFullPath, "meshFullPath"))
  {
    meshMshPath = meshFullPath + ".msh";
    meshTxtPath = meshFullPath + ".txt";
  }
  else
  {
    meshMshPath = meshName + ".msh";
    meshTxtPath = meshName + ".txt";
  }
  if(useSplitted) {
    meshMshPath = meshName + "_splitted_" + std::to_string(mpi::getMPIRank()) + ".msh";
    for(unsigned i = 0; i < mpi::getMPISize(); ++i) {
      if(mpi::isItMySubdomain(i)) {
        gmsh::open(meshName + "_splitted_" + std::to_string(i) + ".msh");
      }
    }
  }

  gmshfem::common::Timer timeLoadMesh, timeCreateEdges, timeCreateFaces;
  timeLoadMesh.tick();
  if (!useSplitted)
    gmsh::open(meshMshPath);
  example::Mesh myMesh(meshTxtPath);
  timeLoadMesh.tock();
  timeCreateEdges.tick();
  //gmsh::model::mesh::createEdges();
  timeCreateEdges.tock();
  timeCreateFaces.tick();
  //gmsh::model::mesh::createFaces();
  timeCreateFaces.tock();
  gmshfem::msg::info << "Time to load mesh on rank, create edges, create faces " << mpi::getMPIRank() << ": " << timeLoadMesh  << ", " << timeCreateEdges << ", " << timeCreateFaces << gmshfem::msg::endl;

  bool saveK = false;
  gmshDdm.userDefinedParameter(saveK, "saveK");
  if(mpi::getMPIRank() == 0 && saveK) {
    gmshfem::post::save(k, myMesh.getOmegaAll(), "k");
  }

  auto ndom = geo.nDoms();
  if(ndom != mpi::getMPISize()) {
    gmshfem::msg::print << "Number of domains does not match the number of MPI processes" << gmshfem::msg::endl;
    return 0;
  }

  std::vector<std::unique_ptr<AbstractOO2Config>> configs;
  configs.push_back(std::make_unique<TaylorOrderTwo>("oo2_alpha_pi_2", 3.1415/2));

  std::string mode = "oras";
  gmshDdm.userDefinedParameter(mode, "mode");
  if (mpi::getMPIRank() == 0)
    gmshfem::msg::info << "Mode: " << mode << gmshfem::msg::endl;
    
  if(mode == "oras")
    solveORAS(myMesh, k, order);
  else if(mode == "direct")
    solveORAS(myMesh, k, order, gmshfem::system::DISTRIBUTED_SOLVE_TYPE::DIRECT);
  else if(mode == "osm")
    solveOSM(myMesh, k, TaylorOrderTwo("oo2_alpha_pi_2", 3.1415/2), order);
  /*else if(mode == "pade_test") {
    auto solBasic = solveSingleMonoDomain(myMesh, k, order);
    auto solPade = solveSingleMonoDomainHABC(myMesh, k, order, PadeCoefs(4, 0.8, order));
    if (mpi::getMPIRank() == 0)
      save(solBasic - solPade, myMesh.getOmegaAll(), "deltaPade");
  }*/
  else if(mode == "oras_conv") {
    auto directSol = solveSingleORAS(myMesh, k, order, std::nullopt);
  }
  else if(mode == "osm_conv") {
    auto sol = solveSingleORAS(myMesh, k, order, std::nullopt);
    //for(unsigned nhabc = 1; nhabc <= 8; ++nhabc)
    //  solveOSMOncePade(myMesh, k, PadeCoefs(nhabc, 0.5, order), order, order, sol.value());

    for (auto& confPtr: configs) {
      for (int gorder = order; gorder <= order; ++gorder) {
        solveOSMOnce(myMesh, k, *confPtr, order, gorder, sol.value());
      }
    }
  }
  else
    throw gmshfem::common::Exception("Invalid mode : " + mode);


  return 0;
}
