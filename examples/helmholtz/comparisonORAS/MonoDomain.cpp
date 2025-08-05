#include "MonoDomain.h"

#include "Mesh.h"
#include "PadeBoundaries.h"
#include "gmshfem/Field.h"
#include "gmshfem/Formulation.h"
#include "gmshfem/GmshFem.h"
#include "gmshfem/SaveField.h"

#include <complex>
#include <gmshddm/MPIInterface.h>
#include <tuple>
#include <vector>

static const PetscScalar im(0, 1);
const std::string gauss = "Gauss10";

using namespace gmshfem;
using namespace gmshfem::domain;
using namespace gmshfem::equation;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;
using namespace gmshddm;


gmshfem::field::Field< PetscScalar, Form::Form0 > solveSingleMonoDomain(const example::AbstractMesh &myMesh, gmshfem::function::ScalarFunction< PetscScalar > k, int order)
{
  // Solve on one domain for the first source, and return the field.
  // Only for validation purpose.
  auto omega = gmshfem::domain::Domain("omega");
  auto gamma = gmshfem::domain::Domain("gamma");
  gmshfem::msg::info << "Omega has " << omega.numberOfEntities() << " entities" << gmshfem::msg::endl;
  gmshfem::msg::info << "Gamma has " << gamma.numberOfEntities() << " entities" << gmshfem::msg::endl;
  gmshfem::field::Field< PetscScalar, Form::Form0 > u_mono("u", omega, FunctionSpaceTypeForm0::HierarchicalH1, order);
  gmshfem::problem::Formulation< PetscScalar > formulation("helmholtzMONO");

  if (mpi::getMPIRank() == 0) {
    gmshfem::post::save(ScalarFunction<double>(1.0), omega, "omega_mono", "msh");
    gmshfem::post::save(ScalarFunction<double>(1.0), gamma, "gamma_mono", "msh");
  }

  formulation.integral(grad(dof(u_mono)), grad(tf(u_mono)), omega, gauss);
  formulation.integral(-k * k * dof(u_mono), tf(u_mono), omega, gauss);
  formulation.integral(-im * k * dof(u_mono), tf(u_mono), gamma, gauss);
  formulation.integral(-1, tf(u_mono), myMesh.getAllSources().at(0), gauss);

  formulation.pre();
  formulation.assemble();
  formulation.solve();

  if(mpi::getMPIRank() == 0) {
    gmshfem::post::save(u_mono, omega, "u_mono");
  }

  return u_mono;
}

static std::vector< std::array< example::DIR, 3 > > getEdgeAroundFace(const example::DIR dir)
{
  using namespace example;

  std::vector< std::array< DIR, 3 > > edges;
  switch(dir) {
  case DIR::WEST:
    edges.push_back({WEST, NONE, TOP});
    edges.push_back({WEST, NONE, BOTTOM});
    edges.push_back({WEST, SOUTH, NONE});
    edges.push_back({WEST, NORTH, NONE});
    break;
  case DIR::EAST:
    edges.push_back({EAST, NONE, TOP});
    edges.push_back({EAST, NONE, BOTTOM});
    edges.push_back({EAST, SOUTH, NONE});
    edges.push_back({EAST, NORTH, NONE});
    break;
  case DIR::NORTH:
    edges.push_back({NONE, NORTH, TOP});
    edges.push_back({NONE, NORTH, BOTTOM});
    edges.push_back({WEST, NORTH, NONE});
    edges.push_back({EAST, NORTH, NONE});
    break;
  case DIR::SOUTH:
    edges.push_back({NONE, SOUTH, TOP});
    edges.push_back({NONE, SOUTH, BOTTOM});
    edges.push_back({WEST, SOUTH, NONE});
    edges.push_back({EAST, SOUTH, NONE});
    break;
  case DIR::TOP:
    edges.push_back({NONE, NORTH, TOP});
    edges.push_back({NONE, SOUTH, TOP});
    edges.push_back({WEST, NONE, TOP});
    edges.push_back({EAST, NONE, TOP});
    break;
  case DIR::BOTTOM:
    edges.push_back({NONE, NORTH, BOTTOM});
    edges.push_back({NONE, SOUTH, BOTTOM});
    edges.push_back({WEST, NONE, BOTTOM});
    edges.push_back({EAST, NONE, BOTTOM});
    break;
  case DIR::NONE:
    throw std::runtime_error("Cannot get edges around a face with no direction");
  }
  return edges;
}

static std::vector< example::DIR > getFaceAroundEdge(std::array< example::DIR, 3 > edge)
{
  std::vector< example::DIR > result;
  for(auto dir : edge) {
    if(dir != example::DIR::NONE) {
      result.push_back(dir);
    }
  }

  if(result.size() != 2) {
    throw std::runtime_error("Not all faces are accounted for");
  }
  return result;
}

static std::vector< std::array< bool, 3 > > getCorners(std::array< example::DIR, 3 > edge)
{
  std::vector< std::array< bool, 3 > > corners;

  using namespace example;

  if(edge[0] == NONE) {
    // Edge is on the x axis
    corners.push_back({false, edge[1] == NORTH, edge[2] == TOP});
    corners.push_back({true, edge[1] == NORTH, edge[2] == TOP});
  }
  else if(edge[1] == NONE) {
    // Edge is on the y axis
    corners.push_back({edge[0] == EAST, false, edge[2] == TOP});
    corners.push_back({edge[0] == EAST, true, edge[2] == TOP});
  }
  else if(edge[2] == NONE) {
    // Edge is on the z axis
    corners.push_back({edge[0] == EAST, edge[1] == NORTH, false});
    corners.push_back({edge[0] == EAST, edge[1] == NORTH, true});
  }

  if(corners.size() != 2) {
    throw std::runtime_error("Not all corners are accounted for");
  }
  return corners;
}

static std::vector< std::array< example::DIR, 3 > > getEdgesAroundCorner(std::array< bool, 3 > corner)
{
  std::vector< std::array< example::DIR, 3 > > edges;
  using namespace example;

  edges.push_back({NONE, corner[1] ? NORTH : SOUTH, corner[2] ? TOP : BOTTOM});
  edges.push_back({corner[0] ? EAST : WEST, NONE, corner[2] ? TOP : BOTTOM});
  edges.push_back({corner[0] ? EAST : WEST, corner[1] ? NORTH : SOUTH, NONE});
  return edges;
}


gmshfem::field::Field< PetscScalar, Form::Form0 > solveSingleMonoDomainHABC(const example::CartesianBoxesMesh &myMesh, gmshfem::function::ScalarFunction< PetscScalar > k, int order, PadeCoefs padeCoefs)
{
  auto omega = myMesh.getOmegaAll();
  auto gamma = myMesh.getGammaAll();

  using example::DIR;
  gmshfem::field::Field< PetscScalar, Form::Form0 > u_mono("u_mono_habc", omega, FunctionSpaceTypeForm0::HierarchicalH1, order);
  auto &u = u_mono;
  gmshfem::problem::Formulation< PetscScalar > formulation("helmholtzMonoHABC");

  using ptrField = std::unique_ptr< gmshfem::field::Field< PetscScalar, Form::Form0 > >;
  std::map< DIR, ptrField > v_habc;
  std::map< DIR, std::vector< ptrField > > u_habc;


  for(unsigned d = 0; d < 6; ++d) {
    DIR dir = static_cast< DIR >(d);
    auto faceDom = myMesh.getGlobalFace(dir);

    v_habc[dir] = std::make_unique< gmshfem::field::Field< PetscScalar, Form::Form0 > >("v_" + std::to_string(d), faceDom, FunctionSpaceTypeForm0::HierarchicalH1, order);

    // v = -du/dn = -ik u
    formulation.integral(dof(*v_habc[dir]), tf(u_mono), faceDom, gauss);

    formulation.integral(dof(*v_habc[dir]), tf(*v_habc[dir]), faceDom, gauss);
    formulation.integral(im * k * padeCoefs.eitheta2 * dof(u_mono), tf(*v_habc[dir]), faceDom, gauss);

    // Face fields
    for(unsigned int m = 0; m < padeCoefs.N; ++m) {
      u_habc[dir].push_back(std::make_unique< gmshfem::field::Field< PetscScalar, Form::Form0 > >("u_" + std::to_string(d) + "_" + std::to_string(m), faceDom, FunctionSpaceTypeForm0::HierarchicalH1, order));
      auto &uH = *u_habc[dir][m];
      // CHECK COEFFICIENTS
      formulation.integral(im * k * padeCoefs.eitheta2 * 2. / padeCoefs.M * padeCoefs.c[m] * dof(u), tf(*v_habc[dir]), faceDom, gauss);
      formulation.integral(im * k * padeCoefs.eitheta2 * 2. / padeCoefs.M * padeCoefs.c[m] * dof(uH), tf(*v_habc[dir]), faceDom, gauss);

      formulation.integral(grad(dof(uH)), grad(tf(uH)), faceDom, gauss);
      formulation.integral(-k * k * (padeCoefs.eitheta * padeCoefs.c[m] + 1.) * dof(uH), tf(uH), faceDom, gauss);
      formulation.integral(-k * k * padeCoefs.eitheta * (padeCoefs.c[m] + 1.) * dof(u), tf(uH), faceDom, gauss);
      /*for (auto neighbor: getEdgeAroundFace(dir)) {
        auto edge = myMesh.getGlobalEdge(neighbor);
        formulation.integral(-im * k * padeCoefs.eitheta * dof(uH), tf(uH), edge, gauss);
      }*/
    }
  }

  // Edge fields
  // Setup all the indices
  std::set< std::array< example::DIR, 3 > > edgeIndices;
  for(unsigned f = 0; f < 6; ++f) {
    for(auto neighbor : getEdgeAroundFace(static_cast< DIR >(f))) {
      edgeIndices.insert(neighbor);
    }
  }
  if(edgeIndices.size() != 12) {
    throw std::runtime_error("Not all edges are accounted for");
  }

  std::map< std::array< example::DIR, 3 >, std::array< std::vector< ptrField >, 2 > > v_habc_edge;
  std::map< std::array< example::DIR, 3 >, std::vector< std::vector< ptrField > > > u_habc_edge;

  for(auto edge : edgeIndices) {
    auto edgeDom = myMesh.getGlobalEdge(edge);
    // On both face, there are N Lagrange Multipliers
    for(int l = 0; l < 2; ++l) {
      for(unsigned m = 0; m < padeCoefs.N; ++m) {
        v_habc_edge[edge][l].push_back(std::make_unique< gmshfem::field::Field< PetscScalar, Form::Form0 > >("v_edge_" + std::to_string(edge[0]) + "_" + std::to_string(edge[1]) + "_" + std::to_string(edge[2]), edgeDom, FunctionSpaceTypeForm0::HierarchicalH1, order));
      }
    }

    // N² auxiliary fields
    u_habc_edge[edge].resize(padeCoefs.N);

    for(unsigned m0 = 0; m0 < padeCoefs.N; ++m0) {
      u_habc_edge[edge][m0].resize(padeCoefs.N);
      for(unsigned m1 = 0; m1 < padeCoefs.N; ++m1) {
        u_habc_edge[edge][m0][m1] = std::make_unique< gmshfem::field::Field< PetscScalar, Form::Form0 > >("u_edge_" + std::to_string(edge[0]) + "_" + std::to_string(edge[1]) + "_" + std::to_string(edge[2]) + "_" + std::to_string(m0) + "_" + std::to_string(m1), edgeDom, FunctionSpaceTypeForm0::HierarchicalH1, order);
      }
    }

    auto faces = getFaceAroundEdge(edge); // Vector of 2 directions
    for(int l = 0; l < 2; ++l) {
      auto face = faces[l];
      for(unsigned m = 0; m < padeCoefs.N; ++m) {
        // Apply the LM to the face
        auto &uH = *u_habc[face][m];
        auto &v = *v_habc_edge[edge][l][m];

        formulation.integral(dof(v), tf(uH), edgeDom, gauss);

        formulation.integral(dof(v), tf(v), edgeDom, gauss);
        formulation.integral(im * k * padeCoefs.eitheta2 * dof(uH), tf(v), edgeDom, gauss);


        for(unsigned m1 = 0; m1 < padeCoefs.N; ++m1) {
          auto &uH1 = *u_habc_edge[edge][m][m1];
          formulation.integral(im * k * padeCoefs.eitheta2 * 2. / padeCoefs.M * padeCoefs.c[m1] * dof(uH), tf(v), edgeDom, gauss);
          formulation.integral(im * k * padeCoefs.eitheta2 * 2. / padeCoefs.M * padeCoefs.c[m1] * dof(uH1), tf(v), edgeDom, gauss);

          // SHOULD BE OUT OF THE L-LOOP ?
          formulation.integral(grad(dof(uH1)), grad(tf(uH1)), edgeDom, gauss);
          formulation.integral(-k * k * (padeCoefs.eitheta * padeCoefs.c[m1] + 1.) * dof(uH1), tf(uH1), edgeDom, gauss);
          formulation.integral(-k * k * padeCoefs.eitheta * (padeCoefs.c[m1] + 1.) * dof(uH), tf(uH1), edgeDom, gauss);

          /*for (auto neighbor: getCorners(edge)) {
            auto corner = myMesh.getGlobalCorner(neighbor);
            formulation.integral(-im * k * padeCoefs.eitheta * dof(uH1), tf(uH1), corner, gauss);
          }*/
        }
      }
    }
  }

  // Corner fields, N³ auxiliary fields and N² Lagrange Multipliers per edge (so 3N²s)
  std::map< std::array< bool, 3 >, std::vector< std::vector< std::vector< ptrField > > > > u_habc_corner;
  std::map< std::array< bool, 3 >, std::array< std::vector< std::vector< ptrField > >, 3 > > v_habc_corner;
  for(int i = 0; i < 8; ++i) {
    std::array< bool, 3 > id = {static_cast<bool>(i & 0b001), static_cast<bool>(i & 0b010), static_cast<bool>(i & 0b100)};
    auto cornerDom = myMesh.getGlobalCorner(id);

    // Initialize the auxiliary fields
    u_habc_corner[id].resize(padeCoefs.N);
    for(unsigned m0 = 0; m0 < padeCoefs.N; ++m0) {
      u_habc_corner[id][m0].resize(padeCoefs.N);
      for(unsigned m1 = 0; m1 < padeCoefs.N; ++m1) {
        u_habc_corner[id][m0][m1].resize(padeCoefs.N);
        for(unsigned m2 = 0; m2 < padeCoefs.N; ++m2) {
          u_habc_corner[id][m0][m1][m2] = std::make_unique< gmshfem::field::Field< PetscScalar, Form::Form0 > >("u_habc_corner_" + std::to_string(i) + "_" + std::to_string(m0) + "_" + std::to_string(m1) + "_" + std::to_string(m2), cornerDom, FunctionSpaceTypeForm0::HierarchicalH1, order);
        }
      }
    }
  }


  // Auxiliary equations
  for(int i = 0; i < 8; ++i) {
    std::array< bool, 3 > id = {static_cast<bool>(i & 0b001), static_cast<bool>(i & 0b010), static_cast<bool>(i & 0b100)};
    auto cornerDom = myMesh.getGlobalCorner(id);

    for(unsigned m0 = 0; m0 < padeCoefs.N; ++m0) {
      for(unsigned m1 = 0; m1 < padeCoefs.N; ++m1) {
        for(unsigned m2 = 0; m2 < padeCoefs.N; ++m2) {
          auto &uC = *u_habc_corner[id][m0][m1][m2];
          auto edgesIds = getEdgesAroundCorner(id);
          for(auto edge : edgesIds)
            gmshfem::msg::print << "Edge : " << edge[0] << " " << edge[1] << " " << edge[2] << gmshfem::msg::endl;
          if(edgesIds.size() != 3) {
            throw std::runtime_error("Not all edges are accounted for");
          }
          auto &uE0 = *u_habc_edge.at(edgesIds.at(0)).at(m0).at(m1);
          auto &uE1 = *u_habc_edge.at(edgesIds.at(1)).at(m1).at(m2);
          auto &uE2 = *u_habc_edge.at(edgesIds.at(2)).at(m2).at(m0);

          // Auxiliary equation, each corner depends on the field of the 3 edges around it
          formulation.integral(padeCoefs.eitheta * (padeCoefs.c[m0] + padeCoefs.c[m1] + padeCoefs.c[m2]) * dof(uC), tf(uC), cornerDom, gauss);
          formulation.integral(padeCoefs.eitheta * (padeCoefs.c[m0] + 1) * dof(uE0), tf(uC), cornerDom, gauss);
          formulation.integral(padeCoefs.eitheta * (padeCoefs.c[m1] + 1) * dof(uE1), tf(uC), cornerDom, gauss);
          formulation.integral(padeCoefs.eitheta * (padeCoefs.c[m2] + 1) * dof(uE2), tf(uC), cornerDom, gauss);
        }
      }
    }
  }


  // Resize arrays as needed
  for(int i = 0; i < 8; ++i) {
    std::array< bool, 3 > id = {static_cast<bool>(i & 0b001), static_cast<bool>(i & 0b010), static_cast<bool>(i & 0b100)};
    auto cornerDom = myMesh.getGlobalCorner(id);


    unsigned nEdge = 0;
    // v_habc_corner[id][m0][m1] is the LM for the edge "ID" and the m0-th and m1-th auxiliary fields (Since each edge has N² fields)
    for(auto edge : getEdgesAroundCorner(id)) {
      auto edgeDom = myMesh.getGlobalEdge(edge);

      v_habc_corner[id][nEdge].resize(padeCoefs.N);
      for(unsigned m0 = 0; m0 < padeCoefs.N; ++m0) {
        v_habc_corner[id][nEdge][m0].resize(padeCoefs.N);
        gmshfem::msg::print << "Edge " << edge[0] << " " << edge[1] << " " << edge[2] << gmshfem::msg::endl;
        for(unsigned m1 = 0; m1 < padeCoefs.N; ++m1) {
          v_habc_corner[id][nEdge][m0][m1] = std::make_unique< gmshfem::field::Field< PetscScalar, Form::Form0 > >("v_habc_corner_" + std::to_string(i) + "_" + std::to_string(m0) + "_" + std::to_string(m1), cornerDom, FunctionSpaceTypeForm0::HierarchicalH1, order);

          // Apply the LM to the edge and set the LM as a function of the auxiliary fields
          auto &v = *v_habc_corner[id][nEdge][m0][m1];

          formulation.integral(dof(v), tf(*u_habc_edge[edge][m0][m1]), cornerDom, gauss);

          formulation.integral(dof(v), tf(v), cornerDom, gauss);
          formulation.integral(im * k * padeCoefs.eitheta2 * dof(*u_habc_edge[edge][m0][m1]), tf(v), cornerDom, gauss);
          for(unsigned m2 = 0; m2 < padeCoefs.N; ++m2) {
            auto &uC = *u_habc_corner[id][m0][m1][m2];
            formulation.integral(im * k * padeCoefs.eitheta2 * 2. / padeCoefs.M * padeCoefs.c[m2] * dof(*u_habc_edge[edge][m0][m1]), tf(v), cornerDom, gauss);
            formulation.integral(im * k * padeCoefs.eitheta2 * 2. / padeCoefs.M * padeCoefs.c[m2] * dof(uC), tf(v), cornerDom, gauss);
          }
        }
      }

      ++nEdge;
    }
  }


  formulation.integral(grad(dof(u_mono)), grad(tf(u_mono)), omega, gauss);
  formulation.integral(-k * k * dof(u_mono), tf(u_mono), omega, gauss);
  //formulation.integral(-im * k * dof(u_mono), tf(u_mono), gamma, gauss);
  formulation.integral(-1, tf(u_mono), myMesh.getSrc().at(0).second, gauss);

  formulation.pre();
  formulation.assemble();
  formulation.solve();

  if(mpi::getMPIRank() == 0) {
    gmshfem::post::save(u_mono, omega, "u_mono_habc_" + std::to_string(padeCoefs.N));
  }
  return u_mono;
}
