#include "gmsh.h"

#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>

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

void waveguide(const unsigned int nDom, const double l, const double L, const double lc)
{
  if(nDom < 2) {
    gmshfem::msg::error << "nDom should be at least equal to 2." << gmshfem::msg::endl;
    exit(0);
  }
  gmsh::model::add("waveguide");

  const double domainSize = L / nDom;

  std::vector< std::vector< int > > borders(nDom);
  std::vector< int > omegas(nDom);
  std::vector< int > sigmas(nDom - 1);

  int p[2];

  p[0] = gmsh::model::geo::addPoint(0., l, 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 0., 0., lc);

  int line = gmsh::model::geo::addLine(p[0], p[1]);
  gmsh::model::addPhysicalGroup(1, {line}, 1);
  gmsh::model::setPhysicalName(1, 1, "gammaDir");

  std::vector< int > cornerTags;
  for(unsigned int i = 0; i < nDom; ++i) {
    std::vector< std::pair< int, int > > extrudeEntities;
    gmsh::model::geo::extrude({std::make_pair(1, line)}, domainSize, 0., 0., extrudeEntities, {static_cast< int >((domainSize) / lc)}, std::vector< double >(), true);
    line = extrudeEntities[0].second;
    omegas[i] = extrudeEntities[1].second;
    borders[i].push_back(extrudeEntities[2].second);
    borders[i].push_back(extrudeEntities[3].second);
    sigmas[i] = line;
    if(i != nDom - 1) {
      cornerTags.push_back(3 + cornerTags.size());
      cornerTags.push_back(3 + cornerTags.size());
    }
  }

  gmsh::model::addPhysicalGroup(1, {line}, 2);
  gmsh::model::setPhysicalName(1, 2, "gammaInf");

  for(unsigned int i = 0; i < borders.size(); ++i) {
    gmsh::model::addPhysicalGroup(1, borders[i], 100 + i);
    gmsh::model::setPhysicalName(1, 100 + i, "border_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < omegas.size(); ++i) {
    gmsh::model::addPhysicalGroup(2, {omegas[i]}, i + 1);
    gmsh::model::setPhysicalName(2, i + 1, "omega_" + std::to_string(i));
  }

  for(unsigned int i = 0; i < sigmas.size(); ++i) {
    gmsh::model::addPhysicalGroup(1, {sigmas[i]}, 200 + i);
    gmsh::model::setPhysicalName(1, 200 + i, "sigma_" + std::to_string(i) + "_" + std::to_string(i + 1));
  }

  gmsh::model::addPhysicalGroup(0, cornerTags, 1000);
  gmsh::model::setPhysicalName(0, 1000, "corner");

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
  //gmsh::write("test.msh");
}

void waveGuideOneDomain(const double l, const double L, const double lc) {
    gmsh::model::add("waveguide");


  //std::vector< std::vector< int > > borders(nDom);
  //std::vector< int > omegas(nDom);
  //std::vector< int > sigmas(nDom - 1);

  int p[2];

  p[0] = gmsh::model::geo::addPoint(0., l, 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 0., 0., lc);

  int line = gmsh::model::geo::addLine(p[0], p[1]);
  gmsh::model::addPhysicalGroup(1, {line}, 1);
  gmsh::model::setPhysicalName(1, 1, "gammaDir");

  std::vector< std::pair< int, int > > extrudeEntities;
  gmsh::model::geo::extrude({std::make_pair(1, line)}, L, 0, 0, extrudeEntities, {static_cast< int >((L) / lc)}, {}, true);

  for (auto e : extrudeEntities) {
    std::cout << e.first << " ; " << e.second << std::endl;
  }

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
  gmsh::write("test.msh");
}

/**
 * Returns ID of the domain containing the source
*/
int mesh(double L, double H, double x_src = 0.4, double y_src = 0.4, unsigned nX = 2, unsigned nY = 2) {
  gmsh::model::add("freeSpace");
  namespace gmodel = gmsh::model;


  std::vector<std::vector<int>> points(nX + 1);
  std::vector<std::vector<int>> edgesH(nX);
  std::vector<std::vector<int>> edgesV(nX+1);
  std::vector<std::vector<int>> curvedLoops(nX);
  // Indices from 0 to N (N+1 points)
  for (unsigned i = 0; i <= nX; ++i)
    points[i].resize(nY + 1);

  const double lc = (L / 50);
  const double dx = L / nX;
  const double dy = H / nY;

  // Create all points
  for (unsigned i = 0; i <= nX; ++i) {
    for (unsigned j = 0; j <= nY; ++j) {
      points[i][j] = gmodel::geo::addPoint(i * dx, j * dy, 0.0, lc);
    }
  }

  // Create all horizontal edges
  for (unsigned i = 0; i < nX; ++i) {
    edgesH[i].resize(nY+1);
    for (unsigned j = 0; j <= nY; ++j) {
      edgesH[i][j] = gmodel::geo::addLine(points.at(i).at(j), points.at(i+1).at(j));
    }
  }

  // Create all vertical edges
  for (unsigned i = 0; i <= nX; ++i) {
    edgesV[i].resize(nY);
    for (unsigned j = 0; j < nY; ++j) {
      edgesV[i][j] = gmodel::geo::addLine(points.at(i).at(j), points.at(i).at(j+1));
    }
  }

  // Create all surfaces
  for (unsigned i = 0; i < nX; ++i) {
    curvedLoops[i].resize(nY);
    for (unsigned j = 0; j < nY; ++j) {
      curvedLoops[i][j] = gmodel::geo::addCurveLoop({edgesH.at(i).at(j), edgesV.at(i+1).at(j), -edgesH.at(i).at(j+1), -edgesV.at(i).at(j)});
      gmodel::geo::addPlaneSurface({curvedLoops[i][j]}, curvedLoops[i][j]); // Same indices
    }
  }

  // Create source
  int source = gmodel::geo::addPoint(x_src, y_src, 0, lc);
  int i_source = int(x_src / dx);
  int j_source = int(y_src / dy);
  gmodel::geo::synchronize();
  gmodel::mesh::embed(0, {source}, 2, curvedLoops[i_source][j_source]);
  gmodel::geo::synchronize();

  /* Define physical entities */

  

  // Domains
  std::vector<int> omegaAll;
  for (unsigned i = 0; i < nX; ++i) {
    for (unsigned j = 0; j < nY; ++j) {
      int omegaIJ = gmodel::addPhysicalGroup(2, {curvedLoops[i][j]}, -1);
      omegaAll.push_back(omegaIJ);
      gmodel::setPhysicalName(2, omegaIJ, "omega_" + std::to_string(i) + "_" + std::to_string(j));
    }
  }

  int omegaAllIdx = gmodel::addPhysicalGroup(2, omegaAll, -1);
  gmodel::setPhysicalName(2, omegaAllIdx, "omega");

  // Outer boundary
  std::vector<int> gammaOut;
  for (unsigned i = 0; i < nX; ++i)
  {
    gammaOut.push_back(edgesH[i][0]);
    gammaOut.push_back(edgesH[i][nY]);
  }

  for (unsigned j = 0; j < nY; ++j)
  {
    gammaOut.push_back(edgesV[0][j]);
    gammaOut.push_back(edgesV[nX][j]);
  }

  int gammaOutIdx = gmodel::addPhysicalGroup(1, gammaOut, -1);
  gmodel::setPhysicalName(1, gammaOutIdx, "gammaOut");

  // All eges
  // H-edges
  for (unsigned i = 0; i < nX; ++i) {
    for (unsigned j = 0; j <= nY; ++j) {
      int HIJ = gmodel::addPhysicalGroup(1, {edgesH[i][j]}, -1);
      gmodel::setPhysicalName(1, HIJ, "edge_h_" + std::to_string(i) + "_" + std::to_string(j));
    }
  }

  // V-edges
  for (unsigned i = 0; i <= nX; ++i) {
    for (unsigned j = 0; j < nY; ++j) {
      int VIJ = gmodel::addPhysicalGroup(1, {edgesV[i][j]}, -1);
      gmodel::setPhysicalName(1, VIJ, "edge_v_" + std::to_string(i) + "_" + std::to_string(j));
      //gmshfem::msg::print << "edge_v_" + std::to_string(i) + "_" + std::to_string(j) << gmshfem::msg::endl;
    }
  }

  // Points
  for (unsigned i = 0; i <= nX; ++i) {
    for (unsigned j = 0; j <= nY; ++j) {
      int VIJ = gmodel::addPhysicalGroup(1, {points[i][j]}, -1);
      gmodel::setPhysicalName(1, VIJ, "point_" + std::to_string(i) + "_" + std::to_string(j));
      //gmshfem::msg::print << "edge_v_" + std::to_string(i) + "_" + std::to_string(j) << gmshfem::msg::endl;
    }
  }

  // Src
  int srcEntity = gmodel::addPhysicalGroup(0, {source});
  gmodel::setPhysicalName(0, srcEntity, "source");

  gmodel::geo::synchronize();
  gmodel::mesh::generate();

  return i_source + j_source * nX;

}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);
  constexpr std::complex<double> im(0, 1);
  constexpr double pi = 3.14159265359;

  int order = 2;
  gmshDdm.userDefinedParameter(order, "order");
  std::string gauss = "Gauss10";
  gmshDdm.userDefinedParameter(gauss, "gauss");

  // Output parameters
  bool save_field{true};
  gmshDdm.userDefinedParameter(save_field, "save_field");


  auto nX = 2;
  auto nY = 2;
  gmshDdm.userDefinedParameter(nX, "nX");
  gmshDdm.userDefinedParameter(nY, "nY");

  double x_source{0.27}, y_source{0.28};
  double L{1}, H{1};
  gmshDdm.userDefinedParameter(x_source, "x_source");
  gmshDdm.userDefinedParameter(y_source, "y_source");
  gmshDdm.userDefinedParameter(L, "L");
  gmshDdm.userDefinedParameter(H, "H");

  int d_source = mesh(1., 1.0, 0.27, 0.28, nX, nY);
  auto nDom = nX * nY;
  double kr = 1;
  gmshDdm.userDefinedParameter(kr, "kr");
  double k = 2 * pi * kr;


  // Define domain
  Subdomain omega(nDom);
  Subdomain gammaOut(nDom);
  Interface sigma(nDom);

  #define OMEGA(i,j) "omega_" + std::to_string((i)) + "_" + std::to_string((j))
  #define POINT(i,j) "point_" + std::to_string((i)) + "_" + std::to_string((j))
  #define EDGE_H(i,j) "edge_h_" + std::to_string((i)) + "_" + std::to_string((j))
  #define EDGE_V(i,j) "edge_v_" + std::to_string((i)) + "_" + std::to_string((j))

  for(int i = 0; i < nX; ++i) {
    for (int j = 0; j < nY; ++j) {
      int d = i + nX * j;
      omega(d) = Domain(OMEGA(i,j));

      // Left border / interface
      if(i == 0) {
        gammaOut(d) |= Domain(EDGE_V(i, j));
      }
      else {
        sigma(d, d - 1) =  Domain(EDGE_V(i, j));
      }
      // Right border / interface
      if(i == nX - 1) {
        gammaOut(d) |= Domain(EDGE_V(i + 1, j));
      }
      else {
        sigma(d, d + 1) =  Domain(EDGE_V(i + 1, j));
      }
      // Bottom border / interface
      if(j == 0) {
        gammaOut(d) |= Domain(EDGE_H(i, j));
      }
      else {
        sigma(d, d - nX) =  Domain(EDGE_H(i, j));
      }
      // Top border / interface
      if(j == nY - 1) {
        gammaOut(d) |= Domain(EDGE_H(i, j + 1));
      }
      else {
        sigma(d, d + nX) =  Domain(EDGE_H(i, j + 1));
      }

      
    }
  }

  // Define topology
  std::vector< std::vector< unsigned int > > topology(nDom);
  for(unsigned int i = 0; i < nX; ++i) {
    for (unsigned int j = 0; j < nY; ++j) {
        unsigned int d = i + nX * j;
        if (i != 0) topology[d].push_back(d-1);
        if (i != nX-1) topology[d].push_back(d+1);
        if (j != 0) topology[d].push_back(d-nX);
        if (j != nY-1) topology[d].push_back(d+nX);
    }
  }


  // Create DDM formulation
  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);

  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | gammaOut| sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);




  
  // Source
  formulation(d_source).integral(formulation.physicalSource(-1), tf(u(d_source)), Domain("source"), gauss);

  // Add terms to the formulation
  for(unsigned int i = 0; i < nDom; ++i) {
    // VOLUME TERMS
    formulation(i).integral(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).integral(-k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), gammaOut(i), gauss);

    // Artificial source
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i).integral(-im * k * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
      formulation(i).integral(formulation.artificialSource(-g(j, i)), tf(u(i)), sigma(i, j), gauss);
    }

    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      gmshfem::msg::print << i << ", " << j << gmshfem::msg::endl;
      formulation(i, j).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i, j).integral(formulation.artificialSource(g(j, i)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i, j).integral(2. * im * k * u(i), tf(g(i, j)), sigma(i, j), gauss);
    }
  }

  // Solve the DDM formulation
  formulation.pre();

  int iterMax = 1000;
  std::string solver = "gmres";
  gmshDdm.userDefinedParameter(solver, "solver");
  gmshDdm.userDefinedParameter(iterMax, "iter");
  formulation.solve(solver, 1e-6, iterMax);
  if (save_field) {
    for(unsigned int i = 0; i < nDom; ++i) {
      if(isItMySubdomain(i)) {
        save(u(i), omega(i), "u_" + std::to_string(i));
      }
    }
  }
  

  bool save_matrix = false;
  gmshDdm.userDefinedParameter(save_matrix, "save_iteration_matrix");
  std::string suffix = std::to_string(kr) + "_" + std::to_string(nX) + "_" + std::to_string(nY);
  std::string mat_name{"matrix_kr_" + suffix}, vec_name{"rhs_kr_" + suffix};
  gmshDdm.userDefinedParameter(vec_name, "save_rhs");
  gmshDdm.userDefinedParameter(mat_name, "save_matrix");
  if (save_matrix) {
    auto mat = formulation.computeMatrix();
    msg::info << "nnz = " << mat.numberOfNonZero() << ", symmetric = " << mat.isSymmetric() << ", hermitian = " << mat.isHermitian() << msg::endl;
    mat.save(mat_name);
    //mat.saveSpyPlot(mat_name);
    formulation.getRHS().save(vec_name);
  }

  return 0;
}
