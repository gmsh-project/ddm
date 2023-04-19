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

void mesh() {
  gmsh::model::add("freeSpace");
  namespace gmodel = gmsh::model;

  double x_src{0.4}, y_src{0.4};

  const unsigned nX = 2;
  const unsigned nY = 1;
  std::vector<std::vector<int>> points(nX + 1);
  std::vector<std::vector<int>> edgesH(nX);
  std::vector<std::vector<int>> edgesV(nX+1);
  std::vector<std::vector<int>> curvedLoops(nX);
  // Indices from 0 to N (N+1 points)
  for (unsigned i = 0; i <= nX; ++i)
    points[i].resize(nY + 1);

  const double L = 1.0;
  const double H = 1.0;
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

  // Src
  int srcEntity = gmodel::addPhysicalGroup(0, {source});
  gmodel::setPhysicalName(0, srcEntity, "source");

  gmodel::geo::synchronize();
  gmodel::mesh::generate();

}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);
  constexpr std::complex<double> im(0, 1);
  constexpr double pi = 3.14159265359;

  mesh();

/*
  gmshfem::problem::Formulation< std::complex<double> > formulation("helmholtz");

  // II. Define physical regions (dim, tag).
  Domain omega("omega");
  Domain gamma("gammaOut");
  Domain source("source");
  Field< std::complex<double>, Form::Form0 > v("v", omega, FunctionSpaceTypeForm0::HierarchicalH1, 2);

  // IV. Write the corresponding weak formulation terms by terms.
  formulation.integral(grad(dof(v)), grad(tf(v)), omega, "Gauss6");
  double k = 2 * pi / 0.25;
  formulation.integral(-k*k*dof(v), tf(v), omega, "Gauss6");
  formulation.integral(-1., tf(v), source, "Gauss6");
  formulation.integral(im * k * dof(v), tf(v), gamma, "Gauss6");

  // Prepro
  formulation.pre();

  // Pro
  formulation.assemble();
  formulation.solve();

  save(v, omega, "poisson");



  return 0;
*/

  int order = 2;
  gmshDdm.userDefinedParameter(order, "order");
  std::string gauss = "Gauss10";
  gmshDdm.userDefinedParameter(gauss, "gauss");

  auto nX = 2;
  auto nY = 1;
  auto nDom = nX * nY;
  double k = 2 * pi / 0.25;


  // Define domain
  Subdomain omega(nDom);
  Subdomain gammaOut(nDom);
  Interface sigma(nDom);

  #define OMEGA(i,j) "omega_" + std::to_string((i)) + "_" + std::to_string((j))
  #define EDGE_H(i,j) "edge_h_" + std::to_string((i)) + "_" + std::to_string((j))
  #define EDGE_V(i,j) "edge_v_" + std::to_string((i)) + "_" + std::to_string((j))

  for(int i = 0; i < nX; ++i) {
    for (int j = 0; j < nY; ++j) {
      int d = i + nX * j;
      omega(d) = Domain(OMEGA(i,j));

      // Left border / interface
      if(i == 0) {
        gammaOut(d) |= Domain(EDGE_V(0, j));
      }
      else {
        sigma(d, d - nX) =  Domain(EDGE_V(0, j));
      }
      // Right border / interface
      if(i == nX - 1) {
        gammaOut(d) |= Domain(EDGE_V(i + 1, j));
      }
      else {
        sigma(d, d + nX) =  Domain(EDGE_V(i + 1, j));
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
 
  for (int d = 0; d < nDom; ++d) {
    gmshfem::msg::print << "For domain " << d << " : " << gmshfem::msg::endl;
    gmshfem::msg::indent();

    for (int dd : topology[d])
    {
          gmshfem::msg::print << dd << gmshfem::msg::endl;

    }

    gmshfem::msg::unindent();
  }

  // Create DDM formulation
  gmshddm::problem::Formulation< std::complex< double > > formulation("Helmholtz", topology);

  // Create fields
  SubdomainField< std::complex< double >, Form::Form0 > u("u", omega | gammaOut| sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(g);

  /*for(unsigned int i = 0; i < nDom; ++i) {
    u(i).addConstraint(border(i), 0.);
  }
  u(0).addConstraint(gammaDir(0), sin< std::complex< double > >(pi * y< std::complex< double > >() / l));
  InterfaceField< std::complex< double >, Form::Form0 > g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  for(unsigned int i = 0; i < nDom; ++i) {
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      g(i, j).addConstraint(corner, 0.);
    }
  }*/



  double noise_factor = 1;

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
      formulation(i, j).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i, j).integral(formulation.artificialSource(g(j, i)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i, j).integral(2. * im * k * u(i), tf(g(i, j)), sigma(i, j), gauss);
    }
  }

  // Solve the DDM formulation
  formulation.pre();
  int iterMax = 1000;
  gmshDdm.userDefinedParameter(iterMax, "iter");
  formulation.solve("gmres", 1e-6, iterMax);

  for(unsigned int i = 0; i < nDom; ++i) {
    if(isItMySubdomain(i)) {
      save(u(i), omega(i), "u_" + std::to_string(i));
    }
  }
/*
  bool save_matrix = false;
  gmshDdm.userDefinedParameter(save_matrix, "save_iteration_matrix");
  std::string mat_name{"matrix"}, vec_name{"rhs"};
  gmshDdm.userDefinedParameter(vec_name, "save_rhs");
  gmshDdm.userDefinedParameter(mat_name, "save_matrix");
  if (save_matrix) {
    auto mat = formulation.computeMatrix();
    msg::info << "nnz = " << mat.numberOfNonZero() << ", symmetric = " << mat.isSymmetric() << ", hermitian = " << mat.isHermitian() << msg::endl;
    mat.save(mat_name);
    //mat.saveSpyPlot(mat_name);
    formulation.getRHS().save(vec_name);
  }*/

  return 0;
}
