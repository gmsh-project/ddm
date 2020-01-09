#include "GmshDdm.h"

#include "FormulationDDM.h"

#include "Message.h"
#include "AnalyticalFunction.h"

#include "gmsh.h"

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;

using namespace gmshfem;
using namespace gmshfem::analytics;
using namespace gmshfem::domain;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;

gmshfem::function::TensorFunction< std::complex< double > > getPmlDParameter(const double k, const double pmlSize, const double pos, const bool onX);
gmshfem::function::ScalarFunction< std::complex< double > > getPmlEParameter(const double k, const double pmlSize, const double pos, const bool onX);

void checkerboard(const unsigned int nDomX, const unsigned int nDomY, const double xSize, const double ySize, const double circleSize, const double pmlSize, const double lc, const bool pml = true, const unsigned int circlePosX = 0, const unsigned int circlePosY = 0)
{
  std::vector< std::vector< int > > omega(nDomX);
  for(unsigned int i = 0; i < nDomX; ++i) {
    omega[i].resize(nDomY);
  }
  
  // ******************
  // borders
  // ******************
  
  //  ****(2)****
  //  *         *
  // (3)       (1)
  //  *         *
  //  ****(0)****
  std::vector< std::vector< std::vector< int > > > borders(nDomX);
  for(unsigned int i = 0; i < nDomX; ++i) {
    borders[i].resize(nDomY);
    for(unsigned int j = 0; j < nDomY; ++j) {
      borders[i][j].resize(4);
    }
  }
  
  // ******************
  // pmls
  // ******************

  //   1         0
  // 0 ****(2)**** 1
  //   *         *
  //  (3)       (1)
  //   *         *
  // 1 ****(0)**** 0
  //   0         1
  
  std::vector< std::vector< std::vector< int > > > pmls(nDomX);
  std::vector< std::vector< std::vector< int > > > pmlsInf(nDomX);
  std::vector< std::vector< std::vector< std::vector< int > > > > pmlsBnd(nDomX);
  for(unsigned int i = 0; i < nDomX; ++i) {
    pmls[i].resize(nDomY);
    pmlsInf[i].resize(nDomY);
    pmlsBnd[i].resize(nDomY);
    for(unsigned int j = 0; j < nDomY; ++j) {
      pmls[i][j].resize(4);
      pmlsInf[i][j].resize(4);
      pmlsBnd[i][j].resize(4);
      for(unsigned int k = 0; k < 4; ++k) {
        pmlsBnd[i][j][k].resize(2);
      }
    }
  }
  
  // ******************
  // pmlsSquare
  // ******************
  
  // (2)*******(1)
  //  *         *
  //  *         *
  //  *         *
  // (3)*******(0)
  
  std::vector< std::vector< std::vector< int > > > pmlsSquare(nDomX);
  for(unsigned int i = 0; i < nDomX; ++i) {
    pmlsSquare[i].resize(nDomY);
    for(unsigned int j = 0; j < nDomY; ++j) {
      pmlsSquare[i][j].resize(4);
    }
  }
  
  std::vector< int > left(nDomY);
  int bottom = 0;
  for(unsigned int i = 0; i < nDomX; ++i) {
    for(unsigned int j = 0; j < nDomY; ++j) {
      int p[4];
      p[0] = gmsh::model::geo::addPoint(i * xSize,       j * ySize,       0., lc);
      p[1] = gmsh::model::geo::addPoint((i + 1) * xSize, j * ySize,       0., lc);
      p[2] = gmsh::model::geo::addPoint((i + 1) * xSize, (j + 1) * ySize, 0., lc);
      p[3] = gmsh::model::geo::addPoint(i * xSize,       (j + 1) * ySize, 0., lc);

      int l[4];
      borders[i][j][0] = l[0] = gmsh::model::geo::addLine(p[0], p[1]);
      borders[i][j][1] = l[1] = gmsh::model::geo::addLine(p[1], p[2]);
      borders[i][j][2] = l[2] = gmsh::model::geo::addLine(p[2], p[3]);
      borders[i][j][3] = l[3] = gmsh::model::geo::addLine(p[3], p[0]);
      
      if(i == 0) {
        left[j] = l[1];
      }
      else {
        borders[i][j][3] = left[j];
        left[j] = l[1];
      }
      
      if(j == 0) {
        bottom = l[2];
      }
      else {
        borders[i][j][0] = bottom;
        bottom = l[2];
      }
            
      int ll = gmsh::model::geo::addCurveLoop({l[0], l[1], l[2], l[3]});
      
      int surface = 0;
      if(i == circlePosX && j == circlePosY) {
        // circle
        int pC[5];
        pC[0] = gmsh::model::geo::addPoint(circlePosX * i + xSize / 2.,              circlePosY * j + ySize / 2.,              0., lc);
        pC[1] = gmsh::model::geo::addPoint(circlePosX * i + xSize / 2. + circleSize, circlePosY * j + ySize / 2.,              0., lc);
        pC[2] = gmsh::model::geo::addPoint(circlePosX * i + xSize / 2.,              circlePosY * j + ySize / 2. + circleSize, 0., lc);
        pC[3] = gmsh::model::geo::addPoint(circlePosX * i + xSize / 2. - circleSize, circlePosY * j + ySize / 2.,              0., lc);
        pC[4] = gmsh::model::geo::addPoint(circlePosX * i + xSize / 2.,              circlePosY * j + ySize / 2. - circleSize, 0., lc);

        int lC[4];
        lC[0] = gmsh::model::geo::addCircleArc(pC[1], pC[0], pC[2]);
        lC[1] = gmsh::model::geo::addCircleArc(pC[2], pC[0], pC[3]);
        lC[2] = gmsh::model::geo::addCircleArc(pC[3], pC[0], pC[4]);
        lC[3] = gmsh::model::geo::addCircleArc(pC[4], pC[0], pC[1]);
        
        // surface
        int llC;
        llC = gmsh::model::geo::addCurveLoop({lC[0], lC[1], lC[2], lC[3]});

        surface = gmsh::model::geo::addPlaneSurface({ll, llC});
        
        gmsh::model::addPhysicalGroup(1, {lC[0], lC[1], lC[2], lC[3]}, 1);
        gmsh::model::setPhysicalName(1, 1, "gammaScat");
      }
      else {
        surface = gmsh::model::geo::addPlaneSurface({ll});
      }
      omega[i][j] = surface;
      
      if(pml) {
        // pmls
        double extrudeX[4] = {0., pmlSize, 0., -pmlSize};
        double extrudeY[4] = {-pmlSize, 0., pmlSize, 0.};
        for(unsigned int k = 0; k < 4; ++k) {
          std::vector< std::pair< int, int > > extrudeEntities;
          gmsh::model::geo::extrude({std::make_pair(1, ((k == 3 && i != 0) || (k == 0 && j != 0) ? 1 : -1) * borders[i][j][k])}, extrudeX[k], extrudeY[k], 0., extrudeEntities, {static_cast< int >(pmlSize / lc)}, std::vector< double >(), true);
          pmlsInf[i][j][k] = extrudeEntities[0].second;
          pmls[i][j][k] = extrudeEntities[1].second;
          if((k == 3 && i != 0) || (k == 0 && j != 0)) {
            pmlsBnd[i][j][k][0] = extrudeEntities[2].second;
            pmlsBnd[i][j][k][1] = extrudeEntities[3].second;
          }
          else {
            pmlsBnd[i][j][k][0] = extrudeEntities[3].second;
            pmlsBnd[i][j][k][1] = extrudeEntities[4].second;
          }
        }
        
        // pmlsSquare
        double extrudeSquareX[4] = {pmlSize, pmlSize, -pmlSize, -pmlSize};
        int side[4] = {0, 2, 2, 0};
        int sideBnd[4] = {1, 0, 1, 0};
        for(unsigned int k = 0; k < 4; ++k) {
          std::vector< std::pair< int, int > > extrudeEntities;
          gmsh::model::geo::extrude({std::make_pair(1, -pmlsBnd[i][j][side[k]][sideBnd[k]])}, extrudeSquareX[k], 0., 0., extrudeEntities, {static_cast< int >(pmlSize / lc)}, std::vector< double >(), true);
          pmlsSquare[i][j][k] = extrudeEntities[1].second;
        }
      }
    }
  }
  
  gmsh::model::geo::synchronize();
  
  // ******************
  // physicals
  // ******************

  for(unsigned int i = 0; i < nDomX; ++i) {
    for(unsigned int j = 0; j < nDomY; ++j) {
      gmsh::model::addPhysicalGroup(2, {omega[i][j]}, i * nDomY + j + 1);
      gmsh::model::setPhysicalName(2, i * nDomY + j + 1, "omega_" + std::to_string(i) + "_" + std::to_string(j));

      gmsh::model::addPhysicalGroup(1, {borders[i][j][0]},  10000 + i * nDomY + j + 1);
      gmsh::model::setPhysicalName(1, 10000 + i * nDomY + j + 1, "sigmaS_" + std::to_string(i) + "_" + std::to_string(j));
      
      gmsh::model::addPhysicalGroup(1, {borders[i][j][1]},  20000 + i * nDomY + j + 1);
      gmsh::model::setPhysicalName(1, 20000 + i * nDomY + j + 1, "sigmaE_" + std::to_string(i) + "_" + std::to_string(j));
      
      gmsh::model::addPhysicalGroup(1, {borders[i][j][2]},  30000 + i * nDomY + j + 1);
      gmsh::model::setPhysicalName(1, 30000 + i * nDomY + j + 1, "sigmaN_" + std::to_string(i) + "_" + std::to_string(j));
      
      gmsh::model::addPhysicalGroup(1, {borders[i][j][3]},  40000 + i * nDomY + j + 1);
      gmsh::model::setPhysicalName(1, 40000 + i * nDomY + j + 1, "sigmaW_" + std::to_string(i) + "_" + std::to_string(j));

      if(pml) {
        // PMLs
        gmsh::model::addPhysicalGroup(2, {pmls[i][j][0]}, 10000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 10000 + i * nDomY + j + 1, "pmlS_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(2, {pmls[i][j][1]}, 20000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 20000 + i * nDomY + j + 1, "pmlE_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(2, {pmls[i][j][2]}, 30000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 30000 + i * nDomY + j + 1, "pmlN_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(2, {pmls[i][j][3]}, 40000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 40000 + i * nDomY + j + 1, "pmlW_" + std::to_string(i) + "_" + std::to_string(j));
        
        // PMLs square
        gmsh::model::addPhysicalGroup(2, {pmlsSquare[i][j][0]}, 100000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 100000 + i * nDomY + j + 1, "pmlSE_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(2, {pmlsSquare[i][j][1]}, 200000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 200000 + i * nDomY + j + 1, "pmlNE_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(2, {pmlsSquare[i][j][2]}, 300000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 300000 + i * nDomY + j + 1, "pmlNW_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(2, {pmlsSquare[i][j][3]}, 400000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(2, 400000 + i * nDomY + j + 1, "pmlSW_" + std::to_string(i) + "_" + std::to_string(j));
        
        // Sigmas in PMLs
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][3][1]}, 100000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 100000 + i * nDomY + j + 1, "sigmaS_W_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][1][0]}, 150000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 150000 + i * nDomY + j + 1, "sigmaS_E_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][0][1]}, 200000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 200000 + i * nDomY + j + 1, "sigmaE_S_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][2][0]}, 250000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 250000 + i * nDomY + j + 1, "sigmaE_N_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][1][1]}, 300000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 300000 + i * nDomY + j + 1, "sigmaN_E_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][3][0]}, 350000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 350000 + i * nDomY + j + 1, "sigmaN_W_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][2][1]}, 400000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 400000 + i * nDomY + j + 1, "sigmaW_N_" + std::to_string(i) + "_" + std::to_string(j));
        
        gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][0][0]}, 450000 + i * nDomY + j + 1);
        gmsh::model::setPhysicalName(1, 450000 + i * nDomY + j + 1, "sigmaW_S_" + std::to_string(i) + "_" + std::to_string(j));
        
      }
    }
  }
  
  gmsh::model::addPhysicalGroup(0, {3}, 1);
  gmsh::model::setPhysicalName(0, 1, "crossPoint");

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();
}

int main(int argc, char **argv)
{
  GmshDdm gmshDdm(argc, argv);
  
  double pi = 3.14159265359;
  
  int nDomX = 2, nDomY = 2;
  gmshDdm.userDefinedParameter(nDomX, "nDomX");
  gmshDdm.userDefinedParameter(nDomY, "nDomY");
  double xSize = 1., ySize = 1.;
  gmshDdm.userDefinedParameter(xSize, "xSize");
  gmshDdm.userDefinedParameter(ySize, "ySize");
  double circleSize = 0.1;
  gmshDdm.userDefinedParameter(circleSize, "circleSize");
  double pmlSize = 0.1;
  gmshDdm.userDefinedParameter(pmlSize, "pmlSize");
  double k = 10. * pi + 0.3;
  gmshDdm.userDefinedParameter(k, "k");
  double lc = 0.02;
  gmshDdm.userDefinedParameter(lc, "lc");
  std::string gauss = "Gauss3";
  gmshDdm.userDefinedParameter(gauss, "gauss");
  int circlePosX = 0, circlePosY = 0;
  gmshDdm.userDefinedParameter(circlePosX, "circlePosX");
  gmshDdm.userDefinedParameter(circlePosY, "circlePosY");
  bool errorMono = false;
  gmshDdm.userDefinedParameter(errorMono, "errorMono");
  bool withSquarePML = true;
  gmshDdm.userDefinedParameter(withSquarePML, "withSquarePML");
  
  // Build geometry and mesh using gmsh API
  checkerboard(nDomX, nDomY, xSize, ySize, circleSize, pmlSize, lc, true, circlePosX, circlePosY);
  
  unsigned int nDom = nDomX * nDomY;
  
  //     |            |
  //  NW |     N      | NE
  // ----**************----
  //     *            *
  //     *            *
  //   W *            * E
  //     *            *
  //     *            *
  // ----**************----
  //  SW |     S      | SE
  //     |            |

  // Define domain
  VolumeDomain omega(nDom);
  VolumeDomain gammaDir(nDom);
  
  VolumeDomain pmlS(nDom);
  VolumeDomain pmlE(nDom);
  VolumeDomain pmlN(nDom);
  VolumeDomain pmlW(nDom);
  
  VolumeDomain pmlSE(nDom);
  VolumeDomain pmlNE(nDom);
  VolumeDomain pmlNW(nDom);
  VolumeDomain pmlSW(nDom);
  
  InterfaceDomain sigmaS(nDom);
  InterfaceDomain sigmaE(nDom);
  InterfaceDomain sigmaN(nDom);
  InterfaceDomain sigmaW(nDom);
  
  InterfaceDomain sigmaS_W(nDom);
  InterfaceDomain sigmaS_E(nDom);
  InterfaceDomain sigmaE_S(nDom);
  InterfaceDomain sigmaE_N(nDom);
  InterfaceDomain sigmaN_E(nDom);
  InterfaceDomain sigmaN_W(nDom);
  InterfaceDomain sigmaW_N(nDom);
  InterfaceDomain sigmaW_S(nDom);
  
  InterfaceDomain pmlS_W(nDom);
  InterfaceDomain pmlS_E(nDom);
  InterfaceDomain pmlE_S(nDom);
  InterfaceDomain pmlE_N(nDom);
  InterfaceDomain pmlN_E(nDom);
  InterfaceDomain pmlN_W(nDom);
  InterfaceDomain pmlW_N(nDom);
  InterfaceDomain pmlW_S(nDom);
  
  InterfaceDomain crossPoint(nDom);
  
  // Define topology
  std::vector< std::vector< unsigned int > > topology(nDom);
  for(unsigned int i = 0; i < static_cast< unsigned int >(nDomX); ++i) {
    for(unsigned int j = 0; j < static_cast< unsigned int >(nDomY); ++j) {
      unsigned int index = i * nDomY + j;
      
      omega(index) = Domain(2, index + 1);
      
      pmlS(index) = Domain(2, 10000 + index + 1);
      pmlE(index) = Domain(2, 20000 + index + 1);
      pmlN(index) = Domain(2, 30000 + index + 1);
      pmlW(index) = Domain(2, 40000 + index + 1);
      
      if(withSquarePML || i == static_cast< unsigned int >(nDomX) - 1 || j == 0) {
        pmlSE(index) = Domain(2, 100000 + index + 1);
      }
      
      if(withSquarePML || i == static_cast< unsigned int >(nDomX) - 1 || j == static_cast< unsigned int >(nDomY) - 1) {
        pmlNE(index) = Domain(2, 200000 + index + 1);
      }
      
      if(withSquarePML || i == 0 || j == static_cast< unsigned int >(nDomY) - 1) {
        pmlNW(index) = Domain(2, 300000 + index + 1);
      }
      
      if(withSquarePML || i == 0 || j == 0) {
        pmlSW(index) = Domain(2, 400000 + index + 1);
      }
      
      if(i == circlePosX && j == circlePosY) {
        gammaDir(index) = Domain(1, 1);
      }
      
      if(i != 0) {
        sigmaW(index, (i-1) * nDomY + j) = Domain(1, 40000 + i * nDomY + j + 1);
        
        crossPoint(index, (i-1) * nDomY + j) = Domain(0, 1);
        
        if(withSquarePML || j == static_cast< unsigned int >(nDomY) - 1) sigmaW_N(index, (i-1) * nDomY + j) = Domain(1, 400000 + i * nDomY + j + 1);
        if(withSquarePML || j == 0) sigmaW_S(index, (i-1) * nDomY + j) = Domain(1, 450000 + i * nDomY + j + 1);
        
        if(j != static_cast< unsigned int >(nDomY) - 1) pmlW_N(index, (i-1) * nDomY + j) = Domain(1, 350000 + i * nDomY + j + 1);
        if(j != 0) pmlW_S(index, (i-1) * nDomY + j) = Domain(1, 100000 + i * nDomY + j + 1);
        
        topology[index].push_back((i-1) * nDomY + j);
      }
      if(i != static_cast< unsigned int >(nDomX) - 1) {
        sigmaE(index, (i+1) * nDomY + j) = Domain(1, 20000 + i * nDomY + j + 1);
        
        crossPoint(index, (i+1) * nDomY + j) = Domain(0, 1);
        
        if(withSquarePML || j == 0) sigmaE_S(index, (i+1) * nDomY + j) = Domain(1, 200000 + i * nDomY + j + 1);
        if(withSquarePML || j == static_cast< unsigned int >(nDomY) - 1) sigmaE_N(index, (i+1) * nDomY + j) = Domain(1, 250000 + i * nDomY + j + 1);
        
        if(j != 0) pmlE_S(index, (i+1) * nDomY + j) = Domain(1, 150000 + i * nDomY + j + 1);
        if(j != static_cast< unsigned int >(nDomY) - 1) pmlE_N(index, (i+1) * nDomY + j) = Domain(1, 300000 + i * nDomY + j + 1);
        
        topology[index].push_back((i+1) * nDomY + j);
      }
      
      if(j != 0) {
        sigmaS(index, i * nDomY + (j-1)) = Domain(1, 10000 + i * nDomY + j + 1);
        
        crossPoint(index, i * nDomY + (j-1)) = Domain(0, 1);
        
        if(withSquarePML || i == 0) sigmaS_W(index, i * nDomY + (j-1)) = Domain(1, 100000 + i * nDomY + j + 1);
        if(withSquarePML || i == static_cast< unsigned int >(nDomX) - 1) sigmaS_E(index, i * nDomY + (j-1)) = Domain(1, 150000 + i * nDomY + j + 1);
        
        if(i != 0) pmlS_W(index, i * nDomY + (j-1)) = Domain(1, 450000 + i * nDomY + j + 1);
        if(i != static_cast< unsigned int >(nDomX) - 1) pmlS_E(index, i * nDomY + (j-1)) = Domain(1, 200000 + i * nDomY + j + 1);
        
        topology[index].push_back(i * nDomY + (j-1));
      }
      if(j != static_cast< unsigned int >(nDomY) - 1) {
        sigmaN(index, i * nDomY + (j+1)) = Domain(1, 30000 + i * nDomY + j + 1);
        
        crossPoint(index, i * nDomY + (j+1)) = Domain(0, 1);
        
        if(withSquarePML || i == static_cast< unsigned int >(nDomX) - 1) sigmaN_E(index, i * nDomY + (j+1)) = Domain(1, 300000 + i * nDomY + j + 1);
        if(withSquarePML || i == 0) sigmaN_W(index, i * nDomY + (j+1)) = Domain(1, 350000 + i * nDomY + j + 1);
        
        if(i != static_cast< unsigned int >(nDomX) - 1) pmlN_E(index, i * nDomY + (j+1)) = Domain(1, 250000 + i * nDomY + j + 1);
        if(i != 0) pmlN_W(index, i * nDomY + (j+1)) = Domain(1, 400000 + i * nDomY + j + 1);
        
        topology[index].push_back(i * nDomY + (j+1));
      }
    }
  }
  
  // Create resolution
  Resolution< std::complex< double > > resolution("DDM");

  // Create DDM formulation
  FormulationDDM< std::complex< double > > formulation("Helmholtz", resolution, topology);
  
  // Create fields
  VolumeField< std::complex< double >, Form::Form0 > u(resolution, "u", omega | gammaDir | pmlS | pmlE | pmlN | pmlW | pmlSE | pmlNE | pmlNW | pmlSW, FunctionSpaceType::Lagrange);
  VolumeField< std::complex< double >, Form::Form0 > lambda(resolution, "lambda", gammaDir, FunctionSpaceType::Lagrange);
  
  InterfaceField< std::complex< double >, Form::Form0 > gS(resolution, "gS", sigmaS | sigmaS_W | sigmaS_E, FunctionSpaceType::Lagrange);
  InterfaceField< std::complex< double >, Form::Form0 > &gS_W = gS;
  InterfaceField< std::complex< double >, Form::Form0 > &gS_E = gS;
//  InterfaceField< std::complex< double >, Form::Form0 > gS_W(resolution, "gS_W", sigmaS_W, FunctionSpaceType::Lagrange);
//  InterfaceField< std::complex< double >, Form::Form0 > gS_E(resolution, "gS_E", sigmaS_E, FunctionSpaceType::Lagrange);
  
  InterfaceField< std::complex< double >, Form::Form0 > gE(resolution, "gE", sigmaE | sigmaE_S | sigmaE_N, FunctionSpaceType::Lagrange);
  InterfaceField< std::complex< double >, Form::Form0 > &gE_S = gE;
  InterfaceField< std::complex< double >, Form::Form0 > &gE_N = gE;
//  InterfaceField< std::complex< double >, Form::Form0 > gE_S(resolution, "gE_S", sigmaE_S, FunctionSpaceType::Lagrange);
//  InterfaceField< std::complex< double >, Form::Form0 > gE_N(resolution, "gE_N", sigmaE_N, FunctionSpaceType::Lagrange);
  
  InterfaceField< std::complex< double >, Form::Form0 > gN(resolution, "gN", sigmaN | sigmaN_E | sigmaN_W, FunctionSpaceType::Lagrange);
  InterfaceField< std::complex< double >, Form::Form0 > &gN_E = gN;
  InterfaceField< std::complex< double >, Form::Form0 > &gN_W = gN;
//  InterfaceField< std::complex< double >, Form::Form0 > gN_E(resolution, "gN_E", sigmaN_E, FunctionSpaceType::Lagrange);
//  InterfaceField< std::complex< double >, Form::Form0 > gN_W(resolution, "gN_W", sigmaN_W, FunctionSpaceType::Lagrange);
  
  InterfaceField< std::complex< double >, Form::Form0 > gW(resolution, "gW", sigmaW | sigmaW_N | sigmaW_S, FunctionSpaceType::Lagrange);
  InterfaceField< std::complex< double >, Form::Form0 > &gW_N = gW;
  InterfaceField< std::complex< double >, Form::Form0 > &gW_S = gW;
//  InterfaceField< std::complex< double >, Form::Form0 > gW_N(resolution, "gW_N", sigmaW_N, FunctionSpaceType::Lagrange);
//  InterfaceField< std::complex< double >, Form::Form0 > gW_S(resolution, "gW_S", sigmaW_S, FunctionSpaceType::Lagrange);
  
  std::complex< double > im(0., 1.);
  AnalyticalFunction< helmholtz2D::SoftScatteringByACylinder< std::complex< double > > > solution(k, circleSize, xSize / 2., ySize / 2., 2 * k);
  
  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulation.addInterfaceField(gS);
//  formulation.addInterfaceField(gS_W);
//  formulation.addInterfaceField(gS_E);
  
  formulation.addInterfaceField(gE);
//  formulation.addInterfaceField(gE_S);
//  formulation.addInterfaceField(gE_N);
  
  formulation.addInterfaceField(gN);
//  formulation.addInterfaceField(gN_E);
//  formulation.addInterfaceField(gN_W);
  
  formulation.addInterfaceField(gW);
//  formulation.addInterfaceField(gW_N);
//  formulation.addInterfaceField(gW_S);
  
  // Add terms to the formulation
  for(unsigned int i = 0; i < nDom; ++i) {
    // Compute PML parameters
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaS = abs(y< std::complex< double > >() - (y< std::complex< double > >(omega(i)) - ySize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaE = abs(x< std::complex< double > >() - (x< std::complex< double > >(omega(i)) + xSize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaN = abs(y< std::complex< double > >() - (y< std::complex< double > >(omega(i)) + ySize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaW = abs(x< std::complex< double > >() - (x< std::complex< double > >(omega(i)) - xSize / 2.));

    gmshfem::function::ScalarFunction< std::complex< double > > sigS = 1. / (pmlSize - distSigmaS) - 1./ pmlSize;
    gmshfem::function::ScalarFunction< std::complex< double > > sigE = 1. / (pmlSize - distSigmaE) - 1./ pmlSize;
    gmshfem::function::ScalarFunction< std::complex< double > > sigN = 1. / (pmlSize - distSigmaN) - 1./ pmlSize;
    gmshfem::function::ScalarFunction< std::complex< double > > sigW = 1. / (pmlSize - distSigmaW) - 1./ pmlSize;

    gmshfem::function::ScalarFunction< std::complex< double > > kyS = 1. + im * sigS / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kxE = 1. + im * sigE / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kyN = 1. + im * sigN / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kxW = 1. + im * sigW / k;

    gmshfem::function::TensorFunction< std::complex< double > > DS = tensorDiag< std::complex< double > >(kyS, 1. / kyS, kyS);
    gmshfem::function::ScalarFunction< std::complex< double > > ES = kyS;

    gmshfem::function::TensorFunction< std::complex< double > > DE = tensorDiag< std::complex< double > >(1. / kxE, kxE, kxE);
    gmshfem::function::ScalarFunction< std::complex< double > > EE = kxE;

    gmshfem::function::TensorFunction< std::complex< double > > DN = tensorDiag< std::complex< double > >(kyN, 1. / kyN, kyN);
    gmshfem::function::ScalarFunction< std::complex< double > > EN = kyN;

    gmshfem::function::TensorFunction< std::complex< double > > DW = tensorDiag< std::complex< double > >(1. / kxW, kxW, kxW);
    gmshfem::function::ScalarFunction< std::complex< double > > EW = kxW;
  
    // VOLUME TERMS
    
    formulation(i).galerkin(grad(dof(u(i))), grad(tf(u(i))), omega(i), gauss);
    formulation(i).galerkin(- k * k * dof(u(i)), tf(u(i)), omega(i), gauss);
    
    // Physical source
    formulation(i).galerkin(dof(lambda(i)), tf(u(i)), gammaDir(i), gauss);
    formulation(i).galerkin(dof(u(i)), tf(lambda(i)), gammaDir(i), gauss);
    formulation(i).galerkin(formulation.physicalSource(-solution), tf(lambda(i)), gammaDir(i), gauss);
    
    // S
    formulation(i).galerkin(DS * grad(dof(u(i))), grad(tf(u(i))), pmlS(i), gauss);
    formulation(i).galerkin(- ES * k * k * dof(u(i)), tf(u(i)), pmlS(i), gauss);
    
    // E
    formulation(i).galerkin(DE * grad(dof(u(i))), grad(tf(u(i))), pmlE(i), gauss);
    formulation(i).galerkin(- EE * k * k * dof(u(i)), tf(u(i)), pmlE(i), gauss);
    
    // N
    formulation(i).galerkin(DN * grad(dof(u(i))), grad(tf(u(i))), pmlN(i), gauss);
    formulation(i).galerkin(- EN * k * k * dof(u(i)), tf(u(i)), pmlN(i), gauss);
    
    // W
    formulation(i).galerkin(DW * grad(dof(u(i))), grad(tf(u(i))), pmlW(i), gauss);
    formulation(i).galerkin(- EW * k * k * dof(u(i)), tf(u(i)), pmlW(i), gauss);
    
    // SE
    formulation(i).galerkin(DS * DE * grad(dof(u(i))), grad(tf(u(i))), pmlSE(i), gauss);
    formulation(i).galerkin(- ES * EE * k * k * dof(u(i)), tf(u(i)), pmlSE(i), gauss);
    
    // NE
    formulation(i).galerkin(DN * DE * grad(dof(u(i))), grad(tf(u(i))), pmlNE(i), gauss);
    formulation(i).galerkin(- EN * EE * k * k * dof(u(i)), tf(u(i)), pmlNE(i), gauss);
    
    // NW
    formulation(i).galerkin(DN * DW * grad(dof(u(i))), grad(tf(u(i))), pmlNW(i), gauss);
    formulation(i).galerkin(- EN * EW * k * k * dof(u(i)), tf(u(i)), pmlNW(i), gauss);
    
    // SW
    formulation(i).galerkin(DS * DW * grad(dof(u(i))), grad(tf(u(i))), pmlSW(i), gauss);
    formulation(i).galerkin(- ES * EW * k * k * dof(u(i)), tf(u(i)), pmlSW(i), gauss);
    
    // Artificial sources
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigmaS(i,j).isEmpty()) {
        formulation(i).galerkin(formulation.artificialSource( -gN(j,i) ), tf(u(i)), sigmaS(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gN_W(j,i) ), tf(u(i)), sigmaS_W(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gN_E(j,i) ), tf(u(i)), sigmaS_E(i,j), gauss);
      }
      if(!sigmaE(i,j).isEmpty()) {
        formulation(i).galerkin(formulation.artificialSource( -gW(j,i) ), tf(u(i)), sigmaE(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gW_S(j,i) ), tf(u(i)), sigmaE_S(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gW_N(j,i) ), tf(u(i)), sigmaE_N(i,j), gauss);
      }
      if(!sigmaN(i,j).isEmpty()) {
        formulation(i).galerkin(formulation.artificialSource( -gS(j,i) ), tf(u(i)), sigmaN(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gS_E(j,i) ), tf(u(i)), sigmaN_E(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gS_W(j,i) ), tf(u(i)), sigmaN_W(i,j), gauss);
      }
      if(!sigmaW(i,j).isEmpty()) {
        formulation(i).galerkin(formulation.artificialSource( -gE(j,i) ), tf(u(i)), sigmaW(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gE_N(j,i) ), tf(u(i)), sigmaW_N(i,j), gauss);
        formulation(i).galerkin(formulation.artificialSource( -gE_S(j,i) ), tf(u(i)), sigmaW_S(i,j), gauss);
      }
    }
    
    // INTERFACE TERMS
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      // S
      if(!sigmaS(i,j).isEmpty()) {
        formulation(i,j).galerkin(dof(gS(i,j)), tf(gS(i,j)), sigmaS(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gN(j,i) ), tf(gS(i,j)), sigmaS(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gS_W(i,j)), tf(gS_W(i,j)), sigmaS_W(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gN_W(j,i) ), tf(gS_W(i,j)), sigmaS_W(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gS_E(i,j)), tf(gS_E(i,j)), sigmaS_E(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gN_E(j,i) ), tf(gS_E(i,j)), sigmaS_E(i,j), gauss);
        
        if(!pmlS_W(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gE_S(i - nDomY,i) ), tf(gS(i,j)), pmlS_W(i,j), gauss);
        if(!pmlS_E(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gW_S(i + nDomY,i) ), tf(gS(i,j)), pmlS_E(i,j), gauss);
        
        formulation(i,j).galerkin(- 2. * DS * grad(u(i)), grad(tf(gS(i,j))), pmlS(i), gauss);
        formulation(i,j).galerkin(2. * ES * k * k * u(i), tf(gS(i,j)), pmlS(i), gauss);
                
        formulation(i,j).galerkin(- 2. * DS * DW * grad(u(i)), grad(tf(gS_W(i,j))), pmlSW(i), gauss);
        formulation(i,j).galerkin(2. * ES * EW * k * k * u(i), tf(gS_W(i,j)), pmlSW(i), gauss);

        formulation(i,j).galerkin(- 2. * DS * DE * grad(u(i)), grad(tf(gS_E(i,j))), pmlSE(i), gauss);
        formulation(i,j).galerkin(2. * ES * EE * k * k * u(i), tf(gS_E(i,j)), pmlSE(i), gauss);
      }
      
      // E
      if(!sigmaE(i,j).isEmpty()) {
        formulation(i,j).galerkin(dof(gE(i,j)), tf(gE(i,j)), sigmaE(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gW(j,i) ), tf(gE(i,j)), sigmaE(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gE_S(i,j)), tf(gE_S(i,j)), sigmaE_S(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gW_S(j,i) ), tf(gE_S(i,j)), sigmaE_S(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gE_N(i,j)), tf(gE_N(i,j)), sigmaE_N(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gW_N(j,i) ), tf(gE_N(i,j)), sigmaE_N(i,j), gauss);
        
        if(!pmlE_S(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gN_E(i - 1,i) ), tf(gE(i,j)), pmlE_S(i,j), gauss);
        if(!pmlE_N(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gS_E(i + 1,i) ), tf(gE(i,j)), pmlE_N(i,j), gauss);
        
        formulation(i,j).galerkin(- 2. * DE * grad(u(i)), grad(tf(gE(i,j))), pmlE(i), gauss);
        formulation(i,j).galerkin(2. * EE * k * k * u(i), tf(gE(i,j)), pmlE(i), gauss);
                
        formulation(i,j).galerkin(- 2. * DS * DE * grad(u(i)), grad(tf(gE_S(i,j))), pmlSE(i), gauss);
        formulation(i,j).galerkin(2. * ES * EE * k * k * u(i), tf(gE_S(i,j)), pmlSE(i), gauss);

        formulation(i,j).galerkin(- 2. * DN * DE * grad(u(i)), grad(tf(gE_N(i,j))), pmlNE(i), gauss);
        formulation(i,j).galerkin(2. * EN * EE * k * k * u(i), tf(gE_N(i,j)), pmlNE(i), gauss);
      }
      
      // N
      if(!sigmaN(i,j).isEmpty()) {
        formulation(i,j).galerkin(dof(gN(i,j)), tf(gN(i,j)), sigmaN(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gS(j,i) ), tf(gN(i,j)), sigmaN(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gN_E(i,j)), tf(gN_E(i,j)), sigmaN_E(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gS_E(j,i) ), tf(gN_E(i,j)), sigmaN_E(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gN_W(i,j)), tf(gN_W(i,j)), sigmaN_W(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gS_W(j,i) ), tf(gN_W(i,j)), sigmaN_W(i,j), gauss);
        
        if(!pmlN_E(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gW_N(i + nDomY,i) ), tf(gN(i,j)), pmlN_E(i,j), gauss);
        if(!pmlN_W(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gE_N(i - nDomY,i) ), tf(gN(i,j)), pmlN_W(i,j), gauss);
        
        formulation(i,j).galerkin(- 2. * DN * grad(u(i)), grad(tf(gN(i,j))), pmlN(i), gauss);
        formulation(i,j).galerkin(2. * EN * k * k * u(i), tf(gN(i,j)), pmlN(i), gauss);
                
        formulation(i,j).galerkin(- 2. * DN * DE * grad(u(i)), grad(tf(gN_E(i,j))), pmlNE(i), gauss);
        formulation(i,j).galerkin(2. * EN * EE * k * k * u(i), tf(gN_E(i,j)), pmlNE(i), gauss);

        formulation(i,j).galerkin(- 2. * DN * DW * grad(u(i)), grad(tf(gN_W(i,j))), pmlNW(i), gauss);
        formulation(i,j).galerkin(2. * EN * EW * k * k * u(i), tf(gN_W(i,j)), pmlNW(i), gauss);
      }
      
      // W
      if(!sigmaW(i,j).isEmpty()) {
        formulation(i,j).galerkin(dof(gW(i,j)), tf(gW(i,j)), sigmaW(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gE(j,i) ), tf(gW(i,j)), sigmaW(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gW_N(i,j)), tf(gW_N(i,j)), sigmaW_N(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gE_N(j,i) ), tf(gW_N(i,j)), sigmaW_N(i,j), gauss);
        
        formulation(i,j).galerkin(dof(gW_S(i,j)), tf(gW_S(i,j)), sigmaW_S(i,j), gauss);
        formulation(i,j).galerkin(formulation.artificialSource( gE_S(j,i) ), tf(gW_S(i,j)), sigmaW_S(i,j), gauss);
        
        if(!pmlW_N(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gS_W(i + 1,i) ), tf(gW(i,j)), pmlW_N(i,j), gauss);
        if(!pmlW_S(i,j).isEmpty() && withSquarePML) formulation(i,j).galerkin(formulation.artificialSource( 2. * gN_W(i - 1,i) ), tf(gW(i,j)), pmlW_S(i,j), gauss);
        
        formulation(i,j).galerkin(- 2. * DW * grad(u(i)), grad(tf(gW(i,j))), pmlW(i), gauss);
        formulation(i,j).galerkin(2. * EW * k * k * u(i), tf(gW(i,j)), pmlW(i), gauss);

        formulation(i,j).galerkin(- 2. * DN * DW * grad(u(i)), grad(tf(gW_N(i,j))), pmlNW(i), gauss);
        formulation(i,j).galerkin(2. * EN * EW * k * k * u(i), tf(gW_N(i,j)), pmlNW(i), gauss);

        formulation(i,j).galerkin(- 2. * DS * DW * grad(u(i)), grad(tf(gW_S(i,j))), pmlSW(i), gauss);
        formulation(i,j).galerkin(2. * ES * EW * k * k * u(i), tf(gW_S(i,j)), pmlSW(i), gauss);
      }
    }
  }
  
  // Solve the DDM formulation
  formulation.solve("gmres", 1e-6, 1000);
  
  if(errorMono) {
    gmshfem::domain::Domain omegaMono, pmlSMono, pmlEMono, pmlNMono, pmlWMono, pmlSEMono, pmlNEMono, pmlNWMono, pmlSWMono;
    for(unsigned int i = 0; i < static_cast< unsigned int >(nDom); ++i) {
      omegaMono |= omega(i);
    }
    
    for(unsigned int i = 0; i < static_cast< unsigned int >(nDomX); ++i) {
      pmlSMono |= pmlS(i * nDomY + 0);
      pmlNMono |= pmlN(i * nDomY + nDomY - 1);
    }
    for(unsigned int j = 0; j < static_cast< unsigned int >(nDomY); ++j) {
      pmlEMono |= pmlE((nDomX - 1) * nDomY + j);
      pmlWMono |= pmlW(0 * nDomY + j);
    }
    pmlSEMono = pmlSE((nDomX - 1) * nDomY + 0);
    pmlNEMono = pmlNE((nDomX - 1) * nDomY + nDomY - 1);
    pmlNWMono = pmlNW(0 * nDomY + nDomY - 1);
    pmlSWMono = pmlSW(0);
    
    gmshfem::function::TensorFunction< std::complex< double > > DSmono = getPmlDParameter(k, pmlSize, 0., false);
    gmshfem::function::TensorFunction< std::complex< double > > DEmono = getPmlDParameter(k, pmlSize, nDomX * xSize, true);
    gmshfem::function::TensorFunction< std::complex< double > > DNmono = getPmlDParameter(k, pmlSize, nDomY * ySize, false);
    gmshfem::function::TensorFunction< std::complex< double > > DWmono = getPmlDParameter(k, pmlSize, 0., true);
    
    gmshfem::function::ScalarFunction< std::complex< double > > ESmono = getPmlEParameter(k, pmlSize, 0., false);
    gmshfem::function::ScalarFunction< std::complex< double > > EEmono = getPmlEParameter(k, pmlSize, nDomX * xSize, true);
    gmshfem::function::ScalarFunction< std::complex< double > > ENmono = getPmlEParameter(k, pmlSize, nDomY * ySize, false);
    gmshfem::function::ScalarFunction< std::complex< double > > EWmono = getPmlEParameter(k, pmlSize, 0., true);
    
    gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > uMono(resolution, "uMono", gammaDir(circlePosX * nDomY + circlePosY) | omegaMono | pmlSMono | pmlEMono | pmlNMono | pmlWMono | pmlSEMono | pmlNEMono | pmlNWMono | pmlSWMono, FunctionSpaceType::Lagrange);
    gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > lambdaMono(resolution, "lambdaMono", gammaDir(circlePosX * nDomY + circlePosY), FunctionSpaceType::Lagrange);
    
    Formulation< std::complex< double > > monodomain("HelmholtzMono", resolution);
    
    monodomain.galerkin(grad(dof(uMono)), grad(tf(uMono)), omegaMono, gauss);
    monodomain.galerkin(- k * k * dof(uMono), tf(uMono), omegaMono, gauss);
  
    monodomain.galerkin(dof(lambdaMono), tf(uMono), gammaDir(circlePosX * nDomY + circlePosY), gauss);
    monodomain.galerkin(dof(uMono), tf(lambdaMono), gammaDir(circlePosX * nDomY + circlePosY), gauss);
    monodomain.galerkin(- solution, tf(lambdaMono), gammaDir(circlePosX * nDomY + circlePosY), gauss);
    
    monodomain.galerkin(DSmono * grad(dof(uMono)), grad(tf(uMono)), pmlSMono, gauss);
    monodomain.galerkin(- k * k * ESmono * dof(uMono), tf(uMono), pmlSMono, gauss);
    
    monodomain.galerkin(DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlEMono, gauss);
    monodomain.galerkin(- k * k * EEmono * dof(uMono), tf(uMono), pmlEMono, gauss);
    
    monodomain.galerkin(DNmono * grad(dof(uMono)), grad(tf(uMono)), pmlNMono, gauss);
    monodomain.galerkin(- k * k * ENmono * dof(uMono), tf(uMono), pmlNMono, gauss);
    
    monodomain.galerkin(DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlWMono, gauss);
    monodomain.galerkin(- k * k * EWmono * dof(uMono), tf(uMono), pmlWMono, gauss);
    
    monodomain.galerkin(DSmono * DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlSEMono, gauss);
    monodomain.galerkin(- k * k * ESmono * EEmono * dof(uMono), tf(uMono), pmlSEMono, gauss);
    
    monodomain.galerkin(DNmono * DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlNEMono, gauss);
    monodomain.galerkin(- k * k * ENmono * EEmono * dof(uMono), tf(uMono), pmlNEMono, gauss);
    
    monodomain.galerkin(DNmono * DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlNWMono, gauss);
    monodomain.galerkin(- k * k * ENmono * EWmono * dof(uMono), tf(uMono), pmlNWMono, gauss);
    
    monodomain.galerkin(DSmono * DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlSWMono, gauss);
    monodomain.galerkin(- k * k * ESmono * EWmono * dof(uMono), tf(uMono), pmlSWMono, gauss);
    
    monodomain.pre();
    monodomain.assemble();
    monodomain.solve();
    
    save(uMono);
    
    for(unsigned int i = 0; i < nDom; ++i) {
      save(uMono - u(i), omega(i), "eMono_" + std::to_string(i));
    }
    
    // L2 error
    double num = 0., den = 0.;
    for(unsigned int i = 0; i < nDom; ++i) {
      std::complex< double > denLocal = integrate(pow(abs(uMono), 2), omega(i), gauss);
      std::complex< double > numLocal = integrate(pow(abs(uMono - u(i)), 2), omega(i), gauss);
      num += numLocal.real();
      den += denLocal.real();
    }
    msg::info << "L2 mono domain error = " << std::sqrt(num / den) << msg::endl;
  }
  
  for(unsigned int i = 0; i < nDom; ++i) {
    save(+u(i), omega(i), "u_" + std::to_string(i));
    //save(u(i));
    save(solution - u(i), omega(i), "e_" + std::to_string(i));
    for(unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if(!sigmaS(i,j).isEmpty()) save(gS(i,j));
      if(!sigmaE(i,j).isEmpty()) save(gE(i,j));
      if(!sigmaN(i,j).isEmpty()) save(gN(i,j));
      if(!sigmaW(i,j).isEmpty()) save(gW(i,j));
    }
  }
  
  return 0;
}

gmshfem::function::TensorFunction< std::complex< double > > getPmlDParameter(const double k, const double pmlSize, const double pos, const bool onX)
{
  gmshfem::function::ScalarFunction< std::complex< double > > kx = 1.;
  gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
  gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;

  std::complex< double > I(0., 1.);
  if(onX) {
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - pos);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigma) - 1./ pmlSize;
    kx = 1. + I * sigmaX / k;
  }
  else { // onY
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(y< std::complex< double > >() - pos);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaY = 1. / (pmlSize - distSigma) - 1./ pmlSize;
    ky = 1. + I * sigmaY / k;
  }

  return tensorDiag< std::complex< double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
}

gmshfem::function::ScalarFunction< std::complex< double > > getPmlEParameter(const double k, const double pmlSize, const double pos, const bool onX)
{
  gmshfem::function::ScalarFunction< std::complex< double > > kx = 1.;
  gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
  gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;

  std::complex< double > I(0., 1.);
  if(onX) {
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - pos);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigma) - 1./ pmlSize;
    kx = 1. + I * sigmaX / k;
  }
  else { // onY
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(y< std::complex< double > >() - pos);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaY = 1. / (pmlSize - distSigma) - 1./ pmlSize;
    ky = 1. + I * sigmaY / k;
  }

  return kx * ky * kz;
}
