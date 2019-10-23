#include "AnalyticalFunction.h"
#include "FieldNode.h"
#include "FieldOperatorDDM.h"
#include "FormulationDDM.h"
#include "GmshDdm.h"
#include "GmshFem.h"
#include "InterfaceFieldNode.h"
#include "scalarNullaryOperatorsDDM.h"
#include "scalarVolumeFieldOperators.h"
#include "vectorVolumeFieldOperators.h"


using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::analytics;
using namespace gmshfem::analytics::helmholtz2D;
using namespace gmshfem::function;
using namespace gmshfem::common;
using namespace gmshfem::domain;
using namespace gmshfem;

using namespace gmshddm::problem;
using namespace gmshddm::field;
using namespace gmshddm::function;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm;

struct Subdomains {
  VolumeDomain omega;
  VolumeDomain gammaDir;
  VolumeDomain gammaInf;
  VolumeDomain border;
  VolumeDomain pmlS;
  VolumeDomain pmlE;
  VolumeDomain pmlN;
  VolumeDomain pmlW;
  VolumeDomain pmlSE;
  VolumeDomain pmlNE;
  VolumeDomain pmlNW;
  VolumeDomain pmlSW;
  VolumeDomain pmlInfS;
  VolumeDomain pmlInfE;
  VolumeDomain pmlInfN;
  VolumeDomain pmlInfW;
  VolumeDomain pmlInfSE;
  VolumeDomain pmlInfNE;
  VolumeDomain pmlInfNW;
  VolumeDomain pmlInfSW;
  InterfaceDomain crossPoint;
  InterfaceDomain sigma;
  InterfaceDomain sigmaX;
  InterfaceDomain sigmaXTop;
  InterfaceDomain sigmaXBottom;
  InterfaceDomain sigmaXTopY;
  InterfaceDomain sigmaXBottomY;
  InterfaceDomain sigmaY;
  InterfaceDomain sigmaYRight;
  InterfaceDomain sigmaYLeft;
  InterfaceDomain sigmaYRightX;
  InterfaceDomain sigmaYLeftX;
  InterfaceDomain sigmaTot;
  InterfaceDomain pmlX;
  InterfaceDomain pmlY;
  InterfaceDomain pmlXTop;
  InterfaceDomain pmlXBottom;
  InterfaceDomain pmlYRight;
  InterfaceDomain pmlYLeft;
  InterfaceDomain pmlXTopExt;
  InterfaceDomain pmlXBottomExt;
  InterfaceDomain pmlYRightExt;
  InterfaceDomain pmlYLeftExt;


  Subdomains(const unsigned int nDom) :
    omega(nDom), gammaDir(nDom), gammaInf(nDom), border(nDom), pmlS(nDom), pmlE(nDom), pmlN(nDom), pmlW(nDom), pmlSE(nDom), pmlNE(nDom), pmlNW(nDom), pmlSW(nDom), pmlInfS(nDom), pmlInfE(nDom), pmlInfN(nDom), pmlInfW(nDom), pmlInfSE(nDom), pmlInfNE(nDom), pmlInfNW(nDom), pmlInfSW(nDom), crossPoint(nDom), sigma(nDom), sigmaX(nDom), sigmaXTop(nDom), sigmaXBottom(nDom), sigmaXTopY(nDom), sigmaXBottomY(nDom), sigmaY(nDom), sigmaYRight(nDom), sigmaYLeft(nDom), sigmaYRightX(nDom), sigmaYLeftX(nDom), sigmaTot(nDom), pmlX(nDom), pmlY(nDom), pmlXTop(nDom), pmlXBottom(nDom), pmlYRight(nDom), pmlYLeft(nDom), pmlXTopExt(nDom), pmlXBottomExt(nDom), pmlYRightExt(nDom), pmlYLeftExt(nDom)
  {
  }
};

gmshfem::function::TensorFunction< std::complex< double > > getPmlDParameter(const double k, const double pmlSize, const double pos, const bool onX);
gmshfem::function::ScalarFunction< std::complex< double > > getPmlEParameter(const double k, const double pmlSize, const double pos, const bool onX);

void waveguide(Subdomains &subdomains, const unsigned int nDom, const double l, const double L, const double lc, const double pmlSize)
{
  if(nDom < 2) {
    gmshfem::msg::error << "nDom should be at least equal to 2." << gmshfem::msg::endl;
    exit(0);
  }
  gmsh::model::add("waveguide");

  const double domainSize = L / nDom;
  if(domainSize - 2. * pmlSize < 0) {
    gmshfem::msg::error << "The pml size is too big." << gmshfem::msg::endl;
    exit(0);
  }

  std::vector< std::vector< int > > borders(nDom);
  std::vector< int > omegas(nDom);
  std::vector< int > sigmas(nDom - 1);
  std::vector< std::pair< int, int > > pmls(nDom - 1);

  int p[2];

  p[0] = gmsh::model::geo::addPoint(0., l, 0., lc);
  p[1] = gmsh::model::geo::addPoint(0., 0., 0., lc);

  int line = gmsh::model::geo::addLine(p[0], p[1]);
  gmsh::model::addPhysicalGroup(1, {line}, 1);
  gmsh::model::setPhysicalName(1, 1, "gammaDir");

  for(unsigned int i = 0; i < nDom; ++i) {
    std::vector< std::pair< int, int > > extrudeEntities;
    gmsh::model::geo::extrude({std::make_pair(1, line)}, domainSize - 2. * pmlSize, 0., 0., extrudeEntities, {static_cast< int >((domainSize - 2. * pmlSize) / lc)}, std::vector< double >(), true);
    line = extrudeEntities[0].second;
    omegas[i] = extrudeEntities[1].second;
    borders[i].push_back(extrudeEntities[2].second);
    borders[i].push_back(extrudeEntities[3].second);

    if(i != nDom - 1) {
      gmsh::model::geo::extrude({std::make_pair(1, line)}, pmlSize, 0., 0., extrudeEntities, {static_cast< int >(pmlSize / lc)}, std::vector< double >(), true);
      line = extrudeEntities[0].second;
      sigmas[i] = extrudeEntities[0].second;
      pmls[i].first = extrudeEntities[1].second;
      borders[i].push_back(extrudeEntities[2].second);
      borders[i].push_back(extrudeEntities[3].second);
      borders[i + 1].push_back(extrudeEntities[2].second);
      borders[i + 1].push_back(extrudeEntities[3].second);

      gmsh::model::geo::extrude({std::make_pair(1, line)}, pmlSize, 0., 0., extrudeEntities, {static_cast< int >(pmlSize / lc)}, std::vector< double >(), true);
      line = extrudeEntities[0].second;
      pmls[i].second = extrudeEntities[1].second;
      borders[i].push_back(extrudeEntities[2].second);
      borders[i].push_back(extrudeEntities[3].second);
      borders[i + 1].push_back(extrudeEntities[2].second);
      borders[i + 1].push_back(extrudeEntities[3].second);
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

  for(unsigned int i = 0; i < pmls.size(); ++i) {
    gmsh::model::addPhysicalGroup(2, {pmls[i].first}, 1000 + i);
    gmsh::model::setPhysicalName(2, 1000 + i, "pml_" + std::to_string(i + 1) + "_" + std::to_string(i));

    gmsh::model::addPhysicalGroup(2, {pmls[i].second}, 1100 + i);
    gmsh::model::setPhysicalName(2, 1100 + i, "pml_" + std::to_string(i) + "_" + std::to_string(i + 1));
  }

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();

  for(unsigned int i = 0; i < nDom; ++i) {
    subdomains.omega(i) = Domain(2, i + 1);
    if(i != 0) {
      subdomains.omega(i) |= Domain(2, 1100 + i - 1);
    }
    if(i != nDom - 1) {
      subdomains.omega(i) |= Domain(2, 1000 + i);
    }

    if(i == 0) {
      subdomains.gammaDir(i) = Domain(1, 1);
    }
    else if(i == nDom - 1) {
      subdomains.gammaInf(i) = Domain(1, 2);
    }

    for(unsigned int j = 0; j < borders[i].size(); ++j) {
      subdomains.border(i) |= Domain(1, 100 + i);
    }
  }

  for(unsigned int i = 0; i < nDom; ++i) {
    if(i != 0) {
      subdomains.sigma(i, i - 1) = Domain(1, 200 + i - 1);
      subdomains.pmlX(i, i - 1) = Domain(2, 1000 + i - 1);
    }
    if(i != nDom - 1) {
      subdomains.sigma(i, i + 1) = Domain(1, 200 + i);
      subdomains.pmlX(i, i + 1) = Domain(2, 1100 + i);
    }
  }
}

void checkerboard(Subdomains &subdomains, const unsigned int nDomX, const unsigned int nDomY, const double xSize, const double ySize, const double circleSize, const double pmlSize, const double lc, const bool pml = false, const unsigned int circlePosX = 0, const unsigned int circlePosY = 0)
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
      gmsh::model::addPhysicalGroup(2, {omega[i][j]}, j * nDomX + i + 1);
      gmsh::model::setPhysicalName(2, j * nDomX + i + 1, "omega_" + std::to_string(i) + "_" + std::to_string(j));

      for(unsigned int k = 0; k < 4; ++k) {
        gmsh::model::addPhysicalGroup(1, {borders[i][j][k]}, (k + 1) * 1000 + j * nDomX + i + 1);
        gmsh::model::setPhysicalName(1, (k + 1) * 1000 + j * nDomX + i + 1, "border_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
      }

      if(pml) {
        for(unsigned int k = 0; k < 4; ++k) {
          gmsh::model::addPhysicalGroup(2, {pmls[i][j][k]}, (k + 1) * 1000 + j * nDomX + i + 1);
          gmsh::model::setPhysicalName(2, (k + 1) * 1000 + j * nDomX + i + 1, "pml_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
          
          gmsh::model::addPhysicalGroup(1, {pmlsInf[i][j][k]}, (k + 1) * 100000 + j * nDomX + i + 1);
          gmsh::model::setPhysicalName(1, (k + 1) * 100000 + j * nDomX + i + 1, "pmlInf_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));

          gmsh::model::addPhysicalGroup(2, {pmlsSquare[i][j][k]}, (k + 1) * 10000 + j * nDomX + i + 1);
          gmsh::model::setPhysicalName(2, (k + 1) * 10000 + j * nDomX + i + 1, "pmlSquare_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));

          gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][k][0]}, 10000 + (k + 1) * 1000 + j * nDomX + i + 1);
          gmsh::model::setPhysicalName(1, 10000 + (k + 1) * 1000 + j * nDomX + i + 1, "pmlBnd_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k) + "_0");

          gmsh::model::addPhysicalGroup(1, {pmlsBnd[i][j][k][1]}, 20000 + (k + 1) * 1000 + j * nDomX + i + 1);
          gmsh::model::setPhysicalName(1, 20000 + (k + 1) * 1000 + j * nDomX + i + 1, "pmlBnd_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k) + "_1");
        }
      }
    }
  }
  
  // Work only for 2 by 2 grid
  if(nDomX == 2 && nDomY == 2) {
    std::vector< std::pair< int, int > > entities;
    gmsh::model::getEntitiesInBoundingBox(xSize, ySize, 0., xSize, ySize, 0., entities, 0);
    gmsh::model::addPhysicalGroup(0, {entities[0].second}, 1);
    gmsh::model::setPhysicalName(0, 1, "cp1");
    
    // To improve
    subdomains.crossPoint(0, 1) = Domain(0, 1);
    subdomains.crossPoint(0, 2) = Domain(0, 1);
    
    subdomains.crossPoint(1, 0) = Domain(0, 1);
    subdomains.crossPoint(1, 3) = Domain(0, 1);
    
    subdomains.crossPoint(2, 0) = Domain(0, 1);
    subdomains.crossPoint(2, 3) = Domain(0, 1);
    
    subdomains.crossPoint(3, 1) = Domain(0, 1);
    subdomains.crossPoint(3, 2) = Domain(0, 1);
  }
  else {
    msg::warning << "CrossPoints are not defined in this case." << msg::endl;
  }

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::generate();

  for(unsigned int i = 0; i < nDomX; ++i) {
    for(unsigned int j = 0; j < nDomY; ++j) {
      subdomains.omega(i * nDomY + j) = Domain(2, j * nDomX + i + 1);
      if(i == circlePosX && j == circlePosY) {
        subdomains.gammaDir(i * nDomY + j) = Domain(1, 1);
      }

      if(i == 0) {
        // abc
        if(pml) {
          subdomains.pmlW(i * nDomY + j) = Domain(2, (3 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlInfW(i * nDomY + j) = Domain(1, (3 + 1) * 1000 + j * nDomX + i + 1);
        }
        subdomains.gammaInf(i * nDomY + j) |= Domain(1, (3 + 1) * 1000 + j * nDomX + i + 1);
      }
      if(i == nDomX - 1) {
        // abc
        if(pml) {
          subdomains.pmlE(i * nDomY + j) = Domain(2, (1 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlInfE(i * nDomY + j) = Domain(1, (1 + 1) * 1000 + j * nDomX + i + 1);
        }
        subdomains.gammaInf(i * nDomY + j) |= Domain(1, (1 + 1) * 1000 + j * nDomX + i + 1);
      }

      if(j == 0) {
        // abc
        if(pml) {
          subdomains.pmlS(i * nDomY + j) = Domain(2, (0 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlInfS(i * nDomY + j) = Domain(1, (0 + 1) * 1000 + j * nDomX + i + 1);
        }
        subdomains.gammaInf(i * nDomY + j) |= Domain(1, (0 + 1) * 1000 + j * nDomX + i + 1);
      }
      if(j == nDomY - 1) {
        // abc
        if(pml) {
          subdomains.pmlN(i * nDomY + j) = Domain(2, (2 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlInfN(i * nDomY + j) = Domain(1, (2 + 1) * 1000 + j * nDomX + i + 1);
        }
        subdomains.gammaInf(i * nDomY + j) |= Domain(1, (2 + 1) * 1000 + j * nDomX + i + 1);
      }

      if(pml) {
        if(i == 0 && j == 0) {
          subdomains.pmlSW(i * nDomY + j) = Domain(2, (3 + 1) * 10000 + j * nDomX + i + 1);
        }

        if(i == nDomX - 1 && j == 0) {
          subdomains.pmlSE(i * nDomY + j) = Domain(2, (0 + 1) * 10000 + j * nDomX + i + 1);
        }

        if(i == 0 && j == nDomY - 1) {
          subdomains.pmlNW(i * nDomY + j) = Domain(2, (2 + 1) * 10000 + j * nDomX + i + 1);
        }

        if(i == nDomX - 1 && j == nDomY - 1) {
          subdomains.pmlNE(i * nDomY + j) = Domain(2, (1 + 1) * 10000 + j * nDomX + i + 1);
        }
      }
    }
  }

  for(unsigned int i = 0; i < nDomX; ++i) {
    for(unsigned int j = 0; j < nDomY; ++j) {
      if(j != 0) {
        subdomains.sigmaY(i * nDomY + j, i * nDomY + j - 1) |= Domain(1, (0 + 1) * 1000 + j * nDomX + i + 1);
        subdomains.sigma(i * nDomY + j, i * nDomY + j - 1) |= Domain(1, (0 + 1) * 1000 + j * nDomX + i + 1);
        if(pml) {
          if(i < nDomX - 1) {
            subdomains.sigmaYRightX(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(1, 10000 + (1 + 1) * 1000 + j * nDomX + i + 1);
          }
          if(i > 0) {
            subdomains.sigmaYLeftX(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(1, 20000 + (3 + 1) * 1000 + j * nDomX + i + 1);
          }
        
          subdomains.sigmaYRight(i * nDomY + j, i * nDomY + j - 1) |= Domain(1, 10000 + (1 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaYLeft(i * nDomY + j, i * nDomY + j - 1) |= Domain(1, 20000 + (3 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaTot(i * nDomY + j, i * nDomY + j - 1) |= subdomains.sigma(i * nDomY + j, i * nDomY + j - 1) | subdomains.sigmaYLeft(i * nDomY + j, i * nDomY + j - 1) | subdomains.sigmaYRight(i * nDomY + j, i * nDomY + j - 1);
        
          subdomains.pmlS(i * nDomY + j) |= Domain(2, (0 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlSE(i * nDomY + j) |= Domain(2, (0 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlSW(i * nDomY + j) |= Domain(2, (3 + 1) * 10000 + j * nDomX + i + 1);

          subdomains.pmlY(i * nDomY + j, i * nDomY + j - 1) |= Domain(2, (0 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlYLeft(i * nDomY + j, i * nDomY + j - 1) |= Domain(2, (3 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlYRight(i * nDomY + j, i * nDomY + j - 1) |= Domain(2, (0 + 1) * 10000 + j * nDomX + i + 1);
          
          if(i == 0) {
            subdomains.pmlYLeftExt(i * nDomY + j, i * nDomY + j - 1) |= Domain(2, (3 + 1) * 10000 + j * nDomX + i + 1);
          }
          if(i == nDomX - 1) {
            subdomains.pmlYRightExt(i * nDomY + j, i * nDomY + j - 1) |= Domain(2, (0 + 1) * 10000 + j * nDomX + i + 1);
          }
        }
      }

      if(i != nDomX - 1) {
        subdomains.sigmaX(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(1, (1 + 1) * 1000 + j * nDomX + i + 1);
        subdomains.sigma(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(1, (1 + 1) * 1000 + j * nDomX + i + 1);
        if(pml) {
          if(j < nDomY - 1) {
            subdomains.sigmaXTopY(i * nDomY + j, i * nDomY + j + 1) |= Domain(1, 10000 + (2 + 1) * 1000 + j * nDomX + i + 1);
          }
          if(j > 0) {
            subdomains.sigmaXBottomY(i * nDomY + j, i * nDomY + j - 1) |= Domain(1, 20000 + (0 + 1) * 1000 + j * nDomX + i + 1);
          }
          
          subdomains.sigmaXTop(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(1, 10000 + (2 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaXBottom(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(1, 20000 + (0 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaTot(i * nDomY + j, (i + 1) * nDomY + j) |= subdomains.sigma(i * nDomY + j, (i + 1) * nDomY + j) | subdomains.sigmaXTop(i * nDomY + j, (i + 1) * nDomY + j) | subdomains.sigmaXBottom(i * nDomY + j, (i + 1) * nDomY + j);
        
          subdomains.pmlE(i * nDomY + j) |= Domain(2, (1 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlNE(i * nDomY + j) |= Domain(2, (1 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlSE(i * nDomY + j) |= Domain(2, (0 + 1) * 10000 + j * nDomX + i + 1);

          subdomains.pmlX(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(2, (1 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlXTop(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(2, (1 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlXBottom(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(2, (0 + 1) * 10000 + j * nDomX + i + 1);
          
          if(j == 0) {
            subdomains.pmlXBottomExt(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(2, (0 + 1) * 10000 + j * nDomX + i + 1);
          }
          if(j == nDomY - 1) {
            subdomains.pmlXTopExt(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(2, (1 + 1) * 10000 + j * nDomX + i + 1);
          }
        }
      }

      if(j != nDomY - 1) {
        subdomains.sigmaY(i * nDomY + j, i * nDomY + j + 1) |= Domain(1, (2 + 1) * 1000 + j * nDomX + i + 1);
        subdomains.sigma(i * nDomY + j, i * nDomY + j + 1) |= Domain(1, (2 + 1) * 1000 + j * nDomX + i + 1);
        if(pml) {
          if(i > 0) {
            subdomains.sigmaYLeftX(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(1, 10000 + (3 + 1) * 1000 + j * nDomX + i + 1);
          }
          if(i < nDomX - 1) {
            subdomains.sigmaYRightX(i * nDomY + j, (i + 1) * nDomY + j) |= Domain(1, 20000 + (1 + 1) * 1000 + j * nDomX + i + 1);
          }
          
          subdomains.sigmaYLeft(i * nDomY + j, i * nDomY + j + 1) |= Domain(1, 10000 + (3 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaYRight(i * nDomY + j, i * nDomY + j + 1) |= Domain(1, 20000 + (1 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaTot(i * nDomY + j, i * nDomY + j + 1) |= subdomains.sigma(i * nDomY + j, i * nDomY + j + 1) | subdomains.sigmaYLeft(i * nDomY + j, i * nDomY + j + 1) | subdomains.sigmaYRight(i * nDomY + j, i * nDomY + j + 1);
    
          subdomains.pmlN(i * nDomY + j) |= Domain(2, (2 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlNE(i * nDomY + j) |= Domain(2, (1 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlNW(i * nDomY + j) |= Domain(2, (2 + 1) * 10000 + j * nDomX + i + 1);

          subdomains.pmlY(i * nDomY + j, i * nDomY + j + 1) |= Domain(2, (2 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlYRight(i * nDomY + j, i * nDomY + j + 1) |= Domain(2, (1 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlYLeft(i * nDomY + j, i * nDomY + j + 1) |= Domain(2, (2 + 1) * 10000 + j * nDomX + i + 1);
          
          if(i == 0) {
            subdomains.pmlYLeftExt(i * nDomY + j, i * nDomY + j + 1) |= Domain(2, (2 + 1) * 10000 + j * nDomX + i + 1);
          }
          if(i == nDomX - 1) {
            subdomains.pmlYRightExt(i * nDomY + j, i * nDomY + j + 1) |= Domain(2, (1 + 1) * 10000 + j * nDomX + i + 1);
          }
        }
      }

      if(i != 0) {
        subdomains.sigmaX(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(1, (3 + 1) * 1000 + j * nDomX + i + 1);
        subdomains.sigma(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(1, (3 + 1) * 1000 + j * nDomX + i + 1);
        if(pml) {
          if(j > 0) {
            subdomains.sigmaXBottomY(i * nDomY + j, i * nDomY + j - 1) |= Domain(1, 10000 + (0 + 1) * 1000 + j * nDomX + i + 1);
          }
          if(j < nDomY - 1) {
            subdomains.sigmaXTopY(i * nDomY + j, i * nDomY + j + 1) |= Domain(1, 20000 + (2 + 1) * 1000 + j * nDomX + i + 1);
          }
          
          subdomains.sigmaXBottom(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(1, 10000 + (0 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaXTop(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(1, 20000 + (2 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.sigmaTot(i * nDomY + j, (i - 1) * nDomY + j) |= subdomains.sigma(i * nDomY + j, (i - 1) * nDomY + j) | subdomains.sigmaXBottom(i * nDomY + j, (i - 1) * nDomY + j) | subdomains.sigmaXTop(i * nDomY + j, (i - 1) * nDomY + j);
        
          subdomains.pmlW(i * nDomY + j) |= Domain(2, (3 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlNW(i * nDomY + j) |= Domain(2, (2 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlSW(i * nDomY + j) |= Domain(2, (3 + 1) * 10000 + j * nDomX + i + 1);

          subdomains.pmlX(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(2, (3 + 1) * 1000 + j * nDomX + i + 1);
          subdomains.pmlXTop(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(2, (2 + 1) * 10000 + j * nDomX + i + 1);
          subdomains.pmlXBottom(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(2, (3 + 1) * 10000 + j * nDomX + i + 1);
          
          if(j == 0) {
            subdomains.pmlXBottomExt(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(2, (3 + 1) * 10000 + j * nDomX + i + 1);
          }
          if(j == nDomY - 1) {
            subdomains.pmlXTopExt(i * nDomY + j, (i - 1) * nDomY + j) |= Domain(2, (2 + 1) * 10000 + j * nDomX + i + 1);
          }
        }
      }
    }
  }
}

//
// ############################################################################################################################
//

int main(int argc, char **argv)
{
  gmshddm::common::GmshDdm gmshDdm(argc, argv);

  int testCase = 1;
  gmshDdm.userDefinedParameter(testCase, "testCase");
  int nDom = 2;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  int iterMax = 1000;
  gmshDdm.userDefinedParameter(iterMax, "iterMax");

  double pmlSize = 0.1;
  gmshDdm.userDefinedParameter(pmlSize, "pmlSize");
  double tolerance = 1e-6;
  gmshDdm.userDefinedParameter(tolerance, "tol");

  if(testCase == 1) { // Ok: field u shows a linear descrease in the PML
    Subdomains subdomains(nDom);
    waveguide(subdomains, nDom, 1., 2., 0.01, pmlSize);
    // gmsh::fltk::run();

    std::vector< std::vector< unsigned int > > topology(nDom);
    for(unsigned int i = 0; i < nDom; ++i) {
      if(i != 0) {
        topology[i].push_back(i - 1);
      }
      if(i != nDom - 1) {
        topology[i].push_back(i + 1);
      }
    }
    FormulationDDM< std::complex< double > > formulation(topology);

    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", subdomains.omega | subdomains.pmlX | subdomains.gammaDir, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", subdomains.gammaDir, FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", subdomains.sigma, FunctionSpaceType::Lagrange);

    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double > I(0., 1.);
    const std::string gauss = "Gauss6";

    formulation.addInterfaceField(&g);

    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - x< std::complex< double > >(subdomains.sigma));
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigma);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX / k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
    gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex< double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    gmshfem::function::ScalarFunction< std::complex< double > > E = kx * ky * kz;

    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), subdomains.omega, gauss);
    formulation.volumeGalerkin(-k * k * dof(u), tf(u), subdomains.omega, gauss);

    formulation.volumeGalerkin(dof(lambda), tf(u), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(formulation.physicalSource(-1.), tf(lambda), subdomains.gammaDir, gauss);

    formulation.volumeGalerkin(-I * k * dof(u), tf(u), subdomains.gammaInf, gauss);
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(g)), tf(u), subdomains.sigma, gauss);
    formulation.volumeGalerkin(D * grad(dof(u)), grad(tf(u)), subdomains.pmlX, gauss);
    formulation.volumeGalerkin(-k * k * E * dof(u), tf(u), subdomains.pmlX, gauss);

    // Surfacic
    formulation.interfaceGalerkin(dof(g), tf(g), subdomains.sigma, gauss);
    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), subdomains.sigma, gauss);
    formulation.interfaceGalerkin(-2. * D * grad(u), grad(tf(g)), subdomains.pmlX, gauss);
    formulation.interfaceGalerkin(2. * k * k * E * u, tf(g), subdomains.pmlX, gauss);

    formulation.solve("gmres");

    formulation.save(u, subdomains.omega, "u");
    formulation.save(norm(+u), subdomains.pmlX, "uPml");
  }
  else if(testCase == 2) {
    const double l = 1.;
    Subdomains subdomains(nDom);
    waveguide(subdomains, nDom, l, 2., 0.01, pmlSize);

    std::vector< std::vector< unsigned int > > topology(nDom);
    for(unsigned int i = 0; i < nDom; ++i) {
      if(i != 0) {
        topology[i].push_back(i - 1);
      }
      if(i != nDom - 1) {
        topology[i].push_back(i + 1);
      }
    }
    FormulationDDM< std::complex< double > > formulation(topology);

    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", subdomains.omega | subdomains.pmlX, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", subdomains.gammaDir, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambdaBorder("lambdaBorder", subdomains.border, FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", subdomains.sigma, FunctionSpaceType::Lagrange);

    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double > I(0., 1.);
    const std::string gauss = "Gauss6";

    formulation.addInterfaceField(&g);

    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - x< std::complex< double > >(subdomains.sigma));
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigma);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX / k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
    gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex< double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    gmshfem::function::ScalarFunction< std::complex< double > > E = kx * ky * kz;

    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), subdomains.omega, gauss);
    formulation.volumeGalerkin(-k * k * dof(u), tf(u), subdomains.omega, gauss);

    formulation.volumeGalerkin(dof(lambda), tf(u), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), subdomains.gammaDir, gauss);
    int n = 1;
    gmshDdm.userDefinedParameter(n, "n");
    formulation.volumeGalerkin(formulation.physicalSource(-sin(n / l * pi * y< std::complex< double > >())), tf(lambda), subdomains.gammaDir, gauss);

    formulation.volumeGalerkin(dof(lambdaBorder), tf(u), subdomains.border, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambdaBorder), subdomains.border, gauss);
    formulation.volumeGalerkin(formulation.physicalSource(0.), tf(lambdaBorder), subdomains.border, gauss);

    formulation.volumeGalerkin(-I * k * dof(u), tf(u), subdomains.gammaInf, gauss);
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(g)), tf(u), subdomains.sigma, gauss);
    formulation.volumeGalerkin(D * grad(dof(u)), grad(tf(u)), subdomains.pmlX, gauss);
    formulation.volumeGalerkin(-k * k * E * dof(u), tf(u), subdomains.pmlX, gauss);

    // Surfacic
    formulation.interfaceGalerkin(dof(g), tf(g), subdomains.sigma, gauss);
    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), subdomains.sigma, gauss);
    formulation.interfaceGalerkin(-2. * D * grad(u), grad(tf(g)), subdomains.pmlX, gauss);
    formulation.interfaceGalerkin(2. * k * k * E * u, tf(g), subdomains.pmlX, gauss);

    formulation.solve("gmres");

    formulation.save(u, subdomains.omega, "u");
  }
  else if(testCase == 3) {
    const double l = 1.;
    const double L = 4.;
    Subdomains subdomains(nDom);
    waveguide(subdomains, nDom, l, L, 0.01, pmlSize);

    std::vector< std::vector< unsigned int > > topology(nDom);
    for(unsigned int i = 0; i < nDom; ++i) {
      if(i != 0) {
        topology[i].push_back(i - 1);
      }
      if(i != nDom - 1) {
        topology[i].push_back(i + 1);
      }
    }
    FormulationDDM< std::complex< double > > formulation(topology);

    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", subdomains.omega | subdomains.pmlX, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", subdomains.gammaDir, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambdaBorder("lambdaBorder", subdomains.border, FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", subdomains.sigma, FunctionSpaceType::Lagrange);

    const double pi = 3.14159265358979323846264338327950288;
    const std::complex< double > I(0., 1.);
    const std::string gauss = "Gauss6";

    formulation.addInterfaceField(&g);

    double om = 20. * pi;
    gmshfem::function::ScalarFunction< std::complex< double > > c = 1.25 * (1. - 0.4 * exp(-32 * (y< std::complex< double > >() - l / 2.) * (y< std::complex< double > >() - l / 2.)));
    gmshfem::function::ScalarFunction< std::complex< double > > k = om / c;

    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(x< std::complex< double > >() - x< std::complex< double > >(subdomains.sigma));
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigma);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX / k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1.;
    gmshfem::function::ScalarFunction< std::complex< double > > kz = 1.;
    TensorFunction< std::complex< double > > D = tensorDiag< std::complex< double > >(ky * kz / kx, kx * kz / ky, kx * ky / kz);
    gmshfem::function::ScalarFunction< std::complex< double > > E = kx * ky * kz;

    // Volumic
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), subdomains.omega, gauss);
    formulation.volumeGalerkin(-k * k * dof(u), tf(u), subdomains.omega, gauss);

    formulation.volumeGalerkin(dof(lambda), tf(u), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), subdomains.gammaDir, gauss);
    int n = 2;
    gmshDdm.userDefinedParameter(n, "n");
    formulation.volumeGalerkin(formulation.physicalSource(-sin(n / l * pi * y< std::complex< double > >())), tf(lambda), subdomains.gammaDir, gauss);

    formulation.volumeGalerkin(dof(lambdaBorder), tf(u), subdomains.border, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambdaBorder), subdomains.border, gauss);
    formulation.volumeGalerkin(formulation.physicalSource(0.), tf(lambdaBorder), subdomains.border, gauss);

    formulation.volumeGalerkin(-I * k * dof(u), tf(u), subdomains.gammaInf, gauss);
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(g)), tf(u), subdomains.sigma, gauss);
    formulation.volumeGalerkin(D * grad(dof(u)), grad(tf(u)), subdomains.pmlX, gauss);
    formulation.volumeGalerkin(-k * k * E * dof(u), tf(u), subdomains.pmlX, gauss);

    // Surfacic
    formulation.interfaceGalerkin(dof(g), tf(g), subdomains.sigma, gauss);
    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), subdomains.sigma, gauss);
    formulation.interfaceGalerkin(-2. * D * grad(u), grad(tf(g)), subdomains.pmlX, gauss);
    formulation.interfaceGalerkin(2. * k * k * E * u, tf(g), subdomains.pmlX, gauss);

    formulation.solve("gmres");

    formulation.save(k, subdomains.omega, "k");
    formulation.save(u, subdomains.omega, "u");
  }
  else if(testCase == 4) {
    int nDomX = 2, nDomY = 2;
    gmshDdm.userDefinedParameter(nDomX, "nDomX");
    gmshDdm.userDefinedParameter(nDomY, "nDomY");

    double xSize = 1., ySize = 1.;
    gmshDdm.userDefinedParameter(xSize, "xSize");
    gmshDdm.userDefinedParameter(ySize, "ySize");

    double rScat = 0.1;
    gmshDdm.userDefinedParameter(rScat, "rScat");

    bool errorMono = false;
    gmshDdm.userDefinedParameter(errorMono, "errorMono");

    Subdomains subdomains(nDomX * nDomY);
    checkerboard(subdomains, nDomX, nDomY, xSize, ySize, rScat, pmlSize, 0.01, true, 0, 0);

    std::vector< std::vector< unsigned int > > topology(nDomX * nDomY);
    for(unsigned int i = 0; i < nDomX; ++i) {
      for(unsigned int j = 0; j < nDomY; ++j) {
        if(i != 0) {
          topology[i * nDomY + j].push_back((i - 1) * nDomY + j);
        }
        if(i != nDomX - 1) {
          topology[i * nDomY + j].push_back((i + 1) * nDomY + j);
        }

        if(j != 0) {
          topology[i * nDomY + j].push_back(i * nDomY + j - 1);
        }
        if(j != nDomY - 1) {
          topology[i * nDomY + j].push_back(i * nDomY + j + 1);
        }
      }
    }
    FormulationDDM< std::complex< double > > formulation(topology);

    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", subdomains.omega | subdomains.pmlS | subdomains.pmlE | subdomains.pmlN | subdomains.pmlW | subdomains.pmlSE | subdomains.pmlNE | subdomains.pmlNW | subdomains.pmlSW | subdomains.pmlX | subdomains.pmlY | subdomains.pmlXTop | subdomains.pmlXBottom | subdomains.pmlYRight | subdomains.pmlYLeft, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", subdomains.gammaDir, FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > gX("gX", subdomains.sigmaX | subdomains.sigmaXTop | subdomains.sigmaXBottom, FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > gY("gY", subdomains.sigmaY | subdomains.sigmaYLeft | subdomains.sigmaYRight, FunctionSpaceType::Lagrange);
    
//    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > gXTop("gXTop", subdomains.sigmaXTop, FunctionSpaceType::Lagrange);
//    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > gXBottom("gXBottom", subdomains.sigmaXBottom, FunctionSpaceType::Lagrange);
//    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > gYLeft("gYLeft", subdomains.sigmaYLeft, FunctionSpaceType::Lagrange);
//    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > gYRight("gYRight", subdomains.sigmaYRight, FunctionSpaceType::Lagrange);
    
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > uXTop("uXTop", subdomains.sigmaXTop, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > uXBottom("uXBottom", subdomains.sigmaXBottom, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > uYLeft("uYLeft", subdomains.sigmaYLeft, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > uYRight("uYRight", subdomains.sigmaYRight, FunctionSpaceType::Lagrange);

    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double > I(0., 1.);
    const std::string gauss = "Gauss6";

    formulation.addInterfaceField(&gX);
//    formulation.addInterfaceField(&gXTop);
//    formulation.addInterfaceField(&gXBottom);
    formulation.addInterfaceField(&gY);
//    formulation.addInterfaceField(&gYLeft);
//    formulation.addInterfaceField(&gYRight);

    AnalyticalFunction< SoftScatteringByACylinder< std::complex< double > > > solution(k, rScat, xSize / 2., ySize / 2., 2 * k);

    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaS = abs(y< std::complex< double > >() - (y< std::complex< double > >(subdomains.omega) - ySize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaE = abs(x< std::complex< double > >() - (x< std::complex< double > >(subdomains.omega) + xSize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaN = abs(y< std::complex< double > >() - (y< std::complex< double > >(subdomains.omega) + ySize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaW = abs(x< std::complex< double > >() - (x< std::complex< double > >(subdomains.omega) - xSize / 2.));

    gmshfem::function::ScalarFunction< std::complex< double > > sigmaS = 1. / (pmlSize - distSigmaS);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaE = 1. / (pmlSize - distSigmaE);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaN = 1. / (pmlSize - distSigmaN);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaW = 1. / (pmlSize - distSigmaW);

    gmshfem::function::ScalarFunction< std::complex< double > > kyS = 1. + I * sigmaS / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kxE = 1. + I * sigmaE / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kyN = 1. + I * sigmaN / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kxW = 1. + I * sigmaW / k;

    gmshfem::function::TensorFunction< std::complex< double > > DS = tensorDiag< std::complex< double > >(kyS, 1. / kyS, kyS);
    gmshfem::function::ScalarFunction< std::complex< double > > ES = kyS;

    gmshfem::function::TensorFunction< std::complex< double > > DE = tensorDiag< std::complex< double > >(1. / kxE, kxE, kxE);
    gmshfem::function::ScalarFunction< std::complex< double > > EE = kxE;

    gmshfem::function::TensorFunction< std::complex< double > > DN = tensorDiag< std::complex< double > >(kyN, 1. / kyN, kyN);
    gmshfem::function::ScalarFunction< std::complex< double > > EN = kyN;

    gmshfem::function::TensorFunction< std::complex< double > > DW = tensorDiag< std::complex< double > >(1. / kxW, kxW, kxW);
    gmshfem::function::ScalarFunction< std::complex< double > > EW = kxW;

    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaX = abs(x< std::complex< double > >() - x< std::complex< double > >(subdomains.sigmaTot));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaY = abs(y< std::complex< double > >() - y< std::complex< double > >(subdomains.sigmaTot));
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigmaX);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaY = 1. / (pmlSize - distSigmaY);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX / k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1. + I * sigmaY / k;
    gmshfem::function::TensorFunction< std::complex< double > > DX = tensorDiag< std::complex< double > >(1. / kx, kx, kx);
    gmshfem::function::ScalarFunction< std::complex< double > > EX = kx;
    gmshfem::function::TensorFunction< std::complex< double > > DY = tensorDiag< std::complex< double > >(ky, 1. / ky, ky);
    gmshfem::function::ScalarFunction< std::complex< double > > EY = ky;

    // Volume
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), subdomains.omega, gauss);
    formulation.volumeGalerkin(-k * k * dof(u), tf(u), subdomains.omega, gauss);

    formulation.volumeGalerkin(dof(lambda), tf(u), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(formulation.physicalSource(-solution), tf(lambda), subdomains.gammaDir, gauss);

    // PML

    formulation.volumeGalerkin(DS * grad(dof(u)), grad(tf(u)), subdomains.pmlS, gauss);
    formulation.volumeGalerkin(-k * k * ES * dof(u), tf(u), subdomains.pmlS, gauss);

    formulation.volumeGalerkin(DE * grad(dof(u)), grad(tf(u)), subdomains.pmlE, gauss);
    formulation.volumeGalerkin(-k * k * EE * dof(u), tf(u), subdomains.pmlE, gauss);

    formulation.volumeGalerkin(DN * grad(dof(u)), grad(tf(u)), subdomains.pmlN, gauss);
    formulation.volumeGalerkin(-k * k * EN * dof(u), tf(u), subdomains.pmlN, gauss);

    formulation.volumeGalerkin(DW * grad(dof(u)), grad(tf(u)), subdomains.pmlW, gauss);
    formulation.volumeGalerkin(-k * k * EW * dof(u), tf(u), subdomains.pmlW, gauss);

    // PML square
    
    formulation.volumeGalerkin(DS * DE * grad(dof(u)), grad(tf(u)), subdomains.pmlSE, gauss);
    formulation.volumeGalerkin(-k * k * ES * EE * dof(u), tf(u), subdomains.pmlSE, gauss);

    formulation.volumeGalerkin(DN * DE * grad(dof(u)), grad(tf(u)), subdomains.pmlNE, gauss);
    formulation.volumeGalerkin(-k * k * EN * EE * dof(u), tf(u), subdomains.pmlNE, gauss);

    formulation.volumeGalerkin(DN * DW * grad(dof(u)), grad(tf(u)), subdomains.pmlNW, gauss);
    formulation.volumeGalerkin(-k * k * EN * EW * dof(u), tf(u), subdomains.pmlNW, gauss);

    formulation.volumeGalerkin(DS * DW * grad(dof(u)), grad(tf(u)), subdomains.pmlSW, gauss);
    formulation.volumeGalerkin(-k * k * ES * EW * dof(u), tf(u), subdomains.pmlSW, gauss);
    
    // Interfaces

    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(gX)), tf(u), subdomains.sigmaX, gauss);
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(gY)), tf(u), subdomains.sigmaY, gauss);
    
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(gX)), tf(u), subdomains.sigmaXTop, gauss);
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(gX)), tf(u), subdomains.sigmaXBottom, gauss);
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(gY)), tf(u), subdomains.sigmaYLeft, gauss);
    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(gY)), tf(u), subdomains.sigmaYRight, gauss);
    
    formulation.volumeGalerkin(dof(uXTop), tf(uXTop), subdomains.sigmaXTop, gauss);
    formulation.volumeGalerkin(-neighbor(gX), tf(uXTop), subdomains.sigmaXTop, gauss);

    formulation.volumeGalerkin(dof(uXBottom), tf(uXBottom), subdomains.sigmaXBottom, gauss);
    formulation.volumeGalerkin(-neighbor(gX), tf(uXBottom), subdomains.sigmaXBottom, gauss);

    formulation.volumeGalerkin(dof(uYLeft), tf(uYLeft), subdomains.sigmaYLeft, gauss);
    formulation.volumeGalerkin(-neighbor(gY), tf(uYLeft), subdomains.sigmaYLeft, gauss);

    formulation.volumeGalerkin(dof(uYRight), tf(uYRight), subdomains.sigmaYRight, gauss);
    formulation.volumeGalerkin(-neighbor(gY), tf(uYRight), subdomains.sigmaYRight, gauss);
  
    // interface pml in included above

    // Surface
    formulation.interfaceGalerkin(dof(gX), tf(gX), subdomains.sigmaX | subdomains.sigmaXTop | subdomains.sigmaXBottom, gauss);
    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(gX)), tf(gX), subdomains.sigmaX | subdomains.sigmaXTop | subdomains.sigmaXBottom, gauss);
    
    formulation.interfaceGalerkin(-2. * DX * grad(u), grad(tf(gX)), subdomains.pmlX, gauss);
    formulation.interfaceGalerkin(2. * k * k * EX * u, tf(gX), subdomains.pmlX, gauss);
    
    formulation.interfaceGalerkin(2. * uYLeft, tf(gX), subdomains.sigmaYLeftX, gauss);
    formulation.interfaceGalerkin(2. * uYRight, tf(gX), subdomains.sigmaYRightX, gauss);
    
    formulation.interfaceGalerkin(dof(gY), tf(gY), subdomains.sigmaY | subdomains.sigmaYLeft | subdomains.sigmaYRight, gauss);
    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(gY)), tf(gY), subdomains.sigmaY | subdomains.sigmaYLeft | subdomains.sigmaYRight, gauss);

    formulation.interfaceGalerkin(-2. * DY * grad(u), grad(tf(gY)), subdomains.pmlY, gauss);
    formulation.interfaceGalerkin(2. * k * k * EY * u, tf(gY), subdomains.pmlY, gauss);
    
    formulation.interfaceGalerkin(2. * uXTop, tf(gY), subdomains.sigmaXTopY, gauss);
    formulation.interfaceGalerkin(2. * uXBottom, tf(gY), subdomains.sigmaXBottomY, gauss);
    
//    formulation.interfaceGalerkin(dof(gXTop), tf(gXTop), subdomains.sigmaXTop, gauss);
//    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(gXTop)), tf(gXTop), subdomains.sigmaXTop, gauss);
    
    formulation.interfaceGalerkin(-2. * DN * DX * grad(u), grad(tf(gX)), subdomains.pmlXTop, gauss);
    formulation.interfaceGalerkin(2. * k * k * EN * EX * u, tf(gX), subdomains.pmlXTop, gauss);
    
//    formulation.interfaceGalerkin(dof(gXBottom), tf(gXBottom), subdomains.sigmaXBottom, gauss);
//    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(gXBottom)), tf(gXBottom), subdomains.sigmaXBottom, gauss);

    formulation.interfaceGalerkin(-2. * DS * DX * grad(u), grad(tf(gX)), subdomains.pmlXBottom, gauss);
    formulation.interfaceGalerkin(2. * k * k * ES * EX * u, tf(gX), subdomains.pmlXBottom, gauss);
    
//    formulation.interfaceGalerkin(dof(gYLeft), tf(gYLeft), subdomains.sigmaYLeft, gauss);
//    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(gYLeft)), tf(gYLeft), subdomains.sigmaYLeft, gauss);

    formulation.interfaceGalerkin(-2. * DW * DY * grad(u), grad(tf(gY)), subdomains.pmlYLeft, gauss);
    formulation.interfaceGalerkin(2. * k * k * EW * EY * u, tf(gY), subdomains.pmlYLeft, gauss);
    
//    formulation.interfaceGalerkin(dof(gYRight), tf(gYRight), subdomains.sigmaYRight, gauss);
//    formulation.interfaceGalerkin(formulation.artificialSource(neighbor(gYRight)), tf(gYRight), subdomains.sigmaYRight, gauss);

    formulation.interfaceGalerkin(-2. * DE * DY * grad(u), grad(tf(gY)), subdomains.pmlYRight, gauss);
    formulation.interfaceGalerkin(2. * k * k * EE * EY * u, tf(gY), subdomains.pmlYRight, gauss);
    
    //
    
//    formulation.interfaceGalerkin(-1. * DN * DX * grad(u), grad(tf(g)), subdomains.pmlXTopExt, gauss);
//    formulation.interfaceGalerkin(1. * k * k * EN * EX * u, tf(g), subdomains.pmlXTopExt, gauss);
//
//    formulation.interfaceGalerkin(-1. * DS * DX * grad(u), grad(tf(g)), subdomains.pmlXBottomExt, gauss);
//    formulation.interfaceGalerkin(1. * k * k * ES * EX * u, tf(g), subdomains.pmlXBottomExt, gauss);
//
//    formulation.interfaceGalerkin(-1. * DW * DY * grad(u), grad(tf(g)), subdomains.pmlYLeftExt, gauss);
//    formulation.interfaceGalerkin(1. * k * k * EW * EY * u, tf(g), subdomains.pmlYLeftExt, gauss);
//
//    formulation.interfaceGalerkin(-1. * DE * DY * grad(u), grad(tf(g)), subdomains.pmlYRightExt, gauss);
//    formulation.interfaceGalerkin(1. * k * k * EE * EY * u, tf(g), subdomains.pmlYRightExt, gauss);
    
    formulation.solve("gmres", tolerance, iterMax);

    gmshfem::problem::Formulation< std::complex< double > > monodomain("monodomain", formulation.getResolution());
    if(errorMono) {
      gmshfem::domain::Domain gammaScat = subdomains.gammaDir(0);
      gmshfem::domain::Domain omega, pmlS, pmlE, pmlN, pmlW, pmlSE, pmlNE, pmlNW, pmlSW;
      for(unsigned int i = 0; i < nDomX * nDomY; ++i) {
        omega |= subdomains.omega(i);
      }
      for(unsigned int i = 0; i < nDomX; ++i) {
        pmlS |= subdomains.pmlS(i * nDomY + 0);
        pmlN |= subdomains.pmlN(i * nDomY + nDomY - 1);
      }
      for(unsigned int j = 0; j < nDomY; ++j) {
        pmlE |= subdomains.pmlE((nDomX - 1) * nDomY + j);
        pmlW |= subdomains.pmlW(0 * nDomY + j);
      }
      pmlSE |= subdomains.pmlSE((nDomX - 1) * nDomY + 0);
      pmlNE |= subdomains.pmlNE((nDomX - 1) * nDomY + nDomY - 1);
      pmlNW |= subdomains.pmlNW(0 * nDomY + nDomY - 1);
      pmlSW |= subdomains.pmlSW(0 * nDomY + 0);
      
      gmshfem::function::TensorFunction< std::complex< double > > DSmono = getPmlDParameter(k, pmlSize, 0., false);
      gmshfem::function::TensorFunction< std::complex< double > > DEmono = getPmlDParameter(k, pmlSize, nDomX * xSize, true);
      gmshfem::function::TensorFunction< std::complex< double > > DNmono = getPmlDParameter(k, pmlSize, nDomY * ySize, false);
      gmshfem::function::TensorFunction< std::complex< double > > DWmono = getPmlDParameter(k, pmlSize, 0., true);
      
      gmshfem::function::ScalarFunction< std::complex< double > > ESmono = getPmlEParameter(k, pmlSize, 0., false);
      gmshfem::function::ScalarFunction< std::complex< double > > EEmono = getPmlEParameter(k, pmlSize, nDomX * xSize, true);
      gmshfem::function::ScalarFunction< std::complex< double > > ENmono = getPmlEParameter(k, pmlSize, nDomY * ySize, false);
      gmshfem::function::ScalarFunction< std::complex< double > > EWmono = getPmlEParameter(k, pmlSize, 0., true);
      
      gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > uMono("uMono", gammaScat | omega | pmlS | pmlE | pmlN | pmlW | pmlSE | pmlNE | pmlNW | pmlSW, FunctionSpaceType::Lagrange);
      gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > lambdaMono("lambdaMono", gammaScat, FunctionSpaceType::Lagrange);
      
      monodomain.galerkin(grad(dof(uMono)), grad(tf(uMono)), omega, gauss);
      monodomain.galerkin(- k * k * dof(uMono), tf(uMono), omega, gauss);
    
      monodomain.galerkin(dof(lambdaMono), tf(uMono), gammaScat, gauss);
      monodomain.galerkin(dof(uMono), tf(lambdaMono), gammaScat, gauss);
      monodomain.galerkin(- solution, tf(lambdaMono), gammaScat, gauss);
      
      monodomain.galerkin(DSmono * grad(dof(uMono)), grad(tf(uMono)), pmlS, gauss);
      monodomain.galerkin(- k * k * ESmono * dof(uMono), tf(uMono), pmlS, gauss);
      
      monodomain.galerkin(DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlE, gauss);
      monodomain.galerkin(- k * k * EEmono * dof(uMono), tf(uMono), pmlE, gauss);
      
      monodomain.galerkin(DNmono * grad(dof(uMono)), grad(tf(uMono)), pmlN, gauss);
      monodomain.galerkin(- k * k * ENmono * dof(uMono), tf(uMono), pmlN, gauss);
      
      monodomain.galerkin(DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlW, gauss);
      monodomain.galerkin(- k * k * EWmono * dof(uMono), tf(uMono), pmlW, gauss);
      
      monodomain.galerkin(DSmono * DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlSE, gauss);
      monodomain.galerkin(- k * k * ESmono * EEmono * dof(uMono), tf(uMono), pmlSE, gauss);
      
      monodomain.galerkin(DNmono * DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlNE, gauss);
      monodomain.galerkin(- k * k * ENmono * EEmono * dof(uMono), tf(uMono), pmlNE, gauss);
      
      monodomain.galerkin(DNmono * DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlNW, gauss);
      monodomain.galerkin(- k * k * ENmono * EWmono * dof(uMono), tf(uMono), pmlNW, gauss);
      
      monodomain.galerkin(DSmono * DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlSW, gauss);
      monodomain.galerkin(- k * k * ESmono * EWmono * dof(uMono), tf(uMono), pmlSW, gauss);
      
      monodomain.pre();
      monodomain.assemble();
      monodomain.solve();
      
      monodomain.save(uMono);
      
      formulation.save(uMono - (+u), subdomains.omega, "eMono");
    }
    formulation.save(u, subdomains.omega, "u");
    //formulation.save(norm(+u), subdomains.pmlS | subdomains.pmlE | subdomains.pmlN | subdomains.pmlW | subdomains.pmlSE | subdomains.pmlNE | subdomains.pmlNW | subdomains.pmlSW, "uPml");
    //formulation.save(norm(+u), subdomains.pmlS | subdomains.pmlE | subdomains.pmlN | subdomains.pmlW | subdomains.pmlSE | subdomains.pmlNE | subdomains.pmlNW | subdomains.pmlSW, "pml");
    //formulation.save(solution, subdomains.omega, "ref");
    //formulation.save(solution - u, subdomains.omega, "e");
  }
  else if(testCase == 5) {
    int nDomX = 2, nDomY = 1;
    gmshDdm.userDefinedParameter(nDomX, "nDomX");
    gmshDdm.userDefinedParameter(nDomY, "nDomY");

    double xSize = 1., ySize = 1.;
    gmshDdm.userDefinedParameter(xSize, "xSize");
    gmshDdm.userDefinedParameter(ySize, "ySize");

    double rScat = 0.1;
    gmshDdm.userDefinedParameter(rScat, "rScat");

    bool errorMono = false;
    gmshDdm.userDefinedParameter(errorMono, "errorMono");
    bool twoS = true;
    gmshDdm.userDefinedParameter(twoS, "twoS");

    Subdomains subdomains(nDomX * nDomY);
    checkerboard(subdomains, nDomX, nDomY, xSize, ySize, rScat, pmlSize, 0.01, false);

    std::vector< std::vector< unsigned int > > topology(nDomX * nDomY);
    for(unsigned int i = 0; i < nDomX; ++i) {
      for(unsigned int j = 0; j < nDomY; ++j) {
        if(i != 0) {
          topology[i * nDomY + j].push_back((i - 1) * nDomY + j);
        }
        if(i != nDomX - 1) {
          topology[i * nDomY + j].push_back((i + 1) * nDomY + j);
        }

        if(j != 0) {
          topology[i * nDomY + j].push_back(i * nDomY + j - 1);
        }
        if(j != nDomY - 1) {
          topology[i * nDomY + j].push_back(i * nDomY + j + 1);
        }
      }
    }
    FormulationDDM< std::complex< double > > formulation(topology);

    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", subdomains.omega, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", subdomains.gammaDir, FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", subdomains.sigma, FunctionSpaceType::Lagrange);

    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double > I(0., 1.);
    const std::string gauss = "Gauss6";

    formulation.addInterfaceField(&g);

    AnalyticalFunction< SoftScatteringByACylinder< std::complex< double > > > solution(k, rScat, xSize / 2., ySize / 2., 2 * k);

    // Volume
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), subdomains.omega, gauss);
    formulation.volumeGalerkin(-k * k * dof(u), tf(u), subdomains.omega, gauss);

    formulation.volumeGalerkin(dof(lambda), tf(u), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(formulation.physicalSource(-solution), tf(lambda), subdomains.gammaDir, gauss);
    
    formulation.volumeGalerkin(- I * k * dof(u), tf(u), subdomains.gammaInf, gauss);

    // Interfaces

    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(g)), tf(u), subdomains.sigma, gauss);
    formulation.volumeGalerkin(- I * k * dof(u), tf(u), subdomains.sigma, gauss);

    // interface pml in included above

    // Surface
    
    formulation.interfaceGalerkin(dof(g), tf(g), subdomains.sigma, gauss);
    if(twoS) {
      formulation.interfaceGalerkin(neighbor(g), tf(g), subdomains.sigma, gauss);
      formulation.interfaceGalerkin(2. * I * k * u, tf(g), subdomains.sigma, gauss);
    }
    else {
      formulation.interfaceGalerkin(grad(u), grad(tf(g)), subdomains.omega, gauss);
      formulation.interfaceGalerkin(- k * k * u, tf(g), subdomains.omega, gauss);
      formulation.interfaceGalerkin(- I * k * u, tf(g), subdomains.gammaInf, gauss);
      formulation.interfaceGalerkin(I * k * u, tf(g), subdomains.sigma, gauss);
    }
    
    formulation.solve("gmres");

    gmshfem::problem::Formulation< std::complex< double > > monodomain("monodomain", formulation.getResolution());
    if(errorMono) {
      gmshfem::domain::Domain gammaScat = subdomains.gammaDir(0);
      gmshfem::domain::Domain omega, gammaInf;
      for(unsigned int i = 0; i < nDomX * nDomY; ++i) {
        omega |= subdomains.omega(i);
        gammaInf |= subdomains.gammaInf(i);
      }
      
      gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > uMono("uMono", gammaScat | omega, FunctionSpaceType::Lagrange);
      gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > lambdaMono("lambdaMono", gammaScat, FunctionSpaceType::Lagrange);
      
      monodomain.galerkin(grad(dof(uMono)), grad(tf(uMono)), omega, gauss);
      monodomain.galerkin(- k * k * dof(uMono), tf(uMono), omega, gauss);
    
      monodomain.galerkin(dof(lambdaMono), tf(uMono), gammaScat, gauss);
      monodomain.galerkin(dof(uMono), tf(lambdaMono), gammaScat, gauss);
      monodomain.galerkin(- solution, tf(lambdaMono), gammaScat, gauss);
      
      monodomain.galerkin(- I * k * dof(uMono), tf(uMono), gammaInf, gauss);
      
      monodomain.pre();
      monodomain.assemble();
      monodomain.solve();
            
      formulation.save(uMono - (+u), subdomains.omega, "eMono");
      
      std::complex< double > num = formulation.integrate(pow(norm(uMono - (+u)), 2), subdomains.omega, gauss);
      std::complex< double > den = formulation.integrate(pow(norm(+uMono), 2), subdomains.omega, gauss);
      msg::info << "L2 mono = " << sqrt(num / den) << msg::endl;
    }
    formulation.save(u, subdomains.omega, "u");
  }
  else if(testCase == 6) {
    int nDomX = 2, nDomY = 1;
    gmshDdm.userDefinedParameter(nDomX, "nDomX");
    gmshDdm.userDefinedParameter(nDomY, "nDomY");

    double xSize = 1., ySize = 1.;
    gmshDdm.userDefinedParameter(xSize, "xSize");
    gmshDdm.userDefinedParameter(ySize, "ySize");

    double rScat = 0.1;
    gmshDdm.userDefinedParameter(rScat, "rScat");

    bool errorMono = false;
    gmshDdm.userDefinedParameter(errorMono, "errorMono");
    bool twoS = true;
    gmshDdm.userDefinedParameter(twoS, "twoS");

    Subdomains subdomains(nDomX * nDomY);
    checkerboard(subdomains, nDomX, nDomY, xSize, ySize, rScat, pmlSize, 0.01, true);

    std::vector< std::vector< unsigned int > > topology(nDomX * nDomY);
    for(unsigned int i = 0; i < nDomX; ++i) {
      for(unsigned int j = 0; j < nDomY; ++j) {
        if(i != 0) {
          topology[i * nDomY + j].push_back((i - 1) * nDomY + j);
        }
        if(i != nDomX - 1) {
          topology[i * nDomY + j].push_back((i + 1) * nDomY + j);
        }

        if(j != 0) {
          topology[i * nDomY + j].push_back(i * nDomY + j - 1);
        }
        if(j != nDomY - 1) {
          topology[i * nDomY + j].push_back(i * nDomY + j + 1);
        }
      }
    }
    FormulationDDM< std::complex< double > > formulation(topology);

    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > u("u", subdomains.omega | subdomains.pmlS | subdomains.pmlE | subdomains.pmlN | subdomains.pmlW | subdomains.pmlSE | subdomains.pmlNE | subdomains.pmlNW | subdomains.pmlSW | subdomains.pmlX | subdomains.pmlY | subdomains.pmlXTop | subdomains.pmlXBottom | subdomains.pmlYRight | subdomains.pmlYLeft, FunctionSpaceType::Lagrange);
    VolumeField< std::complex< double >, gmshfem::field::Form::Form0 > lambda("lambda", subdomains.gammaDir, FunctionSpaceType::Lagrange);
    InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > g("g", subdomains.sigmaTot, FunctionSpaceType::Lagrange);

    const double pi = 3.14159265358979323846264338327950288;
    const double k = 10. * pi;
    const std::complex< double > I(0., 1.);
    const std::string gauss = "Gauss6";

    formulation.addInterfaceField(&g);

    AnalyticalFunction< SoftScatteringByACylinder< std::complex< double > > > solution(k, rScat, xSize / 2., ySize / 2., 2 * k);

    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaS = abs(y< std::complex< double > >() - (y< std::complex< double > >(subdomains.omega) - ySize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaE = abs(x< std::complex< double > >() - (x< std::complex< double > >(subdomains.omega) + xSize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaN = abs(y< std::complex< double > >() - (y< std::complex< double > >(subdomains.omega) + ySize / 2.));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaW = abs(x< std::complex< double > >() - (x< std::complex< double > >(subdomains.omega) - xSize / 2.));

    gmshfem::function::ScalarFunction< std::complex< double > > sigmaS = 1. / (pmlSize - distSigmaS);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaE = 1. / (pmlSize - distSigmaE);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaN = 1. / (pmlSize - distSigmaN);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaW = 1. / (pmlSize - distSigmaW);

    gmshfem::function::ScalarFunction< std::complex< double > > kyS = 1. + I * sigmaS / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kxE = 1. + I * sigmaE / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kyN = 1. + I * sigmaN / k;
    gmshfem::function::ScalarFunction< std::complex< double > > kxW = 1. + I * sigmaW / k;

    gmshfem::function::TensorFunction< std::complex< double > > DS = tensorDiag< std::complex< double > >(kyS, 1. / kyS, kyS);
    gmshfem::function::ScalarFunction< std::complex< double > > ES = kyS;

    gmshfem::function::TensorFunction< std::complex< double > > DE = tensorDiag< std::complex< double > >(1. / kxE, kxE, kxE);
    gmshfem::function::ScalarFunction< std::complex< double > > EE = kxE;

    gmshfem::function::TensorFunction< std::complex< double > > DN = tensorDiag< std::complex< double > >(kyN, 1. / kyN, kyN);
    gmshfem::function::ScalarFunction< std::complex< double > > EN = kyN;

    gmshfem::function::TensorFunction< std::complex< double > > DW = tensorDiag< std::complex< double > >(1. / kxW, kxW, kxW);
    gmshfem::function::ScalarFunction< std::complex< double > > EW = kxW;

    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaX = abs(x< std::complex< double > >() - x< std::complex< double > >(subdomains.sigmaTot));
    gmshfem::function::ScalarFunction< std::complex< double > > distSigmaY = abs(y< std::complex< double > >() - y< std::complex< double > >(subdomains.sigmaTot));
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigmaX);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaY = 1. / (pmlSize - distSigmaY);
    gmshfem::function::ScalarFunction< std::complex< double > > kx = 1. + I * sigmaX / k;
    gmshfem::function::ScalarFunction< std::complex< double > > ky = 1. + I * sigmaY / k;
    gmshfem::function::TensorFunction< std::complex< double > > DX = tensorDiag< std::complex< double > >(1. / kx, kx, kx);
    gmshfem::function::ScalarFunction< std::complex< double > > EX = kx;
    gmshfem::function::TensorFunction< std::complex< double > > DY = tensorDiag< std::complex< double > >(ky, 1. / ky, ky);
    gmshfem::function::ScalarFunction< std::complex< double > > EY = ky;

    // Volume
    formulation.volumeGalerkin(grad(dof(u)), grad(tf(u)), subdomains.omega, gauss);
    formulation.volumeGalerkin(-k * k * dof(u), tf(u), subdomains.omega, gauss);

    formulation.volumeGalerkin(dof(lambda), tf(u), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(dof(u), tf(lambda), subdomains.gammaDir, gauss);
    formulation.volumeGalerkin(formulation.physicalSource(-solution), tf(lambda), subdomains.gammaDir, gauss);

    // PML

    formulation.volumeGalerkin(DS * grad(dof(u)), grad(tf(u)), subdomains.pmlS, gauss);
    formulation.volumeGalerkin(-k * k * ES * dof(u), tf(u), subdomains.pmlS, gauss);

    formulation.volumeGalerkin(DE * grad(dof(u)), grad(tf(u)), subdomains.pmlE, gauss);
    formulation.volumeGalerkin(-k * k * EE * dof(u), tf(u), subdomains.pmlE, gauss);

    formulation.volumeGalerkin(DN * grad(dof(u)), grad(tf(u)), subdomains.pmlN, gauss);
    formulation.volumeGalerkin(-k * k * EN * dof(u), tf(u), subdomains.pmlN, gauss);

    formulation.volumeGalerkin(DW * grad(dof(u)), grad(tf(u)), subdomains.pmlW, gauss);
    formulation.volumeGalerkin(-k * k * EW * dof(u), tf(u), subdomains.pmlW, gauss);
    
    formulation.volumeGalerkin(0., tf(u), subdomains.pmlInfS, gauss);
    formulation.volumeGalerkin(0., tf(u), subdomains.pmlInfE, gauss);
    formulation.volumeGalerkin(0., tf(u), subdomains.pmlInfN, gauss);
    formulation.volumeGalerkin(0., tf(u), subdomains.pmlInfW, gauss);

    // PML square

    formulation.volumeGalerkin(DS * DE * grad(dof(u)), grad(tf(u)), subdomains.pmlSE, gauss);
    formulation.volumeGalerkin(-k * k * ES * EE * dof(u), tf(u), subdomains.pmlSE, gauss);

    formulation.volumeGalerkin(DN * DE * grad(dof(u)), grad(tf(u)), subdomains.pmlNE, gauss);
    formulation.volumeGalerkin(-k * k * EN * EE * dof(u), tf(u), subdomains.pmlNE, gauss);

    formulation.volumeGalerkin(DN * DW * grad(dof(u)), grad(tf(u)), subdomains.pmlNW, gauss);
    formulation.volumeGalerkin(-k * k * EN * EW * dof(u), tf(u), subdomains.pmlNW, gauss);

    formulation.volumeGalerkin(DS * DW * grad(dof(u)), grad(tf(u)), subdomains.pmlSW, gauss);
    formulation.volumeGalerkin(-k * k * ES * EW * dof(u), tf(u), subdomains.pmlSW, gauss);

    // Interfaces

    formulation.volumeGalerkin(formulation.artificialSource(-neighbor(g)), tf(u), subdomains.sigmaTot, gauss);

    // interface pml in included above

    // Surface
    
    formulation.interfaceGalerkin(dof(g), tf(g), subdomains.sigmaTot, gauss);
    
    if(twoS) {
      formulation.interfaceGalerkin(formulation.artificialSource(neighbor(g)), tf(g), subdomains.sigmaTot, gauss);
      
      formulation.interfaceGalerkin(-2. * DX * grad(u), grad(tf(g)), subdomains.pmlX, gauss);
      formulation.interfaceGalerkin(2. * k * k * EX * u, tf(g), subdomains.pmlX, gauss);

      formulation.interfaceGalerkin(-2. * DY * grad(u), grad(tf(g)), subdomains.pmlY, gauss);
      formulation.interfaceGalerkin(2. * k * k * EY * u, tf(g), subdomains.pmlY, gauss);
      
      formulation.interfaceGalerkin(-2. * DN * DX * grad(u), grad(tf(g)), subdomains.pmlXTop, gauss);
      formulation.interfaceGalerkin(2. * k * k * EN * EX * u, tf(g), subdomains.pmlXTop, gauss);

      formulation.interfaceGalerkin(-2. * DS * DX * grad(u), grad(tf(g)), subdomains.pmlXBottom, gauss);
      formulation.interfaceGalerkin(2. * k * k * ES * EX * u, tf(g), subdomains.pmlXBottom, gauss);

      formulation.interfaceGalerkin(-2. * DW * DY * grad(u), grad(tf(g)), subdomains.pmlYLeft, gauss);
      formulation.interfaceGalerkin(2. * k * k * EW * EY * u, tf(g), subdomains.pmlYLeft, gauss);

      formulation.interfaceGalerkin(-2. * DE * DY * grad(u), grad(tf(g)), subdomains.pmlYRight, gauss);
      formulation.interfaceGalerkin(2. * k * k * EE * EY * u, tf(g), subdomains.pmlYRight, gauss);
    }
    else {
      formulation.interfaceGalerkin(grad(u), grad(tf(g)), subdomains.omega, gauss);
      formulation.interfaceGalerkin(- k * k * u, tf(g), subdomains.omega, gauss);
      
      formulation.interfaceGalerkin(DN * grad(u), grad(tf(g)), subdomains.pmlN, gauss);
      formulation.interfaceGalerkin(- k * k * EN * u, tf(g), subdomains.pmlN, gauss);

      formulation.interfaceGalerkin(DS * grad(u), grad(tf(g)), subdomains.pmlS, gauss);
      formulation.interfaceGalerkin(- k * k * ES * u, tf(g), subdomains.pmlS, gauss);
      
      formulation.interfaceGalerkin(- DX * grad(u), grad(tf(g)), subdomains.pmlX, gauss);
      formulation.interfaceGalerkin(k * k * EX * u, tf(g), subdomains.pmlX, gauss);
      
      formulation.interfaceGalerkin(- DY * grad(u), grad(tf(g)), subdomains.pmlY, gauss);
      formulation.interfaceGalerkin(k * k * EY * u, tf(g), subdomains.pmlY, gauss);
      
      formulation.interfaceGalerkin(- DN * DX * grad(u), grad(tf(g)), subdomains.pmlXTop, gauss);
      formulation.interfaceGalerkin(k * k * EN * EX * u, tf(g), subdomains.pmlXTop, gauss);

      formulation.interfaceGalerkin(- DS * DX * grad(u), grad(tf(g)), subdomains.pmlXBottom, gauss);
      formulation.interfaceGalerkin(k * k * ES * EX * u, tf(g), subdomains.pmlXBottom, gauss);

      formulation.interfaceGalerkin(- DW * DY * grad(u), grad(tf(g)), subdomains.pmlYLeft, gauss);
      formulation.interfaceGalerkin(k * k * EW * EY * u, tf(g), subdomains.pmlYLeft, gauss);

      formulation.interfaceGalerkin(- DE * DY * grad(u), grad(tf(g)), subdomains.pmlYRight, gauss);
      formulation.interfaceGalerkin(k * k * EE * EY * u, tf(g), subdomains.pmlYRight, gauss);
    }
    
    formulation.solve("gmres");

    gmshfem::problem::Formulation< std::complex< double > > monodomain("monodomain", formulation.getResolution());
    if(errorMono) {
      gmshfem::domain::Domain gammaScat = subdomains.gammaDir(0);
      gmshfem::domain::Domain omega, pmlS, pmlE, pmlN, pmlW, pmlSE, pmlNE, pmlNW, pmlSW, pmlInf;
      for(unsigned int i = 0; i < nDomX * nDomY; ++i) {
        omega |= subdomains.omega(i);
        pmlInf |= subdomains.pmlInfS(i);
        pmlInf |= subdomains.pmlInfE(i);
        pmlInf |= subdomains.pmlInfN(i);
        pmlInf |= subdomains.pmlInfW(i);
      }
      for(unsigned int i = 0; i < nDomX; ++i) {
        pmlS |= subdomains.pmlS(i * nDomY + 0);
        pmlN |= subdomains.pmlN(i * nDomY + nDomY - 1);
      }
      for(unsigned int j = 0; j < nDomY; ++j) {
        pmlE |= subdomains.pmlE((nDomX - 1) * nDomY + j);
        pmlW |= subdomains.pmlW(0 * nDomY + j);
      }
      pmlSE |= subdomains.pmlSE((nDomX - 1) * nDomY + 0);
      pmlNE |= subdomains.pmlNE((nDomX - 1) * nDomY + nDomY - 1);
      pmlNW |= subdomains.pmlNW(0 * nDomY + nDomY - 1);
      pmlSW |= subdomains.pmlSW(0 * nDomY + 0);
      
      gmshfem::function::TensorFunction< std::complex< double > > DSmono = getPmlDParameter(k, pmlSize, 0., false);
      gmshfem::function::TensorFunction< std::complex< double > > DEmono = getPmlDParameter(k, pmlSize, nDomX * xSize, true);
      gmshfem::function::TensorFunction< std::complex< double > > DNmono = getPmlDParameter(k, pmlSize, nDomY * ySize, false);
      gmshfem::function::TensorFunction< std::complex< double > > DWmono = getPmlDParameter(k, pmlSize, 0., true);
      
      gmshfem::function::ScalarFunction< std::complex< double > > ESmono = getPmlEParameter(k, pmlSize, 0., false);
      gmshfem::function::ScalarFunction< std::complex< double > > EEmono = getPmlEParameter(k, pmlSize, nDomX * xSize, true);
      gmshfem::function::ScalarFunction< std::complex< double > > ENmono = getPmlEParameter(k, pmlSize, nDomY * ySize, false);
      gmshfem::function::ScalarFunction< std::complex< double > > EWmono = getPmlEParameter(k, pmlSize, 0., true);
      
      gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > uMono("uMono", gammaScat | omega | pmlS | pmlE | pmlN | pmlW | pmlSE | pmlNE | pmlNW | pmlSW | pmlInf, FunctionSpaceType::Lagrange);
      gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > lambdaMono("lambdaMono", gammaScat, FunctionSpaceType::Lagrange);
      
      monodomain.galerkin(grad(dof(uMono)), grad(tf(uMono)), omega, gauss);
      monodomain.galerkin(- k * k * dof(uMono), tf(uMono), omega, gauss);
      
      monodomain.galerkin(0., tf(uMono), pmlInf, gauss);
    
      monodomain.galerkin(dof(lambdaMono), tf(uMono), gammaScat, gauss);
      monodomain.galerkin(dof(uMono), tf(lambdaMono), gammaScat, gauss);
      monodomain.galerkin(- solution, tf(lambdaMono), gammaScat, gauss);
      
      monodomain.galerkin(DSmono * grad(dof(uMono)), grad(tf(uMono)), pmlS, gauss);
      monodomain.galerkin(- k * k * ESmono * dof(uMono), tf(uMono), pmlS, gauss);
      
      monodomain.galerkin(DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlE, gauss);
      monodomain.galerkin(- k * k * EEmono * dof(uMono), tf(uMono), pmlE, gauss);
      
      monodomain.galerkin(DNmono * grad(dof(uMono)), grad(tf(uMono)), pmlN, gauss);
      monodomain.galerkin(- k * k * ENmono * dof(uMono), tf(uMono), pmlN, gauss);
      
      monodomain.galerkin(DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlW, gauss);
      monodomain.galerkin(- k * k * EWmono * dof(uMono), tf(uMono), pmlW, gauss);
      
      monodomain.galerkin(DSmono * DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlSE, gauss);
      monodomain.galerkin(- k * k * ESmono * EEmono * dof(uMono), tf(uMono), pmlSE, gauss);
      
      monodomain.galerkin(DNmono * DEmono * grad(dof(uMono)), grad(tf(uMono)), pmlNE, gauss);
      monodomain.galerkin(- k * k * ENmono * EEmono * dof(uMono), tf(uMono), pmlNE, gauss);
      
      monodomain.galerkin(DNmono * DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlNW, gauss);
      monodomain.galerkin(- k * k * ENmono * EWmono * dof(uMono), tf(uMono), pmlNW, gauss);
      
      monodomain.galerkin(DSmono * DWmono * grad(dof(uMono)), grad(tf(uMono)), pmlSW, gauss);
      monodomain.galerkin(- k * k * ESmono * EWmono * dof(uMono), tf(uMono), pmlSW, gauss);
      
      monodomain.pre();
      monodomain.assemble();
      monodomain.solve();
      
      monodomain.save(uMono);
      
      formulation.save(uMono - (+u), subdomains.omega, "eMono");
    }
    formulation.save(u, subdomains.omega, "u");
    //formulation.save(norm(+u), subdomains.pmlS | subdomains.pmlE | subdomains.pmlN | subdomains.pmlW | subdomains.pmlSE | subdomains.pmlNE | subdomains.pmlNW | subdomains.pmlSW, "uPml");
    //formulation.save(solution - u, subdomains.omega, "e");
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
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigma);
    kx = 1. + I * sigmaX / k;
  }
  else { // onY
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(y< std::complex< double > >() - pos);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaY = 1. / (pmlSize - distSigma);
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
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaX = 1. / (pmlSize - distSigma);
    kx = 1. + I * sigmaX / k;
  }
  else { // onY
    gmshfem::function::ScalarFunction< std::complex< double > > distSigma = abs(y< std::complex< double > >() - pos);
    gmshfem::function::ScalarFunction< std::complex< double > > sigmaY = 1. / (pmlSize - distSigma);
    ky = 1. + I * sigmaY / k;
  }

  return kx * ky * kz;
}
