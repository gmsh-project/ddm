#include "Mesh.h"

#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include "CompleteMesh.h"
#include "Crustal.h"
#include <map>
namespace example
{

  int Geometry::domIdx(int i, int j, int k) const
  {
    return i + nx * j + (nx * ny) * k;
  }

  std::optional< int > Geometry::getNeighbor(int tag, DIR dir) const
  {
    return getNeighbor(getIndexX(tag), getIndexY(tag), getIndexZ(tag), dir);
  }

  std::optional< int > Geometry::getNeighbor(int i, int j, int k, DIR dir) const
  {
    if (dir == WEST && i > 0)
      return domIdx(i - 1, j, k);
    if (dir == EAST && i < nx - 1)
      return domIdx(i + 1, j, k);
    if (dir == NORTH && j < ny - 1)
      return domIdx(i, j + 1, k);
    if (dir == SOUTH && j > 0)
      return domIdx(i, j - 1, k);
    if (dir == BOTTOM && k > 0)
      return domIdx(i, j, k - 1);
    if (dir == TOP && k < nz - 1)
      return domIdx(i, j, k + 1);
    return std::nullopt;
  }

  int Geometry::getIndexX(int n) const
  {
    return n % nx;
  }

  int Geometry::getIndexY(int n) const
  {
    int nmi = n - getIndexX(n);
    return (nmi / nx) % (ny);
  }

  int Geometry::getIndexZ(int n) const
  {
    int nxnyk = n - getIndexX(n) - nx * getIndexY(n);
    return nxnyk / (nx * ny);
  }

  int Geometry::nDoms() const
  {
    return nx * ny * nz;
  }

  void Geometry::serialize(std::ofstream &stream) const
  {
    stream << x0 << " " << y0 << " " << z0 << " " << Lx << " " << Ly << " " << Lz << " " << nx << " " << ny << " " << nz << std::endl;
  }

  Geometry Geometry::deserialize(std::ifstream &stream)
  {
    Geometry geo;
    stream >> geo.x0 >> geo.y0 >> geo.z0 >> geo.Lx >> geo.Ly >> geo.Lz >> geo.nx >> geo.ny >> geo.nz;
    return geo;
  }


  CartesianBoxesMesh::CartesianBoxesMesh(Geometry geo, std::variant<double, AbstractMesh::DensityCallback> lcOrCallback, unsigned noverlap, std::vector<std::tuple<double,double,double>> sourcePosition, const std::string &name) :
    _geo(geo),  _nOverlap(noverlap)
  {
    using Point = std::tuple< int, int, int >;
    double lc;
    AbstractMesh::DensityCallback lcCallback;
    bool useCallback = false;
    if (lcOrCallback.index() == 0) {
      lc = std::get< double >(lcOrCallback);
    }
    else {
      useCallback = true;
      lcCallback = std::get< AbstractMesh::DensityCallback >(lcOrCallback);
      lc = lcCallback(0, 0, 0.1, 0, 0, 0);
    }

    gmsh::model::add("cube3D");
    auto nSources = sourcePosition.size();
    std::vector<int> sourcesPoints;
    std::vector<Point> sourceParentVolume;
    std::vector<Point> sourceParentDomain;


    double delta = lc * noverlap;
    double dx = geo.Lx / geo.nx;
    double dy = geo.Ly / geo.ny;
    double dz = geo.Lz / geo.nz;

    // Positions of the geometric points
    std::vector< double > xs(1 + 3 * geo.nx);
    std::vector< double > ys(1 + 3 * geo.ny);
    std::vector< double > zs(1 + 3 * geo.nz);

    // TODO: add non zero origin
    for(unsigned i = 0; i < geo.nx; ++i) {
      xs[3 * i] = i * dx;
      xs[3 * i + 1] = i * dx + delta;
      xs[3 * i + 2] = i * dx + (dx - delta);
    }
    for(unsigned i = 0; i < geo.ny; ++i) {
      ys[3 * i] = i * dy;
      ys[3 * i + 1] = i * dy + delta;
      ys[3 * i + 2] = i * dy + (dy - delta);
    }
    for(unsigned i = 0; i < geo.nz; ++i) {
      zs[3 * i] = i * dz;
      zs[3 * i + 1] = i * dz + delta;
      zs[3 * i + 2] = i * dz + (dz - delta);
    }
    xs.back() = geo.Lx;
    ys.back() = geo.Ly;
    zs.back() = geo.Lz;


    using namespace gmsh::model::geo;
    std::map< Point, int > allPoints;

    for(int i = 0; i < 1 + 3 * geo.nx; ++i) {
      for(int j = 0; j < 1 + 3 * geo.ny; ++j) {
        for(int k = 0; k < 1 + 3 * geo.nz; ++k) {
          allPoints[{i, j, k}] = addPoint(xs[i], ys[j], zs[k], lc);
        }
      }
    }

    // Add the source points
    for (const auto& pos: sourcePosition) {
      sourcesPoints.push_back(addPoint(std::get<0>(pos), std::get<1>(pos), std::get<2>(pos), lc));
      int i = static_cast<int>(std::lower_bound(xs.begin(), xs.end(), std::get<0>(pos)) - xs.begin() - 1);
      int j = static_cast<int>(std::lower_bound(ys.begin(), ys.end(), std::get<1>(pos)) - ys.begin() - 1);
      int k = static_cast<int>(std::lower_bound(zs.begin(), zs.end(), std::get<2>(pos)) - zs.begin() - 1);
      sourceParentVolume.emplace_back(i,j,k);
      sourceParentDomain.emplace_back(i/3,j/3,k/3);
    }

    gmsh::model::geo::synchronize();


    std::map< Point, int > linesX, linesY, linesZ;
    // Generate all horizontal lines
    for(int i = 0; i < xs.size() - 1; ++i) {
      for(int j = 0; j < ys.size(); ++j) {
        for(int k = 0; k < zs.size(); ++k) {
          linesX[{i, j, k}] = addLine(allPoints[{i, j, k}], allPoints[{i + 1, j, k}]);
        }
      }
    }
    // On Y axis
    for(int i = 0; i < xs.size(); ++i) {
      for(int j = 0; j < ys.size() - 1; ++j) {
        for(int k = 0; k < zs.size(); ++k) {
          linesY[{i, j, k}] = addLine(allPoints[{i, j, k}], allPoints[{i, j + 1, k}]);
        }
      }
    }
    // On Z axis
    for(int i = 0; i < xs.size(); ++i) {
      for(int j = 0; j < ys.size(); ++j) {
        for(int k = 0; k < zs.size() - 1; ++k) {
          linesZ[{i, j, k}] = addLine(allPoints[{i, j, k}], allPoints[{i, j, k + 1}]);
        }
      }
    }

    gmsh::model::geo::synchronize();

    // Add surfaces
    std::map< Point, int > facesXY, facesXZ, facesYZ;
    // On Z axis
    for(int i = 0; i < xs.size() - 1; ++i) {
      for(int j = 0; j < ys.size() - 1; ++j) {
        for(int k = 0; k < zs.size(); ++k) {
          int loop = addCurveLoop({linesX[{i, j, k}], linesY[{i + 1, j, k}], linesX[{i, j + 1, k}], linesY[{i, j, k}]}, -1, true);
          facesXY[{i, j, k}] = addPlaneSurface({loop});
        }
      }
    }
    // On Y axis
    for(int i = 0; i < xs.size() - 1; ++i) {
      for(int j = 0; j < ys.size(); ++j) {
        for(int k = 0; k < zs.size() - 1; ++k) {
          int loop = addCurveLoop({linesX[{i, j, k}], linesZ[{i + 1, j, k}], linesX[{i, j, k + 1}], linesZ[{i, j, k}]}, -1, true);
          facesXZ[{i, j, k}] = addPlaneSurface({loop});
        }
      }
    }
    // On X axis
    for(int i = 0; i < xs.size(); ++i) {
      for(int j = 0; j < ys.size() - 1; ++j) {
        for(int k = 0; k < zs.size() - 1; ++k) {
          int loop = addCurveLoop({linesY[{i, j, k}], linesZ[{i, j + 1, k}], linesY[{i, j, k + 1}], linesZ[{i, j, k}]}, -1, true);
          facesYZ[{i, j, k}] = addPlaneSurface({loop});
        }
      }
    }

    std::map< Point, int > volumes;
    for(int i = 0; i < xs.size() - 1; ++i) {
      for(int j = 0; j < ys.size() - 1; ++j) {
        for(int k = 0; k < zs.size() - 1; ++k) {
          int loop = addSurfaceLoop({facesXY[{i, j, k}], facesXZ[{i, j, k}], facesYZ[{i, j, k}],
                                     facesXY[{i, j, k + 1}], facesXZ[{i, j + 1, k}], facesYZ[{i + 1, j, k}]});
          volumes[{i, j, k}] = addVolume({loop});
        }
      }
    }

    gmsh::model::geo::synchronize();

    // Configure volumes
    for(int i = 0; i < geo.nx; ++i) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int k = 0; k < geo.nz; ++k) {
          std::vector< int > entities;
          for(int di = 0; di < 3; ++di) {
            for(int dj = 0; dj < 3; ++dj) {
              for(int dk = 0; dk < 3; ++dk) {
                entities.push_back(volumes[{3 * i + di, 3 * j + dj, 3 * k + dk}]);
              }
            }
          }
          std::string name = "volume_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k);
          splitMeshData.volumeEntitiesTag[{i, j, k}] = addPhysicalGroup(3, entities, 10000 * geo.domIdx(i, j, k) + 7, name);
          splitMeshData.volumeEntities[{i, j, k}] = entities;
        }
      }
    }

    // Configure surfaces
    // On Z axis
    for(int i = 0; i < geo.nx; ++i) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int k = 0; k < geo.nz + 1; ++k) {
          std::vector< int > entities;
          for(int di = 0; di < 3; ++di) {
            for(int dj = 0; dj < 3; ++dj) {
              entities.push_back(facesXY[{3 * i + di, 3 * j + dj, 3 * k}]);
            }
          }
          std::string name = "faceXY_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k);

          splitMeshData.domainsXYTag[{i, j, k}] = addPhysicalGroup(2, {entities}, -1, name);
          splitMeshData.domainsXY[{i, j, k}] = entities;
        }
      }
    }

    // Configure surfaces
    // On Y axis
    for(int i = 0; i < geo.nx; ++i) {
      for(int j = 0; j < geo.ny + 1; ++j) {
        for(int k = 0; k < geo.nz; ++k) {
          std::vector< int > entities;
          for(int di = 0; di < 3; ++di) {
            for(int dk = 0; dk < 3; ++dk) {
              entities.push_back(facesXZ[{3 * i + di, 3 * j, 3 * k + dk}]);
            }
          }
          std::string name = "faceXZ_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k);

          splitMeshData.domainsXZTag[{i, j, k}] = addPhysicalGroup(2, {entities}, -1, name);
          splitMeshData.domainsXZ[{i, j, k}] = entities;
        }
      }
    }

    // Configure surfaces
    // On X axis
    for(int i = 0; i < geo.nx + 1; ++i) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int k = 0; k < geo.nz; ++k) {
          std::vector< int > entities;
          for(int dj = 0; dj < 3; ++dj) {
            for(int dk = 0; dk < 3; ++dk) {
              entities.push_back(facesYZ[{3 * i, 3 * j + dj, 3 * k + dk}]);
            }
          }
          std::string name = "faceYZ_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k);

          splitMeshData.domainsYZTag[{i, j, k}] = addPhysicalGroup(2, {entities}, -1, name);
          splitMeshData.domainsYZ[{i, j, k}] = entities;
        }
      }
    }

    // Configure edges ENTITIES (made of 3 edges each)
    for(int i = 0; i < geo.nx; ++i) {
      for(int j = 0; j < geo.ny + 1; ++j) {
        for(int k = 0; k < geo.nz + 1; ++k) {
          std::vector< int > entities;
          for(int d = 0; d < 3; ++d) {
            entities.push_back(linesX[{3 * i + d, j * 3, k * 3}]);
          }
          splitMeshData.edgesXTag[{i, j, k}] = addPhysicalGroup(1,
                                               entities,
                                               -1,
                                               "edgeX_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
        }
      }
    }
    // On Y axis
    for(int i = 0; i < geo.nx + 1; ++i) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int k = 0; k < geo.nz + 1; ++k) {
          std::vector< int > entities;
          for(int d = 0; d < 3; ++d) {
            entities.push_back(linesY[{i * 3, 3 * j + d, k * 3}]);
          }
          splitMeshData.edgesYTag[{i, j, k}] = addPhysicalGroup(1,
                                               entities,
                                               -1,
                                               "edgeY_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
        }
      }
    }
    // On Z axis
    for(int i = 0; i < geo.nx + 1; ++i) {
      for(int j = 0; j < geo.ny + 1; ++j) {
        for(int k = 0; k < geo.nz; ++k) {
          std::vector< int > entities;
          for(int d = 0; d < 3; ++d) {
            entities.push_back(linesZ[{i * 3, j * 3, 3 * k + d}]);
          }
          splitMeshData.edgesZTag[{i, j, k}] = addPhysicalGroup(1,
                                               entities,
                                               -1,
                                               "edgeZ_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
        }
      }
    }

    // Add point entities
    std::map< Point, int > corners;
    for(int i = 0; i <= geo.nx; ++i) {
      for(int j = 0; j <= geo.ny; ++j) {
        for(int k = 0; k <= geo.nz; ++k) {
          corners[{i, j, k}] = addPhysicalGroup(0, {allPoints[{3 * i, 3 * j, 3 * k}]}, -1, "corner_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
        }
      }
    }



    // Configure the global domain
    std::vector<int> entitiesWest, entitiesEast, entitiesSouth, entitiesNorth, entitiesBottom, entitiesTop;

    for (unsigned j = 0; j < 3*geo.ny; ++j) {
      for (unsigned k = 0; k < 3*geo.nz; ++k) {
        entitiesWest.push_back(facesYZ[{0, j, k}]);
        entitiesEast.push_back(facesYZ[{3*geo.nx, j, k}]);
      }
    }
    for (unsigned i = 0; i < 3*geo.nx; ++i) {
      for (unsigned k = 0; k < 3*geo.nz; ++k) {
        entitiesSouth.push_back(facesXZ[{i, 0, k}]);
        entitiesNorth.push_back(facesXZ[{i, 3*geo.ny, k}]);
      }
    }
    for (unsigned j = 0; j < 3*geo.ny; ++j) {
      for (unsigned i = 0; i < 3*geo.nx; ++i) {
        entitiesBottom.push_back(facesXY[{i, j, 0}]);
        entitiesTop.push_back(facesXY[{i, j, 3*geo.nz}]);
      }
    }
    _globalFaces[NORTH] = addPhysicalGroup(2, entitiesNorth, -1, "globalNorth");
    _globalFaces[SOUTH] = addPhysicalGroup(2, entitiesSouth, -1, "globalSouth");
    _globalFaces[WEST] = addPhysicalGroup(2, entitiesWest, -1, "globalWest");
    _globalFaces[EAST] = addPhysicalGroup(2, entitiesEast, -1, "globalEast");
    _globalFaces[BOTTOM] = addPhysicalGroup(2, entitiesBottom, -1, "globalBottom");
    _globalFaces[TOP] = addPhysicalGroup(2, entitiesTop, -1, "globalTop");

    // Configure the global edges (12)
    std::map< EdgeDirectionId, std::vector<int> > edgesGlobalEntites;

    //We start with the x-going directions
    for (unsigned i = 0; i < 3*geo.nx; ++i) {
      edgesGlobalEntites[{NONE, NORTH, TOP}].push_back(linesX[{i, 3 * geo.ny, 3 * geo.nz}]);
      edgesGlobalEntites[{NONE, NORTH, BOTTOM}].push_back(linesX[{i, 3 * geo.ny, 0}]);
      edgesGlobalEntites[{NONE, SOUTH, TOP}].push_back(linesX[{i, 0, 3 * geo.nz}]);
      edgesGlobalEntites[{NONE, SOUTH, BOTTOM}].push_back(linesX[{i, 0, 0}]);
    }
    _globalEdges[{NONE, NORTH, TOP}] = addPhysicalGroup(1, edgesGlobalEntites[{NONE, NORTH, TOP}], -1, "globalNorthTop");
    _globalEdges[{NONE, NORTH, BOTTOM}] = addPhysicalGroup(1, edgesGlobalEntites[{NONE, NORTH, BOTTOM}], -1, "globalNorthBottom");
    _globalEdges[{NONE, SOUTH, TOP}] = addPhysicalGroup(1, edgesGlobalEntites[{NONE, SOUTH, TOP}], -1, "globalSouthTop");
    _globalEdges[{NONE, SOUTH, BOTTOM}] = addPhysicalGroup(1, edgesGlobalEntites[{NONE, SOUTH, BOTTOM}], -1, "globalSouthBottom");

    // We continute with the y-going directions
    for (unsigned j = 0; j < 3*geo.ny; ++j) {
      edgesGlobalEntites[{WEST, NONE, TOP}].push_back(linesY[{0, j, 3 * geo.nz}]);
      edgesGlobalEntites[{WEST, NONE, BOTTOM}].push_back(linesY[{0, j, 0}]);
      edgesGlobalEntites[{EAST, NONE, TOP}].push_back(linesY[{3 * geo.nx, j, 3 * geo.nz}]);
      edgesGlobalEntites[{EAST, NONE, BOTTOM}].push_back(linesY[{3 * geo.nx, j, 0}]);
    }
    _globalEdges[{WEST, NONE, TOP}] = addPhysicalGroup(1, edgesGlobalEntites[{WEST, NONE, TOP}], -1, "globalWestTop");
    _globalEdges[{WEST, NONE, BOTTOM}] = addPhysicalGroup(1, edgesGlobalEntites[{WEST, NONE, BOTTOM}], -1, "globalWestBottom");
    _globalEdges[{EAST, NONE, TOP}] = addPhysicalGroup(1, edgesGlobalEntites[{EAST, NONE, TOP}], -1, "globalEastTop");
    _globalEdges[{EAST, NONE, BOTTOM}] = addPhysicalGroup(1, edgesGlobalEntites[{EAST, NONE, BOTTOM}], -1, "globalEastBottom");

    // We finish with the z-going directions
    for (unsigned k = 0; k < 3*geo.nz; ++k) {
      edgesGlobalEntites[{WEST, NORTH, NONE}].push_back(linesZ[{0, 3 * geo.ny, k}]);
      edgesGlobalEntites[{WEST, SOUTH, NONE}].push_back(linesZ[{0, 0, k}]);
      edgesGlobalEntites[{EAST, NORTH, NONE}].push_back(linesZ[{3 * geo.nx, 3 * geo.ny, k}]);
      edgesGlobalEntites[{EAST, SOUTH, NONE}].push_back(linesZ[{3 * geo.nx, 0, k}]);
    }
    _globalEdges[{WEST, NORTH, NONE}] = addPhysicalGroup(1, edgesGlobalEntites[{WEST, NORTH, NONE}], -1, "globalWestNorth");
    _globalEdges[{WEST, SOUTH, NONE}] = addPhysicalGroup(1, edgesGlobalEntites[{WEST, SOUTH, NONE}], -1, "globalWestSouth");
    _globalEdges[{EAST, NORTH, NONE}] = addPhysicalGroup(1, edgesGlobalEntites[{EAST, NORTH, NONE}], -1, "globalEastNorth");
    _globalEdges[{EAST, SOUTH, NONE}] = addPhysicalGroup(1, edgesGlobalEntites[{EAST, SOUTH, NONE}], -1, "globalEastSouth");

    // Configure the corners
    for (bool xTop : {true, false}) {
      for (bool yTop : {true, false}) {
        for (bool zTop : {true, false}) {
          int tag = addPhysicalGroup(0, {allPoints[{xTop ? 3*geo.nx : 0, yTop ? 3*geo.ny : 0, zTop ? 3*geo.nz : 0}]}, -1, "globalCorner_" + std::to_string(xTop) + "_" + std::to_string(yTop) + "_" + std::to_string(zTop));
          _globalCorners[{xTop, yTop, zTop}] = tag;
        }
      }
    }
    gmsh::model::geo::synchronize();


    // Embed sources
    for(unsigned s = 0; s < nSources; ++s) {
      gmsh::model::mesh::embed(0, {sourcesPoints[s]}, 3, volumes[sourceParentVolume[s]]);
    }
    gmsh::model::geo::synchronize();

    // Configure sources
    for(unsigned s = 0; s < nSources; ++s) {
      int idom = geo.domIdx(std::get<0>(sourceParentDomain[s]), std::get<1>(sourceParentDomain[s]), std::get<2>(sourceParentDomain[s]));
      int tag = addPhysicalGroup(0, {sourcesPoints[s]}, -1, "source_" + std::to_string(s));
      gmsh::model::geo::synchronize();
      _src.emplace_back(idom, gmshfem::domain::Domain(0, tag));
      splitMeshData.sourceTags.push_back({idom, sourcesPoints[s], tag});
    }

    gmsh::model::geo::synchronize();


    // Configure subdomains
    using gmshfem::domain::Domain;
    this->_domains.reserve(geo.nx * geo.ny * geo.nz);
    // Ordering is critical to fill the vector correctly !
    for(int k = 0; k < geo.nz; ++k) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int i = 0; i < geo.nx; ++i) {

          int idx = geo.domIdx(i, j, k);
          this->_domains.emplace_back(idx, *this);
          auto &sub = _domains[idx];
          sub._volume = gmshfem::domain::Domain(3, splitMeshData.volumeEntitiesTag[{i, j, k}]); // Find tag
          std::array< gmshfem::domain::Domain, 6 > domInterfaces;

          // x prev, x next, y prev, y next, z prev, z next
          sub._faces[WEST] = domInterfaces[0] = Domain(2, splitMeshData.domainsYZTag[{i, j, k}]);
          sub._faces[EAST] = domInterfaces[1] = Domain(2, splitMeshData.domainsYZTag[{i + 1, j, k}]);
          sub._faces[SOUTH] = domInterfaces[2] = Domain(2, splitMeshData.domainsXZTag[{i, j, k}]);
          sub._faces[NORTH] = domInterfaces[3] = Domain(2, splitMeshData.domainsXZTag[{i, j + 1, k}]);
          sub._faces[BOTTOM] = domInterfaces[4] = Domain(2, splitMeshData.domainsXYTag[{i, j, k}]);
          sub._faces[TOP] = domInterfaces[5] = Domain(2, splitMeshData.domainsXYTag[{i, j, k + 1}]);

          // Configure edges
          // West face
          sub._edges[{WEST, NONE, TOP}] = Domain(1, splitMeshData.edgesYTag[{i, j, k+1}]);
          sub._edges[{WEST, NONE, BOTTOM}] = Domain(1, splitMeshData.edgesYTag[{i, j, k}]);
          sub._edges[{WEST, NORTH, NONE}] = Domain(1, splitMeshData.edgesZTag[{i, j+1, k}]);
          sub._edges[{WEST, SOUTH, NONE}] = Domain(1, splitMeshData.edgesZTag[{i, j, k}]);

          // East face
          sub._edges[{EAST, NONE, TOP}] = Domain(1, splitMeshData.edgesYTag[{i+1, j, k+1}]);
          sub._edges[{EAST, NONE, BOTTOM}] = Domain(1, splitMeshData.edgesYTag[{i+1, j, k}]);
          sub._edges[{EAST, NORTH, NONE}] = Domain(1, splitMeshData.edgesZTag[{i+1, j+1, k}]);
          sub._edges[{EAST, SOUTH, NONE}] = Domain(1, splitMeshData.edgesZTag[{i+1, j, k}]);

          // Now the X-pointing edges
          sub._edges[{NONE, NORTH, TOP}] = Domain(1, splitMeshData.edgesXTag[{i, j+1, k+1}]);
          sub._edges[{NONE, NORTH, BOTTOM}] = Domain(1, splitMeshData.edgesXTag[{i, j+1, k}]);
          sub._edges[{NONE, SOUTH, TOP}] = Domain(1, splitMeshData.edgesXTag[{i, j, k+1}]);
          sub._edges[{NONE, SOUTH, BOTTOM}] = Domain(1, splitMeshData.edgesXTag[{i, j, k}]);

          // The 8 corners
          sub._corners[{false, false, false}] = Domain(0, corners[{i, j, k}]);
          sub._corners[{true, false, false}] = Domain(0, corners[{i + 1, j, k}]);
          sub._corners[{false, true, false}] = Domain(0, corners[{i, j + 1, k}]);
          sub._corners[{true, true, false}] = Domain(0, corners[{i + 1, j + 1, k}]);
          sub._corners[{false, false, true}] = Domain(0, corners[{i, j, k + 1}]);
          sub._corners[{true, false, true}] = Domain(0, corners[{i + 1, j, k + 1}]);
          sub._corners[{false, true, true}] = Domain(0, corners[{i, j + 1, k + 1}]);
          sub._corners[{true, true, true}] = Domain(0, corners[{i + 1, j + 1, k + 1}]);

          // Check all corners have one entity
          for (auto& corner: sub._corners) {
            if (corner.second.numberOfEntities() != 1) {
              throw gmshfem::common::Exception("Invalid corner domain");
            }
          }

          if (sub._edges.size() != 12) {
            throw gmshfem::common::Exception("Invalid number of edges in subdomain");
          }

          // Define topology: is the interface physical or artificial ?
          if(i == 0)
            sub._physicalBoundary |= domInterfaces[0];
          else {
            sub._couplingInterfaces[geo.domIdx(i - 1, j, k)] = domInterfaces[0];
          }
          if(i == geo.nx - 1) {
            sub._physicalBoundary |= domInterfaces[1];
          }
          else {
            sub._couplingInterfaces[geo.domIdx(i + 1, j, k)] = domInterfaces[1];
          }

          if(j == 0)
            sub._physicalBoundary |= domInterfaces[2];
          else {
            sub._couplingInterfaces[geo.domIdx(i, j - 1, k)] = domInterfaces[2];
          }
          if(j == geo.ny - 1) {
            sub._physicalBoundary |= domInterfaces[3];
          }
          else {
            sub._couplingInterfaces[geo.domIdx(i, j + 1, k)] = domInterfaces[3];
          }

          if(k == 0)
            sub._physicalBoundary |= domInterfaces[4];
          else {
            sub._couplingInterfaces[geo.domIdx(i, j, k - 1)] = domInterfaces[4];
          }
          if(k == geo.nz - 1) {
            sub._physicalBoundary |= domInterfaces[5];
          }
          else {
            sub._couplingInterfaces[geo.domIdx(i, j, k + 1)] = domInterfaces[5];
          }
        }
      }
    }

    // Add overlapps as gmsh entities.
    // 6 "faces" cases, 12 edges, and 8 corners to handle
    constexpr int ds[3] = {0, 1, 2};



    for(int i = 0; i < geo.nx; ++i) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int k = 0; k < geo.nz; ++k) {

          bool isXmin = i == 0;
          bool isYmin = j == 0;
          bool isZmin = k == 0;
          bool isXmax = i == (geo.nx - 1);
          bool isYmax = j == (geo.ny - 1);
          bool isZmax = k == (geo.nz - 1);

          std::vector<int> volumesInOverlap;
          // "Faces" overlaps
          // On x-axis
          for(int dj : ds) {
            for(int dk : ds) {
              if(!isXmin)
                volumesInOverlap.push_back(volumes[{3*i-1, 3*j+dj, 3*k+dk}]);
              if(!isXmax)
                volumesInOverlap.push_back(volumes[{3*i+3, 3*j+dj, 3*k+dk}]);
            }
          }
          // On y-axis
          for(int di : ds) {
            for(int dk : ds) {
              if(!isYmin)
                volumesInOverlap.push_back(volumes[{3*i+di, 3*j-1, 3*k+dk}]);
              if(!isYmax)
                volumesInOverlap.push_back(volumes[{3*i+di, 3*j+3, 3*k+dk}]);
            }
          }

          // On z-axis
          for(int di : ds) {
            for(int dj : ds) {
              if(!isZmin)
                volumesInOverlap.push_back(volumes[{3*i+di, 3*j+dj, 3*k-1}]);
              if(!isZmax)
                volumesInOverlap.push_back(volumes[{3*i+di, 3*j+dj, 3*k+3}]);
            }
          }

          // Corner cases
          if (!isXmin) {
            if (!isYmin) {
              if (!isZmin)
                volumesInOverlap.push_back(volumes[{3*i-1,3*j-1,3*k-1}]);
              if (!isZmax)
                volumesInOverlap.push_back(volumes[{3*i-1,3*j-1,3*k+3}]);
            }
            if (!isYmax) {
              if (!isZmin)
                volumesInOverlap.push_back(volumes[{3*i-1,3*j+3,3*k-1}]);
              if (!isZmax)
                volumesInOverlap.push_back(volumes[{3*i-1,3*j+3,3*k+3}]);
            }
          }
          if (!isXmax) {
            if (!isYmin) {
              if (!isZmin)
                volumesInOverlap.push_back(volumes[{3*i+3,3*j-1,3*k-1}]);
              if (!isZmax)
                volumesInOverlap.push_back(volumes[{3*i+3,3*j-1,3*k+3}]);
            }
            if (!isYmax) {
              if (!isZmin)
                volumesInOverlap.push_back(volumes[{3*i+3,3*j+3,3*k-1}]);
              if (!isZmax)
                volumesInOverlap.push_back(volumes[{3*i+3,3*j+3,3*k+3}]);
            }
          }

          /// Edge cases
          // Vertical edges, independant of k
          if(!isXmin) {
            if(!isYmin) {
              for(int dk : ds)
                volumesInOverlap.push_back(volumes[{3 * i - 1, 3 * j - 1, 3 * k + dk}]);
            }
            if(!isYmax) {
              for(int dk : ds)
                volumesInOverlap.push_back(volumes[{3 * i - 1, 3 * j + 3, 3 * k + dk}]);
            }
          }
          if(!isXmax) {
            if(!isYmin) {
              for(int dk : ds)
                volumesInOverlap.push_back(volumes[{3 * i + 3, 3 * j - 1, 3 * k + dk}]);
            }
            if(!isYmax) {
              for(int dk : ds)
                volumesInOverlap.push_back(volumes[{3 * i + 3, 3 * j + 3, 3 * k + dk}]);
            }
          }

          // horizontal in X-axis edges, independant of i
          if(!isZmin) {
            if(!isYmin) {
              for(int di : ds)
                volumesInOverlap.push_back(volumes[{3 * i + di, 3 * j - 1, 3 * k - 1}]);
            }
            if(!isYmax) {
              for(int di : ds)
                volumesInOverlap.push_back(volumes[{3 * i + di, 3 * j + 3, 3 * k - 1}]);
            }
          }
          if(!isZmax) {
            if(!isYmin) {
              for(int di : ds)
                volumesInOverlap.push_back(volumes[{3 * i + di, 3 * j - 1, 3 * k + 3}]);
            }
            if(!isYmax) {
              for(int di : ds)
                volumesInOverlap.push_back(volumes[{3 * i + di, 3 * j + 3, 3 * k + 3}]);
            }
          }

          // horizontal in Y-axis edges, independant of j
          if(!isZmin) {
            if(!isXmin) {
              for(int dj : ds)
                volumesInOverlap.push_back(volumes[{3 * i - 1, 3 * j + dj, 3 * k - 1}]);
            }
            if(!isXmax) {
              for(int dj : ds)
                volumesInOverlap.push_back(volumes[{3 * i + 3, 3 * j + dj, 3 * k - 1}]);
            }
          }
          if(!isZmax) {
            if(!isXmin) {
              for(int dj : ds)
                volumesInOverlap.push_back(volumes[{3 * i - 1, 3 * j + dj, 3 * k + 3}]);
            }
            if(!isXmax) {
              for(int dj : ds)
                volumesInOverlap.push_back(volumes[{3 * i + 3, 3 * j + dj, 3 * k + 3}]);
            }
          }


          /// Boundary of overlap
          /* For the 6 directions, we need
          * - The 9 main faces
          * - Up to 4 edges (made of 3 entites)
          * - Up to 4 corners
          */
          std::vector<int> facesOnOverlapBoundary;
          std::vector<int> facesFromGammaOverlap;

          // X-Axis
          std::vector< int > localXofFaces;
          if(!isXmin)
            localXofFaces.push_back(3 * i - 1);
          if(!isXmax)
            localXofFaces.push_back(3 * i + 4);
          for(int localX : localXofFaces) {
            for(auto d1 : ds) {
              for(auto d2 : ds) {
                facesOnOverlapBoundary.push_back(facesYZ[{localX, 3 * j + d1, 3 * k + d2}]);
              }
            }
            std::vector< int > localYs;
            if(!isYmin)
              localYs.push_back(3 * j - 1);
            if(!isYmax)
              localYs.push_back(3 * j + 3);

            for(int localY: localYs) {
              for(auto d : ds) {
                facesOnOverlapBoundary.push_back(facesYZ[{localX, localY, 3 * k + d}]);
              }
              if(!isZmin)
                facesOnOverlapBoundary.push_back(facesYZ[{localX, localY, 3 * k - 1}]);
              if(!isZmax)
                facesOnOverlapBoundary.push_back(facesYZ[{localX, localY, 3 * k + 3}]);
            }

            // Then the remaining edges
            for(auto d : ds) {
              if(!isZmin)
                facesOnOverlapBoundary.push_back(facesYZ[{localX, 3 * j + d, 3 * k - 1}]);
              if(!isZmax)
                facesOnOverlapBoundary.push_back(facesYZ[{localX, 3 * j + d, 3 * k + 3}]);
            }

          }
          // On border, overlap boundary should contain physical boundary
          for(auto d : ds) {
            if(!isXmax) {
              int xTangent = 3 * i + 3;
              if(isYmin) facesFromGammaOverlap.push_back(facesXZ[{xTangent, 3 * j, 3 * k + d}]);
              if(isYmax) facesFromGammaOverlap.push_back(facesXZ[{xTangent, 3 * j + 3, 3 * k + d}]);
              if(isZmin) facesFromGammaOverlap.push_back(facesXY[{xTangent, 3 * j + d, 3 * k}]);
              if(isZmax) facesFromGammaOverlap.push_back(facesXY[{xTangent, 3 * j + d, 3 * k + 3}]);
            }
            if(!isXmin) {
              int xTangent = 3 * i - 1;
              if(isYmin) facesFromGammaOverlap.push_back(facesXZ[{xTangent, 3 * j, 3 * k + d}]);
              if(isYmax) facesFromGammaOverlap.push_back(facesXZ[{xTangent, 3 * j + 3, 3 * k + d}]);
              if(isZmin) facesFromGammaOverlap.push_back(facesXY[{xTangent, 3 * j + d, 3 * k}]);
              if(isZmax) facesFromGammaOverlap.push_back(facesXY[{xTangent, 3 * j + d, 3 * k + 3}]);
            }
          }



          // Y-Axis
          std::vector< int > localYofFaces;
          if(!isYmin)
            localYofFaces.push_back(3 * j - 1);
          if(!isYmax)
            localYofFaces.push_back(3 * j + 4);
          for(int localY : localYofFaces) {
            for(auto d1 : ds) {
              for(auto d2 : ds) {
                facesOnOverlapBoundary.push_back(facesXZ[{3 * i + d1, localY, 3 * k + d2}]);
              }
            }
            std::vector< int > localXs;
            if(!isXmin)
              localXs.push_back(3 * i - 1);
            if(!isXmax)
              localXs.push_back(3 * i + 3);

            for(int localX: localXs) {
              for(auto d : ds) {
                facesOnOverlapBoundary.push_back(facesXZ[{localX, localY, 3 * k + d}]);
              }
              if(!isZmin)
                facesOnOverlapBoundary.push_back(facesXZ[{localX, localY, 3 * k - 1}]);
              if(!isZmax)
                facesOnOverlapBoundary.push_back(facesXZ[{localX, localY, 3 * k + 3}]);
            }

            // Then the remaining edges
            for(auto d : ds) {
              if(!isZmin)
                facesOnOverlapBoundary.push_back(facesXZ[{3 * i + d, localY, 3 * k - 1}]);
              if(!isZmax)
                facesOnOverlapBoundary.push_back(facesXZ[{3 * i + d, localY, 3 * k + 3}]);
            }
          }
          for(auto d : ds) {
            if(!isYmax) {
              int yTangent = 3 * j + 3;
              if(isXmin) facesFromGammaOverlap.push_back(facesYZ[{3 * i, yTangent, 3 * k + d}]);
              if(isXmax) facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, yTangent, 3 * k + d}]);
              if(isZmin) facesFromGammaOverlap.push_back(facesXY[{3 * i + d, yTangent, 3 * k}]);
              if(isZmax) facesFromGammaOverlap.push_back(facesXY[{3 * i + d, yTangent, 3 * k + 3}]);
            }
            if(!isYmin) {
              int yTangent = 3 * j - 1;
              if(isXmin) facesFromGammaOverlap.push_back(facesYZ[{3 * i, yTangent, 3 * k + d}]);
              if(isXmax) facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, yTangent, 3 * k + d}]);
              if(isZmin) facesFromGammaOverlap.push_back(facesXY[{3 * i + d, yTangent, 3 * k}]);
              if(isZmax) facesFromGammaOverlap.push_back(facesXY[{3 * i + d, yTangent, 3 * k + 3}]);
            }
          }

          // Corner XY
          if (!isXmax && !isYmax && isZmax) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i + 3, 3 * j + 3, 3 * k + 3}]);
          }
          if (!isXmax && !isYmax && isZmin) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i + 3, 3 * j + 3, 3 * k + 0}]);
          }
          if (!isXmin && !isYmax && isZmax) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i - 1, 3 * j + 3, 3 * k + 3}]);
          }
          if (!isXmin && !isYmax && isZmin) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i - 1, 3 * j + 3, 3 * k + 0}]);
          }
          if (!isXmax && !isYmin && isZmax) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i + 3, 3 * j - 1, 3 * k + 3}]);
          }
          if (!isXmax && !isYmin && isZmin) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i + 3, 3 * j - 1, 3 * k + 0}]);
          }
          if (!isXmin && !isYmin && isZmax) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i - 1, 3 * j - 1, 3 * k + 3}]);
          }
          if (!isXmin && !isYmin && isZmin) {
            facesFromGammaOverlap.push_back(facesXY[{3 * i - 1, 3 * j - 1, 3 * k + 0}]);
          }

          // Z-Axis
          std::vector< int > localZofFaces;
          if(!isZmin)
            localZofFaces.push_back(3 * k - 1);
          if(!isZmax)
            localZofFaces.push_back(3 * k + 4);
          for(int localZ : localZofFaces) {
            for(auto d1 : ds) {
              for(auto d2 : ds) {
                facesOnOverlapBoundary.push_back(facesXY[{3 * i + d1, 3 * j + d2, localZ}]);
              }
            }
            std::vector< int > localXs;
            if(!isXmin)
              localXs.push_back(3 * i - 1);
            if(!isXmax)
              localXs.push_back(3 * i + 3);

            for(int localX : localXs) {
              for(auto d : ds) {
                facesOnOverlapBoundary.push_back(facesXY[{localX, 3 * j + d, localZ}]);
              }
              if(!isYmin)
                facesOnOverlapBoundary.push_back(facesXY[{localX, 3 * j - 1, localZ}]);
              if(!isYmax)
                facesOnOverlapBoundary.push_back(facesXY[{localX, 3 * j + 3, localZ}]);
            }

            // Then the remaining edges
            for(auto d : ds) {
              if(!isYmin)
                facesOnOverlapBoundary.push_back(facesXY[{3 * i + d, 3 * j + -1, localZ}]);
              if(!isYmax)
                facesOnOverlapBoundary.push_back(facesXY[{3 * i + d, 3 * j + 3, localZ}]);
            }
          }

          for(auto d : ds) {
            if(!isZmax) {
              int zTangent = 3 * k + 3;
              if(isXmin) facesFromGammaOverlap.push_back(facesYZ[{3 * i, 3 * j + d, zTangent}]);
              if(isXmax) facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, 3 * j + d, zTangent}]);
              if(isYmin) facesFromGammaOverlap.push_back(facesXZ[{3 * i + d, 3 * j, zTangent}]);
              if(isYmax) facesFromGammaOverlap.push_back(facesXZ[{3 * i + d, 3 * j + 3, zTangent}]);
            }
            if(!isZmin) {
              int zTangent = 3 * k - 1;
              if(isXmin) facesFromGammaOverlap.push_back(facesYZ[{3 * i, 3 * j + d, zTangent}]);
              if(isXmax) facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, 3 * j + d, zTangent}]);
              if(isYmin) facesFromGammaOverlap.push_back(facesXZ[{3 * i + d, 3 * j, zTangent}]);
              if(isYmax) facesFromGammaOverlap.push_back(facesXZ[{3 * i + d, 3 * j + 3, zTangent}]);
            }
          }

          // Corner XZ
          if(!isXmax && !isZmax && isYmax) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i + 3, 3 * j + 3, 3 * k + 3}]);
          }
          if(!isXmax && !isZmax && isYmin) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i + 3, 3 * j + 0, 3 * k + 3}]);
          }
          if(!isXmin && !isZmax && isYmax) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i - 1, 3 * j + 3, 3 * k + 3}]);
          }
          if(!isXmin && !isZmax && isYmin) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i - 1, 3 * j + 0, 3 * k + 3}]);
          }
          if(!isXmax && !isZmin && isYmax) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i + 3, 3 * j + 3, 3 * k - 1}]);
          }
          if(!isXmax && !isZmin && isYmin) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i + 3, 3 * j + 0, 3 * k - 1}]);
          }
          if(!isXmin && !isZmin && isYmax) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i - 1, 3 * j + 3, 3 * k - 1}]);
          }
          if(!isXmin && !isZmin && isYmin) {
            facesFromGammaOverlap.push_back(facesXZ[{3 * i - 1, 3 * j + 0, 3 * k - 1}]);
          }

          // Corner YZ
          if(!isYmax && !isZmax && isXmax) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, 3 * j + 3, 3 * k + 3}]);
          }
          if(!isYmax && !isZmax && isXmin) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 0, 3 * j + 3, 3 * k + 3}]);
          }
          if(!isYmin && !isZmax && isXmax) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, 3 * j - 1, 3 * k + 3}]);
          }
          if(!isYmin && !isZmax && isXmin) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 0, 3 * j - 1, 3 * k + 3}]);
          }
          if(!isYmax && !isZmin && isXmax) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, 3 * j + 3, 3 * k + 0}]);
          }
          if(!isYmax && !isZmin && isXmin) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 0, 3 * j + 3, 3 * k + 0}]);
          }
          if(!isYmin && !isZmin && isXmax) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 3, 3 * j - 1, 3 * k + 0}]);
          }
          if(!isYmin && !isZmin && isXmin) {
            facesFromGammaOverlap.push_back(facesYZ[{3 * i + 0, 3 * j - 1, 3 * k + 0}]);
          }


          // Create entity
          std::string name = "_overlap_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k);
          if(volumesInOverlap.empty())
            continue;
          splitMeshData.volumeOverlapTag[{i, j, k}] = addPhysicalGroup(3, volumesInOverlap, -1, "volume" + name);
          splitMeshData.volumeOverlapEntities[{i, j, k}] = std::move(volumesInOverlap);

          splitMeshData.surfaceOverlapTag[{i, j, k}] = addPhysicalGroup(2, facesOnOverlapBoundary, -1, "inner_boundary" + name);
          splitMeshData.surfaceOverlapEntities[{i, j, k}] = std::move(facesOnOverlapBoundary);

          splitMeshData.overlapOfGammaTag[{i, j, k}] = addPhysicalGroup(2, facesFromGammaOverlap, -1, "gamma" + name);
          splitMeshData.overlapOfGammaEntities[{i, j, k}] = std::move(facesFromGammaOverlap);
        }
      }
    }

    gmsh::model::geo::synchronize();

    // Add overlaps - as FEM domains
    for(int i = 0; i < geo.nx; ++i) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int k = 0; k < geo.nz; ++k) {
          _domains[geo.domIdx(i, j, k)]._overlap = gmshfem::domain::Domain(3, splitMeshData.volumeOverlapTag[{i, j, k}]);
          _domains[geo.domIdx(i, j, k)]._overlapBoundary = gmshfem::domain::Domain(2, splitMeshData.surfaceOverlapTag[{i, j, k}]);
          _domains[geo.domIdx(i, j, k)]._gammaBoundary = gmshfem::domain::Domain(2, splitMeshData.overlapOfGammaTag[{i, j, k}]);

        }
      }
    }

    // Use heterogeneous meshing:
    if (useCallback)
      gmsh::model::mesh::setSizeCallback(lcCallback);
    gmsh::option::setNumber("Mesh.Algorithm3D", 10);
    gmsh::model::mesh::generate(3);
    gmsh::option::setNumber("Mesh.Binary", 1);

    gmsh::model::mesh::createEdges();
    gmsh::model::mesh::createFaces();

    gmsh::write(name + ".msh");
  }

  CartesianBoxesMesh::CartesianBoxesMesh(const std::string &path)
  {
    using namespace std;
    ifstream file(path);
    if (!file.is_open())
      throw runtime_error("Could not open file " + path);

    string line;

    // Geometry
    getline(file, line);
    if (line != "geometry") {
      throw runtime_error("Expected geometry section but got " + line);
    }
    this->_geo = Geometry::deserialize(file);
    file.ignore(100, '\n');
    getline(file, line);
    if (line != "end_geometry") {
      throw runtime_error("Expected end_geometry section but got " + line);
    }

    // Sources
    getline(file, line);
    if (line != "sources") {
      throw runtime_error("Expected sources section but got " + line);
    }
    while (getline(file, line) && line != "end_sources") {
      istringstream iss(line);
      int idom;
      int tag;
      int dim;
      iss >> idom >> dim >> tag;
      gmshfem::domain::Domain domain;
      domain.addEntity(dim, tag);
      _src.emplace_back(idom, domain);
    }

    // Subdomains
    while (getline(file, line) && line != "global_entities") {
      if (line != "subdomain") {
        throw runtime_error("Expected subdomain section but got " + line);
      }
      _domains.push_back(Subdomain::deserialize(file, *this));
    }

    // Global faces, edges and corners
    getline(file, line); // Faces
    {
      istringstream iss(line);
      for (unsigned int i = 0; i < 6; ++i) {
        int tag;
        DIR dir = static_cast<DIR>(i);
        iss >> tag;
        _globalFaces[dir] = tag;
      }
    }
    getline(file, line); // Edges
    {
      istringstream iss(line);
      iss >> _globalEdges[{WEST, NORTH, NONE}];
      iss >> _globalEdges[{WEST, SOUTH, NONE}];
      iss >> _globalEdges[{WEST, NONE, TOP}];
      iss >> _globalEdges[{WEST, NONE, BOTTOM}];
      iss >> _globalEdges[{EAST, NORTH, NONE}];
      iss >> _globalEdges[{EAST, SOUTH, NONE}];
      iss >> _globalEdges[{EAST, NONE, TOP}];
      iss >> _globalEdges[{EAST, NONE, BOTTOM}];
      iss >> _globalEdges[{NONE, NORTH, TOP}];
      iss >> _globalEdges[{NONE, NORTH, BOTTOM}];
      iss >> _globalEdges[{NONE, SOUTH, TOP}];
      iss >> _globalEdges[{NONE, SOUTH, BOTTOM}];
    }
    getline(file, line); // Corners
    {
      istringstream iss(line);
      for (bool i : {true, false}) {
        for (bool j : {true, false}) {
          for (bool k : {true, false}) {
            int tag;
            iss >> tag;
            _globalCorners[{i, j, k}] = tag;
          }
        }
      }
    }
    std::getline(file, line);
    if (line != "end_global_entities") {
      throw runtime_error("Expected end_global_entities section but got " + line);
    }

  }

  const Subdomain &CartesianBoxesMesh::subdomain(int i, int j, int k) const
  {
    return subdomain(_geo.domIdx(i,j,k));
  }

  const Subdomain &CartesianBoxesMesh::subdomain(int idom) const
  {
    return _domains.at(idom);
  }

  const Geometry &CartesianBoxesMesh::getGeometry() const
  {
    return this->_geo;
  }

  std::vector< std::vector< unsigned int > > CartesianBoxesMesh::genTopology() const
  {
    std::vector< std::vector< unsigned int > > topology(_geo.nDoms());
    for (unsigned idom = 0; idom < topology.size(); ++idom) {
      for (const auto& pair: _domains[idom].getCoupling()) {
        topology[idom].push_back(pair.first); // Domain index of the neighbor
      }
    }

    return topology;
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getOmegaAll() const
  {
    gmshfem::domain::Domain dom;
    for(const auto &sub : this->_domains) {
      dom |= sub.getVolume();
    }
    return dom;
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getGammaAll() const
  {
    gmshfem::domain::Domain dom;
    for(const auto &sub : this->_domains) {
      dom |= sub.getPhysicalBoundary();
    }
    return dom;
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getOmega(unsigned idom) const
  {
    return subdomain(idom).getVolume();
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getGamma(unsigned idom) const
  {
    return subdomain(idom).getPhysicalBoundary();
  }

  std::vector< std::pair< int, gmshfem::domain::Domain > > CartesianBoxesMesh::getNonOverlappingInterfaces(unsigned idom) const
  {
    // Transform map into vector of pair
    std::vector< std::pair< int, gmshfem::domain::Domain > > result;
    for (auto& pair : subdomain(idom).getCoupling()) {
      result.push_back(pair);
    }
    return result;
  }

  unsigned CartesianBoxesMesh::nDom() const
  {
    return _geo.nDoms();
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getGammaOverlap(unsigned idom) const
  {
    gmshfem::msg::warning << "getGammaOverlap not tested" << gmshfem::msg::endl;
    return subdomain(idom).getGammaOverlap();
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getGlobalFace(DIR dir) const
  {
    return gmshfem::domain::Domain(2, _globalFaces.at(dir));
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getGlobalEdge(EdgeDirectionId id) const
  {
    return gmshfem::domain::Domain(1, _globalEdges.at(id));
  }

  gmshfem::domain::Domain CartesianBoxesMesh::getGlobalCorner(CornerDirectionId id) const
  {
    return gmshfem::domain::Domain(0, _globalCorners.at(id));
  }

  void CartesianBoxesMesh::serialize(const std::string &path) const
  {

    std::ofstream file(path);
    file << "geometry" << std::endl;
    this->_geo.serialize(file);
    file << "end_geometry" << std::endl;
    file << "sources" << std::endl;
    for (const auto &src : this->_src) {
      if (src.second.numberOfEntities() != 1)
        throw std::runtime_error("Source should be a single entity but has " + std::to_string(src.second.numberOfEntities()) + " entities");
      file << src.first << " " << src.second.cbegin()->first << " " << src.second.cbegin()->second << std::endl;
    }
    file << "end_sources" << std::endl;
    for (const auto& sub : this->_domains) {
      file << "subdomain" << std::endl;
      sub.serialize(file);
      file << "end_subdomain" << std::endl;
    }

    file << "global_entities" << std::endl;
    for(unsigned int i = 0; i < 6; ++i) {
      DIR dir = static_cast< DIR >(i);
      file << _globalFaces.at(dir) << " ";
    }
    file << std::endl;

    file << _globalEdges.at({WEST, NORTH, NONE}) << " ";
    file << _globalEdges.at({WEST, SOUTH, NONE}) << " ";
    file << _globalEdges.at({WEST, NONE, TOP}) << " ";
    file << _globalEdges.at({WEST, NONE, BOTTOM}) << " ";
    file << _globalEdges.at({EAST, NORTH, NONE}) << " ";
    file << _globalEdges.at({EAST, SOUTH, NONE}) << " ";
    file << _globalEdges.at({EAST, NONE, TOP}) << " ";
    file << _globalEdges.at({EAST, NONE, BOTTOM}) << " ";
    file << _globalEdges.at({NONE, NORTH, TOP}) << " ";
    file << _globalEdges.at({NONE, NORTH, BOTTOM}) << " ";
    file << _globalEdges.at({NONE, SOUTH, TOP}) << " ";
    file << _globalEdges.at({NONE, SOUTH, BOTTOM}) << " ";
    file << std::endl;

    for (bool i : {true, false}) {
      for (bool j : {true, false}) {
        for (bool k : {true, false}) {
          file << _globalCorners.at({i, j, k}) << " ";
        }
      }
    }
    file << std::endl;
    file << "end_global_entities" << std::endl;
  }

  void CartesianBoxesMesh::saveSplittedMesh(const std::string &path) const
  {
    int domIdx = 0;
    const Geometry &geo = _geo;
    using Point = std::tuple< int, int, int >;
    using gmsh::model::addPhysicalGroup;

    for(int i = 0; i < geo.nx; ++i) {
      for(int j = 0; j < geo.ny; ++j) {
        for(int k = 0; k < geo.nz; ++k) {
          Point idx = {i, j, k};
          domIdx = geo.domIdx(i, j, k);
          gmsh::model::removePhysicalGroups();
          addPhysicalGroup(3, splitMeshData.volumeEntities.at(idx), splitMeshData.volumeEntitiesTag.at(idx), "volume_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));

          // Add surfaces
          addPhysicalGroup(2, splitMeshData.domainsXY.at(Point(i, j, k)), splitMeshData.domainsXYTag.at(Point(i, j, k)), "surface_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
          addPhysicalGroup(2, splitMeshData.domainsXY.at(Point(i, j, k+1)), splitMeshData.domainsXYTag.at(Point(i, j, k+1)), "surface_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k+1));

          addPhysicalGroup(2, splitMeshData.domainsXZ.at(Point(i, j, k)), splitMeshData.domainsXZTag.at(Point(i, j, k)), "surface_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
          addPhysicalGroup(2, splitMeshData.domainsXZ.at(Point(i, j+1, k)), splitMeshData.domainsXZTag.at(Point(i, j+1, k)), "surface_" + std::to_string(i) + "_" + std::to_string(j+1) + "_" + std::to_string(k));

          addPhysicalGroup(2, splitMeshData.domainsYZ.at(Point(i, j, k)), splitMeshData.domainsYZTag.at(Point(i, j, k)), "surface_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k));
          addPhysicalGroup(2, splitMeshData.domainsYZ.at(Point(i+1, j, k)), splitMeshData.domainsYZTag.at(Point(i+1, j, k)), "surface_" + std::to_string(i+1) + "_" + std::to_string(j) + "_" + std::to_string(k));

          // Corners ETC: todo

          // Overlaps
          {
            std::string name = "_overlap_" + std::to_string(i) + "_" + std::to_string(j) + "_" + std::to_string(k);
            addPhysicalGroup(3, splitMeshData.volumeOverlapEntities.at(Point(i, j, k)), splitMeshData.volumeOverlapTag.at({i, j, k}), "volume" + name);
            addPhysicalGroup(2, splitMeshData.surfaceOverlapEntities.at(Point(i, j, k)), splitMeshData.surfaceOverlapTag.at({i, j, k}), "surface" + name);
            addPhysicalGroup(2, splitMeshData.overlapOfGammaEntities.at(Point(i, j, k)), splitMeshData.overlapOfGammaTag.at({i, j, k}), "surface_outer" + name);
          }


          // sources
          for (auto [dom, entity, tag]: splitMeshData.sourceTags) {
            if (dom == domIdx)
              addPhysicalGroup(0, {entity}, tag, "source_" + std::to_string(domIdx));
          }

          gmsh::model::geo::synchronize();
          gmsh::write(path + "_" + std::to_string(domIdx) + ".msh");
        }
      }
    }
  }

  Subdomain::Subdomain(int tag, const CartesianBoxesMesh &parentMesh) :
    tag(tag), _parentMesh(parentMesh)
  {
  }

  gmshfem::domain::Domain Subdomain::getVolume() const
  {
    return this->_volume;
  }

  gmshfem::domain::Domain Subdomain::getPhysicalBoundary() const
  {
    return this->_physicalBoundary;
  }

  gmshfem::domain::Domain Subdomain::getOverlapVolume() const
  {
    return this->_overlap;
  }

  gmshfem::domain::Domain Subdomain::getOverlapVolumeBoundary() const
  {
    return this->_overlapBoundary;
  }

  gmshfem::domain::Domain Subdomain::getGammaOverlap() const
  {
    return this->_gammaBoundary;
  }

  const std::map< Subdomain::EdgeDirectionId, gmshfem::domain::Domain > &Subdomain::getEdges() const
  {
    return this->_edges;
  }

  std::vector< gmshfem::domain::Domain > Subdomain::getEdges(DIR dir) const
  {
    gmshfem::msg::print << "Getting edges for direction " + std::to_string(static_cast<int>(dir))  << " and there are " << _edges.size() << " edges." << gmshfem::msg::endl;

    if(_edges.size() != 12) {
      throw gmshfem::common::Exception("getEdges(dir): Invalid number of edges in subdomain");
    }

    switch(dir) {
    case DIR::WEST:
      return {_edges.at({WEST, NORTH, NONE}),
              _edges.at({WEST, SOUTH, NONE}),
              _edges.at({WEST, NONE, TOP}),
              _edges.at({WEST, NONE, BOTTOM})};
    case DIR::EAST:
      return {_edges.at({EAST, NORTH, NONE}),
              _edges.at({EAST, SOUTH, NONE}),
              _edges.at({EAST, NONE, TOP}),
              _edges.at({EAST, NONE, BOTTOM})};
    case DIR::NORTH:
      return {_edges.at({WEST, NORTH, NONE}),
              _edges.at({EAST, NORTH, NONE}),
              _edges.at({NONE, NORTH, TOP}),
              _edges.at({NONE, NORTH, BOTTOM})};
    case DIR::SOUTH:
      return {_edges.at({WEST, SOUTH, NONE}),
              _edges.at({EAST, SOUTH, NONE}),
              _edges.at({NONE, SOUTH, TOP}),
              _edges.at({NONE, SOUTH, BOTTOM})};
    case DIR::TOP:
      return {_edges.at({WEST, NONE, TOP}),
              _edges.at({EAST, NONE, TOP}),
              _edges.at({NONE, NORTH, TOP}),
              _edges.at({NONE, SOUTH, TOP})};
    case DIR::BOTTOM:
      return {_edges.at({WEST, NONE, BOTTOM}),
              _edges.at({EAST, NONE, BOTTOM}),
              _edges.at({NONE, NORTH, BOTTOM}),
              _edges.at({NONE, SOUTH, BOTTOM})};

    default:
      throw std::runtime_error("Invalid direction");
    }
  }

  const std::map< Subdomain::CornerDirectionId, gmshfem::domain::Domain > &Subdomain::getCorners() const
  {
    return _corners;
  }

  const std::map< DIR, gmshfem::domain::Domain > &Subdomain::getFaces() const
  {
    return _faces;
  }

  bool Subdomain::isBoundary(example::DIR dir) const
  {
    using namespace example;
    const Geometry& geo = _parentMesh.getGeometry();
    switch (dir)
    {
    case NONE:
      throw std::runtime_error("Invalid direction");
      break;
    case WEST:
      return geo.getIndexX(tag) == 0;
      break;
    case EAST:
      return geo.getIndexX(tag) == geo.nx - 1;
      break;
    case NORTH:
      return geo.getIndexY(tag) == geo.ny - 1;
      break;
    case SOUTH:
      return geo.getIndexY(tag) == 0;
      break;
    case TOP:
      return geo.getIndexZ(tag) == geo.nz - 1;
      break;
    case BOTTOM:
      return geo.getIndexZ(tag) == 0;
      break;
    default:
      break;
    }
  }

  const std::map< int, gmshfem::domain::Domain > &Subdomain::getCoupling() const
  {
    return this->_couplingInterfaces;
  }

  void Subdomain::serialize(std::ofstream &stream) const
  {
    // Tag and number of entities in each domain
    stream << tag << " "  << _volume.numberOfEntities() << " " << _overlap.numberOfEntities() << " " << _overlapBoundary.numberOfEntities() << " " << _physicalBoundary.numberOfEntities() << " " << _gammaBoundary.numberOfEntities() << std::endl;

    // Volume
    stream << "volume" << std::endl;
    for (auto it = _volume.cbegin(); it != _volume.cend(); ++it) {
      stream << it->first << " " << it->second << std::endl;
    }
    stream << "overlap" << std::endl;
    for (auto it = _overlap.cbegin(); it != _overlap.cend(); ++it) {
      stream << it->first << " " << it->second << std::endl;
    }
    stream << "physical_boundary" << std::endl;
    for (auto it = _physicalBoundary.cbegin(); it != _physicalBoundary.cend(); ++it) {
      stream << it->first << " " << it->second << std::endl;
    }
    stream << "overlap_boundary" << std::endl;
    for (auto it = _overlapBoundary.cbegin(); it != _overlapBoundary.cend(); ++it) {
      stream << it->first << " " << it->second << std::endl;
    }
    stream << "gamma_overlap" << std::endl;
    for (auto it = _gammaBoundary.cbegin(); it != _gammaBoundary.cend(); ++it) {
      stream << it->first << " " << it->second << std::endl;
    }

    stream << "faces" << std::endl;
    for (unsigned int i = 0; i < 6; ++i) {
      DIR dir = static_cast<DIR>(i);
      for (auto it = _faces.at(dir).cbegin(); it != _faces.at(dir).cend(); ++it) {
        stream << it->second << " ";
      }
      stream << std::endl;
    }
    stream << "end_faces" << std::endl;

    stream << "corners" << std::endl;
    for (unsigned int i = 0; i < 8; ++i) {
      if (_corners.size() != 8) {
        throw std::runtime_error("Invalid number of corners");
      }
      CornerDirectionId id = {static_cast<bool>(i & 0b001), static_cast<bool>(i & 0b010), static_cast<bool>(i & 0b100)};
      if (_corners.at(id).numberOfEntities() != 1) {
          throw std::runtime_error("Invalid number of entities in corner: " + std::to_string(_corners.at(id).numberOfEntities()));
        }
      for (auto it = _corners.at(id).cbegin(); it != _corners.at(id).cend(); ++it) {

        stream << it->second << " ";
      }
      stream << std::endl;
    }
    stream << "end_corners" << std::endl;


    stream << "edges" << std::endl;
    for (const auto &pair : _edges) {
      // Pair is an array of DIR (ints) and the domain, made of 3 edges
      stream << pair.first[0] << " " << pair.first[1] << " " << pair.first[2] << std::endl;
      for (auto it = pair.second.cbegin(); it != pair.second.cend(); ++it) {
        stream << it->first << " " << it->second << std::endl;
      }
    }
    stream << "end_edges" << std::endl;

    for (const auto &pair : _couplingInterfaces) {
      stream << "coupling" << std::endl;
      // Tag of the neighbor and number of entities
      stream << pair.first << " " << pair.second.numberOfEntities() << std::endl;
      for (auto it = pair.second.cbegin(); it != pair.second.cend(); ++it) {
        stream << it->first << " " << it->second << std::endl;
      }
    }
  }


  Subdomain Subdomain::deserialize(std::ifstream &stream, CartesianBoxesMesh& parentMesh)
  {
    std::string line;
    std::getline(stream, line); // Read the first line

    // Parse the tag and number of entities in each domain
    int tag, numVolume, numOverlap, numOverlapBoundary, numPhysicalBoundary, numGammaBoundary;
    std::istringstream iss(line);
    iss >> tag >> numVolume >> numOverlap >> numOverlapBoundary >> numPhysicalBoundary >> numGammaBoundary;

    // Create a new Subdomain object
    Subdomain subdomain(tag, parentMesh);
    subdomain.tag = tag;

    // Read and parse the volume
    std::getline(stream, line); // Read the "volume" line
    if (line != "volume") {
      throw std::runtime_error("Expected 'volume' but got " + line);
    }
    while (std::getline(stream, line) && line != "overlap") {
      std::istringstream iss(line);
      int dim, entity;;
      iss >> dim >> entity;
      subdomain._volume.addEntity(dim, entity);
    }
    if (subdomain._volume.numberOfEntities() != numVolume) {
      throw std::runtime_error("Expected " + std::to_string(numVolume) + " entities in volume but got " + std::to_string(subdomain._volume.numberOfEntities()));
    }

    // Read and parse the overlap
    while (std::getline(stream, line) && line != "physical_boundary") {
      std::istringstream iss(line);
      int dim, entity;
      iss >> dim >> entity;
      subdomain._overlap.addEntity(dim, entity);
    }
    if(subdomain._overlap.numberOfEntities() != numOverlap) {
      throw std::runtime_error("Expected " + std::to_string(numOverlap) + " entities in volume but got " + std::to_string(subdomain._overlap.numberOfEntities()));
    }

    // Read and parse physical boundary
    while (std::getline(stream, line) && line != "overlap_boundary") {
      std::istringstream iss(line);
      int dim, entity;
      iss >> dim >> entity;
      subdomain._physicalBoundary.addEntity(dim, entity);
    }
    if (subdomain._physicalBoundary.numberOfEntities() != numPhysicalBoundary) {
      throw std::runtime_error("Expected " + std::to_string(numPhysicalBoundary) + " entities in physical boundary but got " + std::to_string(subdomain._physicalBoundary.numberOfEntities()));
    }

    // Read and parse overlap boundary
    while (std::getline(stream, line) && line != "gamma_overlap") {
      if (line == "faces" || line == "end_subdomain") {
        break;
      }
      std::istringstream iss(line);
      int dim, entity;
      iss >> dim >> entity;
      subdomain._overlapBoundary.addEntity(dim, entity);
    }
    if (subdomain._overlapBoundary.numberOfEntities() != numOverlapBoundary) {
      throw std::runtime_error("Expected " + std::to_string(numOverlapBoundary) + " entities in overlap boundary but got " + std::to_string(subdomain._overlapBoundary.numberOfEntities()));
    }

    // Read and parse gamma overlap
    while (std::getline(stream, line)) {
      if (line == "faces" || line == "end_subdomain") {
        break;
      }
      std::istringstream iss(line);
      int dim, entity;
      iss >> dim >> entity;
      subdomain._gammaBoundary.addEntity(dim, entity);
    }
    if (subdomain._gammaBoundary.numberOfEntities() != numGammaBoundary) {
      throw std::runtime_error("Expected " + std::to_string(numGammaBoundary) + " entities in overlap boundary but got " + std::to_string(subdomain._gammaBoundary.numberOfEntities()));
    }

    // Read and parse faces
    if (line != "faces") {
      throw std::runtime_error("Expected 'faces' but got " + line);
    }
    std::getline(stream, line);
    while (line != "end_faces") {
      for (unsigned int i = 0; i < 6; ++i) {
        DIR dir = static_cast< DIR >(i);
        std::istringstream iss(line);
        int entity;
        subdomain._faces[dir] = gmshfem::domain::Domain();
        for(unsigned int j = 0; j < 9; ++j) {
          iss >> entity;
          subdomain._faces[dir].addEntity(2, entity);
        }
        std::getline(stream, line);
      }
    }

    std::getline(stream, line); // Read the line past "end_faces"
    if (line != "corners") {
      throw std::runtime_error("Expected 'corners' but got " + line);
    }

    // Read and parse corners
    while(std::getline(stream, line) && line != "end_corners") {
      for(unsigned int i = 0; i < 8; ++i) {
        CornerDirectionId corner = {static_cast<bool>(i & 0b001), static_cast<bool>(i & 0b010), static_cast<bool>(i & 0b100)};
        std::istringstream iss(line);
        int entity;
        iss >> entity;
        subdomain._corners[corner] = gmshfem::domain::Domain();
        subdomain._corners[corner].addEntity(0, entity);
      }
    }
    std::getline(stream, line); // Read the line past "end_faces"
    if (line != "edges") {
      throw std::runtime_error("Expected 'edges' but got " + line);
    }

    // Read and parse edges
    while (std::getline(stream, line) && line != "end_edges") {
      std::istringstream iss(line);
      int dir[3];
      iss >> dir[0] >> dir[1] >> dir[2];
      gmshfem::domain::Domain edge;
      for (int i = 0; i < 3; i++) {
        std::getline(stream, line);
        std::istringstream iss(line);
        int dim, entity;
        iss >> dim >> entity;
        edge.addEntity(dim, entity);
      }
      subdomain._edges[{static_cast<DIR>(dir[0]), static_cast<DIR>(dir[1]), static_cast<DIR>(dir[2])}] = edge;
    }
    if (subdomain._edges.size() != 12) {
      throw std::runtime_error("Expected 12 edges but got " + std::to_string(subdomain._edges.size()));
    }
    std::getline(stream, line); // Read the line past "end_edges"

    do {
      if(line == "end_subdomain") {
        break;
      }
      if(line != "coupling") {
        throw std::runtime_error("Expected 'coupling' but got " + line);
      }
      std::getline(stream, line); // Read the line with the neighbor tag and number of entities
      std::istringstream iss(line);
      int neighborTag, numEntities;
      iss >> neighborTag >> numEntities;
      gmshfem::domain::Domain couplingDomain;
      for(int i = 0; i < numEntities; i++) {
        std::getline(stream, line);
        std::istringstream iss(line);
        int dim, entity;
        iss >> dim >> entity;
        couplingDomain.addEntity(dim, entity);
      }
      subdomain._couplingInterfaces[neighborTag] = couplingDomain;
      std::getline(stream, line);

    } while(line == "coupling");

    return subdomain;

  }

} // namespace example
