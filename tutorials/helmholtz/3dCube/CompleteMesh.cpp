#include "CompleteMesh.h"

#include <gmsh.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include <array>

namespace example
{
  CompleteMesh::CompleteMesh(std::string name, unsigned ndom, unsigned order, std::optional<int> rank, bool fullMesh) : _omega(ndom), _gamma(ndom), _interfaces(ndom), _nDom(ndom)
  {
    std::string meshName;
    if (!rank.has_value()) {
      rank = gmshddm::mpi::getMPIRank();
    }
    if(fullMesh) {
      meshName = name + "_" + std::to_string(ndom) + "_" + std::to_string(order);
    } else {
      meshName = name + "_" + std::to_string(ndom) + "_" + std::to_string(order) + "_rank" + std::to_string(rank.value());
    }

    gmsh::open(meshName + ".msh");

    // One pass over the entities: looping over the subdomains first costs nDom x nEntities gmsh calls
    auto dispatch = [ndom](const gmshfem::domain::Domain &full, gmshddm::domain::Subdomain &sub) {
      sub = gmshddm::domain::Subdomain(ndom);
      for(unsigned d = 0; d < ndom; ++d)
        sub(d) = gmshfem::domain::Domain();
      for(auto entity : full) {
        std::vector< int > partitions;
        gmsh::model::getPartitions(entity.first, entity.second, partitions);
        if(partitions.size() == 1 && partitions[0] >= 1 && (unsigned)partitions[0] <= ndom)
          sub(partitions[0] - 1).addEntity(entity.first, entity.second);
      }
    };
    dispatch(gmshfem::domain::Domain("omega"), _omega);
    dispatch(gmshfem::domain::Domain("gamma"), _gamma);
    _interfaces = gmshddm::domain::Interface::buildInterface(_topology);

    gmsh::vectorpair sources;
    gmsh::model::getPhysicalGroups(sources, 0);
    for(auto source : sources) {
      std::string name;
      gmsh::model::getPhysicalName(0, source.second, name);
      if(name.find("source_") == 0) {
        _allSources.push_back(gmshfem::domain::Domain(name));
      }
    }

    gmshddm::mpi::barrier();
    if (*rank == 0)
      gmshfem::msg::info << "All ranks are done constructing mesh object of type CompleteMesh." << gmshfem::msg::endl;
  }

  void CompleteMesh::generate(std::string name, double lc, std::tuple< double, double, double > size, std::vector< std::tuple< double, double, double > > sourcePosition, unsigned nDoms, unsigned order, bool fullMesh)
  {
    gmsh::model::add("cube3D");
    std::array< int, 8 > corners;
    double lx = std::get<0>(size);
    double ly = std::get<1>(size);
    double lz = std::get<2>(size);
    gmshfem::msg::info << "Creating cube with size: " << lx << " x " << ly << " x " << lz << gmshfem::msg::endl;
    corners[0] = gmsh::model::geo::addPoint(0, 0, 0, lc);
    corners[1] = gmsh::model::geo::addPoint(lx, 0, 0, lc);
    corners[2] = gmsh::model::geo::addPoint(lx, ly, 0, lc);
    corners[3] = gmsh::model::geo::addPoint(0, ly, 0, lc);
    corners[4] = gmsh::model::geo::addPoint(0, 0, lz, lc);
    corners[5] = gmsh::model::geo::addPoint(lx, 0, lz, lc);
    corners[6] = gmsh::model::geo::addPoint(lx, ly, lz, lc);
    corners[7] = gmsh::model::geo::addPoint(0, ly, lz, lc);

    std::array< int, 12 > edges;
    // Lower
    edges[0] = gmsh::model::geo::addLine(corners[0], corners[1]);
    edges[1] = gmsh::model::geo::addLine(corners[1], corners[2]);
    edges[2] = gmsh::model::geo::addLine(corners[2], corners[3]);
    edges[3] = gmsh::model::geo::addLine(corners[3], corners[0]);
    // Vertical
    edges[4] = gmsh::model::geo::addLine(corners[0], corners[4]);
    edges[5] = gmsh::model::geo::addLine(corners[1], corners[5]);
    edges[6] = gmsh::model::geo::addLine(corners[2], corners[6]);
    edges[7] = gmsh::model::geo::addLine(corners[3], corners[7]);
    // Upper
    edges[8] = gmsh::model::geo::addLine(corners[4], corners[5]);
    edges[9] = gmsh::model::geo::addLine(corners[5], corners[6]);
    edges[10] = gmsh::model::geo::addLine(corners[6], corners[7]);
    edges[11] = gmsh::model::geo::addLine(corners[7], corners[4]);

    std::array< int, 6 > faces;
    faces[0] = gmsh::model::geo::addCurveLoop({edges[0], edges[1], edges[2], edges[3]}); // z = 0
    faces[1] = gmsh::model::geo::addCurveLoop({edges[0], edges[5], -edges[8], -edges[4]}); // y = 0
    faces[2] = gmsh::model::geo::addCurveLoop({edges[1], edges[6], -edges[9], -edges[5]}); // x = Lx
    faces[3] = gmsh::model::geo::addCurveLoop({edges[2], edges[7], -edges[10], -edges[6]}); // y = Ly
    faces[4] = gmsh::model::geo::addCurveLoop({edges[3], edges[4], -edges[11], -edges[7]}); // x = 0
    faces[5] = gmsh::model::geo::addCurveLoop({edges[8], edges[9], edges[10], edges[11]}); // z = Lz

    std::vector< int > surfaces(6);
    for(int f = 0; f < 6; ++f) {
      surfaces[f] = gmsh::model::geo::addPlaneSurface({faces[f]}, f + 1);
    }

    int volume = gmsh::model::geo::addSurfaceLoop({surfaces[0], surfaces[1], surfaces[2], surfaces[3], surfaces[4], surfaces[5]});
    volume = gmsh::model::geo::addVolume({volume}, 1);

    gmsh::model::geo::synchronize();
    gmsh::model::addPhysicalGroup(3, {volume}, 1, "omega");
    gmsh::model::addPhysicalGroup(2, surfaces, 2, "gamma");
    gmsh::model::geo::synchronize();

    std::vector< int > sourcePoints;
    for(const auto &pos : sourcePosition) {
      sourcePoints.push_back(gmsh::model::geo::addPoint(std::get< 0 >(pos), std::get< 1 >(pos), std::get< 2 >(pos), lc));
      gmsh::model::geo::synchronize();
      gmsh::model::mesh::embed(0, {sourcePoints.back()}, 3, volume);
    }
    gmsh::model::geo::synchronize();

    unsigned srcIdx = 0;
    for (int sourcePoint : sourcePoints) {
      gmsh::model::addPhysicalGroup(0, {sourcePoint}, -1, "source_" + std::to_string(srcIdx++));
    }
    gmsh::model::geo::synchronize();

    gmsh::option::setNumber("Mesh.Algorithm3D", 10);
    // save all, as partitioning will create some entities without physical groups
    gmsh::option::setNumber("Mesh.SaveAll", 1);

    gmsh::model::mesh::generate(3);
    gmsh::model::mesh::setOrder(order);
    gmsh::model::mesh::createEdges();
    gmsh::model::mesh::createFaces();
    gmsh::model::mesh::partition(nDoms);

    const std::string base = name + "_" + std::to_string(nDoms) + "_" + std::to_string(order);
    if (fullMesh) {
      gmsh::write(base + ".msh");
    } else {
      // One file per MPI rank, with the partitions (1-indexed) of the subdomains it owns
      const int nRanks = gmshddm::mpi::getMPISize();
      std::vector< std::vector< int > > partitions(nRanks);
      for (unsigned i = 0; i < nDoms; i++){
        partitions[gmshddm::mpi::rankOfSubdomain(i)].push_back(i + 1);
      }
      for (int i = 0; i < nRanks; ++i){
        gmsh::model::mesh::writePartitions(base + "_rank" + std::to_string(i) + ".msh", partitions[i]);
      }
    }

    gmsh::clear();
  }

  gmshfem::domain::Domain CompleteMesh::getOmega(unsigned idom) const
  {
    return _omega(idom);
  }

  gmshfem::domain::Domain CompleteMesh::getGamma(unsigned idom) const
  {
    return _gamma(idom);
  }

  std::vector< std::pair< int, gmshfem::domain::Domain > > CompleteMesh::getNonOverlappingInterfaces(unsigned idom) const
  {
    std::vector< std::pair< int, gmshfem::domain::Domain > > result;
    for (unsigned j: _topology[idom]) {
      result.push_back({j, _interfaces(idom, j)});
    }
    return result;
  }

  std::vector< gmshfem::domain::Domain > CompleteMesh::getAllSources() const
  {
    return _allSources;
  }

  std::vector< std::vector< unsigned int > > CompleteMesh::genTopology() const
  {
    return _topology;
  }

} // namespace example
