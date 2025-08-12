#include "CompleteMesh.h"
#include <gmshfem/CSVio.h>
#include <gmshddm/MPIInterface.h>
#include <gmshfem/Message.h>
#include <gmshfem/Post.h>
#include <gmshddm/Subdomain.h>
#include <gmshddm/Interface.h>

namespace example
{


  example::CompleteMesh::CompleteMesh(std::string name, unsigned ndom, std::optional<int> rank, bool fullMesh) : _omega(ndom), _gamma(ndom), _interfaces(ndom), _nDom(ndom)
  {
    if (!rank.has_value()) {
      rank = gmshddm::mpi::getMPIRank();
    }
    if(fullMesh) {
      throw gmshfem::common::Exception("Full mesh not supported currently");
      //gmsh::merge(name + ".msh");
    } else {
      std::string meshName = name + "_" + std::to_string(ndom) + "_" + std::to_string(rank.value());
      gmsh::open(meshName + ".msh");
    }

    _omega = gmshddm::domain::Subdomain(ndom);
    gmshfem::domain::Domain omegaFull = gmshfem::domain::Domain("omega");
    for(unsigned d = 0; d < ndom; ++d) {
      _omega(d) = gmshfem::domain::Domain();
      for (auto entity: omegaFull)
        {
          std::vector<int> partitions;
          gmsh::model::getPartitions(entity.first, entity.second, partitions);
          if (partitions.size() == 1 && partitions[0] == d + 1)
            _omega(d).addEntity(entity.first, entity.second);
        }
    }
    _gamma = gmshddm::domain::Subdomain(ndom);
    gmshfem::domain::Domain gammaFull = gmshfem::domain::Domain("gamma");
    for(unsigned d = 0; d < ndom; ++d) {
      _gamma(d) = gmshfem::domain::Domain();
      for (auto entity: gammaFull)
        {
          std::vector<int> partitions;
          gmsh::model::getPartitions(entity.first, entity.second, partitions);
          if (partitions.size() == 1 && partitions[0] == d + 1)
            _gamma(d).addEntity(entity.first, entity.second);
        }
    }
    _interfaces = gmshddm::domain::Interface::buildInterface(_topology);

    // Use all sources
    gmsh::vectorpair sources;
    gmsh::model::getPhysicalGroups(sources, 0);
    for(auto source : sources) {
      std::string name;
      gmsh::model::getPhysicalName(0, source.second, name);
      if(name.find("source_") == 0) {
        _allSources.push_back(gmshfem::domain::Domain(name));
      }
    }

    // Find overlaps

    // _overlaps.resize(ndom);
    // _overlapBnds.resize(ndom);
    // _gammaOvlp.resize(ndom);
    // for(unsigned r = 0; r < ndom; ++r) {
    //   std::vector< int > buffer, otherBuffer;
    //   gmsh::model::mesh::findOverlapEntities(3, 1, r + 1 , buffer);
    //   for(int tag : buffer) {
    //     _overlaps[r].addEntity(3, tag);
    //   }
    //   gmsh::model::mesh::findOverlapBoundariesEntities(3, 1, r + 1, buffer, otherBuffer);
    //   for(int tag : buffer) {
    //     _overlapBnds[r].addEntity(2, tag);
    //   }
    //   for (int tag : otherBuffer) {
    //     _gammaOvlp[r].addEntity(2, tag);
    //   }
    //   if(r == *rank) {
    //     gmshfem::msg::debug << "Overlap " << r << " has " << _overlaps[r].numberOfEntities() << " entities and " << _overlapBnds[r].numberOfEntities() << " boundaries" << gmshfem::msg::endl;
    //   }
    // }
    // Recover sources
    /*gmsh::vectorpair sources, omegaEntities;
    gmsh::model::getPhysicalGroups(sources, 0);
    std::vector< std::string > myNames;
    for(auto source : sources) {
      std::string name;
      gmsh::model::getPhysicalName(0, source.second, name);
      if(name.find("source_") == 0) {
        gmshfem::msg::print << "Entity with name " << name << " and tag " << source.second << gmshfem::msg::endl;
        std::vector< int > tags, partitions;
        gmsh::model::getEntitiesForPhysicalGroup(source.first, source.second, tags);
        for(auto tag : tags) {
          gmsh::model::getPartitions(0, tag, partitions);
          gmshfem::msg::print << "Entity with tag " << tag << " and partitions " << partitions.size() << gmshfem::msg::endl;
          for(auto part : partitions) {
            gmshfem::msg::print << " - " << part << gmshfem::msg::endl;
            if(part == rank + 1)
              myNames.push_back(name);
              _srcInThisDomain.push_back(gmshfem::domain::Domain(name));
          }
        }
      }
    }
    gmshfem::msg::print << "Sources in this rank : " << _srcInThisDomain.size() << gmshfem::msg::endl;
    for(auto name : myNames) {
      gmshfem::msg::print << " - " << name << gmshfem::msg::endl;
    }*/
    /*if (omegaEntities.size() != 1 + ndom)
      throw gmshfem::common::Exception("Invalid number of entities for omega: " + std::to_string(omegaEntities.size()));
    for (auto src: sources) {
      std::vector< int > entities;
      gmsh::model::getEntitiesForPhysicalGroup(src.first, src.second, entities);
      for (auto entity: entities) {
        int parentDim, parentTag;
        gmsh::model::getParent(0, entity, parentDim, parentTag);
        gmshfem::msg::print << "Source " << src.second << " in entity " << entity << " with parent tag " << parentTag << gmshfem::msg::endl;
      }
    }*/
    gmshddm::mpi::barrier();
    if (*rank == 0)
      gmshfem::msg::info << "All ranks are done constructing mesh object of type CompleteMesh." << gmshfem::msg::endl;
  }

  void CompleteMesh::generate(std::string name, std::variant<double, AbstractMesh::DensityCallback> lcOrCallback, std::tuple< double, double, double > size, std::vector< std::tuple< double, double, double > > sourcePosition, unsigned nDoms, bool partitionCoarse)
  {

    double lc;
    AbstractMesh::DensityCallback lcCallback;
    bool useCallback = false;
    if(lcOrCallback.index() == 0) {
      lc = std::get< double >(lcOrCallback);
      if (partitionCoarse)
        lc = lc * 2;
    }
    else {
      useCallback = true;
      lcCallback = std::get< AbstractMesh::DensityCallback >(lcOrCallback);
      if (partitionCoarse)
        lcCallback = [lcCallback](double x, double y, double z, int dim, int tag, int entity) {
          return lcCallback(x, y, z, dim, tag, entity) * 2;
        };
      lc = lcCallback(0, 0, 0.0, 0, 0, 0);
      gmshfem::msg::info << "Default lc is set to " << lc << gmshfem::msg::endl;
    }

    gmsh::model::add("cube3D");
    std::array< int, 8 > corners;
    double lx = std::get<0>(size);
    double ly = std::get<1>(size);
    double lz = std::get<2>(size);
    std::cout << "Creating cube with size: " << lx << " x " << ly << " x " << lz << std::endl;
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
    // Vertical edges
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
    // Build the faces
    faces[0] = gmsh::model::geo::addCurveLoop({edges[0], edges[1], edges[2], edges[3]}); // Bottom
    faces[1] = gmsh::model::geo::addCurveLoop({edges[0], edges[5], -edges[8], -edges[4]}); // x = 0
    faces[2] = gmsh::model::geo::addCurveLoop({edges[1], edges[6], -edges[9], -edges[5]}); // y = 0
    faces[3] = gmsh::model::geo::addCurveLoop({edges[2], edges[7], -edges[10], -edges[6]}); // x = Lx
    faces[4] = gmsh::model::geo::addCurveLoop({edges[3], edges[4], -edges[11], -edges[7]}); // y = Ly
    faces[5] = gmsh::model::geo::addCurveLoop({edges[8], edges[9], edges[10], edges[11]});

    std::vector< int> surfaces(6);
    // Define the surface
    for(int f = 0; f < 6; ++f) {
      surfaces[f] = gmsh::model::geo::addPlaneSurface({faces[f]}, f+1);
    }

    int volume;
    // Define the volume
    volume = gmsh::model::geo::addSurfaceLoop({surfaces[0], surfaces[1], surfaces[2], surfaces[3], surfaces[4], surfaces[5]});
    volume = gmsh::model::geo::addVolume({volume}, 1);

    gmsh::model::geo::synchronize();
    gmsh::model::addPhysicalGroup(3, {volume}, 1, "omega");
    gmsh::model::addPhysicalGroup(2, surfaces, 2, "gamma");
    gmsh::model::geo::synchronize();


    // Add sources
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

    if(useCallback)
      gmsh::model::mesh::setSizeCallback(lcCallback);
    gmsh::model::geo::synchronize();

    gmsh::option::setNumber("Mesh.Algorithm3D", 10);
    // save all, as partitioning will create some entities without physical groups
    gmsh::option::setNumber("Mesh.SaveAll", 1);
    //gmsh::option::setNumber("Mesh.SaveFullBrep", 0);
    gmsh::option::setNumber("Mesh.PartitionSplitMeshFiles", 1);

    //gmsh::model::mesh::setOrder(3);
    //gmsh::option::setNumber("Mesh.SecondOrderLinear", 1);
    gmsh::model::mesh::generate(3);

    // If partitionCoarse, we create edges after partitioning + refining
    if(!partitionCoarse) {
      gmsh::model::mesh::createEdges();
      gmsh::model::mesh::createFaces();
    }

    gmsh::model::mesh::partition(nDoms);
    if(partitionCoarse) {
      gmsh::model::mesh::refine();

      gmsh::model::mesh::createEdges();
      gmsh::model::mesh::createFaces();
    }
    //gmsh::model::mesh::generateOverlapForEntity(3, volume);
    gmsh::option::setNumber("Mesh.PartitionSplitMeshFiles", 0);
    gmsh::write(name + "_" + std::to_string(nDoms) + "_" + std::to_string(gmshddm::mpi::getMPIRank()) + ".msh");
    gmsh::clear();
  }

  gmshfem::domain::Domain CompleteMesh::getOmegaAll() const
  {
    return gmshfem::domain::Domain("omega");
  }

  gmshfem::domain::Domain CompleteMesh::getGammaAll() const
  {
    return gmshfem::domain::Domain("gamma");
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
    gmshfem::msg::debug << "getNonOverlappingInterfaces returns " << result.size() << " interfaces" << gmshfem::msg::endl;
    return result;
  }

  std::vector< gmshfem::domain::Domain > CompleteMesh::getAllSources() const
  {
    return _allSources;
  }

  std::vector< std::vector< unsigned int > > CompleteMesh::genTopology() const
  {
    gmshfem::msg::info << "Getting topology on rank " << gmshddm::mpi::getMPIRank() << " with size " << _topology.size() << gmshfem::msg::endl;
    return _topology;
  }

  std::optional< std::vector< int > > CompleteMesh::getOverlappingTopologyOnPartition(unsigned idom) const
  {
    int part = idom + 1; // Partitions are 1-indexed
    std::set<int> parts;
    gmsh::vectorpair dimTags;
    gmsh::model::getEntities(dimTags, 3);
    for (auto [dim, tag] : dimTags) {
      std::vector<int> partitionsOfThis;
      gmsh::model::getPartitions(dim, tag, partitionsOfThis);
      for (int part: partitionsOfThis)
        parts.insert(part);
    }

    // Remove myself:
    parts.erase(part);
    std::vector< int > result;
    for (int part: parts)
      result.push_back(part - 1); // Convert to 0-indexed
    return result;
  }

  gmshfem::domain::Domain CompleteMesh::getGammaOverlap(unsigned idom) const
  {
    return _gammaOvlp.at(idom);
  }

  void CompleteMesh::dumpEdges() const
  {

    for (bool completed: {true, false})
    {
      if (!completed)
        gmsh::model::mesh::createEdges();
      std::vector< size_t > tags, nodes;
      auto rank = gmshddm::mpi::getMPIRank();
      auto ndom = gmshddm::mpi::getMPISize();
      gmsh::model::mesh::getAllEdges(tags, nodes);
      std::string name = "edges_mesh_";
      if (!completed)
        name += "completed_";
      gmshfem::common::CSVio out(name + std::to_string(ndom) + "_" + std::to_string(rank + 1));
      if(2 * tags.size() != nodes.size()) {
        throw gmshfem::common::Exception("Invalid number of tags and nodes: " + std::to_string(tags.size()) + " and " + std::to_string(nodes.size()));
      }
      for(size_t k = 0; k < tags.size(); ++k) {
        out << tags[k] << nodes[2 * k] << nodes[2 * k + 1] << gmshfem::csv::endl;
      }
    }
    
  }


} // namespace example
