// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "RankPartition.h"

#include "MPIInterface.h"
#include "gmshddmDefines.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <gmsh.h>
#include <gmshfem/Exception.h>
#include <gmshfem/Message.h>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace gmshddm
{


  namespace domain
  {


    namespace
    {
      // Sorted corner nodes of a face (3D) or an edge (2D), 0 for the unused ones
      using Key = std::array< std::size_t, 4 >;

      struct KeyHash {
        std::size_t operator()(const Key &k) const
        {
          std::size_t h = 0xcbf29ce484222325ULL;
          for(std::size_t v : k)
            h = (h ^ v) * 0x100000001b3ULL;
          return h;
        }
      };

      Key makeKey(const std::size_t *nodes, const std::vector< int > &corners)
      {
        Key k{0, 0, 0, 0};
        const std::size_t n = std::min(corners.size(), k.size());
        for(std::size_t i = 0; i < n; ++i)
          k[i] = nodes[corners[i]];
        std::sort(k.begin(), k.begin() + n);
        return k;
      }

      struct ElementInfo {
        int dim, numNodes, numCorners;
      };

      ElementInfo elementInfo(const int type)
      {
        static std::map< int, ElementInfo > cache;
        auto it = cache.find(type);
        if(it != cache.end())
          return it->second;
        std::string name;
        int dim, order, numNodes, numCorners;
        std::vector< double > coord;
        gmsh::model::mesh::getElementProperties(type, name, dim, order, numNodes, coord, numCorners);
        return cache[type] = {dim, numNodes, numCorners};
      }

      std::vector< int > firstNodes(const int n)
      {
        std::vector< int > c(n);
        std::iota(c.begin(), c.end(), 0);
        return c;
      }

      // Corners of the faces (3D) or edges (2D) of an element, in the gmsh node ordering
      const std::vector< std::vector< int > > &sidesOf(const ElementInfo &e)
      {
        static const std::vector< std::vector< int > > triangle{{0, 1}, {1, 2}, {2, 0}};
        static const std::vector< std::vector< int > > quadrangle{{0, 1}, {1, 2}, {2, 3}, {3, 0}};
        static const std::vector< std::vector< int > > tetrahedron{{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}};
        static const std::vector< std::vector< int > > hexahedron{{0, 3, 2, 1}, {0, 1, 5, 4}, {0, 4, 7, 3}, {1, 2, 6, 5}, {2, 3, 7, 6}, {4, 5, 6, 7}};
        static const std::vector< std::vector< int > > prism{{0, 2, 1}, {3, 4, 5}, {0, 1, 4, 3}, {0, 3, 5, 2}, {1, 2, 5, 4}};
        static const std::vector< std::vector< int > > pyramid{{0, 3, 2, 1}, {0, 1, 4}, {3, 0, 4}, {1, 2, 4}, {2, 3, 4}};
        if(e.dim == 2 && e.numCorners == 3) return triangle;
        if(e.dim == 2 && e.numCorners == 4) return quadrangle;
        if(e.dim == 3 && e.numCorners == 4) return tetrahedron;
        if(e.dim == 3 && e.numCorners == 8) return hexahedron;
        if(e.dim == 3 && e.numCorners == 6) return prism;
        if(e.dim == 3 && e.numCorners == 5) return pyramid;
        throw gmshfem::common::Exception("RankPartition: unsupported element of dimension " + std::to_string(e.dim) + " with " + std::to_string(e.numCorners) + " corners");
      }

      // Elements of one dimension below the mesh, element by element
      struct Sides {
        std::vector< int > types;
        std::vector< std::size_t > tags, start, nodes;
        std::vector< Key > keys;

        void add(const int type, const std::vector< std::size_t > &elementTags, const std::vector< std::size_t > &nodeTags)
        {
          const ElementInfo e = elementInfo(type);
          const std::vector< int > corners = firstNodes(e.numCorners); // corners first, whatever the order
          for(std::size_t i = 0; i < elementTags.size(); ++i) {
            types.push_back(type);
            tags.push_back(elementTags[i]);
            start.push_back(nodes.size());
            nodes.insert(nodes.end(), nodeTags.begin() + i * e.numNodes, nodeTags.begin() + (i + 1) * e.numNodes);
            keys.push_back(makeKey(&nodeTags[i * e.numNodes], corners));
          }
        }

        void addTo(const int tag) const
        {
          std::map< int, std::pair< std::vector< std::size_t >, std::vector< std::size_t > > > byType;
          for(std::size_t i = 0; i < tags.size(); ++i) {
            auto &[t, n] = byType[types[i]];
            t.push_back(tags[i]);
            n.insert(n.end(), nodes.begin() + start[i], nodes.begin() + start[i] + elementInfo(types[i]).numNodes);
          }
          for(const auto &[type, tn] : byType)
            gmsh::model::mesh::addElementsByType(tag, type, tn.first, tn.second);
        }

        void copyElement(const Sides &from, const std::size_t i)
        {
          types.push_back(from.types[i]);
          tags.push_back(from.tags[i]);
          start.push_back(nodes.size());
          nodes.insert(nodes.end(), from.nodes.begin() + from.start[i], from.nodes.begin() + from.start[i] + elementInfo(from.types[i]).numNodes);
        }
      };
    } // namespace

    RankPartition::RankPartition(const unsigned int nDom) :
      _nDom(nDom), _interfaces(nDom)
    {
      const auto now = [] { return std::chrono::steady_clock::now(); };
      const auto t0 = now();
      const int rank = mpi::getMPIRank();
      const int nRanks = mpi::getMPISize();
      for(unsigned int i = 0; i < nDom; ++i) {
        if(mpi::isItMySubdomain(i, nDom))
          _local.push_back(i);
      }
      if(_local.empty())
        throw gmshfem::common::Exception("RankPartition: no subdomain on rank " + std::to_string(rank) + ", more ranks than subdomains");
      const int dim = gmsh::model::getDimension();

      // partition() and unpartition() delete the elements shared with the other ranks (their parent is the volume)
      std::map< int, Sides > shared; // other rank -> elements
      gmsh::vectorpair entities;
      gmsh::model::getEntities(entities, dim - 1);
      for(const auto &[d, t] : entities) {
        std::vector< int > parts;
        gmsh::model::getPartitions(d, t, parts);
        if(parts.size() != 2 || (parts[0] != rank + 1 && parts[1] != rank + 1))
          continue;
        std::vector< int > types;
        std::vector< std::vector< std::size_t > > elementTags, nodeTags;
        gmsh::model::mesh::getElements(types, elementTags, nodeTags, d, t);
        for(std::size_t i = 0; i < types.size(); ++i)
          shared[(parts[0] == rank + 1 ? parts[1] : parts[0]) - 1].add(types[i], elementTags[i], nodeTags[i]);
      }
      // They also delete the physical groups of points (e.g. point sources): keep them by unpartitioned point
      std::vector< std::pair< std::string, std::set< int > > > pointGroups;
      gmsh::vectorpair groups;
      gmsh::model::getPhysicalGroups(groups, 0);
      for(const auto &[d, t] : groups) {
        std::string name;
        gmsh::model::getPhysicalName(d, t, name);
        std::vector< int > points;
        gmsh::model::getEntitiesForPhysicalGroup(d, t, points);
        std::set< int > original;
        for(int p : points) {
          int parentDim, parentTag;
          gmsh::model::getParent(0, p, parentDim, parentTag);
          original.insert(parentDim == 0 ? parentTag : p);
        }
        pointGroups.push_back({name, original});
      }

      const auto t1 = now();
      if(_local.size() > 1)
        gmsh::model::mesh::partition(_local.size());
      else
        gmsh::model::mesh::unpartition();
      const auto t2 = now();

      std::map< int, std::vector< int > > children;
      gmsh::model::getEntities(entities, 0);
      for(const auto &[d, t] : entities) {
        int parentDim, parentTag;
        gmsh::model::getParent(d, t, parentDim, parentTag);
        if(parentDim == 0)
          children[parentTag].push_back(t);
      }
      gmsh::model::getPhysicalGroups(groups, 0);
      std::set< std::string > kept;
      for(const auto &[d, t] : groups) {
        std::string name;
        gmsh::model::getPhysicalName(d, t, name);
        kept.insert(name);
      }
      for(const auto &[name, original] : pointGroups) {
        if(kept.count(name))
          continue;
        std::vector< int > points;
        for(int p : original) {
          auto it = children.find(p);
          if(it == children.end())
            points.push_back(p); // not split, or not on this rank (then empty, as in a one-level file)
          else
            points.insert(points.end(), it->second.begin(), it->second.end());
        }
        gmsh::model::addPhysicalGroup(0, points, -1, name);
      }

      // Subdomain of each shared element: the one of the element behind it
      std::unordered_map< Key, unsigned int, KeyHash > behind;
      for(const auto &[s, sides] : shared)
        for(const Key &k : sides.keys)
          behind.emplace(k, nDom);
      if(!behind.empty()) {
        gmsh::model::getEntities(entities, dim);
        for(const auto &[d, t] : entities) {
          const unsigned int sub = _subdomainOf(d, t);
          if(sub == nDom)
            continue;
          std::vector< int > types;
          std::vector< std::vector< std::size_t > > elementTags, nodeTags;
          gmsh::model::mesh::getElements(types, elementTags, nodeTags, d, t);
          for(std::size_t i = 0; i < types.size(); ++i) {
            const ElementInfo e = elementInfo(types[i]);
            const auto &sides = sidesOf(e);
            for(std::size_t el = 0; el < elementTags[i].size(); ++el) {
              for(const auto &corners : sides) {
                auto it = behind.find(makeKey(&nodeTags[i][el * e.numNodes], corners));
                if(it != behind.end())
                  it->second = sub;
              }
            }
          }
        }
      }

      // Both ranks hold the same shared elements: sorted by key, they line up, so swapping the subdomains is enough
      std::map< int, std::vector< std::size_t > > order;
      std::map< int, std::vector< int > > mine, theirs;
#ifdef HAVE_MPI
      std::vector< MPI_Request > requests;
#endif
      for(const auto &[s, sides] : shared) {
        auto &o = order[s];
        o.resize(sides.tags.size());
        std::iota(o.begin(), o.end(), 0);
        std::sort(o.begin(), o.end(), [&](std::size_t a, std::size_t b) { return sides.keys[a] < sides.keys[b]; });
        auto &m = mine[s];
        for(std::size_t i : o) {
          const unsigned int sub = behind.at(sides.keys[i]);
          if(sub == nDom)
            throw gmshfem::common::Exception("RankPartition: element " + std::to_string(sides.tags[i]) + " shared with rank " + std::to_string(s) + " has no element behind it");
          m.push_back(sub);
        }
        theirs[s].resize(m.size());
#ifdef HAVE_MPI
        requests.resize(requests.size() + 2);
        MPI_Isend(m.data(), m.size(), MPI_INT, s, 0, MPI_COMM_WORLD, &requests[requests.size() - 2]);
        MPI_Irecv(theirs[s].data(), m.size(), MPI_INT, s, 0, MPI_COMM_WORLD, &requests[requests.size() - 1]);
#endif
      }
#ifdef HAVE_MPI
      std::vector< MPI_Status > statuses(requests.size());
      MPI_Waitall(requests.size(), requests.data(), statuses.data());
      for(std::size_t r = 1; r < statuses.size(); r += 2) {
        int count;
        MPI_Get_count(&statuses[r], MPI_INT, &count);
        if(count != (int)mine[statuses[r].MPI_SOURCE].size())
          throw gmshfem::common::Exception("RankPartition: ranks " + std::to_string(rank) + " and " + std::to_string(statuses[r].MPI_SOURCE) + " do not share the same elements: files from different meshes?");
      }
#endif

      // One entity per pair (subdomain of this rank, subdomain of the other rank), with the original element tags
      std::set< std::pair< unsigned int, unsigned int > > pairs;
      std::vector< std::pair< std::pair< unsigned int, unsigned int >, int > > interfaceEntities;
      for(const auto &[s, sides] : shared) {
        std::map< std::pair< unsigned int, unsigned int >, Sides > pieces;
        for(std::size_t k = 0; k < order[s].size(); ++k)
          pieces[{mine[s][k], theirs[s][k]}].copyElement(sides, order[s][k]);
        for(const auto &[ij, piece] : pieces) {
          const int tag = gmsh::model::addDiscreteEntity(dim - 1);
          piece.addTo(tag);
          interfaceEntities.push_back({ij, tag});
          pairs.insert({std::min(ij.first, ij.second), std::max(ij.first, ij.second)});
        }
      }
      // Interfaces between the subdomains of this rank: made by partition()
      gmsh::model::getEntities(entities, dim - 1);
      for(const auto &[d, t] : entities) {
        std::vector< int > parts;
        gmsh::model::getPartitions(d, t, parts);
        if(_local.size() < 2 || parts.size() != 2)
          continue;
        if(parts[0] < 1 || parts[1] < 1 || parts[0] > (int)_local.size() || parts[1] > (int)_local.size())
          throw gmshfem::common::Exception("RankPartition: invalid partitions of entity (" + std::to_string(d) + ", " + std::to_string(t) + ")");
        const unsigned int i = _local[parts[0] - 1], j = _local[parts[1] - 1];
        interfaceEntities.push_back({{i, j}, t});
        interfaceEntities.push_back({{j, i}, t});
        pairs.insert({std::min(i, j), std::max(i, j)});
      }

#ifdef HAVE_MPI
      // Every rank must create the same interface fields in the same order (see Interface::buildInterface)
      if(nRanks > 1) {
        std::vector< int > local;
        for(const auto &p : pairs) {
          local.push_back(p.first);
          local.push_back(p.second);
        }
        int localSize = local.size();
        std::vector< int > sizes(nRanks), offsets(nRanks, 0);
        MPI_Allgather(&localSize, 1, MPI_INT, sizes.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for(int r = 1; r < nRanks; ++r)
          offsets[r] = offsets[r - 1] + sizes[r - 1];
        std::vector< int > all(offsets.back() + sizes.back());
        MPI_Allgatherv(local.data(), localSize, MPI_INT, all.data(), sizes.data(), offsets.data(), MPI_INT, MPI_COMM_WORLD);
        for(std::size_t k = 0; k < all.size(); k += 2)
          pairs.insert({all[k], all[k + 1]});
      }
#endif

      _topology.assign(nDom, {});
      for(const auto &p : pairs) {
        _interfaces(p.first, p.second);
        _interfaces(p.second, p.first);
        _topology[p.first].push_back(p.second);
        _topology[p.second].push_back(p.first);
      }
      for(const auto &[ij, tag] : interfaceEntities)
        _interfaces(ij.first, ij.second).addEntity(dim - 1, tag);

      double times[3] = {std::chrono::duration< double >(t1 - t0).count(), std::chrono::duration< double >(t2 - t1).count(),
                         std::chrono::duration< double >(now() - t2).count()};
#ifdef HAVE_MPI
      MPI_Allreduce(MPI_IN_PLACE, times, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
      if(rank == 0)
        gmshfem::msg::info << "Rank partition: " << _local.size() << " subdomains on rank 0, max over the ranks: setup " << times[0]
                           << " s, partition " << times[1] << " s, interfaces " << times[2] << " s" << gmshfem::msg::endl;
    }

    unsigned int RankPartition::_subdomainOf(const int dim, const int tag) const
    {
      std::vector< int > parts;
      gmsh::model::getPartitions(dim, tag, parts);
      if(_local.size() == 1)
        return parts.empty() ? _local[0] : _nDom;
      if(parts.size() == 1 && parts[0] >= 1 && parts[0] <= (int)_local.size())
        return _local[parts[0] - 1];
      return _nDom;
    }

    Subdomain RankPartition::subdomains(const gmshfem::domain::Domain &domain) const
    {
      Subdomain sub(_nDom);
      for(unsigned int d = 0; d < _nDom; ++d)
        sub(d) = gmshfem::domain::Domain();
      for(const auto &entity : domain) {
        const unsigned int s = _subdomainOf(entity.first, entity.second);
        if(s < _nDom)
          sub(s).addEntity(entity.first, entity.second);
      }
      return sub;
    }

    const Interface &RankPartition::interfaces() const
    {
      return _interfaces;
    }

    const std::vector< std::vector< unsigned int > > &RankPartition::topology() const
    {
      return _topology;
    }

    const std::vector< unsigned int > &RankPartition::localSubdomains() const
    {
      return _local;
    }


  } // namespace domain


} // namespace gmshddm
