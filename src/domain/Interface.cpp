// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Interface.h"

#include "MPIInterface.h"
#include "Options.h"
#include "Subdomain.h"
#include "gmshddmDefines.h"

#include <algorithm>
#include <gmsh.h>
#include <gmshfem/Message.h>
#include <set>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace gmshddm
{


  namespace domain
  {


    Interface::Interface(const unsigned int nDom) :
      _domains(nDom), _emptyDomain()
    {
      // Same as Subdomain(nDom)
      if(nDom != 0 && common::Options::instance()->nDom == 0) common::Options::instance()->nDom = nDom;
    }

    Interface::Interface(const Interface &other) :
      _domains(other._domains), _emptyDomain()
    {
    }

    Interface::Interface(Interface &&other) :
      _domains(std::move(other._domains)), _emptyDomain()
    {
    }

    Interface::~Interface()
    {
    }

    unsigned int Interface::numberOfSubdomains() const
    {
      return _domains.size();
    }

    unsigned int Interface::numberOfNeighbors(unsigned int i) const
    {
      return _domains[i].size();
    }

    const gmshfem::domain::Domain &Interface::operator()(unsigned int i, unsigned int j) const
    {
      auto it = _domains[i].find(j);
      if(it == _domains[i].end()) {
        _emptyDomain.clear();
        return _emptyDomain;
      }
      return _domains[i].at(j);
    }

    gmshfem::domain::Domain &Interface::operator()(unsigned int i, unsigned int j)
    {
      auto it = _domains[i].find(j);
      if(it == _domains[i].end()) {
        _domains[i].insert(std::make_pair(j, gmshfem::domain::Domain()));
        return _domains[i].at(j);
      }
      return _domains[i].at(j);
    }

    const std::unordered_map< unsigned int, gmshfem::domain::Domain > &Interface::operator[](unsigned int i) const
    {
      return _domains[i];
    }

    bool Interface::operator==(const Interface &other) const
    {
      return _domains == other._domains;
    }

    bool Interface::operator!=(const Interface &other) const
    {
      return !((*this) == other);
    }

    Interface &Interface::operator=(const Interface &other)
    {
      _domains = other._domains;
      return *this;
    }

    Interface &Interface::operator=(Interface &&other)
    {
      _domains = std::move(other._domains);
      return *this;
    }

    Interface &Interface::operator|=(const Interface &other)
    {
      for(auto i = 0ULL; i < other._domains.size(); ++i) {
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
          _domains[i][it->first] |= it->second;
        }
      }
      return *this;
    }

    Interface Interface::operator|(const Interface &other) const
    {
      Interface domain(*this);
      domain |= other;

      return domain;
    }

    Interface &Interface::operator&=(const Interface &other)
    {
      for(auto i = 0ULL; i < _domains.size(); ++i) {
        for(auto it = _domains[i].begin(); it != _domains[i].end(); ++it) {
          _domains[i][it->first] &= it->second;
        }
      }
      return *this;
    }

    Interface Interface::operator&(const Interface &other) const
    {
      Interface domain(*this);
      domain &= other;

      return domain;
    }

    Interface Interface::buildInterface(std::vector< std::vector< unsigned int > > &topology)
    {
      topology.clear();

      const int modelDim = gmsh::model::getDimension();
      const int numPart = gmsh::model::getNumberOfPartitions();
      Interface interfaces(numPart);
      topology.resize(numPart);
      std::vector< std::pair< int, int > > entities;
      gmsh::model::getEntities(entities);
      std::set< std::pair< int, int > > pairs;
      std::vector< std::pair< std::pair< int, int >, std::pair< int, int > > > interfaceEntities;
      for(auto i = 0ULL; i < entities.size(); ++i) {
        if(entities[i].first == modelDim - 1) {
          std::vector< int > part;
          gmsh::model::getPartitions(entities[i].first, entities[i].second, part);
          if(part.size() == 2) {
            if(part[0] < 1 || part[0] > numPart) {
              throw gmshfem::common::Exception("Invalid Gmsh partition " + std::to_string(part[0]));
            }
            if(part[1] < 1 || part[1] > numPart) {
              throw gmshfem::common::Exception("Invalid Gmsh partition " + std::to_string(part[1]));
            }
            const std::pair< int, int > p(std::min(part[0], part[1]) - 1, std::max(part[0], part[1]) - 1);
            pairs.insert(p);
            interfaceEntities.push_back({p, entities[i]});
          }
        }
      }

#ifdef HAVE_MPI
      // With Mesh.PartitionSplitLocalBrep, each rank only reads the interfaces touching its own subdomains.
      // Every rank must still create the same interface fields in the same order: field tags come from a global
      // counter and are used as MPI tags and DOF offsets in the exchanges between ranks.
      if(mpi::getMPISize() > 1) {
        std::vector< int > local;
        for(const auto &p : pairs) {
          local.push_back(p.first);
          local.push_back(p.second);
        }
        int localSize = local.size();
        std::vector< int > sizes(mpi::getMPISize()), offsets(mpi::getMPISize(), 0);
        MPI_Allgather(&localSize, 1, MPI_INT, sizes.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for(auto r = 1ULL; r < sizes.size(); ++r) {
          offsets[r] = offsets[r - 1] + sizes[r - 1];
        }
        std::vector< int > all(offsets.back() + sizes.back());
        MPI_Allgatherv(local.data(), localSize, MPI_INT, all.data(), sizes.data(), offsets.data(), MPI_INT, MPI_COMM_WORLD);
        for(auto k = 0ULL; k < all.size(); k += 2) {
          pairs.insert({all[k], all[k + 1]});
        }
      }
#endif

      // Keys inserted in the same (sorted) order on every rank, so that the unordered_map iteration order matches too
      for(const auto &p : pairs) {
        interfaces(p.first, p.second);
        interfaces(p.second, p.first);
        topology[p.first].push_back(p.second);
        topology[p.second].push_back(p.first);
      }
      for(const auto &[p, entity] : interfaceEntities) {
        interfaces(p.first, p.second).addEntity(entity.first, entity.second);
        interfaces(p.second, p.first).addEntity(entity.first, entity.second);
      }

      return interfaces;
    }


  } // namespace domain


} // namespace gmshddm
