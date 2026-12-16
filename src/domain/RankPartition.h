// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_RANKPARTITION
#define H_GMSHDDM_RANKPARTITION

#include "Interface.h"
#include "Subdomain.h"

#include <gmshfem/Domain.h>
#include <vector>

namespace gmshddm
{


  namespace domain
  {


    // Second level of a two-level partition. The current gmsh model must be the mesh part of this MPI rank: part
    // rank + 1 of a partition in one part per rank, written by gmsh::model::mesh::writePartitions(file, {rank + 1})
    // from the same model for every rank, so that the node, edge and face tags are global. The constructor
    // (collective) splits it into the subdomains of the rank (isItMySubdomain), whatever their number, and rebuilds
    // all the interfaces, those with the subdomains of the other ranks included.
    class RankPartition
    {
     private:
      unsigned int _nDom;
      std::vector< unsigned int > _local;
      Interface _interfaces;
      std::vector< std::vector< unsigned int > > _topology;

      // Subdomain of an entity of the split mesh, _nDom if none
      unsigned int _subdomainOf(const int dim, const int tag) const;

     public:
      RankPartition(const unsigned int nDom);

      // The entities of `domain' (e.g. a physical group) dispatched to their subdomain, as with a one-level partition
      Subdomain subdomains(const gmshfem::domain::Domain &domain) const;
      const Interface &interfaces() const;
      // Neighbours of each subdomain, the same on every rank
      const std::vector< std::vector< unsigned int > > &topology() const;
      const std::vector< unsigned int > &localSubdomains() const;
    };


  } // namespace domain


} // namespace gmshddm

#endif // H_GMSHDDM_RANKPARTITION
