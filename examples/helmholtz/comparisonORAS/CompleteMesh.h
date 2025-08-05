#ifndef COMPLETEMESH_H
#define COMPLETEMESH_H

#include "Mesh.h"

#include <gmshddm/Interface.h>
#include <gmshddm/Subdomain.h>
#include <variant>
#include <optional>

namespace example
{
  class CompleteMesh : public AbstractMesh
  {
   public:
    CompleteMesh(std::string name, unsigned ndom, std::optional<int> rank = std::nullopt, bool fullMesh = false);
    static void generate(std::string name, std::variant<double, AbstractMesh::DensityCallback> lcOrCallback, std::vector< std::tuple< double, double, double > > sourcePosition, unsigned ndom, bool partitionCoarse = false);

    // Methods from AbstractMesh
    virtual gmshfem::domain::Domain getOmegaAll() const override;
    virtual gmshfem::domain::Domain getGammaAll() const override;
    virtual std::vector< gmshfem::domain::Domain > getAllSources() const override;
    virtual unsigned nDom() const override
    {
      return _nDom;
    }


    virtual gmshfem::domain::Domain getOmega(unsigned idom) const override;
    virtual gmshfem::domain::Domain getGamma(unsigned idom) const override;
    virtual std::vector< std::pair< int, gmshfem::domain::Domain > > getNonOverlappingInterfaces(unsigned idom) const override;
    virtual std::vector< std::vector< unsigned int > > genTopology() const override;
    virtual std::optional<std::vector<int>> getOverlappingTopologyOnPartition(unsigned idom) const override;

    // Overlapping - TODO
    virtual gmshfem::domain::Domain getOmegaOverlap(unsigned idom) const override {
      return _overlaps[idom];
    }
    virtual gmshfem::domain::Domain getOverlapBoundary(unsigned idom) const override
    {
      return _overlapBnds[idom];
    }

    virtual gmshfem::domain::Domain getGammaOverlap(unsigned idom) const override;

   private:
    gmshddm::domain::Subdomain _omega, _gamma;
    gmshddm::domain::Interface _interfaces;
    std::vector< std::vector< unsigned int > > _topology;
    const unsigned _nDom;
    std::vector<gmshfem::domain::Domain> _allSources;
    std::vector<gmshfem::domain::Domain> _overlaps;
    std::vector<gmshfem::domain::Domain> _overlapBnds;
    std::vector<gmshfem::domain::Domain> _gammaOvlp;

    void dumpEdges() const;
  };


} // namespace example
#endif // COMPLETEMESH_H
