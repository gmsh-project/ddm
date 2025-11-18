#ifndef COMPLETEMESH_H
#define COMPLETEMESH_H

#include "AbstractMesh.h"

#include <gmshddm/Interface.h>
#include <gmshddm/Subdomain.h>
#include <variant>
#include <optional>

namespace example
{

  struct Geometry {
    double x0 = 0;
    double y0 = 0;
    double z0 = 0;
    double Lx = 1;
    double Ly = 1;
    double Lz = 1;
    // Partitions
    int nx = 2;
    int ny = 2;
    int nz = 2;

    int domIdx(int i, int j, int k) const;
    int getIndexX(int n) const;
    int getIndexY(int n) const;
    int getIndexZ(int n) const;
    int nDoms() const;

    void serialize(std::ofstream &stream) const;
    static Geometry deserialize(std::ifstream &stream);
  };

  
  class CompleteMesh : public AbstractMesh
  {
   public:
    CompleteMesh(std::string name, unsigned ndom, unsigned order, std::optional<int> rank = std::nullopt, bool fullMesh = false);
    static void generate(std::string name, std::variant<double, AbstractMesh::DensityCallback> lcOrCallback, std::tuple< double, double, double > size, std::vector< std::tuple< double, double, double > > sourcePosition, unsigned ndom, unsigned order, bool fullMesh = false, bool partitionCoarse = false);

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
    virtual gmshfem::domain::Domain getGammaSource(unsigned idom) const override;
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
    gmshddm::domain::Subdomain _omega, _gamma, _gammaSource;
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
