#pragma once

#include <gmsh.h>
#include <gmshfem/Domain.h>
#include <gmshfem/ScalarFunction.h>
#include <map>
#include <tuple>
#include <functional>
#include <optional>

namespace example
{

  class AbstractMesh
  {
   public:
    // Global things and information
    virtual gmshfem::domain::Domain getOmegaAll() const = 0;
    virtual gmshfem::domain::Domain getGammaAll() const = 0;
    virtual std::vector< gmshfem::domain::Domain > getAllSources() const = 0;
    virtual unsigned nDom() const = 0;

    // Non-overlapping DDM infos
    virtual gmshfem::domain::Domain getOmega(unsigned idom) const = 0;
    virtual gmshfem::domain::Domain getGamma(unsigned idom) const = 0;
    virtual gmshfem::domain::Domain getGammaSource(unsigned idom) const = 0;
    virtual std::vector< std::pair< int, gmshfem::domain::Domain > > getNonOverlappingInterfaces(unsigned idom) const = 0;
    virtual std::vector< std::vector< unsigned int > > genTopology() const = 0;
    virtual std::optional<std::vector<int>> getOverlappingTopologyOnPartition(unsigned idom) const {return std::nullopt;}

    // Additional info for overlapping DDM
    virtual gmshfem::domain::Domain getOmegaOverlap(unsigned idom) const = 0;
    virtual gmshfem::domain::Domain getOverlapBoundary(unsigned idom) const = 0;
    virtual gmshfem::domain::Domain getGammaOverlap(unsigned idom) const = 0;

    // Useful alias
    using DensityCallback = std::function<double(int, int, double, double, double, double)>;
  };

} // namespace example