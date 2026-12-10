#pragma once

#include <gmshfem/Domain.h>
#include <utility>
#include <vector>

namespace example
{

  class AbstractMesh
  {
   public:
    virtual ~AbstractMesh() = default;

    virtual std::vector< gmshfem::domain::Domain > getAllSources() const = 0;
    virtual unsigned nDom() const = 0;

    // Non-overlapping DDM infos
    virtual gmshfem::domain::Domain getOmega(unsigned idom) const = 0;
    virtual gmshfem::domain::Domain getGamma(unsigned idom) const = 0;
    virtual std::vector< std::pair< int, gmshfem::domain::Domain > > getNonOverlappingInterfaces(unsigned idom) const = 0;
    virtual std::vector< std::vector< unsigned int > > genTopology() const = 0;
  };

} // namespace example
