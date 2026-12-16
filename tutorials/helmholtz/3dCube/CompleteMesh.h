#ifndef COMPLETEMESH_H
#define COMPLETEMESH_H

#include "AbstractMesh.h"

#include <gmshddm/Interface.h>
#include <gmshddm/Subdomain.h>
#include <optional>
#include <string>
#include <tuple>

namespace example
{
  // Box mesh partitioned by METIS: one subdomain per partition.
  // twoLevel: the file of each rank holds one METIS part per rank, which the rank splits itself into its subdomains
  class CompleteMesh : public AbstractMesh
  {
   public:
    CompleteMesh(std::string name, unsigned ndom, unsigned order, std::optional<int> rank = std::nullopt, bool fullMesh = false, bool twoLevel = false);
    static void generate(std::string name, double lc, std::tuple< double, double, double > size, std::vector< std::tuple< double, double, double > > sourcePosition, unsigned ndom, unsigned order, bool fullMesh = false, bool twoLevel = false);

    virtual std::vector< gmshfem::domain::Domain > getAllSources() const override;
    virtual unsigned nDom() const override
    {
      return _nDom;
    }

    virtual gmshfem::domain::Domain getOmega(unsigned idom) const override;
    virtual gmshfem::domain::Domain getGamma(unsigned idom) const override;
    virtual std::vector< std::pair< int, gmshfem::domain::Domain > > getNonOverlappingInterfaces(unsigned idom) const override;
    virtual std::vector< std::vector< unsigned int > > genTopology() const override;

   private:
    gmshddm::domain::Subdomain _omega, _gamma;
    gmshddm::domain::Interface _interfaces;
    std::vector< std::vector< unsigned int > > _topology;
    const unsigned _nDom;
    std::vector<gmshfem::domain::Domain> _allSources;
  };


} // namespace example
#endif // COMPLETEMESH_H
