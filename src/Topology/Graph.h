#ifndef H_GRAPH
#define H_GRAPH

#include "DDMDomain.h"
#include "DDMInterfaceDomain.h"

#include "Domain.h"

#include <vector>

namespace Topology
{
  template< class T_Scalar >
  class Subdomain;
} // namespace Topology

namespace Topology
{
  
  
  template< class T_Scalar >
  class Graph
  {
   private:
    std::vector< Subdomain< T_Scalar > * > _subdomains;
  
   public:
    Graph();
    ~Graph();
  
    unsigned int numberOfSubdomain() const;
  
    Subdomain< T_Scalar > *addSubdomain(const int dim, const int tag);
    Subdomain< T_Scalar > *addSubdomain(const gmshfem::domain::Domain< T_Scalar > &domain);
  
    Subdomain< T_Scalar > *operator[](unsigned int i) const;
  
    DDMDomain< T_Scalar > domain(const std::string &name) const;
    DDMInterfaceDomain< T_Scalar > interfaceDomain(const std::string &name) const;
  
    void convertPhysicalsToEntities() const;
  };


} // namespace Topology


#endif // H_GRAPH
