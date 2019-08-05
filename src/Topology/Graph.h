#ifndef H_GRAPH
#define H_GRAPH

#include "Domain.h"

#include <unordered_set>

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
    std::unordered_set< Subdomain< T_Scalar > * > _subdomains;
  
   public:
    Graph();
    ~Graph();
  
    unsigned int numberOfSubdomain() const;
  
    Subdomain< T_Scalar > *addSubdomain(const int dim, const int tag);
    Subdomain< T_Scalar > *addSubdomain(const Domains::Domain< T_Scalar > &domain);
  };


} // namespace Topology


#endif // H_GRAPH
