#ifndef H_SUBDOMAIN
#define H_SUBDOMAIN

#include "Interface.h"

#include "Domain.h"

#include <unordered_set>

namespace Topology
{


  template< class T_Scalar >
  class Subdomain
  {
   private:
    const unsigned int _tag;
    const Domains::Domain< T_Scalar > _domain;
    std::unordered_set< Interface< T_Scalar > * > _interfaces;
  
   public:
    Subdomain(const int dim, const int tag);
    Subdomain(const Domains::Domain< T_Scalar > &domain);
    ~Subdomain();
  
    void addInterface(const int dim, const int tag, const Subdomain< T_Scalar > *const neighbor);
    void addInterface(const Domains::Domain< T_Scalar > &domain, const Subdomain< T_Scalar > *const neighbor);
    void addInterfaceWithPML(const int dim, const int tag, const int tagPml, const Subdomain< T_Scalar > *const neighbor);
    void addInterfaceWithPML(const Domains::Domain< T_Scalar > &domain, const Domains::Domain< T_Scalar > &domainPml, const Subdomain< T_Scalar > *const neighbor);
  };


} // namespace Topology

#endif // H_SUBDOMAIN
