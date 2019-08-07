#ifndef H_SUBDOMAIN
#define H_SUBDOMAIN

#include "Interface.h"

#include "Domain.h"

#include <unordered_set>
#include <map>

namespace Topology
{


  template< class T_Scalar >
  class Subdomain
  {
   private:
    const unsigned int _tag;
    const Domains::Domain< T_Scalar > _domain;
    std::unordered_set< Interface< T_Scalar > * > _interfaces;
    std::map< std::string, Domains::Domain< T_Scalar > > _otherDomains;
  
   public:
    Subdomain(const int dim, const int tag, const unsigned int subdomainTag);
    Subdomain(const Domains::Domain< T_Scalar > &domain, const unsigned int subdomainTag);
    ~Subdomain();
  
    unsigned int tag() const;
  
    Domains::Domain< T_Scalar > getDomain() const;
    unsigned int numberOfNeighbor() const;
  
    typename std::unordered_set< Interface< T_Scalar > * >::iterator begin();
    typename std::unordered_set< Interface< T_Scalar > * >::iterator end();
    typename std::unordered_set< Interface< T_Scalar > * >::const_iterator begin() const;
    typename std::unordered_set< Interface< T_Scalar > * >::const_iterator end() const;
  
    void addInterface(const int dim, const int tag, const Subdomain< T_Scalar > *const neighbor);
    void addInterface(const Domains::Domain< T_Scalar > &domain, const Subdomain< T_Scalar > *const neighbor);
    void addInterfaceWithPML(const int dim, const int tag, const int tagPml, const Subdomain< T_Scalar > *const neighbor);
    void addInterfaceWithPML(const Domains::Domain< T_Scalar > &domain, const Domains::Domain< T_Scalar > &domainPml, const Subdomain< T_Scalar > *const neighbor);
  
    void addOtherDomain(const std::string &name, const int dim, const int tag);
    void addOtherDomain(const std::string &name, const Domains::Domain< T_Scalar > &domain);
  };


} // namespace Topology

#endif // H_SUBDOMAIN
