#include "Subdomain.h"

#include "InterfacePML.h"

namespace Topology
{


  template< class T_Scalar >
  Subdomain< T_Scalar >::Subdomain(const int dim, const int tag, const unsigned int subdomainTag) :
    _tag(subdomainTag), _domain(dim, tag), _interfaces(), _otherDomains()
  {

  }

  template< class T_Scalar >
  Subdomain< T_Scalar >::Subdomain(const Domains::Domain< T_Scalar > &domain, const unsigned int subdomainTag) :
    _tag(subdomainTag), _domain(domain), _interfaces(), _otherDomains()
  {

  }

  template< class T_Scalar >
  Subdomain< T_Scalar >::~Subdomain()
  {
    for(auto it = _interfaces.begin(); it != _interfaces.end(); ++it) {
      delete *it;
    }
  }
  
  template< class T_Scalar >
  unsigned int Subdomain< T_Scalar >::tag() const
  {
    return _tag;
  }
  
  template< class T_Scalar >
  Domains::Domain< T_Scalar > Subdomain< T_Scalar >::getDomain() const
  {
    return _domain;
  }
  
  template< class T_Scalar >
  unsigned int Subdomain< T_Scalar >::numberOfNeighbor() const
  {
    return _interfaces.size();
  }
  
  template< class T_Scalar >
  typename std::unordered_set< Interface< T_Scalar > * >::iterator Subdomain< T_Scalar >::begin()
  {
    return _interfaces.begin();
  }
  
  template< class T_Scalar >
  typename std::unordered_set< Interface< T_Scalar > * >::iterator Subdomain< T_Scalar >::end()
  {
    return _interfaces.end();
  }
  
  template< class T_Scalar >
  typename std::unordered_set< Interface< T_Scalar > * >::const_iterator Subdomain< T_Scalar >::begin() const
  {
    return _interfaces.begin();
  }
  
  template< class T_Scalar >
  typename std::unordered_set< Interface< T_Scalar > * >::const_iterator Subdomain< T_Scalar >::end() const
  {
    return _interfaces.end();
  }

  template< class T_Scalar >
  void Subdomain< T_Scalar >::addInterface(const int dim, const int tag, const Subdomain< T_Scalar > *const neighbor)
  {
    Interface< T_Scalar > *interface = new Interface< T_Scalar >(dim, tag, neighbor);
    _interfaces.insert(interface);
  }

  template< class T_Scalar >
  void Subdomain< T_Scalar >::addInterface(const Domains::Domain< T_Scalar > &domain, const Subdomain< T_Scalar > *const neighbor)
  {
    Interface< T_Scalar > *interface = new Interface< T_Scalar >(domain, neighbor);
    _interfaces.insert(interface);
  }

  template< class T_Scalar >
  void Subdomain< T_Scalar >::addInterfaceWithPML(const int dim, const int tag, const int tagPml, const Subdomain< T_Scalar > *const neighbor)
  {
    InterfacePML< T_Scalar > *interface = new InterfacePML< T_Scalar >(dim, tag, tagPml, neighbor);
    _interfaces.insert(interface);
  }

  template< class T_Scalar >
  void Subdomain< T_Scalar >::addInterfaceWithPML(const Domains::Domain< T_Scalar > &domain, const Domains::Domain< T_Scalar > &domainPml, const Subdomain< T_Scalar > *const neighbor)
  {
    InterfacePML< T_Scalar > *interface = new InterfacePML< T_Scalar >(domain, domainPml, neighbor);
    _interfaces.insert(interface);
  }
  
  template< class T_Scalar >
  void Subdomain< T_Scalar >::addOtherDomain(const std::string &name, const int dim, const int tag)
  {
    addOtherDomain(name, Domains::Domain< T_Scalar >(dim, tag));
  }
  
  template< class T_Scalar >
  void Subdomain< T_Scalar >::addOtherDomain(const std::string &name, const Domains::Domain< T_Scalar > &domain)
  {
    _otherDomains[name] |= domain;
  }


  template class Subdomain< double >;
  template class Subdomain< float >;


} // namespace Topology
