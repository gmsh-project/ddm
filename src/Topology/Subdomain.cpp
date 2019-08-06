#include "Subdomain.h"

#include "InterfacePML.h"

namespace Topology
{


  static unsigned int nbrSubdomain = 0;

  template< class T_Scalar >
  Subdomain< T_Scalar >::Subdomain(const int dim, const int tag) :
    _tag(nbrSubdomain++), _domain(dim, tag), _interfaces()
  {

  }

  template< class T_Scalar >
  Subdomain< T_Scalar >::Subdomain(const Domains::Domain< T_Scalar > &domain) :
    _tag(nbrSubdomain++), _domain(domain), _interfaces()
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


  template class Subdomain< double >;
  template class Subdomain< float >;


} // namespace Topology
