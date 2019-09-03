#include "Subdomain.h"

namespace Topology
{


  template< class T_Scalar >
  Subdomain< T_Scalar >::Subdomain(const unsigned int tag) :
    _tag(tag)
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
  gmshfem::domain::Domain< T_Scalar > Subdomain< T_Scalar >::getDomain(const std::string &name) const
  {
    auto it = _domains.find(name);
    if(it == _domains.end()) {
      return gmshfem::domain::Domain< T_Scalar >();
    }
    return _domains.at(name);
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
  Interface< T_Scalar > *Subdomain< T_Scalar >::addInterface(const Subdomain< T_Scalar > *const neighbor)
  {
    Interface< T_Scalar > *interface = new Interface< T_Scalar >(neighbor);
    _interfaces.insert(interface);
    return interface;
  }
  
  template< class T_Scalar >
  void Subdomain< T_Scalar >::addDomain(const std::string &name, const int dim, const int tag)
  {
    addDomain(name, gmshfem::domain::Domain< T_Scalar >(dim, tag));
  }
  
  template< class T_Scalar >
  void Subdomain< T_Scalar >::addDomain(const std::string &name, const gmshfem::domain::Domain< T_Scalar > &domain)
  {
    _domains[name] |= domain;
  }
  
  template< class T_Scalar >
  void Subdomain< T_Scalar >::convertPhysicalsToEntities() const
  {
    for(auto it = _domains.begin(); it != _domains.end(); ++it) {
      it->second.convertPhysicalsToEntities();
    }
  
    for(auto it = _interfaces.begin(); it != _interfaces.end(); ++it) {
      (*it)->convertPhysicalsToEntities();
    }
  }


  template class Subdomain< double >;
  template class Subdomain< float >;


} // namespace Topology
