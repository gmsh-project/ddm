#include "Interface.h"

namespace Topology
{


  template< class T_Scalar >
  Interface< T_Scalar >::Interface(const Subdomain< T_Scalar > *const neighbor) :
    _neighbor(neighbor)
  {
  }
  
  template< class T_Scalar >
  Interface< T_Scalar >::~Interface()
  {
  }
  
  template< class T_Scalar >
  const Subdomain< T_Scalar > *Interface< T_Scalar >::neighbor() const
  {
    return _neighbor;
  }
  
  template< class T_Scalar >
  gmshfem::domain::Domain< T_Scalar > Interface< T_Scalar >::getDomain(const std::string &name) const
  {
    auto it = _domains.find(name);
    if(it == _domains.end()) {
      return gmshfem::domain::Domain< T_Scalar >();
    }
    return _domains.at(name);
  }
  
  template< class T_Scalar >
  void Interface< T_Scalar >::addDomain(const std::string &name, const int dim, const int tag)
  {
    addDomain(name, gmshfem::domain::Domain< T_Scalar >(dim, tag));
  }
  
  template< class T_Scalar >
  void Interface< T_Scalar >::addDomain(const std::string &name, const gmshfem::domain::Domain< T_Scalar > &domain)
  {
    _domains[name] |= domain;
  }
  
  template< class T_Scalar >
  void Interface< T_Scalar >::convertPhysicalsToEntities() const
  {
    for(auto it = _domains.begin(); it != _domains.end(); ++it) {
      it->second.convertPhysicalsToEntities();
    }
  }
  
  
  template class Interface< double >;
  template class Interface< float >;


}
