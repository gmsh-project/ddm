#include "Interface.h"

namespace Topology
{


  template< class T_Scalar >
  Interface< T_Scalar >::Interface(const int dim, const int tag, const Subdomain< T_Scalar > *const neighbor) :
    _neighbor(neighbor), _border(dim, tag)
  {
  }

  template< class T_Scalar >
  Interface< T_Scalar >::Interface(const Domains::Domain< T_Scalar > &border, const Subdomain< T_Scalar > *const neighbor) :
    _neighbor(neighbor), _border(border)
  {
  }

  template< class T_Scalar >
  Interface< T_Scalar >::~Interface()
  {
  }
  
  template< class T_Scalar >
  const Subdomain< T_Scalar > *const Interface< T_Scalar >::neighbor() const
  {
    return _neighbor;
  }
  
  template< class T_Scalar >
  Domains::Domain< T_Scalar > Interface< T_Scalar >::getDomain() const
  {
    return _border;
  }
  
  
  template class Interface< double >;
  template class Interface< float >;


}
