#include "InterfacePML.h"

namespace Topology
{


  template< class T_Scalar >
  InterfacePML< T_Scalar >::InterfacePML(const int dim, const int tag, const int tagPml, const Subdomain< T_Scalar > *const neighbor) :
    Interface< T_Scalar >(dim, tag, neighbor), _pml(dim + 1, tagPml)
  {

  }

  template< class T_Scalar >
  InterfacePML< T_Scalar >::InterfacePML(const Domains::Domain< T_Scalar > &border, const Domains::Domain< T_Scalar > &pml, const Subdomain< T_Scalar > *const neighbor) :
    Interface< T_Scalar >(border, neighbor), _pml(pml)
  {

  }

  template< class T_Scalar >
  InterfacePML< T_Scalar >::~InterfacePML()
  {

  }
  
  
  template class InterfacePML< double >;
  template class InterfacePML< float >;


}
