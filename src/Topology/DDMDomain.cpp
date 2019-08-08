#include "DDMDomain.h"


namespace Topology
{


  template< class T_Scalar >
  DDMDomain< T_Scalar >::DDMDomain(const unsigned int size) :
    _domains(size)
  {
  }

  template< class T_Scalar >
  DDMDomain< T_Scalar >::~DDMDomain()
  {
  }
  
  template< class T_Scalar >
  const Domains::Domain< T_Scalar > &DDMDomain< T_Scalar >::operator[](unsigned int i) const
  {
    return _domains[i];
  }
  
  template< class T_Scalar >
  Domains::Domain< T_Scalar > &DDMDomain< T_Scalar >::operator[](unsigned int i)
  {
    return _domains[i];
  }
  


  template class DDMDomain< double >;
  template class DDMDomain< float >;


} // namespace Topology
