#include "DDMInterfaceDomain.h"


namespace Topology
{


  template< class T_Scalar >
  DDMInterfaceDomain< T_Scalar >::DDMInterfaceDomain(const unsigned int size) :
    _domains(size)
  {
  }

  template< class T_Scalar >
  DDMInterfaceDomain< T_Scalar >::~DDMInterfaceDomain()
  {
  }
  
  template< class T_Scalar >
  const std::unordered_map< unsigned int, gmshfem::domain::Domain< T_Scalar > > &DDMInterfaceDomain< T_Scalar >::operator[](unsigned int i) const
  {
    return _domains[i];
  }
  
  template< class T_Scalar >
  std::unordered_map< unsigned int, gmshfem::domain::Domain< T_Scalar > > &DDMInterfaceDomain< T_Scalar >::operator[](unsigned int i)
  {
    return _domains[i];
  }
  


  template class DDMInterfaceDomain< double >;
  template class DDMInterfaceDomain< float >;


} // namespace Topology
