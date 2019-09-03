#include "DDMDomain.h"

#include "DDMInterfaceDomain.h"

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
  const gmshfem::domain::Domain< T_Scalar > &DDMDomain< T_Scalar >::operator[](unsigned int i) const
  {
    return _domains[i];
  }
  
  template< class T_Scalar >
  gmshfem::domain::Domain< T_Scalar > &DDMDomain< T_Scalar >::operator[](unsigned int i)
  {
    return _domains[i];
  }
  
  template< class T_Scalar >
  DDMDomain< T_Scalar > &DDMDomain< T_Scalar >::operator|(const DDMDomain< T_Scalar > & other)
  {
    for(unsigned int i = 0; i < _domains.size(); ++i) {
      _domains[i] |= other._domains[i];
    }
    return *this;
  }
  
  template< class T_Scalar >
  DDMDomain< T_Scalar > &DDMDomain< T_Scalar >::operator|(const DDMInterfaceDomain< T_Scalar > & other)
  {
    for(unsigned int i = 0; i < _domains.size(); ++i) {
      for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
        _domains[i] |= it->second;
      }
    }
    return *this;
  }
  


  template class DDMDomain< double >;
  template class DDMDomain< float >;


} // namespace Topology
