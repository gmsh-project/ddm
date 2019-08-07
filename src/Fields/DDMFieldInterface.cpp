#include "DDMFieldInterface.h"

#include <complex>

namespace Fields
{


  template< class T_Scalar >
  DDMFieldInterface< T_Scalar >::DDMFieldInterface(const std::string &name) :
    _name(name)
  {
  }
  
  template< class T_Scalar >
  DDMFieldInterface< T_Scalar >::~DDMFieldInterface()
  {
  }
  
  
  template class DDMFieldInterface< std::complex< double > >;
  template class DDMFieldInterface< double >;

  template class DDMFieldInterface< std::complex< float > >;
  template class DDMFieldInterface< float >;


} // namespace Problem

