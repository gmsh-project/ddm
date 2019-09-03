#include "DDMFieldInterface.h"


namespace Fields {


  template< class T_Scalar >
  DDMFieldInterface< T_Scalar >::DDMFieldInterface(const std::string &name, const gmshfem::problem::FunctionSpaceType &type, const unsigned int degree) :
    gmshfem::field::FieldInterface< T_Scalar >(name, gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > >(), type, degree)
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


}
