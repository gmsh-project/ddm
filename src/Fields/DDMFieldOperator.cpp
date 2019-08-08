#include "DDMFieldOperator.h"

#include "Function.h"

namespace Fields
{

  template< class T_Scalar >
  DDMFieldOperator< T_Scalar >::DDMFieldOperator(const Fields::FieldOperation &op, const Fields::DDMFieldInterface< T_Scalar > *const field) :
    FieldOperator< T_Scalar >(op, nullptr), _field(field)
  {
  }

  template< class T_Scalar >
  DDMFieldOperator< T_Scalar >::~DDMFieldOperator()
  {
  }
  
  template< class T_Scalar >
  DDMFieldOperator< T_Scalar > *DDMFieldOperator< T_Scalar >::copy() const
  {
    return new DDMFieldOperator< T_Scalar >(this->_op, _field);
  }
  
  template< class T_Scalar >
  const Fields::DDMFieldInterface< T_Scalar > *DDMFieldOperator< T_Scalar >::getDDMField() const
  {
    return _field;
  }


  template class DDMFieldOperator< std::complex< double > >;
  template class DDMFieldOperator< double >;

  template class DDMFieldOperator< std::complex< float > >;
  template class DDMFieldOperator< float >;


} // namespace Fields
