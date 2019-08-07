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
  DDMFieldOperator< T_Scalar >::DDMFieldOperator(const DDMFieldOperator &other) :
    FieldOperator< T_Scalar >(other), _field(other._field)
  {
  }

  template< class T_Scalar >
  DDMFieldOperator< T_Scalar >::DDMFieldOperator(DDMFieldOperator &&other) :
    FieldOperator< T_Scalar >(other), _field(other._field)
  {
  }

  template< class T_Scalar >
  DDMFieldOperator< T_Scalar >::~DDMFieldOperator()
  {
  }


  template class DDMFieldOperator< std::complex< double > >;
  template class DDMFieldOperator< double >;

  template class DDMFieldOperator< std::complex< float > >;
  template class DDMFieldOperator< float >;


} // namespace Fields
