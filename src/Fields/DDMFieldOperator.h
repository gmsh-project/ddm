#ifndef H_DDMFIELDOPERATOR
#define H_DDMFIELDOPERATOR

#include "DDMFieldInterface.h"
#include "DDMField.h"
#include "FieldOperator.h"
#include "nullaryOperations.h"

namespace Fields
{


  template< class T_Scalar >
  class DDMFieldOperator : public FieldOperator< T_Scalar >
  {
   private:
    const Fields::DDMFieldInterface< T_Scalar > *const _field;

   public:
    DDMFieldOperator(const Fields::FieldOperation &op, const Fields::DDMFieldInterface< T_Scalar > *const field);
    ~DDMFieldOperator();
  
    virtual DDMFieldOperator< T_Scalar > *copy() const;
    const Fields::DDMFieldInterface< T_Scalar > *getDDMField() const;

    friend Functions::Function< T_Scalar, Degree::Degree0 > operator*(const T_Scalar &a, const DDMFieldOperator< T_Scalar > &b)
    {
      return Functions::Function< T_Scalar, Degree::Degree0 >(new Functions::NullaryNode< Functions::Value< T_Scalar, Degree::Degree0 > >(Functions::Value< T_Scalar, Degree::Degree0 >(a)), &b);
    }
  };

  template< class T_Scalar >
  DDMFieldOperator< T_Scalar > &dof(const DDMField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return *(new DDMFieldOperator< T_Scalar >(FieldOperation::None, &field));
  }

  template< class T_Scalar >
  DDMFieldOperator< T_Scalar > &grad(DDMFieldOperator< T_Scalar > &fieldOperator)
  {
    fieldOperator.operation(FieldOperation::Grad);
    return fieldOperator;
  }

  template< class T_Scalar >
  DDMFieldOperator< T_Scalar > &tf(const DDMField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return *(new DDMFieldOperator< T_Scalar >(FieldOperation::None, &field));
  }


} // namespace Fields


#endif // H_DDMFIELDOPERATOR
