#ifndef H_FIELDOPERATORDDM
#define H_FIELDOPERATORDDM

#include "VolumeField.h"
#include "InterfaceField.h"

#include "FieldOperator.h"

namespace gmshddm
{


  namespace field
  {

    template< class T_Scalar >
    gmshfem::field::FieldOperator< T_Scalar > &dof(const VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return *(new gmshfem::field::FieldOperator< T_Scalar >(gmshfem::field::FieldOperation::None, &field));
    }

    template< class T_Scalar >
    gmshfem::field::FieldOperator< T_Scalar > &tf(const VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return *(new gmshfem::field::FieldOperator< T_Scalar >(gmshfem::field::FieldOperation::None, &field));
    }
  
    template< class T_Scalar >
    gmshfem::field::FieldOperator< T_Scalar > &dof(const InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return *(new gmshfem::field::FieldOperator< T_Scalar >(gmshfem::field::FieldOperation::None, &field));
    }

    template< class T_Scalar >
    gmshfem::field::FieldOperator< T_Scalar > &tf(const InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return *(new gmshfem::field::FieldOperator< T_Scalar >(gmshfem::field::FieldOperation::None, &field));
    }


  } // namespace field


} // namespace gmshfem


#endif // H_FIELDOPERATORDDM
