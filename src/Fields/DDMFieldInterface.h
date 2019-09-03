#ifndef H_DDMFIELDINTERFACE
#define H_DDMFIELDINTERFACE

#include "Field.h"
#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"

#include <vector>
#include <string>

namespace Fields
{
  
  
  template< class T_Scalar >
  class DDMFieldInterface : public gmshfem::field::FieldInterface< T_Scalar >
  {
   public:
    DDMFieldInterface(const std::string &name, const gmshfem::problem::FunctionSpaceType &type, const unsigned int degree = 1);
    virtual ~DDMFieldInterface();
  };
  
  template< class T_Scalar >
  gmshfem::field::FieldOperator< T_Scalar > &dof(const DDMFieldInterface< T_Scalar > &field)
  {
    return *(new gmshfem::field::FieldOperator< T_Scalar >(gmshfem::field::FieldOperation::None, &field));
  }

  template< class T_Scalar >
  gmshfem::field::FieldOperator< T_Scalar > &tf(const DDMFieldInterface< T_Scalar > &field)
  {
    return *(new gmshfem::field::FieldOperator< T_Scalar >(gmshfem::field::FieldOperation::None, &field));
  }



} // namespace Fields


#include "InterfaceField.h"
#include "VolumeField.h"


#endif // H_DDMFIELDINTERFACE
