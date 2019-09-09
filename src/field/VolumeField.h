#ifndef H_VOLUMEFIELD
#define H_VOLUMEFIELD

#include "Field.h"
#include "Function.h"
#include "VolumeDomain.h"

#include <vector>

namespace gmshddm {


  namespace field
  {
  
  
    template< class T_Scalar, gmshfem::field::Form T_Form >
    class VolumeField : public gmshfem::field::FieldInterface< T_Scalar >
    {
     private:
      std::vector< gmshfem::field::Field< T_Scalar, T_Form > > _fields;
    
     public:
      VolumeField(const std::string &name, const domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > &domains, const gmshfem::problem::FunctionSpaceType &type, const unsigned int degree = 1);
      ~VolumeField();
    
      virtual gmshfem::field::Form form() const;
    
      const gmshfem::field::Field< T_Scalar, T_Form > &operator[](const unsigned int i) const;
      gmshfem::field::Field< T_Scalar, T_Form > &operator[](const unsigned int i);
    
      operator gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >() const;
    };


  } // namespace field


}


#endif // H_VOLUMEFIELD
