#ifndef H_VOLUMEFIELD
#define H_VOLUMEFIELD

#include "FieldInterface.h"
#include "VolumeDomain.h"

#include <vector>
#include <string>

namespace gmshfem {


  namespace problem
  {
    template< class T_Scalar >
    class Resolution;
  } // namespace problem
  
  
} // namespace gmshfem

namespace gmshddm
{


  namespace field
  {


    template< class T_Scalar, gmshfem::field::Form T_Form >
    class VolumeField
    {
     private:
      std::string _name;
      std::vector< gmshfem::field::Field< T_Scalar, T_Form > > _fields;

     public:
      VolumeField();
      VolumeField(gmshfem::problem::Resolution< T_Scalar > &resolution, const std::string &name, const domain::VolumeDomain &domains, const gmshfem::field::FunctionSpaceTypeForm0 &type, const unsigned int degree = 1);
      VolumeField(const VolumeField< T_Scalar, T_Form > &other);
      VolumeField(VolumeField< T_Scalar, T_Form > &&other);
      ~VolumeField();
      
      VolumeField &operator=(const VolumeField< T_Scalar, T_Form > &other);

      gmshfem::field::Form form() const;

      const gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i) const;
      gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i);
    };


  } // namespace field


} // namespace gmshddm


#endif // H_VOLUMEFIELD
