#ifndef H_INTERFACEFIELD
#define H_INTERFACEFIELD

#include "FieldInterface.h"
#include "InterfaceDomain.h"

#include <string>
#include <unordered_map>
#include <vector>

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
    class InterfaceField : public gmshfem::field::Field< T_Scalar, T_Form >
    {
     private:
      std::vector< std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > > _fields;

     public:
      InterfaceField(gmshfem::problem::Resolution< T_Scalar > &resolution, const std::string &name, const domain::InterfaceDomain &domains, const gmshfem::field::FunctionSpaceTypeForm0 &type, const unsigned int degree = 1);
      ~InterfaceField();

      virtual gmshfem::field::Form form() const;

      bool isDefined(const unsigned int i, const unsigned int j) const;
      const gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i, const unsigned int j) const;
      gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i, const unsigned int j);
    };


  } // namespace field


} // namespace gmshddm


#endif // H_INTERFACEFIELD
