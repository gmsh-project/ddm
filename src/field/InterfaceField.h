#ifndef H_INTERFACEFIELD
#define H_INTERFACEFIELD

#include "Field.h"
#include "Function.h"
#include "InterfaceDomain.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace gmshddm
{


  namespace field
  {


    template< class T_Scalar, gmshfem::field::Form T_Form >
    class InterfaceField : public gmshfem::field::FieldInterface< T_Scalar >
    {
     private:
      std::vector< std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > > _fields;

     public:
      InterfaceField(const std::string &name, const domain::InterfaceDomain &domains, const gmshfem::problem::FunctionSpaceType &type, const unsigned int degree = 1);
      ~InterfaceField();

      virtual gmshfem::field::Form form() const;

      bool isDefined(const unsigned int i, const unsigned int j) const;
      const std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > &operator[](const unsigned int i) const;
      std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > &operator[](const unsigned int i);

      operator gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >() const;
    };


  } // namespace field


} // namespace gmshddm


#endif // H_INTERFACEFIELD
