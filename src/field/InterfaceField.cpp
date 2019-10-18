#include "InterfaceField.h"

#include "FieldNode.h"
#include "InterfaceFieldNode.h"
#include "fieldOperations.h"

namespace gmshddm
{


  namespace field
  {


    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::InterfaceField(const std::string &name, const domain::InterfaceDomain &domains, const gmshfem::problem::FunctionSpaceType &type, const unsigned int degree) :
      gmshfem::field::FieldInterface< T_Scalar >(name, gmshfem::domain::Domain(), type, degree), _fields(domains.numberOfSubdomains())
    {
      for(unsigned int i = 0; i < domains.numberOfSubdomains(); ++i) {
        for(auto it = domains[i].begin(); it != domains[i].end(); ++it) {
          _fields[i].insert(std::make_pair(it->first, gmshfem::field::Field< T_Scalar, T_Form >(this->name() + "_" + std::to_string(i) + "_" + std::to_string(it->first), it->second, type, degree)));
        }
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::~InterfaceField()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Form InterfaceField< T_Scalar, T_Form >::form() const
    {
      return T_Form;
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    bool InterfaceField< T_Scalar, T_Form >::isDefined(const unsigned int i, const unsigned int j) const
    {
      auto it = _fields[i].find(j);
      if(it == _fields[i].end()) {
        return false;
      }
      return true;
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    const std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > &InterfaceField< T_Scalar, T_Form >::operator[](const unsigned int i) const
    {
      return _fields[i];
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > &InterfaceField< T_Scalar, T_Form >::operator[](const unsigned int i)
    {
      return _fields[i];
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::operator gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >() const
    {
      return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new function::InterfaceFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(this));
    }


    template class InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 >;
    template class InterfaceField< double, gmshfem::field::Form::Form0 >;

    template class InterfaceField< std::complex< float >, gmshfem::field::Form::Form0 >;
    template class InterfaceField< float, gmshfem::field::Form::Form0 >;


  } // namespace field


} // namespace gmshddm
