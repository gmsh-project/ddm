#include "SubdomainField.h"

#include <gmshfem/Exception.h>

#include <string>

namespace gmshddm
{


  namespace field
  {

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField() :
      _name(), _fields()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField(const std::string &name, const domain::Subdomain &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const unsigned int degree) :
      _name(name), _fields()
    {
      for(unsigned int i = 0; i < domains.numberOfSubdomains(); ++i) {
        _fields.push_back(gmshfem::field::Field< T_Scalar, T_Form >(_name + "_" + std::to_string(i), domains(i), type, degree));
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField(const SubdomainField< T_Scalar, T_Form > &other) :
      _name(other._name), _fields(other._fields)
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField(SubdomainField< T_Scalar, T_Form > &&other) :
      _name(std::move(other._name)), _fields(std::move(other._fields))
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form > &SubdomainField< T_Scalar, T_Form >::operator=(const SubdomainField< T_Scalar, T_Form > &other)
    {
      _name = other._name;
      _fields = other._fields;
      return *this;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::~SubdomainField()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Form SubdomainField< T_Scalar, T_Form >::form() const
    {
      return T_Form;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    const gmshfem::field::Field< T_Scalar, T_Form > &SubdomainField< T_Scalar, T_Form >::operator()(const unsigned int i) const
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Try to acces to field(" + std::to_string(i) + ") of field '" + _name + "'.", gmshfem::common::Exception::Level::Error);
      }

      return _fields[i];
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Field< T_Scalar, T_Form > &SubdomainField< T_Scalar, T_Form >::operator()(const unsigned int i)
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Try to acces to field(" + std::to_string(i) + ") of field '" + _name + "'.", gmshfem::common::Exception::Level::Error);
      }

      return _fields[i];
    }


    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form0 >;
    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form1 >;
    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form2 >;
    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form3 >;
    
    template class SubdomainField< double, gmshfem::field::Form::Form0 >;
    template class SubdomainField< double, gmshfem::field::Form::Form1 >;
    template class SubdomainField< double, gmshfem::field::Form::Form2 >;
    template class SubdomainField< double, gmshfem::field::Form::Form3 >;


    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form0 >;
    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form1 >;
    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form2 >;
    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form3 >;
    
    template class SubdomainField< float, gmshfem::field::Form::Form0 >;
    template class SubdomainField< float, gmshfem::field::Form::Form1 >;
    template class SubdomainField< float, gmshfem::field::Form::Form2 >;
    template class SubdomainField< float, gmshfem::field::Form::Form3 >;


  } // namespace field


} // namespace gmshddm
