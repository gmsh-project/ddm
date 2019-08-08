#include "DDMField.h"

#include "Subdomain.h"

namespace Fields
{


  template< class T_Scalar, Fields::Form T_Form >
  DDMField< T_Scalar, T_Form >::DDMField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree) :
    DDMFieldInterface< T_Scalar >(name), _fields()
  {
    for(unsigned int i = 0; i < graph.numberOfSubdomain(); ++i) {
      _fields.push_back(Field< T_Scalar, T_Form >(this->_name + "_" + std::to_string(i), domains[i], type, degree));
    }
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  DDMField< T_Scalar, T_Form >::~DDMField()
  {
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  const Field< T_Scalar, T_Form > *DDMField< T_Scalar, T_Form >::operator[](const unsigned int i) const
  {
    return &_fields[i];
  }
  
  
  template class DDMField< std::complex< double >, Fields::Form::Form0 >;
  template class DDMField< double, Fields::Form::Form0 >;

  template class DDMField< std::complex< float >, Fields::Form::Form0 >;
  template class DDMField< float, Fields::Form::Form0 >;


} // namespace Problem

