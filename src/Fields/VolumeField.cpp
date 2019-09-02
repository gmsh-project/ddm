#include "VolumeField.h"

#include "Subdomain.h"
#include "VolumeFieldNode.h"

namespace Fields
{


  template< class T_Scalar, Fields::Form T_Form >
  VolumeField< T_Scalar, T_Form >::VolumeField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree) :
    DDMFieldInterface< T_Scalar >(name, type, degree), _fields()
  {
    for(unsigned int i = 0; i < graph.numberOfSubdomain(); ++i) {
      _fields.push_back(Field< T_Scalar, T_Form >(this->name() + "_" + std::to_string(i), domains[i], type, degree));
    }
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  VolumeField< T_Scalar, T_Form >::~VolumeField()
  {
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  Fields::Form VolumeField< T_Scalar, T_Form >::form() const
  {
    return T_Form;
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  const Field< T_Scalar, T_Form > *VolumeField< T_Scalar, T_Form >::operator[](const unsigned int i) const
  {
    return &_fields[i];
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  VolumeField< T_Scalar, T_Form >::operator Functions::Function< T_Scalar, Degree::Degree0 >() const
  {
    return Functions::Function< T_Scalar, Degree::Degree0 >(new Functions::VolumeFieldNode< Functions::None< T_Scalar, Degree::Degree0 > >(this));
  }
  
  
  template class VolumeField< std::complex< double >, Fields::Form::Form0 >;
  template class VolumeField< double, Fields::Form::Form0 >;

  template class VolumeField< std::complex< float >, Fields::Form::Form0 >;
  template class VolumeField< float, Fields::Form::Form0 >;


} // namespace Problem

