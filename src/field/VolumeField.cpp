#include "VolumeField.h"

#include "Exception.h"

#include <string>

namespace gmshddm
{


  namespace field
  {

    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form >::VolumeField() :
      _name(), _fields()
    {
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form >::VolumeField(gmshfem::problem::Resolution< T_Scalar > &resolution, const std::string &name, const domain::VolumeDomain &domains, const gmshfem::field::FunctionSpaceTypeForm0 &type, const unsigned int degree) :
      _name(name), _fields()
    {
      for(unsigned int i = 0; i < domains.numberOfSubdomains(); ++i) {
        _fields.push_back(gmshfem::field::Field< T_Scalar, T_Form >(resolution, _name + "_" + std::to_string(i), domains(i), type, degree));
      }
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form >::VolumeField(const VolumeField< T_Scalar, T_Form > &other) :
      _name(other._name), _fields(other._fields)
    {
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form >::VolumeField(VolumeField< T_Scalar, T_Form > &&other) :
      _name(std::move(other._name)), _fields(std::move(other._fields))
    {
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form > &VolumeField< T_Scalar, T_Form >::operator=(const VolumeField< T_Scalar, T_Form > &other)
    {
      _name = other._name;
      _fields = other._fields;
      return *this;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form >::~VolumeField()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Form VolumeField< T_Scalar, T_Form >::form() const
    {
      return T_Form;
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    const gmshfem::field::Field< T_Scalar, T_Form > &VolumeField< T_Scalar, T_Form >::operator()(const unsigned int i) const
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Try to acces to field(" + std::to_string(i) + ") of field '" + _name + "'.", gmshfem::common::Exception::Level::Error);
      }
      
      return _fields[i];
    }
    
    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Field< T_Scalar, T_Form > &VolumeField< T_Scalar, T_Form >::operator()(const unsigned int i)
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Try to acces to field(" + std::to_string(i) + ") of field '" + _name + "'.", gmshfem::common::Exception::Level::Error);
      }
      
      return _fields[i];
    }


    template class VolumeField< std::complex< double >, gmshfem::field::Form::Form0 >;
    template class VolumeField< double, gmshfem::field::Form::Form0 >;

    template class VolumeField< std::complex< float >, gmshfem::field::Form::Form0 >;
    template class VolumeField< float, gmshfem::field::Form::Form0 >;


  } // namespace field


} // namespace gmshddm
