#include "VolumeField.h"

#include "Subdomain.h"
#include "FieldNode.h"
#include "VolumeFieldNode.h"

#include "fieldOperations.h"

namespace gmshddm
{


  namespace field
  {


    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form >::VolumeField(const std::string &name, const Topology::Graph< gmshfem::scalar::Precision< T_Scalar > > &graph, const Topology::DDMDomain< gmshfem::scalar::Precision< T_Scalar > > &domains, const gmshfem::problem::FunctionSpaceType &type, const unsigned int degree) :
      gmshfem::field::FieldInterface< T_Scalar >(name, gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > >(), type, degree), _fields()
    {
      for(unsigned int i = 0; i < graph.numberOfSubdomain(); ++i) {
        _fields.push_back(gmshfem::field::Field< T_Scalar, T_Form >(this->name() + "_" + std::to_string(i), domains[i], type, degree));
      }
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
    const gmshfem::field::Field< T_Scalar, T_Form > &VolumeField< T_Scalar, T_Form >::operator[](const unsigned int i) const
    {
      return _fields[i];
    }
  
    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Field< T_Scalar, T_Form > &VolumeField< T_Scalar, T_Form >::operator[](const unsigned int i)
    {
      return _fields[i];
    }
  
    template< class T_Scalar, gmshfem::field::Form T_Form >
    VolumeField< T_Scalar, T_Form >::operator gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >() const
    {
      return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new function::VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(this));
    }
  
  
    template class VolumeField< std::complex< double >, gmshfem::field::Form::Form0 >;
    template class VolumeField< double, gmshfem::field::Form::Form0 >;

    template class VolumeField< std::complex< float >, gmshfem::field::Form::Form0 >;
    template class VolumeField< float, gmshfem::field::Form::Form0 >;


  } // namespace field


} // namespace gmshddm

