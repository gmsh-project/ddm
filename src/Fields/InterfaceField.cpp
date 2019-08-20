#include "InterfaceField.h"

#include "Subdomain.h"
#include "Interface.h"

namespace Fields
{


  template< class T_Scalar, Fields::Form T_Form >
  InterfaceField< T_Scalar, T_Form >::InterfaceField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree) :
    DDMFieldInterface< T_Scalar >(name, type, degree), _fields(graph.numberOfSubdomain())
  {
    for(unsigned int i = 0; i < graph.numberOfSubdomain(); ++i) {
      for(auto it = graph[i]->begin(); it != graph[i]->end(); ++it) {
        _fields[i].insert(std::make_pair((*it)->neighbor()->tag(), Field< T_Scalar, T_Form >(this->name() + "_" + std::to_string(i) + "_" + std::to_string((*it)->neighbor()->tag()), domains[i].at((*it)->neighbor()->tag()), type, degree)));
      }
    }
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  InterfaceField< T_Scalar, T_Form >::~InterfaceField()
  {
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  Fields::Form InterfaceField< T_Scalar, T_Form >::form() const
  {
    return T_Form;
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  const std::unordered_map< unsigned int, Field< T_Scalar, T_Form > > &InterfaceField< T_Scalar, T_Form >::operator[](const unsigned int i) const
  {
    return _fields[i];
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  std::unordered_map< unsigned int, Field< T_Scalar, T_Form > > &InterfaceField< T_Scalar, T_Form >::operator[](const unsigned int i)
  {
    return _fields[i];
  }
  
  
  template class InterfaceField< std::complex< double >, Fields::Form::Form0 >;
  template class InterfaceField< double, Fields::Form::Form0 >;

  template class InterfaceField< std::complex< float >, Fields::Form::Form0 >;
  template class InterfaceField< float, Fields::Form::Form0 >;


} // namespace Problem

