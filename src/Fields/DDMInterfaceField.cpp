#include "DDMInterfaceField.h"

#include "Subdomain.h"
#include "Interface.h"

namespace Fields
{


  template< class T_Scalar, Fields::Form T_Form >
  DDMInterfaceField< T_Scalar, T_Form >::DDMInterfaceField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree) :
    DDMFieldInterface< T_Scalar >(name), _fields(graph.numberOfSubdomain())
  {
    for(unsigned int i = 0; i < graph.numberOfSubdomain(); ++i) {
      for(auto it = graph[i]->begin(); it != graph[i]->end(); ++it) {
        _fields[i].insert(std::make_pair((*it)->neighbor()->tag(), Field< T_Scalar, T_Form >(this->_name + "_" + std::to_string(i) + "_" + std::to_string((*it)->neighbor()->tag()), domains[i].at((*it)->neighbor()->tag()), type, degree)));
      }
    }
  }
  
  template< class T_Scalar, Fields::Form T_Form >
  DDMInterfaceField< T_Scalar, T_Form >::~DDMInterfaceField()
  {
  }
  
  
  template class DDMInterfaceField< std::complex< double >, Fields::Form::Form0 >;
  template class DDMInterfaceField< double, Fields::Form::Form0 >;

  template class DDMInterfaceField< std::complex< float >, Fields::Form::Form0 >;
  template class DDMInterfaceField< float, Fields::Form::Form0 >;


} // namespace Problem

