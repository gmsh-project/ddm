#include "DDMFormulation.h"

#include "DDMFieldInterface.h"

#include "Subdomain.h"
#include "InterfaceFieldNode.h"

namespace Problem
{


  template< class T_Scalar >
  DDMFormulation< T_Scalar >::DDMFormulation(const Topology::Graph< Scalar::Precision< T_Scalar > > &graph) :
    _graph(&graph), _resolution("DDM"), _volume(), _surface(graph.numberOfSubdomain())
  {
    for(unsigned int i = 0; i < graph.numberOfSubdomain(); ++i) {
      _volume.push_back(Problem::Formulation< T_Scalar >("volume_" + std::to_string(i), _resolution));
      for(auto it = graph[i]->begin(); it != graph[i]->end(); ++it) {
        _surface[i].insert(std::make_pair((*it)->neighbor()->tag(), Problem::Formulation< T_Scalar >("volume_" + std::to_string(i) + "_" + std::to_string((*it)->neighbor()->tag()), _resolution)));
      }
    }
  }
  
  template< class T_Scalar >
  DDMFormulation< T_Scalar >::~DDMFormulation()
  {
  }
  
  template< class T_Scalar >
  const Functions::ScalarFunction< T_Scalar > DDMFormulation< T_Scalar >::physicalSource(const Functions::ScalarFunction< T_Scalar > &f)
  {
    return commutator(f, &_physicalCommutator);
  }
  
  template< class T_Scalar >
  const Functions::ScalarFunction< T_Scalar > DDMFormulation< T_Scalar >::artificialSource(const Functions::ScalarFunction< T_Scalar > &f)
  {
    return commutator(f, &_artificialCommutator);
  }
  
  template< class T_Scalar >
  void DDMFormulation< T_Scalar >::volumeGalerkin(const Functions::ScalarFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType)
  {
    const Fields::FieldInterface< T_Scalar > *fieldI = functionI.getField();
    const Fields::FieldInterface< T_Scalar > *fieldJ = functionJ.getField();

    for(unsigned int i = 0; i < _graph->numberOfSubdomain(); ++i) {
      Functions::ScalarFunction< T_Scalar > functionICopy(functionI.copy());
      if(fieldI != nullptr) {
        const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > *fields = static_cast< const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > * >(fieldI);
        functionICopy.setFieldOperator(Fields::FieldOperator< T_Scalar >(functionI.getFieldOperation(), (*fields)[i]));
      }
      Functions::ScalarFunction< T_Scalar > functionJCopy(functionJ.copy());
      if(fieldJ != nullptr) {
        const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > *fields = static_cast< const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > * >(fieldJ);
        functionJCopy.setFieldOperator(Fields::FieldOperator< T_Scalar >(functionJ.getFieldOperation(), (*fields)[i]));
      }
      _volume[i].galerkin(functionICopy, functionJCopy, domain[i], integrationType);
    }
  }
  
  template< class T_Scalar >
  void DDMFormulation< T_Scalar >::volumeGalerkin(const Functions::ScalarFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType)
  {
    const Fields::FieldInterface< T_Scalar > *fieldI = functionI.getField();
    const Fields::FieldInterface< T_Scalar > *fieldJ = functionJ.getField();

    for(unsigned int i = 0; i < _graph->numberOfSubdomain(); ++i) {
      for(auto it = (*_graph)[i]->begin(); it != (*_graph)[i]->end(); ++it) {
        if(functionI.getTree()->haveField()) {
          for(auto itF = functionI.begin(); itF != functionI.end(); ++it) {
            const Functions::InterfaceFieldNode< Functions::None< T_Scalar, Degree::Degree0 > > *node = dynamic_cast< const Functions::InterfaceFieldNode< Functions::None< T_Scalar, Degree::Degree0 > > * >(*itF);
            if(node != nullptr) {
              node->setIJ(i, (*it)->neighbor()->tag());
            }
          }
        }
        Functions::ScalarFunction< T_Scalar > functionICopy(functionI.copy());
        if(fieldI != nullptr) {
          const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > *fields = static_cast< const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > * >(fieldI);
          functionICopy.setFieldOperator(Fields::FieldOperator< T_Scalar >(functionI.getFieldOperation(), (*fields)[i]));
        }
        
        
        if(functionJ.getTree()->haveField()) {
          for(auto itF = functionI.begin(); itF != functionI.end(); ++it) {
            const Functions::InterfaceFieldNode< Functions::None< T_Scalar, Degree::Degree0 > > *node = dynamic_cast< const Functions::InterfaceFieldNode< Functions::None< T_Scalar, Degree::Degree0 > > * >(*itF);
            if(node != nullptr) {
              node->setIJ(i, (*it)->neighbor()->tag());
            }
          }
        }
        Functions::ScalarFunction< T_Scalar > functionJCopy(functionJ.copy());
        if(fieldJ != nullptr) {
          const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > *fields = static_cast< const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > * >(fieldJ);
          functionJCopy.setFieldOperator(Fields::FieldOperator< T_Scalar >(functionJ.getFieldOperation(), (*fields)[i]));
        }
        _volume[i].galerkin(functionICopy, functionJCopy, domain[i].at((*it)->neighbor()->tag()), integrationType);
      }
    }
  }
  
  
  template class DDMFormulation< std::complex< double > >;
  template class DDMFormulation< std::complex< float > >;
  template class DDMFormulation< double >;
  template class DDMFormulation< float >;


} // namespace Problem

