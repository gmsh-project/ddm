#include "FormulationDDM.h"

#include "FieldOperator.h"
#include "InterfaceFieldNode.h"
#include "MatrixCOO.h"
#include "Vector.h"
#include "VolumeFieldNode.h"

#include "petsc.h"

namespace gmshddm
{


  namespace problem
  {


    template< class T_Scalar >
    FormulationDDM< T_Scalar >::FormulationDDM(const std::vector< std::vector< unsigned int > > &topology) :
      _resolution("DDM"), _volume(), _surface(topology.size()), _interfaceFields(), _physicalCommutator(false), _artificialCommutator(false), _r0Norm(0.)
    {
      for(unsigned int i = 0; i < topology.size(); ++i) {
        _volume.push_back(new gmshfem::problem::Formulation< T_Scalar >("volume_" + std::to_string(i), _resolution));
        for(unsigned int ii = 0; ii < topology[i].size(); ++ii) {
          const unsigned int j = topology[i][ii];
          _surface[i].insert(std::make_pair(j, new gmshfem::problem::Formulation< T_Scalar >("surface_" + std::to_string(i) + "_" + std::to_string(j), _resolution)));
        }
      }
    }

    template< class T_Scalar >
    FormulationDDM< T_Scalar >::~FormulationDDM()
    {
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::_runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm)
    {
      if(iteration == 0) {
        _r0Norm = rnorm;
      }
      gmshfem::msg::info << "Iteration " << iteration << ": absolute residual = " << rnorm << ", relative residual = " << rnorm / _r0Norm << gmshfem::msg::endl;
    }

    template< class T_Scalar >
    const gmshfem::function::ScalarFunction< T_Scalar > FormulationDDM< T_Scalar >::physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f)
    {
      return commutator(f, &_physicalCommutator);
    }

    template< class T_Scalar >
    const gmshfem::function::ScalarFunction< T_Scalar > FormulationDDM< T_Scalar >::artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f)
    {
      return commutator(f, &_artificialCommutator);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::addInterfaceField(gmshfem::field::FieldInterface< T_Scalar > *interfaceField)
    {
      _interfaceFields.push_back(interfaceField);
    }

    template< class T_Scalar, gmshfem::Degree T_Degree >
    static void initializeFunctionForCopy(const gmshfem::function::Function< T_Scalar, T_Degree > &function, const unsigned int i, const unsigned int j = 0)
    {
      for(auto it = function.begin(); it != function.end(); ++it) {
        const function::InterfaceNode *interfaceNode = dynamic_cast< const function::InterfaceNode * >(*it);
        if(interfaceNode != nullptr) {
          interfaceNode->setIJ(i, j);
        }

        const function::VolumeNode *volumeNode = dynamic_cast< const function::VolumeNode * >(*it);
        if(volumeNode != nullptr) {
          volumeNode->setI(i);
        }
      }
    }
    
    template< class T_Scalar, gmshfem::Degree T_Degree >
    static void correctFieldOperator(gmshfem::function::Function< T_Scalar, T_Degree > &functionOUT, const gmshfem::function::Function< T_Scalar, T_Degree > &functionIN, const unsigned int i, const unsigned int j = 0)
    {
      const gmshfem::field::FieldInterface< T_Scalar > *field = functionIN.getField();
      if(field != nullptr) {
        switch(field->form()) {
          case gmshfem::field::Form::Form0:
          {
            const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > *volumeField = dynamic_cast< const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > * >(field);
            if(volumeField != nullptr) {
              functionOUT.setFieldOperator(gmshfem::field::FieldOperator< T_Scalar >(functionIN.getFieldOperation(), &(*volumeField)[i]));
            }
            
            const field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > *interfaceField = dynamic_cast< const field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(field);
            if(interfaceField != nullptr) {
              functionOUT.setFieldOperator(gmshfem::field::FieldOperator< T_Scalar >(functionIN.getFieldOperation(), &(*interfaceField)[i].at(j)));
            }
          }
        break;
          case gmshfem::field::Form::Form1:
          {
            gmshfem::msg::error << "1-form not supported!" << gmshfem::msg::endl;
          }
        break;
          case gmshfem::field::Form::Form2:
          {
            gmshfem::msg::error << "2-form not supported!" << gmshfem::msg::endl;
          }
        break;
          case gmshfem::field::Form::Form3:
          {
            gmshfem::msg::error << "3-form not supported!" << gmshfem::msg::endl;
          }
        break;
          default:
        break;
        }
      }
    }
    
    //******
    // Volume with VolumeDomain
    //******
    
    template< class T_Scalar, gmshfem::Degree T_DegreeA, gmshfem::Degree T_DegreeB >
    void static volumeWithVolumeDomain(std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, const gmshfem::function::Function< T_Scalar, T_DegreeA > &functionI, const gmshfem::function::Function< T_Scalar, T_DegreeB > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      for(unsigned int i = 0; i < volume.size(); ++i) {
        if(!domain(i).isEmpty()) {
          initializeFunctionForCopy(functionI, i);
          gmshfem::function::Function< T_Scalar, T_DegreeA > functionICopy(functionI.copy());
          correctFieldOperator(functionICopy, functionI, i);

          initializeFunctionForCopy(functionJ, i);
          gmshfem::function::Function< T_Scalar, T_DegreeB > functionJCopy(functionJ.copy());
          correctFieldOperator(functionJCopy, functionJ, i);

          volume[i]->galerkin(functionICopy, functionJCopy, domain(i), integrationType);
        }
      }
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      volumeWithVolumeDomain(_volume, functionI, functionJ, domain, integrationType);
    }
    
    //******
    // Volume with InterfaceDomain
    //******
    
    template< class T_Scalar, gmshfem::Degree T_DegreeA, gmshfem::Degree T_DegreeB >
    void static volumeWithInterfaceDomain(std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface, const gmshfem::function::Function< T_Scalar, T_DegreeA > &functionI, const gmshfem::function::Function< T_Scalar, T_DegreeB > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      for(unsigned int i = 0; i < surface.size(); ++i) {
        for(auto it = surface[i].begin(); it != surface[i].end(); ++it) {
          const unsigned int j = it->first;
          if(!domain(i, j).isEmpty()) {
            initializeFunctionForCopy(functionI, i, j);
            gmshfem::function::Function< T_Scalar, T_DegreeA > functionICopy(functionI.copy());
            correctFieldOperator(functionICopy, functionI, i, j);

            initializeFunctionForCopy(functionJ, i, j);
            gmshfem::function::Function< T_Scalar, T_DegreeB > functionJCopy(functionJ.copy());
            correctFieldOperator(functionJCopy, functionJ, i, j);

            volume[i]->galerkin(functionICopy, functionJCopy, domain(i, j), integrationType);
          }
        }
      }
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      volumeWithInterfaceDomain(_volume, _surface, functionI, functionJ, domain, integrationType);
    }
    
    //******
    // Interface with VolumeDomain
    //******
    
    template< class T_Scalar, gmshfem::Degree T_DegreeA, gmshfem::Degree T_DegreeB >
    void static interfaceWithVolumeDomain(std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface, const gmshfem::function::Function< T_Scalar, T_DegreeA > &functionI, const gmshfem::function::Function< T_Scalar, T_DegreeB > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      for(unsigned int i = 0; i < surface.size(); ++i) {
        for(auto it = surface[i].begin(); it != surface[i].end(); ++it) {
          if(!domain(i).isEmpty()) {
            const unsigned int j = it->first;
            
            initializeFunctionForCopy(functionI, i, j);
            gmshfem::function::Function< T_Scalar, T_DegreeA > functionICopy(functionI.copy());
            correctFieldOperator(functionICopy, functionI, i, j);

            initializeFunctionForCopy(functionJ, i, j);
            gmshfem::function::Function< T_Scalar, T_DegreeB > functionJCopy(functionJ.copy());
            correctFieldOperator(functionJCopy, functionJ, i, j);

            surface[i][j]->galerkin(functionICopy, functionJCopy, domain(i), integrationType);
          }
        }
      }
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      interfaceWithVolumeDomain(_surface, functionI, functionJ, domain, integrationType);
    }
    
    //******
    // Interface with InterfaceDomain
    //******
    
    template< class T_Scalar, gmshfem::Degree T_DegreeA, gmshfem::Degree T_DegreeB >
    void static interfaceWithInterfaceDomain(std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface, const gmshfem::function::Function< T_Scalar, T_DegreeA > &functionI, const gmshfem::function::Function< T_Scalar, T_DegreeB > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      for(unsigned int i = 0; i < surface.size(); ++i) {
        for(auto it = surface[i].begin(); it != surface[i].end(); ++it) {
          const unsigned int j = it->first;
          if(!domain(i, j).isEmpty()) {
            initializeFunctionForCopy(functionI, i, j);
            gmshfem::function::Function< T_Scalar, T_DegreeA > functionICopy(functionI.copy());
            correctFieldOperator(functionICopy, functionI, i, j);

            initializeFunctionForCopy(functionJ, i, j);
            gmshfem::function::Function< T_Scalar, T_DegreeB > functionJCopy(functionJ.copy());
            correctFieldOperator(functionJCopy, functionJ, i, j);

            surface[i][j]->galerkin(functionICopy, functionJCopy, domain(i, j), integrationType);
          }
        }
      }
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }
    
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType)
    {
      interfaceWithInterfaceDomain(_surface, functionI, functionJ, domain, integrationType);
    }

    template< class T_Scalar >
    gmshfem::common::Timer FormulationDDM< T_Scalar >::solve(const std::string &solver, const double tolerance, const int iterMax)
    {
      gmshfem::common::Timer time;
      time.tick();

      // ******************************************************
      // Initialize Kyrlov solver (compute b of (A-I) g^n = b)
      // ******************************************************

      _physicalCommutator = true;
      _artificialCommutator = false;

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->pre();
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          it->second->pre();
        }
      }

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->assemble();
        _volume[idom]->solve();
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          it->second->assemble();
        }
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          it->second->solve();
        }
      }

      _valueG.resize(_interfaceFields.size());
      for(unsigned int i = 0; i < _interfaceFields.size(); ++i) {
        _valueG[i].resize(_surface.size());
      }
      gmshfem::system::Vector< T_Scalar > b;
      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          for(unsigned int i = 0; i < _interfaceFields.size(); ++i) {
            if(static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(_interfaceFields[i])->isDefined(idom, it->first)) {
              _valueG[i][idom].insert(std::make_pair(it->first, (*static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(_interfaceFields[i]))[idom].at(it->first).getValues()));
              b.concatenate(_valueG[i][idom].at(it->first).getVector());
            }
          }
        }
      }
      b.assemblePetsc();
      //b.save("b");

      // ******************************************************
      // Iterative solver
      // ******************************************************

      // PETSc
      Mat A;
      Vec X, Y;

      VecDuplicate(b.getPetsc(), &X);
      VecDuplicate(b.getPetsc(), &Y);

      MatCreateShell(PETSC_COMM_SELF, b.size(), b.size(), b.size(), b.size(), this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & iterativeSolver< T_Scalar >);

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->removeSystem();
        _volume[idom]->removeDofs();
        _volume[idom]->initSystem();
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          it->second->removeSystem();
          it->second->removeDofs();
          it->second->initSystem();
        }
      }

      _physicalCommutator = false;
      _artificialCommutator = true;

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->pre();
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          it->second->pre();
        }
      }

      if(solver == "jacobi") { // Jacobi
        _IA = false;
        Vec W;
        VecDuplicate(b.getPetsc(), &W);
        VecSet(X, 0.);
        PetscReal norm = 1;
        int i = 0;
        while(norm > tolerance && i < iterMax) {
          iterativeSolver< T_Scalar >(A, X, Y);
          VecAYPX(Y, 1., b.getPetsc());
          VecWAXPY(W, -1., X, Y);
          VecCopy(Y, X);

          VecNorm(W, NORM_2, &norm);
          _runIterationOperations(i, norm);
          i++;
        }
        VecDestroy(&W);
      }
      else if(solver == "gmres") { // gmres
        _IA = true;
        KSP ksp;
        PC pc;
        KSPCreate(PETSC_COMM_SELF, &ksp);
        KSPSetOperators(ksp, A, A);
        KSPSetType(ksp, "gmres");
        KSPMonitorSet(ksp, kspPrint< T_Scalar >, this, PETSC_NULL);
        KSPSetTolerances(ksp, tolerance, PETSC_DEFAULT, PETSC_DEFAULT, iterMax);
        KSPGetPC(ksp, &pc);
        PCSetType(pc, PCNONE);
        KSPGMRESSetRestart(ksp, 10000);
        KSPSolve(ksp, b.getPetsc(), Y);
        //KSPView(ksp, PETSC_VIEWER_STDOUT_WORLD);
      }
      else if(solver == "matrix") { // print the A operator
        _IA = true;
        gmshfem::system::MatrixCOO< std::complex< double > > mat(b.size());
        gmshfem::system::Vector< std::complex< double > > vec(b.size());
        std::vector< PetscInt > ai(b.size());
        for(int i = 0; i < b.size(); ++i) {
          ai[i] = i;
        }
        std::vector< PetscScalar > a(b.size());
        for(int i = 0; i < b.size(); ++i) {
          gmshfem::msg::info << "Column number " << i << " over " << b.size() << "." << gmshfem::msg::endl;
          vec.addValue(i, 1.);
          vec.assemblePetsc();
          iterativeSolver< T_Scalar >(A, vec.getPetsc(), Y);
          VecGetValues(Y, b.size(), &ai[0], &a[0]);
          mat.addValue(ai.size(), 1., &ai[0], &i, &a[0]);
          vec.setToZero();
        }
        mat.save("iterationMatrix");

        time.tock();
        return time;
      }

      // ******************************************************
      // Final solution
      // ******************************************************

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->removeSystem();
        _volume[idom]->removeDofs();
        _volume[idom]->initSystem();
      }

      _physicalCommutator = true;
      _artificialCommutator = true;

      gmshfem::system::Vector< std::complex< double > > gTot;
      PetscScalar *array;
      VecGetArray(Y, &array);
      unsigned int pos = 0;
      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        _volume[idom]->pre();
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          for(unsigned int i = 0; i < _interfaceFields.size(); ++i) {
            if(static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(_interfaceFields[i])->isDefined(idom, it->first)) {
              _valueG[i][idom].at(it->first).replace(&array[pos]);
              (*static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(_interfaceFields[i]))[idom].at(it->first).setValues(_valueG[i][idom].at(it->first));
              pos += _valueG[i][idom].at(it->first).size();
            }
          }
        }
      }
      VecRestoreArray(Y, &array);

      // SolveVolumePDE:
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->assemble();
        _volume[idom]->solve();
      }

      MatDestroy(&A);
      VecDestroy(&X);
      VecDestroy(&Y);

      time.tock();
      return time;
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field, const std::string &format, const std::string &path)
    {
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->save(field[idom], format, path);
      }
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &field, const std::string &format, const std::string &path)
    {
      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          it->second->save(field[idom].at(it->first), format, path);
        }
      }
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const gmshfem::function::ScalarFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &name, const std::string &format, const std::string &path)
    {
      for(unsigned int i = 0; i < _volume.size(); ++i) {
        initializeFunctionForCopy(function, i);
        gmshfem::function::ScalarFunction< T_Scalar > functionCopy(function.copy());
        _volume[i]->save(functionCopy, domain(i), name + "_" + std::to_string(i), format, path);
      }
    }
  
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const gmshfem::function::VectorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &name, const std::string &format, const std::string &path)
    {
      for(unsigned int i = 0; i < _volume.size(); ++i) {
        initializeFunctionForCopy(function, i);
        gmshfem::function::VectorFunction< T_Scalar > functionCopy(function.copy());
        _volume[i]->save(functionCopy, domain(i), name + "_" + std::to_string(i), format, path);
      }
    }
  
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const gmshfem::function::TensorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &name, const std::string &format, const std::string &path)
    {
      for(unsigned int i = 0; i < _volume.size(); ++i) {
        initializeFunctionForCopy(function, i);
        gmshfem::function::TensorFunction< T_Scalar > functionCopy(function.copy());
        _volume[i]->save(functionCopy, domain(i), name + "_" + std::to_string(i), format, path);
      }
    }

    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const gmshfem::function::ScalarFunction< T_Scalar > &function, const domain::InterfaceDomain &domain, const std::string &name, const std::string &format, const std::string &path)
    {
      for(unsigned int i = 0; i < _surface.size(); ++i) {
        for(auto it = _surface[i].begin(); it != _surface[i].end(); ++it) {
          const unsigned int j = it->first;
          initializeFunctionForCopy(function, i, j);
          gmshfem::function::ScalarFunction< T_Scalar > functionCopy(function.copy());
          it->second->save(functionCopy, domain(i, j), name + "_" + std::to_string(i) + "_" + std::to_string(j), format, path);
        }
      }
    }
  
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const gmshfem::function::VectorFunction< T_Scalar > &function, const domain::InterfaceDomain &domain, const std::string &name, const std::string &format, const std::string &path)
    {
      for(unsigned int i = 0; i < _surface.size(); ++i) {
        for(auto it = _surface[i].begin(); it != _surface[i].end(); ++it) {
          const unsigned int j = it->first;
          initializeFunctionForCopy(function, i, j);
          gmshfem::function::VectorFunction< T_Scalar > functionCopy(function.copy());
          it->second->save(functionCopy, domain(i, j), name + "_" + std::to_string(i) + "_" + std::to_string(j), format, path);
        }
      }
    }
  
    template< class T_Scalar >
    void FormulationDDM< T_Scalar >::save(const gmshfem::function::TensorFunction< T_Scalar > &function, const domain::InterfaceDomain &domain, const std::string &name, const std::string &format, const std::string &path)
    {
      for(unsigned int i = 0; i < _surface.size(); ++i) {
        for(auto it = _surface[i].begin(); it != _surface[i].end(); ++it) {
          const unsigned int j = it->first;
          initializeFunctionForCopy(function, i, j);
          gmshfem::function::TensorFunction< T_Scalar > functionCopy(function.copy());
          it->second->save(functionCopy, domain(i, j), name + "_" + std::to_string(i) + "_" + std::to_string(j), format, path);
        }
      }
    }
    
    template< class T_Scalar >
    typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object FormulationDDM< T_Scalar >::integrate(const gmshfem::function::ScalarFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object value;
      for(unsigned int i = 0; i < _volume.size(); ++i) {
        initializeFunctionForCopy(function, i);
        gmshfem::function::ScalarFunction< T_Scalar > functionCopy(function.copy());
        value += _volume[i]->integrate(functionCopy, domain(i), integrationType);
      }
      return value;
    }
    
    template< class T_Scalar >
    typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree1 >::Object FormulationDDM< T_Scalar >::integrate(const gmshfem::function::VectorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree1 >::Object value;
      for(unsigned int i = 0; i < _volume.size(); ++i) {
        initializeFunctionForCopy(function, i);
        gmshfem::function::VectorFunction< T_Scalar > functionCopy(function.copy());
        value += _volume[i]->integrate(functionCopy, domain(i), integrationType);
      }
      return value;
    }
    
    template< class T_Scalar >
    typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree2 >::Object FormulationDDM< T_Scalar >::integrate(const gmshfem::function::TensorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &integrationType)
    {
      typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree2 >::Object value;
      for(unsigned int i = 0; i < _volume.size(); ++i) {
        initializeFunctionForCopy(function, i);
        gmshfem::function::TensorFunction< T_Scalar > functionCopy(function.copy());
        value += _volume[i]->integrate(functionCopy, domain(i), integrationType);
      }
      return value;
    }

    template< class T_Scalar >
    gmshfem::problem::Resolution< T_Scalar > &FormulationDDM< T_Scalar >::getResolution()
    {
      return _resolution;
    }

    template< class T_Scalar >
    static PetscErrorCode iterativeSolver(Mat A, Vec X, Vec Y)
    {
      FormulationDDM< T_Scalar > *formulation;
      MatShellGetContext(A, (void **)&formulation);

      PetscScalar *array;
      VecGetArray(X, &array);
      unsigned int pos = 0;
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
          for(unsigned int i = 0; i < formulation->_interfaceFields.size(); ++i) {
            if(static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[i])->isDefined(idom, it->first)) {
              formulation->_valueG[i][idom].at(it->first).replace(&array[pos]);
              (*static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[i]))[idom].at(it->first).setValues(formulation->_valueG[i][idom].at(it->first));
              pos += formulation->_valueG[i][idom].at(it->first).size();
            }
          }
        }
      }
      VecRestoreArray(X, &array);

      // SolveVolumePDE:
      for(unsigned int idom = 0; idom < formulation->_volume.size(); ++idom) {
        formulation->_volume[idom]->setRHSToZero();
        formulation->_volume[idom]->assemble();
      }

      for(unsigned int idom = 0; idom < formulation->_volume.size(); ++idom) {
        formulation->_volume[idom]->solve(true);
      }

      // SolveSurfacePDE:
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
          it->second->setRHSToZero();
          it->second->assemble();
        }
      }

      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
          it->second->solve(true);
        }
      }

      gmshfem::system::Vector< std::complex< double > > gTot;
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
          for(unsigned int i = 0; i < formulation->_interfaceFields.size(); ++i) {
            if(static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[i])->isDefined(idom, it->first)) {
              formulation->_valueG[i][idom].at(it->first) = (*static_cast< field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[i]))[idom].at(it->first).getValues();
              gTot.concatenate(formulation->_valueG[i][idom].at(it->first).getVector());
            }
          }
        }
      }
      gTot.assemblePetsc();
      VecCopy(gTot.getPetsc(), Y);
      if(formulation->_IA) {
        VecAYPX(Y, -1., X);
      }
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    static int kspPrint(KSP ksp, PetscInt it, PetscReal rnorm, void *mctx)
    {
      FormulationDDM< T_Scalar > *formulation = static_cast< FormulationDDM< T_Scalar > * >(mctx);
      formulation->_runIterationOperations(it, rnorm);
      return 0;
    }


    template class FormulationDDM< std::complex< double > >;
    //template class Formulation< std::complex< float > >;
    //template class FormulationDDM< double >;
    //template class Formulation< float >;


  } // namespace problem


} // namespace gmshddm
