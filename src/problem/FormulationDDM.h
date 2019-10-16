#ifndef H_FORMULATIONDDM
#define H_FORMULATIONDDM

#include "Formulation.h"
#include "InterfaceField.h"
#include "Resolution.h"
#include "VolumeField.h"

#include "petsc.h"

#include <unordered_map>
#include <vector>

namespace gmshddm
{


  namespace problem
  {

    template< class T_Scalar >
    static PetscErrorCode iterativeSolver(Mat A, Vec X, Vec Y);

    template< class T_Scalar >
    static int kspPrint(KSP ksp, PetscInt it, PetscReal rnorm, void *mctx);

    template< class T_Scalar >
    class FormulationDDM
    {
     private:
      gmshfem::problem::Resolution< T_Scalar > _resolution;
      std::vector< gmshfem::problem::Formulation< T_Scalar > * > _volume;
      std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > _surface;
      std::vector< gmshfem::field::FieldInterface< T_Scalar > * > _interfaceFields;
      bool _physicalCommutator;
      bool _artificialCommutator;
      bool _IA;
      std::vector< std::vector< std::unordered_map< unsigned int, gmshfem::dofs::DofsValueVector< T_Scalar > > > > _valueG;
      gmshfem::scalar::Precision< T_Scalar > _r0Norm;
      //std::vector< gmshfem::post::PostInterface
      
     protected:
      void _runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm);

     public:
      FormulationDDM(const std::vector< std::vector< unsigned int > > &topology);
      ~FormulationDDM();

      const gmshfem::function::ScalarFunction< T_Scalar > physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
      const gmshfem::function::ScalarFunction< T_Scalar > artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);

      void addInterfaceField(gmshfem::field::FieldInterface< T_Scalar > *interfaceField);

      void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);

      void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);

      void interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::VolumeDomain &domain, const std::string &integrationType);
      
      void interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);
      void interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const domain::InterfaceDomain &domain, const std::string &integrationType);

      gmshfem::common::Timer solve(const std::string &solver, const double tolerance = 1e-6, const int iterMax = 1000);

      void save(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field, const std::string &format = "msh", const std::string &path = "");
      void save(const field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &field, const std::string &format = "msh", const std::string &path = "");
      void save(const gmshfem::function::ScalarFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &name, const std::string &format = "msh", const std::string &path = "");
      void save(const gmshfem::function::VectorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &name, const std::string &format = "msh", const std::string &path = "");
      void save(const gmshfem::function::TensorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &name, const std::string &format = "msh", const std::string &path = "");
      void save(const gmshfem::function::ScalarFunction< T_Scalar > &function, const domain::InterfaceDomain &domain, const std::string &name, const std::string &format = "msh", const std::string &path = "");
      void save(const gmshfem::function::VectorFunction< T_Scalar > &function, const domain::InterfaceDomain &domain, const std::string &name, const std::string &format = "msh", const std::string &path = "");
      void save(const gmshfem::function::TensorFunction< T_Scalar > &function, const domain::InterfaceDomain &domain, const std::string &name, const std::string &format = "msh", const std::string &path = "");
    
      typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object integrate(const gmshfem::function::ScalarFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &integrationType);
      typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree1 >::Object integrate(const gmshfem::function::VectorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &integrationType);
      typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree2 >::Object integrate(const gmshfem::function::TensorFunction< T_Scalar > &function, const domain::VolumeDomain &domain, const std::string &integrationType);

      gmshfem::problem::Resolution< T_Scalar > &getResolution();

      friend PetscErrorCode iterativeSolver< T_Scalar >(Mat A, Vec X, Vec Y);
      friend int kspPrint< T_Scalar >(KSP ksp, PetscInt it, PetscReal rnorm, void *mctx);
    };


  } // namespace problem


} // namespace gmshddm

#endif // H_FORMULATIONDDM
