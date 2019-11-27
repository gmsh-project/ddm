#ifndef H_FORMULATIONDDM
#define H_FORMULATIONDDM

#include "Formulation.h"
#include "InterfaceField.h"
#include "Resolution.h"
#include "VolumeField.h"

typedef struct _p_Mat* Mat;
typedef struct _p_Vec* Vec;
typedef struct _p_KSP* KSP;

#include <unordered_map>
#include <vector>

namespace gmshddm
{


  namespace problem
  {

    template< class T_Scalar >
    static int iterativeSolver(Mat A, Vec X, Vec Y);

    template< class T_Scalar >
    static int kspPrint(KSP ksp, int it, double rnorm, void *mctx);

    template< class T_Scalar >
    class FormulationDDM
    {
     private:
      gmshfem::problem::Resolution< T_Scalar > *const _resolution;
      const std::string _name;
      std::vector< gmshfem::problem::Formulation< T_Scalar > > _volume;
      std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > > > _surface;
      std::vector< gmshfem::field::FieldInterface< T_Scalar > * > _interfaceFields;

      gmshfem::scalar::Precision< T_Scalar > _r0Norm;
      bool _physicalCommutator;
      bool _artificialCommutator;
      bool _IA;
      
     protected:
      void _runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm);

     public:
      FormulationDDM(const std::string &name, gmshfem::problem::Resolution< T_Scalar > &resolution, const std::vector< std::vector< unsigned int > > &topology);
      ~FormulationDDM();

      const gmshfem::function::ScalarFunction< T_Scalar > physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
      const gmshfem::function::ScalarFunction< T_Scalar > artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);

      void addInterfaceField(gmshfem::field::FieldInterface< T_Scalar > &interfaceField);
      
      unsigned int galerkin(const unsigned int i, const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::VectorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      unsigned int galerkin(const unsigned int i, const unsigned int j, const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::TensorFunction< T_Scalar > &functionJ, const gmshfem::domain::Domain &domain, const std::string &integrationType);
      
      gmshfem::common::Timer solve(const std::string &solver, const double tolerance = 1e-6, const int iterMax = 1000);

      friend int iterativeSolver< T_Scalar >(Mat A, Vec X, Vec Y);
      friend int kspPrint< T_Scalar >(KSP ksp, int it, double rnorm, void *mctx);
    };


  } // namespace problem


} // namespace gmshddm

#endif // H_FORMULATIONDDM
