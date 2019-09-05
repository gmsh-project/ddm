#ifndef H_DDMFORMULATION
#define H_DDMFORMULATION

#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"
#include "InterfaceFieldNode.h"
#include "FieldNode.h"

#include <vector>
#include <unordered_map>

#include "petsc.h"

namespace Problem
{
  
  template< class T_Scalar >
  static PetscErrorCode iterativeSolver(Mat A, Vec X, Vec Y);
  
  template< class T_Scalar >
  static int kspPrint(KSP ksp, PetscInt it, PetscReal rnorm, void *mctx);
  
  template< class T_Scalar >
  class DDMFormulation
  {
   private:
    const Topology::Graph< gmshfem::scalar::Precision< T_Scalar > > *const _graph;
    gmshfem::problem::Resolution< T_Scalar > _resolution;
    std::vector< gmshfem::problem::Formulation< T_Scalar > * > _volume;
    std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > _surface;
    gmshfem::field::FieldInterface< T_Scalar > *_interfaceField;
    bool _physicalCommutator;
    bool _artificialCommutator;
    bool _IA;
    std::vector< std::unordered_map< unsigned int, gmshfem::dofs::DofsValueVector< T_Scalar > > > _valueG;
  
    const Fields::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > *_fieldU; // for debug
  
   public:
    DDMFormulation(const Topology::Graph< gmshfem::scalar::Precision< T_Scalar > > &graph);
    ~DDMFormulation();
  
    const gmshfem::function::ScalarFunction< T_Scalar > physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
    const gmshfem::function::ScalarFunction< T_Scalar > artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
  
    void setInterfaceField(gmshfem::field::FieldInterface< T_Scalar > *interfaceField);
  
    void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  
    void volumeGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void volumeGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  
    void interfaceGalerkin(const gmshfem::function::ScalarFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void interfaceGalerkin(const gmshfem::function::VectorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void interfaceGalerkin(const gmshfem::function::TensorFunction< T_Scalar > &functionI, const gmshfem::function::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  
    gmshfem::common::Timer solve(const std::string &solver);
  
    gmshfem::common::Timer post();
  
    void save(const Fields::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field, const std::string &format = "msh", const std::string &path = "");
    void save(const Fields::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &field, const std::string &format = "msh", const std::string &path = "");
    void save(const gmshfem::function::ScalarFunction< T_Scalar > &function, const Topology::DDMDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &name, const std::string &format = "msh",  const std::string &path = "");
    void save(const gmshfem::function::ScalarFunction< T_Scalar > &function, const Topology::DDMInterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain, const std::string &name, const std::string &format = "msh",  const std::string &path = "");
  
    gmshfem::problem::Resolution< T_Scalar > &getResolution();
  
    friend PetscErrorCode iterativeSolver< T_Scalar >(Mat A, Vec X, Vec Y);
    friend int kspPrint< T_Scalar >(KSP ksp, PetscInt it, PetscReal rnorm, void *mctx);
  
    void setU(const Fields::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > *field) { _fieldU = field; }; // for debug
  };


} // namespace Problem


#endif // H_DDMFORMULATION
