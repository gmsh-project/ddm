#ifndef H_DDMFORMULATION
#define H_DDMFORMULATION

#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"
#include "InterfaceFieldNode.h"
#include "VolumeFieldNode.h"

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
    const Topology::Graph< Scalar::Precision< T_Scalar > > *const _graph;
    Problem::Resolution< T_Scalar > _resolution;
    std::vector< Problem::Formulation< T_Scalar > * > _volume;
    std::vector< std::unordered_map< unsigned int, Problem::Formulation< T_Scalar > * > > _surface;
    Fields::FieldInterface< T_Scalar > *_interfaceField;
    bool _physicalCommutator;
    bool _artificialCommutator;
    bool _IA;
    std::vector< std::unordered_map< unsigned int, Dofs::DofsValueVector< T_Scalar > > > _valueG;
  
    const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > *_fieldU;
  
   public:
    DDMFormulation(const Topology::Graph< Scalar::Precision< T_Scalar > > &graph);
    ~DDMFormulation();
  
    const Functions::ScalarFunction< T_Scalar > physicalSource(const Functions::ScalarFunction< T_Scalar > &f);
    const Functions::ScalarFunction< T_Scalar > artificialSource(const Functions::ScalarFunction< T_Scalar > &f);
  
    void setInterfaceField(Fields::FieldInterface< T_Scalar > *interfaceField);
  
    void volumeGalerkin(const Functions::ScalarFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void volumeGalerkin(const Functions::TensorFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  
    void volumeGalerkin(const Functions::ScalarFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void volumeGalerkin(const Functions::TensorFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  
    void interfaceGalerkin(const Functions::ScalarFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void interfaceGalerkin(const Functions::VectorFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
    void interfaceGalerkin(const Functions::TensorFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  
    Common::Timer solve(const std::string &solver);
  
    Common::Timer post();
  
    void save(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field, const std::string &format = "msh", const std::string &path = "");
    void save(const Fields::InterfaceField< T_Scalar, Fields::Form::Form0 > &field, const std::string &format = "msh", const std::string &path = "");
    void save(const Functions::ScalarFunction< T_Scalar > &function, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &name, const std::string &format = "msh",  const std::string &path = "");
    void save(const Functions::ScalarFunction< T_Scalar > &function, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &name, const std::string &format = "msh",  const std::string &path = "");
  
    friend PetscErrorCode iterativeSolver< T_Scalar >(Mat A, Vec X, Vec Y);
    friend int kspPrint< T_Scalar >(KSP ksp, PetscInt it, PetscReal rnorm, void *mctx);
  
    void setU(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > *field) { _fieldU = field; };
  };


} // namespace Problem


#endif // H_DDMFORMULATION
