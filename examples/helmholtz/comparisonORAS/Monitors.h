#include <PetscInterface.h>
#include <algorithm>
#include <chrono>
#include <gmsh.h>
#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshddm/InterfaceField.h>
#include <gmshddm/Solvers.h>
#include <gmshddm/SubdomainField.h>
#include <gmshfem/CSVio.h>
#include <gmshfem/DistributedField.h>
#include <gmshfem/Formulation.h>
#include <gmshfem/GmshFem.h>
#include <gmshfem/MatrixFactory.h>
#include <gmshfem/Solver.h>
#include <gmshfem/SolverMonitor.h>
#include <gmshfem/VectorFactory.h>
#include <thread>

class MonitorL2Error : public gmshfem::system::AbstractMonitor
{

 private:
  gmshfem::domain::Domain dom;
  gmshfem::function::ScalarFunction < PetscScalar> field;
  gmshfem::field::DistributedField< PetscScalar, gmshfem::field::Form::Form0 > &UnknownField;
  double normSol;
  gmshfem::problem::Formulation< PetscScalar > &formulation;
  std::unique_ptr< gmshfem::common::CSVio > file;

 public:
  MonitorL2Error(const std::string &name, gmshfem::domain::Domain dom, gmshfem::function::ScalarFunction < PetscScalar> field, gmshfem::field::DistributedField< PetscScalar, gmshfem::field::Form::Form0 > &UnknownField, gmshfem::problem::Formulation< PetscScalar > &form);

  virtual PetscErrorCode Monitor(KSP ksp, PetscInt n, PetscReal rnorm);
};

class MonitorL2ErrorOSM : public gmshfem::system::AbstractMonitor
{

 private:
  gmshfem::domain::Domain dom;
  gmshfem::function::ScalarFunction < PetscScalar> truth;
  gmshfem::field::Field< PetscScalar, gmshfem::field::Form::Form0 > &toEvaluate;
  double normSol;
  gmshddm::problem::Formulation< PetscScalar > &formulation;
  gmshddm::field::SubdomainField< PetscScalar, gmshfem::field::Form::Form0 > &u;
  std::unique_ptr< gmshfem::common::CSVio > file;
    std::vector<Vec> intermediates;

 public:
  MonitorL2ErrorOSM(const std::string &name, gmshfem::domain::Domain dom, gmshfem::function::ScalarFunction < PetscScalar> truth, gmshfem::field::Field< PetscScalar, gmshfem::field::Form::Form0 > &field, gmshddm::problem::Formulation< PetscScalar > &formulation, gmshddm::field::SubdomainField< PetscScalar, gmshfem::field::Form::Form0 >& u);
  ~MonitorL2ErrorOSM();
  virtual PetscErrorCode Monitor(KSP ksp, PetscInt n, PetscReal rnorm);
};