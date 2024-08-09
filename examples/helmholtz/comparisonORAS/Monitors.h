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
  gmshfem::function::ScalarFunction < std::complex< double >> field;
  gmshfem::field::DistributedField< std::complex< double >, gmshfem::field::Form::Form0 > &UnknownField;
  double normSol;
  gmshfem::problem::Formulation< std::complex< double > > &formulation;
  std::unique_ptr< gmshfem::common::CSVio > file;

 public:
  MonitorL2Error(const std::string &name, gmshfem::domain::Domain dom, gmshfem::function::ScalarFunction < std::complex< double >> field, gmshfem::field::DistributedField< std::complex< double >, gmshfem::field::Form::Form0 > &UnknownField, gmshfem::problem::Formulation< std::complex< double > > &form);

  virtual PetscErrorCode Monitor(KSP ksp, PetscInt n, PetscReal rnorm);
};

class MonitorL2ErrorOSM : public gmshfem::system::AbstractMonitor
{

 private:
  gmshfem::domain::Domain dom;
  gmshfem::function::ScalarFunction < std::complex< double >> truth;
  gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > &toEvaluate;
  double normSol;
  gmshddm::problem::Formulation< std::complex< double > > &formulation;
  gmshddm::field::SubdomainField< std::complex< double >, gmshfem::field::Form::Form0 > &u;
  std::unique_ptr< gmshfem::common::CSVio > file;
    std::vector<Vec> intermediates;

 public:
  MonitorL2ErrorOSM(const std::string &name, gmshfem::domain::Domain dom, gmshfem::function::ScalarFunction < std::complex< double >> truth, gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > &field, gmshddm::problem::Formulation< std::complex< double > > &formulation, gmshddm::field::SubdomainField< std::complex< double >, gmshfem::field::Form::Form0 >& u);
  ~MonitorL2ErrorOSM();
  virtual PetscErrorCode Monitor(KSP ksp, PetscInt n, PetscReal rnorm);
};