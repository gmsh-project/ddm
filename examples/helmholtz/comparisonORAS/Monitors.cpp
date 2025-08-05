#include "Monitors.h"
#include <gmshddm/MPIInterface.h>

using namespace gmshfem;
using namespace gmshfem::common;
using namespace gmshfem::problem;
using namespace gmshfem::domain;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;
using namespace gmshfem::equation;
using namespace gmshfem::msg;

MonitorL2Error::MonitorL2Error(const std::string &name, gmshfem::domain::Domain dom, gmshfem::function::ScalarFunction < PetscScalar> field, gmshfem::field::DistributedField< PetscScalar, gmshfem::field::Form::Form0 > &UnknownField, gmshfem::problem::Formulation< PetscScalar > &form) :
  dom(dom), field(field), UnknownField(UnknownField), formulation(form)
{

  auto rank = GmshFem::getMPIRank();
  if(rank == 0)
    file = std::make_unique< CSVio >("l2_error_" + name);
  normSol = GmshFem::reductionSum(real(integrate((field)*conj(field), dom, "Gauss6")));
  if(rank == 0)
    msg::info << "Initalize L2 monitor with " << normSol << msg::endl;
}

PetscErrorCode MonitorL2Error::Monitor(KSP ksp, PetscInt n, PetscReal rnorm)
{
  PetscFunctionBeginUser;
  auto MPI_Rank = GmshFem::getMPIRank();
  Vec x;
  KSPBuildSolution(ksp, nullptr, &x);
  // Note: vector x must NOT be destroyed by hand
  std::vector< PetscScalar > values(formulation.getNumberOfUnknownDof());
  formulation.getDistributedContext()->readScatteredData(values, x);
  using namespace gmshfem::post;
  formulation.setSolutionIntoFields(values);

  double normErr = gmshfem::common::GmshFem::reductionSum(real(integrate((field - UnknownField) * conj(field - UnknownField), dom, "Gauss6")));

  if(MPI_Rank == 0) {
    msg::info << "Monitor (FEM) called " << n << " and rnorm " << rnorm << ". Rel L² error is: " << sqrt(normErr / normSol) << msg::endl;
    *file << sqrt(normErr / normSol) << rnorm << gmshfem::csv::endl;
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

MonitorL2ErrorOSM::MonitorL2ErrorOSM(const std::string &name,
                                     gmshfem::domain::Domain dom,
                                     gmshfem::function::ScalarFunction< PetscScalar > truth,
                                     gmshfem::field::Field< PetscScalar, gmshfem::field::Form::Form0 > &field,
                                     gmshddm::problem::Formulation< PetscScalar > &form,
                                     gmshddm::field::SubdomainField< PetscScalar, gmshfem::field::Form::Form0 > &u) :
  dom(dom),
  truth(truth),
  toEvaluate(field),
  formulation(form),
  u(u)
{
  auto rank = GmshFem::getMPIRank();
  if(rank == 0)
    file = std::make_unique< CSVio >("l2_error_" + name);
  normSol = GmshFem::reductionSum(real(integrate((truth)*conj(truth), dom, "Gauss6")));
  if(rank == 0) {
    msg::info << "Initalize L2 monitor with " << normSol << msg::endl;
    //*file << 1.0 <<  1.0 << gmshfem::csv::endl;
  }
}

MonitorL2ErrorOSM::~MonitorL2ErrorOSM()
{
  /*auto MPI_Rank = gmshfem::common::GmshFem::getMPIRank();

  if(MPI_Rank == 0)
    msg::info << "Destroying monitor..." << msg::endl;

  unsigned i = 0;
  if(MPI_Rank == 0)
    *file << 1.0 << csv::endl;
  for(Vec v : intermediates) {
    formulation._fromPetscToFullSolution(v, true);
    ++i;

    double normErr = gmshfem::common::GmshFem::reductionSum(real(integrate((toEvaluate - truth) * conj(toEvaluate - truth), dom, "Gauss6")));
    // double normErr = (real(integrate((field - UnknownField) * conj(field - UnknownField), dom, "Gauss6")));
    // save(UnknownField, dom, "uddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(i));
    // save(field, dom, "refddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(i));
    if(MPI_Rank == 0) {
      double rnorm = 1;
      msg::info << "Monitor called " << i << " and rnorm " << rnorm << ". Rel L² error is: " << sqrt(normErr / normSol) << msg::endl;
      *file << sqrt(normErr / normSol) << csv::endl;
    }
  }*/
}

PetscErrorCode MonitorL2ErrorOSM::Monitor(KSP ksp, PetscInt n, PetscReal rnorm)
{
  PetscFunctionBeginUser;
  auto MPI_Rank = GmshFem::getMPIRank();
  Vec x;
  // Note: vector x must NOT be destroyed by hand
  PetscCall(KSPBuildSolution(ksp, nullptr, &x));
  //Vec dup;
  //PetscCall(VecDuplicate(x, &dup));
  //PetscCall(VecCopy(x, dup));
  //intermediates.push_back(dup);
  formulation.fromPetscToFullSolution(x, true);
  //  save(u.buildUnifiedField(), u.getLocalDomain(), "sol_osm_rank_" + std::to_string(gmshddm::mpi::getMPIRank()) + "_iter_" + std::to_string(n));


  double normErr = gmshfem::common::GmshFem::reductionSum(real(integrate((toEvaluate - truth) * conj(toEvaluate - truth), dom, "Gauss6")));

  if(MPI_Rank == 0) {
    msg::info << "Monitor (OSM) called " << n << " and rnorm " << rnorm << ". Rel L² error is: " << sqrt(normErr / normSol) << msg::endl;
    *file << sqrt(normErr / normSol) << rnorm << gmshfem::csv::endl;
  }

  PetscFunctionReturn(0);
}
