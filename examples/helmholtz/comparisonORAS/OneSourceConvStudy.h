#ifndef ONESOURCECONVSTUDY_H
#define ONESOURCECONVSTUDY_H

#include <optional>
#include <vector>
#include <tuple>

#include "AbstractMesh.h"
#include "Mesh.h"
#include "OO2Configs.h"
#include "PadeUtils.h"

#include <gmshfem/Field.h>
#include <gmshfem/Function.h>
#include <gmshfem/DistributedField.h>
#include <gmshfem/Formulation.h>
#include <gmshfem/Domain.h>

// Solve with ORAS for one source and compare to the given solution.
// If not provided, the solution is computed and returned. If the solution is provided,
// Nothing is returned.

std::optional< gmshfem::field::DistributedField< PetscScalar, gmshfem::field::Form::Form0 > > solveSingleORAS(
  const example::AbstractMesh &myMesh,
  gmshfem::function::ScalarFunction<PetscScalar> k,
  std::string name,
  bool taylor2,
  double alpha,
  int order,
  std::optional< gmshfem::function::ScalarFunction< PetscScalar > > sol = std::nullopt);

void solveOSMOnce(const example::AbstractMesh &myMesh,
                  gmshfem::function::ScalarFunction< PetscScalar > k,
                  std::string name,
                  bool taylor2,
                  double alpha,
                  int order,
                  int gorder,
                  gmshfem::function::ScalarFunction< PetscScalar > sol);

void solveOSMOncePade(const example::CartesianBoxesMesh &myMesh,
                  gmshfem::function::ScalarFunction<PetscScalar> k,
                  const PadeCoefs &config,
                  int order,
                  int gorder,
                  gmshfem::function::ScalarFunction< PetscScalar > sol);


#endif // ONESOURCECONVSTUDY_H
