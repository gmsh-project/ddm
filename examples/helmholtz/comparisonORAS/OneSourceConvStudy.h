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

std::optional< gmshfem::field::DistributedField< std::complex< double >, gmshfem::field::Form::Form0 > > solveSingleORAS(
  const example::AbstractMesh &myMesh,
  gmshfem::function::ScalarFunction<std::complex<double>> k,
  int order,
  std::optional< gmshfem::function::ScalarFunction< std::complex< double > > > sol = std::nullopt);

void solveOSMOnce(const example::AbstractMesh &myMesh,
                  gmshfem::function::ScalarFunction<std::complex<double>> k,
                  const AbstractOO2Config &config,
                  int order,
                  int gorder,
                  gmshfem::function::ScalarFunction< std::complex< double > > sol);

void solveOSMOncePade(const example::CartesianBoxesMesh &myMesh,
                  gmshfem::function::ScalarFunction<std::complex<double>> k,
                  const PadeCoefs &config,
                  int order,
                  int gorder,
                  gmshfem::function::ScalarFunction< std::complex< double > > sol);


#endif // ONESOURCECONVSTUDY_H
