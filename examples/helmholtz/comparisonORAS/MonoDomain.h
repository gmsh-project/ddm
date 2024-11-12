#ifndef MONODOMAIN_H
#define MONODOMAIN_H

#include <complex>
#include <vector>
#include <tuple>

#include "Mesh.h"
#include "CompleteMesh.h"
#include "PadeUtils.h"
#include "gmshfem/Field.h"
#include "gmshfem/Formulation.h"
#include "gmshfem/SaveField.h"
#include "gmshfem/GmshFem.h"


gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > solveSingleMonoDomain(
  const example::AbstractMesh &myMesh,
  gmshfem::function::ScalarFunction< std::complex< double > > k,
  int order);

gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 > solveSingleMonoDomainHABC(
  const example::CartesianBoxesMesh &myMesh,
  gmshfem::function::ScalarFunction< std::complex< double > > k,
  int order,
  PadeCoefs padeCoefs);

#endif // MONODOMAIN_H
