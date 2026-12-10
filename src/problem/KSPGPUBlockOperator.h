// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_KSPGPUBLOCKOPERATOR
#define H_GMSHDDM_KSPGPUBLOCKOPERATOR

#include "gmshddmDefines.h"
#include <petscksp.h>

// Needs the device side of PETSc (cuBLAS / hipBLAS handles, device contexts)
#if (defined(USE_CUDA) && defined(PETSC_HAVE_CUDA)) || (defined(USE_HIP) && defined(PETSC_HAVE_HIP))
#define GMSHDDM_HAVE_GPUGMRES
#endif

namespace gmshddm
{
  namespace problem
  {
    // Y = A X for a whole block of columns (X and Y are GPU dense matrices). Without it, the
    // operator is applied one column at a time with MatMult.
    using KSPGPUBlockOperator = int (*)(Mat A, Mat X, Mat Y);
  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_KSPGPUBLOCKOPERATOR
