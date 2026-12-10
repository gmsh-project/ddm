// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_KSPGPUBCGS
#define H_GMSHDDM_KSPGPUBCGS

#include "KSPGPUBlockOperator.h"

namespace gmshddm
{
  namespace problem
  {
    // Pseudo-block BiCGStab for KSPMatSolve, all vectors on the GPU : 6 blocks whatever the number
    // of iterations (the GMRES basis has restart + 1), 2 operator products per iteration.
    // Registered as "gpubcgs" (-ddm_ksp_type gpubcgs). No-op without GMSHDDM_HAVE_GPUGMRES.
    PetscErrorCode KSPGPUBCGSRegister();

    // Block product used instead of column by column MatMult, see KSPGPUBlockOperator.h
    PetscErrorCode KSPGPUBCGSSetBlockOperator(KSP ksp, KSPGPUBlockOperator op);

  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_KSPGPUBCGS
