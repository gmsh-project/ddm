// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_KSPGPUGMRES
#define H_GMSHDDM_KSPGPUGMRES

#include "KSPGPUBlockOperator.h"

namespace gmshddm
{
  namespace problem
  {
    // Pseudo-block GMRES for KSPMatSolve whose Krylov basis stays on the GPU : the columns run
    // independent Arnoldi processes, but the operator is applied to all of them at once.
    // Registered as "gpugmres" (-ddm_ksp_type gpugmres), restart with -ddm_ksp_gmres_restart
    // (or -ksp_gmres_restart, like the single RHS solver). No-op without GMSHDDM_HAVE_GPUGMRES.
    PetscErrorCode KSPGPUGMRESRegister();

    // Block product used instead of column by column MatMult, see KSPGPUBlockOperator.h
    PetscErrorCode KSPGPUGMRESSetBlockOperator(KSP ksp, KSPGPUBlockOperator op);

  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_KSPGPUGMRES
