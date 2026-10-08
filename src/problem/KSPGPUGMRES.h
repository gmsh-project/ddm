// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_KSPGPUGMRES
#define H_GMSHDDM_KSPGPUGMRES

#include <petscksp.h>

namespace gmshddm
{
  namespace problem
  {
    // Pseudo-block GMRES for KSPMatSolve whose Krylov basis stays on the GPU : the columns run
    // independent Arnoldi processes, but the operator is applied to all of them at once.
    // Registered as "gpugmres" (-ddm_ksp_type gpugmres), restart with -ddm_ksp_gmres_restart
    // (or -ksp_gmres_restart, like the single RHS solver).
    PetscErrorCode KSPGPUGMRESRegister();

    // Y = A X for a whole block of columns (X and Y are GPU dense matrices). Without it, the
    // operator is applied one column at a time with MatMult.
    using KSPGPUGMRESBlockOperator = int (*)(Mat A, Mat X, Mat Y);
    PetscErrorCode KSPGPUGMRESSetBlockOperator(KSP ksp, KSPGPUGMRESBlockOperator op);

  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_KSPGPUGMRES
