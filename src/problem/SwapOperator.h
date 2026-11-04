// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_SWAPOPERATOR
#define H_GMSHDDM_SWAPOPERATOR

#include <petsc.h>

namespace gmshddm
{
  namespace problem
  {

    /// Build a MatShell swap operator wrapping the given VecScatter.
    /// The scatter must map g(i,j) -> g(j,i).  Destroys *out if non-null.
    /// Supports MatMult (single-RHS) and MatMatMult (multi-RHS via strided SF).
    PetscErrorCode buildSwapOperator(VecScatter scatter, PetscInt localSize, Mat *out);

  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_SWAPOPERATOR
