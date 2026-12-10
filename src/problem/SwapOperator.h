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

    /// Multi-RHS swap of the dense g (localSize x n) into y (n columns of localSize stacked), for the GPU backends.
    /// CUDA : g is copied to the device if needed and the n values of a row travel as one MPI unit.
    /// Otherwise : the strided SF of the operator, with memory-type aware arrays.
    PetscErrorCode swapColumnsInto(Mat S, Mat g, Vec y);

  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_SWAPOPERATOR
