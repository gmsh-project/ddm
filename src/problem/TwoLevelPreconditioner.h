// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_TWOLEVELPRECONDITIONER
#define H_GMSHDDM_TWOLEVELPRECONDITIONER

#include <petsc.h>

namespace gmshddm
{
  namespace problem
  {

    /// Composition used to combine the identity (one-level) correction with
    /// the Galerkin coarse correction Q = Z (Z^T A Z)^{-1} Z^T.
    enum class TwoLevelCorrection
    {
      Additive,
      FineThenCoarse,
      CoarseThenFine
    };

    /// Human-readable name used in diagnostics and PETSc PC views.
    const char *twoLevelCorrectionName(TwoLevelCorrection correction);

    /// Configure `pc` as a two-level coarse-correction preconditioner (a
    /// PCSHELL) for the fine operator A using the coarse space Z.
    ///
    /// A is the matrix-free DDM operator (a MatShell applying I - A_ddm), m x m.
    /// Z is a dense coarse-space basis, m x nc (rows partitioned like A's vectors).
    /// The Galerkin coarse operator E = Z^T A Z (nc x nc) is formed and LU-factored
    /// redundantly on every rank. `correction` selects one of
    ///
    ///   Additive:       M^{-1} r = r + Qr,
    ///   FineThenCoarse: M^{-1} r = r + Q(r - Ar),
    ///   CoarseThenFine: M^{-1} r = Qr + (r - AQr).
    ///
    /// Z is borrowed (not owned): it must outlive the PC. All other objects are owned
    /// by the shell and released by its destroy callback.
    PetscErrorCode buildTwoLevelPC(
        PC pc, Mat A, Mat Z,
        TwoLevelCorrection correction = TwoLevelCorrection::FineThenCoarse);

  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_TWOLEVELPRECONDITIONER
