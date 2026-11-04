// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "TwoLevelPreconditioner.h"

#include <vector>

namespace {
  using gmshddm::problem::TwoLevelCorrection;

  struct TwoLevelCtx {
    Mat Z;         // coarse space, m x nc (borrowed, not owned)
    Mat A;         // fine operator I - A_ddm, m x m MatShell (borrowed, not owned)
    Mat E;         // Z^T A Z, nc x nc SEQDENSE, LU-factored in place (owned)
    Vec rc, ec;    // coarse work vectors, size nc, on PETSC_COMM_SELF (owned)
    Vec work;      // fine-space work vector, size m (owned)
    PetscInt nc;   // number of coarse basis vectors
    TwoLevelCorrection correction;
  };

  static PetscErrorCode applyOperatorToBasis(Mat A, Mat Z, Mat *image)
  {
    PetscFunctionBeginUser;
    PetscInt globalRows, localRows, columns;
    PetscCall(MatGetSize(Z, &globalRows, &columns));
    PetscCall(MatGetLocalSize(Z, &localRows, NULL));
    PetscCall(MatCreateDense(PetscObjectComm((PetscObject)Z), localRows, PETSC_DECIDE,
                             globalRows, columns, NULL, image));
    for(PetscInt column = 0; column < columns; ++column) {
      Vec basisColumn, imageColumn;
      PetscCall(MatDenseGetColumnVecRead(Z, column, &basisColumn));
      PetscCall(MatDenseGetColumnVecWrite(*image, column, &imageColumn));
      PetscCall(MatMult(A, basisColumn, imageColumn));
      PetscCall(MatDenseRestoreColumnVecWrite(*image, column, &imageColumn));
      PetscCall(MatDenseRestoreColumnVecRead(Z, column, &basisColumn));
    }
    PetscFunctionReturn(0);
  }

  static PetscErrorCode buildFactoredCoarseOperator(Mat Z, Mat operatorImage, Mat *coarse)
  {
    PetscFunctionBeginUser;
    PetscInt localRows, columns;
    PetscCall(MatGetLocalSize(Z, &localRows, NULL));
    PetscCall(MatGetSize(Z, NULL, &columns));

    const PetscScalar *zArray, *imageArray;
    PetscInt zLda, imageLda;
    PetscCall(MatDenseGetArrayRead(Z, &zArray));
    PetscCall(MatDenseGetLDA(Z, &zLda));
    PetscCall(MatDenseGetArrayRead(operatorImage, &imageArray));
    PetscCall(MatDenseGetLDA(operatorImage, &imageLda));

    // Column-major redundant representation of E = Z^T A Z.
    std::vector< PetscScalar > entries(
        static_cast< size_t >(columns) * columns, 0.0);
    for(PetscInt column = 0; column < columns; ++column) {
      const PetscScalar *imageColumn = imageArray + column * imageLda;
      for(PetscInt row = 0; row < columns; ++row) {
        const PetscScalar *basisColumn = zArray + row * zLda;
        PetscScalar value = 0.0;
        for(PetscInt i = 0; i < localRows; ++i)
          value += basisColumn[i] * imageColumn[i];
        entries[static_cast< size_t >(column) * columns + row] = value;
      }
    }
    PetscCall(MatDenseRestoreArrayRead(operatorImage, &imageArray));
    PetscCall(MatDenseRestoreArrayRead(Z, &zArray));

    if(columns > 0)
      PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, entries.data(),
                                 static_cast< PetscMPIInt >(columns) * columns,
                                 MPIU_SCALAR, MPI_SUM,
                                 PetscObjectComm((PetscObject)Z)));

    PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, columns, columns, NULL, coarse));
    PetscScalar *coarseArray;
    PetscCall(MatDenseGetArrayWrite(*coarse, &coarseArray));
    PetscCall(PetscArraycpy(coarseArray, entries.data(), entries.size()));
    PetscCall(MatDenseRestoreArrayWrite(*coarse, &coarseArray));
    PetscCall(MatAssemblyBegin(*coarse, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(*coarse, MAT_FINAL_ASSEMBLY));

    MatFactorInfo info;
    PetscCall(MatFactorInfoInitialize(&info));
    PetscCall(MatLUFactor(*coarse, NULL, NULL, &info));
    PetscFunctionReturn(0);
  }

  /// Apply Q = Z (Z^T A Z)^{-1} Z^T. The coarse solve is redundant: every
  /// process owns the same factored E and coarse vectors.
  static PetscErrorCode applyCoarseProjection(TwoLevelCtx &ctx, Vec source, Vec target)
  {
    PetscFunctionBeginUser;
    PetscInt mloc;
    PetscCall(VecGetLocalSize(source, &mloc));

    const PetscScalar *sourceArray;
    PetscCall(VecGetArrayRead(source, &sourceArray));
    const PetscScalar *zArr;
    PetscInt ldaZ;
    PetscCall(MatDenseGetArrayRead(ctx.Z, &zArr));
    PetscCall(MatDenseGetLDA(ctx.Z, &ldaZ));

    std::vector< PetscScalar > coarseResidual(ctx.nc, 0.0);
    for(PetscInt a = 0; a < ctx.nc; ++a) {
      const PetscScalar *zCol = zArr + a * ldaZ;
      PetscScalar s = 0.0;
      for(PetscInt i = 0; i < mloc; ++i) s += zCol[i] * sourceArray[i];
      coarseResidual[a] = s;
    }
    if(ctx.nc > 0)
      PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, coarseResidual.data(),
                                 static_cast< PetscMPIInt >(ctx.nc), MPIU_SCALAR, MPI_SUM,
                                 PetscObjectComm((PetscObject)ctx.Z)));

    PetscScalar *rcv;
    PetscCall(VecGetArray(ctx.rc, &rcv));
    for(PetscInt a = 0; a < ctx.nc; ++a) rcv[a] = coarseResidual[a];
    PetscCall(VecRestoreArray(ctx.rc, &rcv));
    PetscCall(MatSolve(ctx.E, ctx.rc, ctx.ec));

    const PetscScalar *ecv;
    PetscCall(VecGetArrayRead(ctx.ec, &ecv));
    PetscScalar *targetArray;
    PetscCall(VecGetArray(target, &targetArray));
    for(PetscInt i = 0; i < mloc; ++i) {
      PetscScalar value = 0.0;
      for(PetscInt a = 0; a < ctx.nc; ++a) value += zArr[a * ldaZ + i] * ecv[a];
      targetArray[i] = value;
    }
    PetscCall(VecRestoreArray(target, &targetArray));
    PetscCall(VecRestoreArrayRead(ctx.ec, &ecv));
    PetscCall(MatDenseRestoreArrayRead(ctx.Z, &zArr));
    PetscCall(VecRestoreArrayRead(source, &sourceArray));
    PetscFunctionReturn(0);
  }

  static PetscErrorCode twoLevelApply(PC pc, Vec r, Vec y)
  {
    PetscFunctionBeginUser;
    TwoLevelCtx *ctx;
    PetscCall(PCShellGetContext(pc, (void **)&ctx));

    switch(ctx->correction) {
    case TwoLevelCorrection::Additive:
      PetscCall(applyCoarseProjection(*ctx, r, y));
      PetscCall(VecAXPY(y, 1.0, r));
      break;

    case TwoLevelCorrection::FineThenCoarse:
      // work = r - Ar; y = r + Q work.
      PetscCall(MatMult(ctx->A, r, ctx->work));
      PetscCall(VecAYPX(ctx->work, -1.0, r));
      PetscCall(applyCoarseProjection(*ctx, ctx->work, y));
      PetscCall(VecAXPY(y, 1.0, r));
      break;

    case TwoLevelCorrection::CoarseThenFine:
      // y = Qr; work = Ay; y = y + (r - work).
      PetscCall(applyCoarseProjection(*ctx, r, y));
      PetscCall(MatMult(ctx->A, y, ctx->work));
      PetscCall(VecAXPY(y, 1.0, r));
      PetscCall(VecAXPY(y, -1.0, ctx->work));
      break;
    }
    PetscFunctionReturn(0);
  }

  static PetscErrorCode twoLevelDestroy(PC pc)
  {
    PetscFunctionBeginUser;
    TwoLevelCtx *ctx;
    PetscCall(PCShellGetContext(pc, (void **)&ctx));
    if(ctx) {
      if(ctx->E) PetscCall(MatDestroy(&ctx->E));
      if(ctx->rc) PetscCall(VecDestroy(&ctx->rc));
      if(ctx->ec) PetscCall(VecDestroy(&ctx->ec));
      if(ctx->work) PetscCall(VecDestroy(&ctx->work));
      delete ctx;
    }
    PetscFunctionReturn(0);
  }
} // anonymous namespace

const char *gmshddm::problem::twoLevelCorrectionName(TwoLevelCorrection correction)
{
  switch(correction) {
  case TwoLevelCorrection::Additive: return "additive coarse correction";
  case TwoLevelCorrection::FineThenCoarse: return "fine-then-coarse correction";
  case TwoLevelCorrection::CoarseThenFine: return "coarse-then-fine correction";
  }
  return "unknown";
}

PetscErrorCode gmshddm::problem::buildTwoLevelPC(
    PC pc, Mat A, Mat Z, TwoLevelCorrection correction)
{
  PetscFunctionBeginUser;

  PetscInt nc;
  PetscCall(MatGetSize(Z, NULL, &nc));

  auto *ctx = new TwoLevelCtx{Z, A, nullptr, nullptr, nullptr, nullptr, nc, correction};

  Mat operatorImage;
  PetscCall(applyOperatorToBasis(A, Z, &operatorImage));
  PetscCall(buildFactoredCoarseOperator(Z, operatorImage, &ctx->E));
  PetscCall(MatDestroy(&operatorImage));

  PetscCall(VecCreateSeq(PETSC_COMM_SELF, nc, &ctx->rc));
  PetscCall(VecDuplicate(ctx->rc, &ctx->ec));
  PetscCall(MatCreateVecs(A, &ctx->work, NULL));

  PetscCall(PCSetType(pc, PCSHELL));
  PetscCall(PCShellSetContext(pc, ctx));
  PetscCall(PCShellSetApply(pc, twoLevelApply));
  PetscCall(PCShellSetDestroy(pc, twoLevelDestroy));
  PetscCall(PCShellSetName(pc, twoLevelCorrectionName(correction)));

  PetscFunctionReturn(0);
}
