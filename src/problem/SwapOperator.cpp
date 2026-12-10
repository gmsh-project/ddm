// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "SwapOperator.h"
#include "GPUBackend.h"
#include "gmshddmDefines.h"

namespace {
  struct SwapCtx {
    VecScatter scatter;         // the base globalInterfaceScatter (not owned)
    VecScatter stridedScatter;  // cached strided SF for multi-RHS
    PetscInt cachedNcols;       // number of columns for which stridedScatter is valid
    PetscInt localSize;         // local G size (leading dimension for dense mats)
  };

  static PetscErrorCode swapMatMult(Mat S, Vec x, Vec y)
  {
    PetscFunctionBeginUser;
    SwapCtx *ctx;
    PetscCall(MatShellGetContext(S, (void **)&ctx));
    PetscCall(VecScatterBegin(ctx->scatter, x, y, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(ctx->scatter, x, y, INSERT_VALUES, SCATTER_FORWARD));
    PetscFunctionReturn(0);
  }

  static PetscErrorCode swapMatDestroy(Mat S)
  {
    PetscFunctionBeginUser;
    SwapCtx *ctx;
    PetscCall(MatShellGetContext(S, (void **)&ctx));
    if(ctx) {
      if(ctx->stridedScatter) {
        PetscCall(VecScatterDestroy(&ctx->stridedScatter));
      }
      delete ctx;
    }
    PetscFunctionReturn(0);
  }

  // Rebuilt only when the number of columns changes
  static PetscErrorCode stridedScatterFor(SwapCtx *ctx, PetscInt ncols)
  {
    PetscFunctionBeginUser;
    if(ncols != ctx->cachedNcols) {
      if(ctx->stridedScatter) {
        PetscCall(VecScatterDestroy(&ctx->stridedScatter));
      }
      PetscCall(PetscSFCreateStridedSF(ctx->scatter, ncols, ctx->localSize, ctx->localSize, &ctx->stridedScatter));
      ctx->cachedNcols = ncols;
    }
    PetscFunctionReturn(0);
  }

  static PetscErrorCode swapMatMatMultNumeric(Mat S, Mat X, Mat Y, void *)
  {
    PetscFunctionBeginUser;
    SwapCtx *ctx;
    PetscCall(MatShellGetContext(S, (void **)&ctx));

    PetscInt ncols;
    PetscCall(MatGetSize(X, NULL, &ncols));
    PetscCall(stridedScatterFor(ctx, ncols));

    const PetscScalar *xArray;
    PetscScalar *yArray;
    PetscCall(MatDenseGetArrayRead(X, &xArray));
    PetscCall(MatDenseGetArray(Y, &yArray));

    PetscCall(PetscSFBcastBegin(ctx->stridedScatter, MPIU_SCALAR, xArray, yArray, MPI_REPLACE));
    PetscCall(PetscSFBcastEnd(ctx->stridedScatter, MPIU_SCALAR, xArray, yArray, MPI_REPLACE));

    PetscCall(MatDenseRestoreArrayRead(X, &xArray));
    PetscCall(MatDenseRestoreArray(Y, &yArray));

    PetscFunctionReturn(0);
  }
} // anonymous namespace

PetscErrorCode gmshddm::problem::buildSwapOperator(VecScatter scatter, PetscInt localSize, Mat *out)
{
  PetscFunctionBeginUser;
  if(*out) {
    PetscCall(MatDestroy(out));
  }

  auto *ctx = new SwapCtx{scatter, nullptr, 0, localSize};

  PetscCall(MatCreateShell(MPI_COMM_WORLD, localSize, localSize,
                           PETSC_DETERMINE, PETSC_DETERMINE, ctx, out));
  PetscCall(MatShellSetOperation(*out, MATOP_MULT,
                                 (void (*)(void))&swapMatMult));
  PetscCall(MatShellSetOperation(*out, MATOP_MULT_TRANSPOSE,
                                 (void (*)(void))&swapMatMult));
  PetscCall(MatShellSetOperation(*out, MATOP_MAT_MULT_NUMERIC,
                                 (void (*)(void))&swapMatMatMultNumeric));
  PetscCall(MatShellSetOperation(*out, MATOP_MAT_TRANSPOSE_MULT_NUMER,
                                 (void (*)(void))&swapMatMatMultNumeric));
  PetscCall(MatShellSetOperation(*out, MATOP_DESTROY,
                                 (void (*)(void))&swapMatDestroy));

  PetscFunctionReturn(0);
}

PetscErrorCode gmshddm::problem::swapColumnsInto(Mat S, Mat g, Vec y)
{
  PetscFunctionBeginUser;
  SwapCtx *ctx;
  PetscCall(MatShellGetContext(S, (void **)&ctx));
  PetscInt ncols;
  PetscCall(MatGetSize(g, NULL, &ncols));
#ifdef USE_CUDA
  // The strided SF cost 75 ms per iteration on lucia (4:13000, 32 RHS), the transposed exchange 55 ms
  Mat gDev = g;
  if(!isDeviceDense(g)) {
    PetscCall(deviceDenseLike(g, &gDev));
    PetscCall(copyDense(g, gDev));
  }
  const PetscScalar *ga;
  PetscMemType gm;
  PetscCall(MatDenseGetArrayReadAndMemType(gDev, &ga, &gm));
  PetscCall(sfBcastColumnsTransposed(ctx->scatter, ctx->localSize, ncols, ga, y));
  PetscCall(MatDenseRestoreArrayReadAndMemType(gDev, &ga));
  if(gDev != g) PetscCall(MatDestroy(&gDev));
#else
  PetscCall(stridedScatterFor(ctx, ncols));
  const PetscScalar *ga;
  PetscScalar *ya;
  PetscMemType gm, ym;
  PetscCall(MatDenseGetArrayReadAndMemType(g, &ga, &gm));
  PetscCall(VecGetArrayAndMemType(y, &ya, &ym));
  PetscCall(PetscSFBcastWithMemTypeBegin(ctx->stridedScatter, MPIU_SCALAR, gm, ga, ym, ya, MPI_REPLACE));
  PetscCall(PetscSFBcastEnd(ctx->stridedScatter, MPIU_SCALAR, ga, ya, MPI_REPLACE));
  PetscCall(VecRestoreArrayAndMemType(y, &ya));
  PetscCall(MatDenseRestoreArrayReadAndMemType(g, &ga));
#endif
  PetscFunctionReturn(0);
}
