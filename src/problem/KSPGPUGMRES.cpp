// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "KSPGPUGMRES.h"
#include "gmshddmDefines.h"
#include "GPUBackend.h"

#include <petsc/private/kspimpl.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace gmshddm
{
  namespace problem
  {
    namespace
    {
      const char *const kspGPUGMRESName = "gpugmres";

      struct KSP_GPUGMRES {
        PetscInt restart = 30;
        KSPGPUGMRESBlockOperator blockOp = nullptr;
      };

      // One Vec per column, on the device storage of A. Their state has to be bumped by hand
      // whenever A is written through the Mat (see touch), or PETSc serves stale cached norms.
      PetscErrorCode wrapColumns(Mat A, std::vector< Vec > &cols)
      {
        PetscFunctionBegin;
        PetscInt m, M, N, lda;
        PetscCall(MatGetLocalSize(A, &m, nullptr));
        PetscCall(MatGetSize(A, &M, &N));
        PetscCall(MatDenseGetLDA(A, &lda));
        PetscScalar *array;
        PetscMemType memType;
        PetscCall(MatDenseGetArrayAndMemType(A, &array, &memType));
        cols.resize(N);
        for(PetscInt c = 0; c < N; ++c) {
#if defined(USE_CUDA)
          PetscCall(VecCreateMPICUDAWithArray(PetscObjectComm((PetscObject)A), 1, m, M, array + c * lda, &cols[c]));
#elif defined(USE_HIP)
          PetscCall(VecCreateMPIHIPWithArray(PetscObjectComm((PetscObject)A), 1, m, M, array + c * lda, &cols[c]));
#endif
        }
        PetscCall(MatDenseRestoreArrayAndMemType(A, &array));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode touch(std::vector< Vec > &cols)
      {
        PetscFunctionBegin;
        for(Vec v : cols) PetscCall(PetscObjectStateIncrease((PetscObject)v));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode applyOperator(KSP ksp, Mat in, Mat out, std::vector< Vec > &outCols)
      {
        PetscFunctionBegin;
        KSP_GPUGMRES *gm = static_cast< KSP_GPUGMRES * >(ksp->data);
        Mat A;
        PetscCall(KSPGetOperators(ksp, &A, nullptr));
        if(gm->blockOp) {
          PetscCall(gm->blockOp(A, in, out));
        }
        else {
          PetscInt N;
          PetscCall(MatGetSize(in, nullptr, &N));
          for(PetscInt c = 0; c < N; ++c) {
            Vec vin, vout;
            PetscCall(MatDenseGetColumnVecRead(in, c, &vin));
            PetscCall(MatDenseGetColumnVecWrite(out, c, &vout));
            PetscCall(MatMult(A, vin, vout));
            PetscCall(MatDenseRestoreColumnVecWrite(out, c, &vout));
            PetscCall(MatDenseRestoreColumnVecRead(in, c, &vin));
          }
        }
        PetscCall(touch(outCols));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode monitorAndTest(KSP ksp, PetscReal rnorm)
      {
        PetscFunctionBegin;
        ksp->rnorm = rnorm;
        PetscCall(KSPLogResidualHistory(ksp, rnorm));
        PetscCall(KSPMonitor(ksp, ksp->its, rnorm));
        PetscCall((*ksp->converged)(ksp, ksp->its, rnorm, &ksp->reason, ksp->cnvP));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPMatSolve_GPUGMRES(KSP ksp, Mat B, Mat X)
      {
        using Complex = std::complex< double >; // Hessenberg and rotations in double on the host
        PetscFunctionBegin;
        KSP_GPUGMRES *gm = static_cast< KSP_GPUGMRES * >(ksp->data);
        const MPI_Comm comm = PetscObjectComm((PetscObject)ksp);
        const PetscInt restart = gm->restart;
        PetscCheck(restart > 0, comm, PETSC_ERR_ARG_OUTOFRANGE, "Restart must be positive");
        {
          PC pc;
          PetscBool none;
          PetscCall(KSPGetPC(ksp, &pc));
          PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCNONE, &none));
          PetscCheck(none, comm, PETSC_ERR_SUP, "KSP gpugmres has no preconditioner support, use -pc_type none");
        }

        PetscInt m, mCols, M, p;
        PetscCall(MatGetLocalSize(B, &m, &mCols));
        PetscCall(MatGetSize(B, &M, &p));

        // B and X cross the bus once each, everything else stays on the device
        Mat Bd = B, Xd = X;
        if(!isDeviceDense(B)) {
          PetscCall(createDeviceDense(comm, m, mCols, M, p, &Bd));
          PetscCall(copyDense(B, Bd));
        }
        if(!isDeviceDense(X)) {
          PetscCall(createDeviceDense(comm, m, mCols, M, p, &Xd));
          if(ksp->guess_zero) PetscCall(MatZeroEntries(Xd));
          else PetscCall(copyDense(X, Xd));
        }
        std::vector< Vec > b, x;
        PetscCall(wrapColumns(Bd, b));
        PetscCall(wrapColumns(Xd, x));

        // Krylov basis : V[i] holds v_i of every column, basis[c][i] is v_i of column c
        std::vector< Mat > V(restart + 1);
        std::vector< std::vector< Vec > > v(restart + 1);
        for(PetscInt i = 0; i <= restart; ++i) {
          PetscCall(createDeviceDense(comm, m, mCols, M, p, &V[i]));
          PetscCall(wrapColumns(V[i], v[i]));
        }
        std::vector< std::vector< Vec > > basis(p, std::vector< Vec >(restart + 1));
        for(PetscInt c = 0; c < p; ++c)
          for(PetscInt i = 0; i <= restart; ++i) basis[c][i] = v[i][c];

        const PetscInt ldh = restart + 1;
        std::vector< std::vector< Complex > > H(p, std::vector< Complex >(ldh * restart)), g(p, std::vector< Complex >(ldh)), sn(p, std::vector< Complex >(restart));
        std::vector< std::vector< double > > cs(p, std::vector< double >(restart));
        std::vector< PetscReal > beta(p), norm0(p), res(p);
        std::vector< char > active(p);
        std::vector< PetscInt > k(p);
        std::vector< PetscScalar > h(restart + 1), h2(restart + 1), y(restart);

        // HPDDM does the same : KSPConvergedDefault cannot handle several initial norms
        if(ksp->converged == KSPConvergedDefault) PetscCall(KSPConvergedDefaultSetUIRNorm(ksp));

        ksp->its = 0;
        ksp->reason = KSP_CONVERGED_ITERATING;
        if(ksp->guess_zero) {
          for(PetscInt c = 0; c < p; ++c) PetscCall(VecCopy(b[c], v[0][c]));
        }
        else {
          PetscCall(applyOperator(ksp, Xd, V[0], v[0]));
          for(PetscInt c = 0; c < p; ++c) PetscCall(VecAYPX(v[0][c], -1., b[c]));
        }
        for(PetscInt c = 0; c < p; ++c) {
          PetscCall(VecNorm(v[0][c], NORM_2, &beta[c]));
          norm0[c] = res[c] = beta[c];
        }
        auto columnTolerance = [&](PetscInt c) { return std::max(ksp->rtol * norm0[c], ksp->abstol); };
        for(PetscInt c = 0; c < p; ++c) active[c] = beta[c] > columnTolerance(c);
        PetscCall(monitorAndTest(ksp, *std::max_element(res.begin(), res.end())));
        if(!ksp->reason && std::none_of(active.begin(), active.end(), [](char a) { return a; })) ksp->reason = KSP_CONVERGED_RTOL;

        while(!ksp->reason) {
          for(PetscInt c = 0; c < p; ++c) {
            k[c] = 0;
            if(active[c]) {
              PetscCall(VecScale(v[0][c], 1. / beta[c]));
              std::fill(g[c].begin(), g[c].end(), Complex(0.));
              g[c][0] = beta[c];
            }
            else {
              PetscCall(VecZeroEntries(v[0][c]));
            }
          }

          for(PetscInt j = 0; j < restart && !ksp->reason; ++j) {
            PetscCall(applyOperator(ksp, V[j], V[j + 1], v[j + 1]));
            for(PetscInt c = 0; c < p; ++c) {
              if(!active[c]) {
                PetscCall(VecZeroEntries(v[j + 1][c]));
                continue;
              }
              Vec w = v[j + 1][c];
              // Classical Gram-Schmidt with one reorthogonalization : 2 reductions instead of j+1
              PetscCall(VecMDot(w, j + 1, basis[c].data(), h.data()));
              for(PetscInt i = 0; i <= j; ++i) h2[i] = -h[i];
              PetscCall(VecMAXPY(w, j + 1, h2.data(), basis[c].data()));
              PetscCall(VecMDot(w, j + 1, basis[c].data(), h2.data()));
              for(PetscInt i = 0; i <= j; ++i) {
                h[i] += h2[i];
                h2[i] = -h2[i];
              }
              PetscCall(VecMAXPY(w, j + 1, h2.data(), basis[c].data()));
              PetscReal hn;
              PetscCall(VecNorm(w, NORM_2, &hn));
              if(hn > 0.) PetscCall(VecScale(w, 1. / hn));

              Complex *Hj = H[c].data() + j * ldh;
              for(PetscInt i = 0; i <= j; ++i) Hj[i] = Complex(PetscRealPart(h[i]), PetscImaginaryPart(h[i]));
              Hj[j + 1] = hn;
              for(PetscInt i = 0; i < j; ++i) {
                const Complex t = cs[c][i] * Hj[i] + sn[c][i] * Hj[i + 1];
                Hj[i + 1] = -std::conj(sn[c][i]) * Hj[i] + cs[c][i] * Hj[i + 1];
                Hj[i] = t;
              }
              // Rotation zeroing Hj[j + 1] : [[c, s], [-conj(s), c]] with c real
              const double nu = std::hypot(std::abs(Hj[j]), std::abs(Hj[j + 1]));
              if(nu == 0.) {
                cs[c][j] = 1.;
                sn[c][j] = 0.;
              }
              else {
                const Complex alpha = std::abs(Hj[j]) > 0. ? Hj[j] / std::abs(Hj[j]) : Complex(1.);
                cs[c][j] = std::abs(Hj[j]) / nu;
                sn[c][j] = alpha * std::conj(Hj[j + 1]) / nu;
                Hj[j] = alpha * nu;
                Hj[j + 1] = 0.;
              }
              g[c][j + 1] = -std::conj(sn[c][j]) * g[c][j];
              g[c][j] = cs[c][j] * g[c][j];

              res[c] = std::abs(g[c][j + 1]);
              k[c] = j + 1;
              if(res[c] <= columnTolerance(c) || hn == 0.) active[c] = false; // hn == 0 : exact solution in the space
            }
            ++ksp->its;
            PetscCall(monitorAndTest(ksp, *std::max_element(res.begin(), res.end())));
            if(!ksp->reason && std::none_of(active.begin(), active.end(), [](char a) { return a; })) ksp->reason = KSP_CONVERGED_RTOL;
            if(!ksp->reason && ksp->its >= ksp->max_it) ksp->reason = KSP_DIVERGED_ITS;
          }

          // x_c += V_c y_c, with R y_c = g_c (R : the rotated Hessenberg, upper triangular)
          for(PetscInt c = 0; c < p; ++c) {
            const PetscInt kc = k[c];
            if(kc == 0) continue;
            std::vector< Complex > yc(kc);
            for(PetscInt i = kc - 1; i >= 0; --i) {
              Complex s = g[c][i];
              for(PetscInt l = i + 1; l < kc; ++l) s -= H[c][i + l * ldh] * yc[l];
              yc[i] = s / H[c][i + i * ldh];
            }
            for(PetscInt i = 0; i < kc; ++i) y[i] = PetscScalar(yc[i].real(), yc[i].imag());
            PetscCall(VecMAXPY(x[c], kc, y.data(), basis[c].data()));
          }
          if(ksp->reason) break;

          // Restart from the true residual of the columns still running
          PetscCall(applyOperator(ksp, Xd, V[0], v[0]));
          for(PetscInt c = 0; c < p; ++c) {
            if(!active[c]) continue;
            PetscCall(VecAYPX(v[0][c], -1., b[c]));
            PetscCall(VecNorm(v[0][c], NORM_2, &beta[c]));
            res[c] = beta[c];
            active[c] = beta[c] > columnTolerance(c);
          }
          if(std::none_of(active.begin(), active.end(), [](char a) { return a; })) ksp->reason = KSP_CONVERGED_RTOL;
        }

        for(auto &cols : v)
          for(Vec &col : cols) PetscCall(VecDestroy(&col));
        for(Mat &Vi : V) PetscCall(MatDestroy(&Vi));
        for(Vec &col : b) PetscCall(VecDestroy(&col));
        for(Vec &col : x) PetscCall(VecDestroy(&col));
        if(Xd != X) {
          PetscCall(copyDense(Xd, X));
          PetscCall(MatDestroy(&Xd));
        }
        else {
          PetscCall(PetscObjectStateIncrease((PetscObject)X));
        }
        if(Bd != B) PetscCall(MatDestroy(&Bd));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPSolve_GPUGMRES(KSP ksp)
      {
        PetscFunctionBegin;
        SETERRQ(PetscObjectComm((PetscObject)ksp), PETSC_ERR_SUP, "KSP gpugmres only implements KSPMatSolve()");
      }

      PetscErrorCode KSPSetUp_GPUGMRES(KSP)
      {
        PetscFunctionBegin;
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPSetFromOptions_GPUGMRES(KSP ksp, PetscOptionItems PetscOptionsObject)
      {
        PetscFunctionBegin;
        KSP_GPUGMRES *gm = static_cast< KSP_GPUGMRES * >(ksp->data);
        PetscOptionsHeadBegin(PetscOptionsObject, "KSP gpugmres options");
        PetscCall(PetscOptionsInt("-ksp_gmres_restart", "Number of Krylov directions before restart", "", gm->restart, &gm->restart, nullptr));
        PetscOptionsHeadEnd();
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPView_GPUGMRES(KSP ksp, PetscViewer viewer)
      {
        PetscFunctionBegin;
        KSP_GPUGMRES *gm = static_cast< KSP_GPUGMRES * >(ksp->data);
        PetscCall(PetscViewerASCIIPrintf(viewer, "  restart=%" PetscInt_FMT ", block operator %s\n", gm->restart, gm->blockOp ? "set" : "not set (column by column MatMult)"));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPDestroy_GPUGMRES(KSP ksp)
      {
        PetscFunctionBegin;
        delete static_cast< KSP_GPUGMRES * >(ksp->data);
        ksp->data = nullptr;
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPCreate_GPUGMRES(KSP ksp)
      {
        PetscFunctionBegin;
        ksp->data = new KSP_GPUGMRES();
        PetscCall(KSPSetSupportedNorm(ksp, KSP_NORM_UNPRECONDITIONED, PC_LEFT, 3));
        PetscCall(KSPSetSupportedNorm(ksp, KSP_NORM_PRECONDITIONED, PC_LEFT, 2));
        PetscCall(KSPSetSupportedNorm(ksp, KSP_NORM_NONE, PC_LEFT, 1));
        ksp->ops->solve = KSPSolve_GPUGMRES;
        ksp->ops->matsolve = KSPMatSolve_GPUGMRES;
        ksp->ops->setup = KSPSetUp_GPUGMRES;
        ksp->ops->setfromoptions = KSPSetFromOptions_GPUGMRES;
        ksp->ops->view = KSPView_GPUGMRES;
        ksp->ops->destroy = KSPDestroy_GPUGMRES;
        PetscFunctionReturn(PETSC_SUCCESS);
      }
    } // namespace

    PetscErrorCode KSPGPUGMRESRegister()
    {
      static bool registered = false;
      PetscFunctionBegin;
      if(!registered) {
        PetscCall(KSPRegister(kspGPUGMRESName, KSPCreate_GPUGMRES));
        registered = true;
      }
      PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode KSPGPUGMRESSetBlockOperator(KSP ksp, KSPGPUGMRESBlockOperator op)
    {
      PetscBool isGPUGMRES;
      PetscFunctionBegin;
      PetscCall(PetscObjectTypeCompare((PetscObject)ksp, kspGPUGMRESName, &isGPUGMRES));
      if(isGPUGMRES) static_cast< KSP_GPUGMRES * >(ksp->data)->blockOp = op;
      PetscFunctionReturn(PETSC_SUCCESS);
    }

  } // namespace problem
} // namespace gmshddm
