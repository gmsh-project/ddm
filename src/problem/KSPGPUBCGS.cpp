// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "KSPGPUBCGS.h"

#ifdef GMSHDDM_HAVE_GPUGMRES
#include "KSPGPUCommon.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace gmshddm
{
  namespace problem
  {
    using namespace gpuksp;

    namespace
    {
      const char *const kspGPUBCGSName = "gpubcgs";

      struct KSP_GPUBCGS {
        KSPGPUBlockOperator blockOp = nullptr;
      };

      PetscLogEvent evVecOps = 0;

      PetscErrorCode KSPMatSolve_GPUBCGS(KSP ksp, Mat B, Mat X)
      {
        using Complex = std::complex< double >;
        PetscFunctionBegin;
        KSP_GPUBCGS *bcgs = static_cast< KSP_GPUBCGS * >(ksp->data);
        const MPI_Comm comm = PetscObjectComm((PetscObject)ksp);
        {
          PC pc;
          PetscBool none;
          PetscCall(KSPGetPC(ksp, &pc));
          PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCNONE, &none));
          PetscCheck(none, comm, PETSC_ERR_SUP, "KSP gpubcgs has no preconditioner support, use -pc_type none");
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

        BlockOps ops;
        PetscCall(ops.init(comm, m, p, 2));

        // One buffer, in an order that lets one gemv read the operands of each fused operation :
        // [RHAT R] and [R T] are contiguous, [P R] and [R V] are 2 blocks apart.
        // S has no block : it overwrites R.
        enum { P, RHAT, R, T, V, XBEST, NBLOCKS }; // XBEST : iterate of the smallest true residual
        PetscScalar *base;
        PetscCall(PetscDeviceCalloc(ops.dctx, PETSC_MEMTYPE_DEVICE, (size_t)m * p * NBLOCKS, &base));
        auto ptr = [&](int i) { return base + (size_t)i * m * p; };
        const PetscInt ldBlock = m * p;
        Mat W[NBLOCKS];
        for(int i = 0; i < NBLOCKS; ++i) PetscCall(createDeviceDense(comm, m, mCols, M, p, &W[i], ptr(i)));
        // cuBLAS writes behind PETSc's back
        auto touched = [&](int i) { return PetscObjectStateIncrease((PetscObject)W[i]); };

        std::vector< PetscReal > norm0(p), res(p), rhatNorm(p), tmpNorm(p);
        std::vector< Complex > rho(p), alpha(p), omega(p);
        std::vector< PetscScalar > d(2 * p), s(p), tmp;
        std::vector< char > active(p), failed(p, 0), fresh(p, 1), verified(p, 0), replace(p, 0);
        // Residual at the last restart, smallest one since, smallest true one seen, replacements without progress
        std::vector< PetscReal > resStart(p), resMin(p), trueMin(p);
        std::vector< int > stalled(p, 0);
        PetscInt nRestarts = 0, nTrue = 0;
        // The recursion loses its bi-orthogonality (then the residual grows back) once the residual has
        // dropped too far : start over from the true residual before that, or if it grows anyway
        const double growthLimit = 100.;
        std::vector< double > dropLimit(p, 10. * std::sqrt(double(PETSC_MACHINE_EPSILON)));
        const int maxStalled = 3;
        // Iterations allowed without halving resMin
        const PetscInt patience = 200;
        std::vector< PetscReal > resRef(p);
        std::vector< PetscInt > itRef(p, 0);

        // Same as gpugmres : KSPConvergedDefault cannot handle several initial norms
        if(ksp->converged == KSPConvergedDefault) PetscCall(KSPConvergedDefaultSetUIRNorm(ksp));
        const bool defaultTest = ksp->converged == KSPConvergedDefault;

        auto toC = [](PetscScalar z) { return Complex(PetscRealPart(z), PetscImaginaryPart(z)); };
        auto toS = [](Complex z) { return PetscScalar(z.real(), z.imag()); };
        auto finite = [](Complex z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); };
        auto columnTolerance = [&](PetscInt c) { return std::max(ksp->rtol * norm0[c], ksp->abstol); };
        auto noneActive = [&]() { return std::none_of(active.begin(), active.end(), [](char a) { return a; }); };
        auto anyFailed = [&]() { return std::any_of(failed.begin(), failed.end(), [](char f) { return f; }); };
        auto maxResidual = [&]() {
          PetscReal r = 0.;
          for(PetscReal v : res) {
            if(PetscIsInfOrNanReal(v)) return v; // std::max would drop a NaN
            r = std::max(r, v);
          }
          return r;
        };
        // W_i <- B - A X
        auto trueResidual = [&](int i) {
          PetscFunctionBegin;
          PetscCall(applyOperator(ksp, bcgs->blockOp, Xd, W[i]));
          PetscCall(MatAYPX(W[i], -1., Bd, SAME_NONZERO_PATTERN));
          PetscFunctionReturn(PETSC_SUCCESS);
        };
        // XBEST_c = x_c, or the other way round to restore it
        auto setColumnX = [&](PetscInt c, bool restore) {
          PetscFunctionBegin;
          PetscScalar *xa;
          PetscMemType mt;
          PetscInt ld;
          PetscCall(MatDenseGetLDA(Xd, &ld));
          PetscCall(MatDenseGetArrayAndMemType(Xd, &xa, &mt));
          if(restore) PetscCall(ops.copyColumn(ptr(XBEST) + (size_t)c * m, xa + (size_t)c * ld, 0, 0));
          else PetscCall(ops.copyColumn(xa + (size_t)c * ld, ptr(XBEST) + (size_t)c * m, 0, 0));
          PetscCall(MatDenseRestoreArrayAndMemType(Xd, &xa));
          PetscFunctionReturn(PETSC_SUCCESS);
        };
        // r^_c = r_c, with ||r_c|| = res[c]
        auto restartColumn = [&](PetscInt c) {
          PetscFunctionBegin;
          PetscCall(ops.copyColumn(ptr(R), ptr(RHAT), m, c));
          rhatNorm[c] = resStart[c] = resMin[c] = resRef[c] = res[c];
          itRef[c] = ksp->its;
          rho[c] = Complex(double(res[c]) * double(res[c]));
          fresh[c] = 1;
          PetscFunctionReturn(PETSC_SUCCESS);
        };

        ksp->its = 0;
        ksp->reason = KSP_CONVERGED_ITERATING;
        if(ksp->guess_zero) PetscCall(MatCopy(Bd, W[R], SAME_NONZERO_PATTERN));
        else PetscCall(trueResidual(R));
        PetscCall(ops.norms(ptr(R), m, tmp, res));
        norm0 = res;
        for(PetscInt c = 0; c < p; ++c) {
          active[c] = res[c] > columnTolerance(c);
          verified[c] = !active[c];
          trueMin[c] = res[c];
          PetscCall(setColumnX(c, false));
          if(active[c]) {
            PetscCall(restartColumn(c));
            PetscCall(ops.copyColumn(ptr(R), ptr(P), m, c));
          }
        }
        PetscCall(touched(P));
        PetscCall(monitorAndTest(ksp, maxResidual()));
        // The default test sees the largest column only : per column, only the code below decides
        auto keepColumnCriterion = [&]() {
          if(defaultTest && ksp->reason > 0) ksp->reason = KSP_CONVERGED_ITERATING;
        };
        keepColumnCriterion();
        if(!ksp->reason && noneActive()) ksp->reason = KSP_CONVERGED_RTOL;

        PetscInt ldx;
        PetscCall(MatDenseGetLDA(Xd, &ldx));

        while(!ksp->reason) {
          if(ksp->its >= ksp->max_it) {
            ksp->reason = KSP_DIVERGED_ITS;
            break;
          }
          // v = A p, alpha = rho / (r^, v)
          PetscCall(applyOperator(ksp, bcgs->blockOp, W[P], W[V]));
          PetscCall(PetscLogEventBegin(evVecOps, 0, 0, 0, 0));
          PetscCall(ops.dots(ptr(RHAT), m, m, 1, ptr(V), m, d.data()));
          for(PetscInt c = 0; c < p; ++c) {
            alpha[c] = 0.;
            if(!active[c]) continue;
            alpha[c] = rho[c] / toC(d[c]);
            if(!finite(alpha[c])) {
              alpha[c] = 0.;
              // (r, A r) = 0 : restarting from the same r would break down again
              if(fresh[c]) {
                failed[c] = 1;
                active[c] = 0;
              }
            }
          }
          // s = r - alpha v
          for(PetscInt c = 0; c < p; ++c) s[c] = toS(alpha[c]);
          PetscCall(ops.axpy(ptr(V), m, m, 1, s.data(), 1, -1., ptr(R), m));
          PetscCall(touched(R));
          PetscCall(PetscLogEventEnd(evVecOps, 0, 0, 0, 0));

          // t = A s, omega = (t, s) / (t, t)
          PetscCall(applyOperator(ksp, bcgs->blockOp, W[R], W[T]));
          PetscCall(PetscLogEventBegin(evVecOps, 0, 0, 0, 0));
          PetscCall(ops.dots(ptr(R), ldBlock, m, 2, ptr(T), m, d.data()));
          for(PetscInt c = 0; c < p; ++c) {
            omega[c] = 0.;
            if(!active[c] || alpha[c] == 0.) continue;
            omega[c] = std::conj(toC(d[2 * c])) / toC(d[2 * c + 1]);
            if(!finite(omega[c])) omega[c] = 0.; // t = 0 : x + alpha p may already be the solution
          }
          // x += alpha p + omega s
          for(PetscInt c = 0; c < p; ++c) {
            d[2 * c] = toS(alpha[c]);
            d[2 * c + 1] = toS(omega[c]);
          }
          {
            PetscScalar *xa;
            PetscMemType mt;
            PetscCall(MatDenseGetArrayAndMemType(Xd, &xa, &mt));
            PetscCall(ops.axpy(ptr(P), 2 * ldBlock, m, 2, d.data(), 2, 1., xa, ldx));
            PetscCall(MatDenseRestoreArrayAndMemType(Xd, &xa));
          }
          // r = s - omega t
          for(PetscInt c = 0; c < p; ++c) s[c] = toS(omega[c]);
          PetscCall(ops.axpy(ptr(T), m, m, 1, s.data(), 1, -1., ptr(R), m));
          PetscCall(touched(R));

          // (r^, r) and ||r||^2 in one reduction
          PetscCall(ops.dots(ptr(RHAT), ldBlock, m, 2, ptr(R), m, d.data()));
          ++ksp->its;

          for(PetscInt c = 0; c < p; ++c) s[c] = 0.; // beta
          std::vector< PetscScalar > dirCoef(2 * p, PetscScalar(0.)); // p = beta p + 1 r - beta omega v
          for(PetscInt c = 0; c < p; ++c) {
            if(!active[c]) continue;
            res[c] = PetscSqrtReal(std::max(PetscRealPart(d[2 * c + 1]), PetscReal(0.)));
            if(PetscIsInfOrNanScalar(d[2 * c + 1])) res[c] = std::numeric_limits< PetscReal >::quiet_NaN();
            if(res[c] <= columnTolerance(c)) {
              active[c] = 0;
              continue;
            }
            const Complex rhoNew = toC(d[2 * c]);
            const Complex beta = (rhoNew / rho[c]) * (alpha[c] / omega[c]);
            dirCoef[2 * c] = 1.;
            // r^ orthogonal to r up to rounding, or stagnation (omega = 0) : new shadow residual
            if(!finite(beta) || alpha[c] == 0. || omega[c] == 0. || std::abs(rhoNew) <= 10. * PETSC_MACHINE_EPSILON * double(rhatNorm[c]) * double(res[c])) {
              PetscCall(restartColumn(c));
              ++nRestarts;
            }
            else {
              resMin[c] = std::min(resMin[c], res[c]);
              const bool grew = res[c] > growthLimit * resMin[c];
              if(res[c] < 0.5 * resRef[c]) {
                resRef[c] = res[c];
                itRef[c] = ksp->its;
              }
              replace[c] = grew || res[c] <= dropLimit[c] * resStart[c] || ksp->its - itRef[c] >= patience;
              if(grew) {
                // Back to the best iterate, and keep the progress sooner this time
                PetscCall(setColumnX(c, true));
                dropLimit[c] = std::min(10. * dropLimit[c], 0.1);
              }
              s[c] = toS(beta);
              dirCoef[2 * c + 1] = toS(-beta * omega[c]);
              rho[c] = rhoNew;
              fresh[c] = 0;
            }
          }
          PetscCall(ops.scale(ptr(P), m, s));
          PetscCall(ops.axpy(ptr(R), 2 * ldBlock, m, 2, dirCoef.data(), 2, 1., ptr(P), m));
          PetscCall(touched(P));
          PetscCall(PetscLogEventEnd(evVecOps, 0, 0, 0, 0));

          // The recursive residual drifts (much more than GMRES's) : the true one has the last word. One
          // product serves every column that needs it, converged columns wait for the others to finish.
          bool needTrue = std::any_of(replace.begin(), replace.end(), [](char r) { return r; });
          if(noneActive()) {
            for(PetscInt c = 0; c < p; ++c) needTrue = needTrue || (!verified[c] && !failed[c]);
          }
          if(needTrue) {
            ++nTrue;
            PetscCall(trueResidual(T));
            PetscCall(ops.norms(ptr(T), m, tmp, tmpNorm));
            for(PetscInt c = 0; c < p; ++c) {
              if(failed[c] || verified[c] || (active[c] && !replace[c])) continue;
              replace[c] = 0;
              res[c] = tmpNorm[c];
              if(res[c] <= columnTolerance(c)) {
                active[c] = 0;
                verified[c] = 1;
                continue;
              }
              stalled[c] = res[c] < 0.5 * trueMin[c] ? 0 : stalled[c] + 1;
              if(res[c] < trueMin[c]) {
                trueMin[c] = res[c];
                PetscCall(setColumnX(c, false));
              }
              if(stalled[c] >= maxStalled) {
                res[c] = trueMin[c];
                active[c] = 0;
                failed[c] = 1;
                continue;
              }
              active[c] = 1;
              PetscCall(ops.copyColumn(ptr(T), ptr(R), m, c));
              PetscCall(ops.copyColumn(ptr(T), ptr(P), m, c));
              PetscCall(restartColumn(c));
              ++nRestarts;
            }
            PetscCall(touched(R));
            PetscCall(touched(P));
          }
          PetscCall(monitorAndTest(ksp, maxResidual()));
          keepColumnCriterion();
          if(!ksp->reason && noneActive()) ksp->reason = anyFailed() ? KSP_DIVERGED_BREAKDOWN_BICG : KSP_CONVERGED_RTOL; // not DIVERGED_BREAKDOWN : retrying with a scaled RHS would not help
        }

        // Never worse than the best known iterate, whatever made the solve stop
        if(ksp->reason < 0) {
          PetscInt nFailed = 0;
          for(PetscInt c = 0; c < p; ++c) {
            if(verified[c]) continue;
            ++nFailed;
            if(failed[c] || !(res[c] <= trueMin[c])) {
              PetscCall(setColumnX(c, true));
              res[c] = trueMin[c];
            }
          }
          ksp->rnorm = maxResidual();
          PetscCall(PetscPrintf(comm, "gpubcgs : %" PetscInt_FMT " of %" PetscInt_FMT " columns not converged, stopped at %s (the attainable accuracy of the recursion or of the precision may be reached) ; returning their best iterate, largest residual %g\n", nFailed, p, KSPConvergedReasons[ksp->reason], (double)ksp->rnorm));
        }
        {
          double used = 0., mx = 0.;
          size_t freeMem = 0, totalMem = 0;
          if(GPU_MEM_GET_INFO(&freeMem, &totalMem) == 0) used = double(totalMem - freeMem);
          PetscCallMPI(MPIU_Allreduce(&used, &mx, 1, MPI_DOUBLE, MPI_MAX, comm));
          const double MiB = 1024. * 1024., work = double(sizeof(PetscScalar)) * m * p * NBLOCKS;
          PetscCall(PetscPrintf(comm, "gpubcgs : GPU memory used (MemGetInfo, max over ranks) : %.0f MiB (Krylov vectors on rank 0 : %.0f MiB) ; %" PetscInt_FMT " column restarts, %" PetscInt_FMT " true residual products\n", mx / MiB, work / MiB, nRestarts, nTrue));
        }
        for(Mat &Wi : W) PetscCall(MatDestroy(&Wi));
        PetscCall(PetscDeviceFree(ops.dctx, base));
        PetscCall(ops.destroy());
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

      PetscErrorCode KSPSolve_GPUBCGS(KSP ksp)
      {
        PetscFunctionBegin;
        SETERRQ(PetscObjectComm((PetscObject)ksp), PETSC_ERR_SUP, "KSP gpubcgs only implements KSPMatSolve(), use bcgs for a single right-hand side");
      }

      PetscErrorCode KSPSetUp_GPUBCGS(KSP)
      {
        PetscFunctionBegin;
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPView_GPUBCGS(KSP ksp, PetscViewer viewer)
      {
        PetscFunctionBegin;
        KSP_GPUBCGS *bcgs = static_cast< KSP_GPUBCGS * >(ksp->data);
        PetscCall(PetscViewerASCIIPrintf(viewer, "  block operator %s\n", bcgs->blockOp ? "set" : "not set (column by column MatMult)"));
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPDestroy_GPUBCGS(KSP ksp)
      {
        PetscFunctionBegin;
        delete static_cast< KSP_GPUBCGS * >(ksp->data);
        ksp->data = nullptr;
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPCreate_GPUBCGS(KSP ksp)
      {
        PetscFunctionBegin;
        ksp->data = new KSP_GPUBCGS();
        PetscCall(KSPSetSupportedNorm(ksp, KSP_NORM_UNPRECONDITIONED, PC_LEFT, 3));
        PetscCall(KSPSetSupportedNorm(ksp, KSP_NORM_PRECONDITIONED, PC_LEFT, 2));
        PetscCall(KSPSetSupportedNorm(ksp, KSP_NORM_NONE, PC_LEFT, 1));
        ksp->ops->solve = KSPSolve_GPUBCGS;
        ksp->ops->matsolve = KSPMatSolve_GPUBCGS;
        ksp->ops->setup = KSPSetUp_GPUBCGS;
        ksp->ops->view = KSPView_GPUBCGS;
        ksp->ops->destroy = KSPDestroy_GPUBCGS;
        PetscFunctionReturn(PETSC_SUCCESS);
      }
    } // namespace

    PetscErrorCode KSPGPUBCGSRegister()
    {
      static bool registered = false;
      PetscFunctionBegin;
      if(!registered) {
        PetscCall(KSPRegister(kspGPUBCGSName, KSPCreate_GPUBCGS));
        PetscCall(PetscLogEventRegister("GPUBCGS VecOps", KSP_CLASSID, &evVecOps));
        registered = true;
      }
      PetscFunctionReturn(PETSC_SUCCESS);
    }

    PetscErrorCode KSPGPUBCGSSetBlockOperator(KSP ksp, KSPGPUBlockOperator op)
    {
      PetscBool isGPUBCGS;
      PetscFunctionBegin;
      PetscCall(PetscObjectTypeCompare((PetscObject)ksp, kspGPUBCGSName, &isGPUBCGS));
      if(isGPUBCGS) static_cast< KSP_GPUBCGS * >(ksp->data)->blockOp = op;
      PetscFunctionReturn(PETSC_SUCCESS);
    }

  } // namespace problem
} // namespace gmshddm

#else

namespace gmshddm
{
  namespace problem
  {
    PetscErrorCode KSPGPUBCGSRegister() { return PETSC_SUCCESS; }
    PetscErrorCode KSPGPUBCGSSetBlockOperator(KSP, KSPGPUBlockOperator) { return PETSC_SUCCESS; }
  } // namespace problem
} // namespace gmshddm

#endif // GMSHDDM_HAVE_GPUGMRES
