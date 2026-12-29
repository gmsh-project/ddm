// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "KSPGPUGMRES.h"

#ifdef GMSHDDM_HAVE_GPUGMRES
#include "GPUBackend.h"

#include <petsc/private/kspimpl.h>
#include <petscdevice.h>
#if defined(USE_CUDA)
#include <petscdevice_cuda.h>
#elif defined(USE_HIP)
#include <petscdevice_hip.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

// BLAS(op) : the cuBLAS / hipBLAS routine for PetscScalar, e.g. cublasCgemvStridedBatched
#if defined(USE_CUDA)
#define GPUBLAS_LIB cublas
#define GPUBLAS_OP_N CUBLAS_OP_N
#define GPUBLAS_OP_C CUBLAS_OP_C
#define GPUBLAS_POINTER_MODE_HOST CUBLAS_POINTER_MODE_HOST
#define GPU_MEMCPY_ASYNC cudaMemcpyAsync
#define GPU_STREAM_SYNC cudaStreamSynchronize
#define GPU_H2D cudaMemcpyHostToDevice
#define GPU_D2H cudaMemcpyDeviceToHost
#define GPU_MEM_GET_INFO cudaMemGetInfo
#elif defined(USE_HIP)
#define GPUBLAS_LIB hipblas
#define GPUBLAS_OP_N HIPBLAS_OP_N
#define GPUBLAS_OP_C HIPBLAS_OP_C
#define GPUBLAS_POINTER_MODE_HOST HIPBLAS_POINTER_MODE_HOST
#define GPU_MEMCPY_ASYNC hipMemcpyAsync
#define GPU_STREAM_SYNC hipStreamSynchronize
#define GPU_H2D hipMemcpyHostToDevice
#define GPU_D2H hipMemcpyDeviceToHost
#define GPU_MEM_GET_INFO hipMemGetInfo
#endif
#if defined(PETSC_USE_COMPLEX) && defined(PETSC_USE_REAL_SINGLE)
#define GPUBLAS_T C
#elif defined(PETSC_USE_COMPLEX)
#define GPUBLAS_T Z
#elif defined(PETSC_USE_REAL_SINGLE)
#define GPUBLAS_T S
#else
#define GPUBLAS_T D
#endif
#define GPUBLAS_CAT(a, b, c) a##b##c
#define GPUBLAS_XCAT(a, b, c) GPUBLAS_CAT(a, b, c)
#define BLAS(op) GPUBLAS_XCAT(GPUBLAS_LIB, GPUBLAS_T, op)

namespace gmshddm
{
  namespace problem
  {
    namespace
    {
      const char *const kspGPUGMRESName = "gpugmres";

      // Own copy of PETSc's CGS refinement enum, which was renamed in 3.26
      enum CGSRefine { REFINE_NEVER, REFINE_IFNEEDED, REFINE_ALWAYS };
      const char *const cgsRefineTypes[] = {"REFINE_NEVER", "REFINE_IFNEEDED", "REFINE_ALWAYS", "CGSRefine", "", nullptr};

      struct KSP_GPUGMRES {
        PetscInt restart = 30;
        CGSRefine refine = REFINE_IFNEEDED;
        KSPGPUGMRESBlockOperator blockOp = nullptr;
      };

      PetscLogEvent evOrthog = 0, evUpdate = 0;

      // Converts to the library's scalar pointer type (cuComplex*, hipblasComplex*, ...), same layout as PetscScalar
      struct BlasPtr {
        const void *p;
        template< class T >
        operator T *() const { return (T *)p; }
      };

#if defined(USE_CUDA)
      using BlasHandle = cublasHandle_t;
      using GpuStream = cudaStream_t;
#elif defined(USE_HIP)
      using BlasHandle = hipblasHandle_t;
      using GpuStream = hipStream_t;
#endif

      // Column-wise operations on the p columns of a block at once : one gemv batched over the
      // columns and, for the reductions, a single MPI_Allreduce. A_c = A + c * strideA (m x n,
      // ld lda) and W_c = W + c * ldw are the column c operands, coefficients are n x p (ld n).
      struct BlockOps {
        MPI_Comm comm;
        int m, p;
        BlasHandle handle;
        GpuStream stream; // PETSc's, which the BLAS handle is bound to
        PetscDeviceContext dctx;
        PetscScalar *dCoef = nullptr;

        PetscErrorCode init(MPI_Comm c, PetscInt mLocal, PetscInt nCols, PetscInt maxN)
        {
          PetscFunctionBegin;
          comm = c;
          m = (int)mLocal;
          p = (int)nCols;
          PetscCall(PetscDeviceContextGetCurrentContext(&dctx));
#if defined(USE_CUDA)
          PetscCall(PetscCUBLASGetHandle(&handle));
          PetscCall(PetscGetCurrentCUDAStream(&stream));
          PetscCheck(cublasSetPointerMode(handle, GPUBLAS_POINTER_MODE_HOST) == 0, comm, PETSC_ERR_LIB, "cublasSetPointerMode failed");
#elif defined(USE_HIP)
          PetscCall(PetscHIPBLASGetHandle(&handle));
          PetscCall(PetscGetCurrentHIPStream(&stream));
          PetscCheck(hipblasSetPointerMode(handle, GPUBLAS_POINTER_MODE_HOST) == 0, comm, PETSC_ERR_LIB, "hipblasSetPointerMode failed");
#endif
          PetscCall(PetscDeviceMalloc(dctx, PETSC_MEMTYPE_DEVICE, (size_t)maxN * p, &dCoef));
          PetscFunctionReturn(PETSC_SUCCESS);
        }

        PetscErrorCode destroy()
        {
          PetscFunctionBegin;
          PetscCall(PetscDeviceFree(dctx, dCoef));
          PetscFunctionReturn(PETSC_SUCCESS);
        }

        // out[c * n + i] = A_c(:, i)^H W_c, summed over the ranks. Bandwidth bound : the cost is
        // reading A once, splitting the rows or going through gemm does not change it.
        PetscErrorCode dots(const PetscScalar *A, PetscInt lda, PetscInt strideA, PetscInt n, const PetscScalar *W, PetscInt ldw, PetscScalar *out)
        {
          PetscFunctionBegin;
          // m == 0 : BLAS quick-returns without writing y
          if(m > 0) {
            const PetscScalar one = 1., zero = 0.;
            PetscCheck(BLAS(gemvStridedBatched)(handle, GPUBLAS_OP_C, m, (int)n, BlasPtr{&one}, BlasPtr{A}, (int)lda, (long long)strideA, BlasPtr{W}, 1, (long long)ldw, BlasPtr{&zero}, BlasPtr{dCoef}, 1, (long long)n, p) == 0, comm, PETSC_ERR_LIB, "batched gemv failed");
            // Not PetscDeviceArrayCopy : it rejects host pointers PETSc did not allocate
            PetscCheck(GPU_MEMCPY_ASYNC(out, dCoef, (size_t)n * p * sizeof(PetscScalar), GPU_D2H, stream) == 0 && GPU_STREAM_SYNC(stream) == 0, comm, PETSC_ERR_LIB, "device to host copy failed");
          }
          else {
            std::fill(out, out + n * p, PetscScalar(0.));
          }
          PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, out, (PetscMPIInt)(n * p), MPIU_SCALAR, MPIU_SUM, comm));
          PetscFunctionReturn(PETSC_SUCCESS);
        }

        // W_c += alpha A_c coef_c, coef_c at coef + c * ldCoef
        PetscErrorCode axpy(const PetscScalar *A, PetscInt lda, PetscInt strideA, PetscInt n, const PetscScalar *coef, PetscInt ldCoef, PetscScalar alpha, PetscScalar *W, PetscInt ldw)
        {
          PetscFunctionBegin;
          if(m > 0 && n > 0) {
            const PetscScalar one = 1.;
            PetscCheck(GPU_MEMCPY_ASYNC(dCoef, coef, (size_t)ldCoef * p * sizeof(PetscScalar), GPU_H2D, stream) == 0, comm, PETSC_ERR_LIB, "host to device copy failed");
            PetscCheck(BLAS(gemvStridedBatched)(handle, GPUBLAS_OP_N, m, (int)n, BlasPtr{&alpha}, BlasPtr{A}, (int)lda, (long long)strideA, BlasPtr{dCoef}, 1, (long long)ldCoef, BlasPtr{&one}, BlasPtr{W}, 1, (long long)ldw, p) == 0, comm, PETSC_ERR_LIB, "batched gemv failed");
          }
          PetscFunctionReturn(PETSC_SUCCESS);
        }

        PetscErrorCode norms(const PetscScalar *W, PetscInt ldw, std::vector< PetscScalar > &tmp, std::vector< PetscReal > &out)
        {
          PetscFunctionBegin;
          tmp.resize(p);
          PetscCall(dots(W, m, ldw, 1, W, ldw, tmp.data()));
          for(int c = 0; c < p; ++c) out[c] = std::sqrt(std::max(PetscRealPart(tmp[c]), PetscReal(0.)));
          PetscFunctionReturn(PETSC_SUCCESS);
        }

        // W_c *= s[c] : p asynchronous scal, no reduction
        PetscErrorCode scale(PetscScalar *W, PetscInt ldw, const std::vector< PetscScalar > &s)
        {
          PetscFunctionBegin;
          if(m > 0) {
            for(int c = 0; c < p; ++c) {
              PetscCheck(BLAS(scal)(handle, m, BlasPtr{&s[c]}, BlasPtr{W + (size_t)c * ldw}, 1) == 0, comm, PETSC_ERR_LIB, "scal failed");
            }
          }
          PetscFunctionReturn(PETSC_SUCCESS);
        }
      };

      PetscErrorCode applyOperator(KSP ksp, Mat in, Mat out)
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

        BlockOps ops;
        PetscCall(ops.init(comm, m, p, restart + 2));

        // Krylov basis in one buffer, V[i] (m x p) at Vbase + i m p : the basis of column c then
        // starts at Vbase + c m with ld m p, which is what the strided batched gemv takes.
        // Zeroed so that the columns scaled by 0 never meet a NaN.
        PetscScalar *Vbase;
        PetscCall(PetscDeviceCalloc(ops.dctx, PETSC_MEMTYPE_DEVICE, (size_t)m * p * (restart + 1), &Vbase));
        auto vPtr = [&](PetscInt i) { return Vbase + (size_t)i * m * p; };
        const PetscInt ldBasis = m * p;
        std::vector< Mat > V(restart + 1);
        for(PetscInt i = 0; i <= restart; ++i) PetscCall(createDeviceDense(comm, m, mCols, M, p, &V[i], vPtr(i)));

        // Device memory in use (all allocations, context included) : the backends print their peak before this basis exists
        double usedAfterBasis = 0., usedPeak = 0.;
        auto sampleUsed = [&]() {
#if defined(GPU_MEM_GET_INFO)
          size_t freeMem = 0, totalMem = 0;
          if(GPU_MEM_GET_INFO(&freeMem, &totalMem) == 0) usedPeak = std::max(usedPeak, double(totalMem - freeMem));
#endif
        };
        sampleUsed();
        usedAfterBasis = usedPeak;

        const PetscInt ldh = restart + 1;
        std::vector< std::vector< Complex > > H(p, std::vector< Complex >(ldh * restart)), g(p, std::vector< Complex >(ldh)), sn(p, std::vector< Complex >(restart));
        std::vector< std::vector< double > > cs(p, std::vector< double >(restart));
        std::vector< PetscReal > beta(p), norm0(p), res(p), hn(p);
        PetscInt nReorth = 0;
        std::vector< char > active(p);
        std::vector< PetscInt > k(p);
        std::vector< PetscScalar > h((restart + 2) * p), h2((restart + 2) * p), s(p), tmp;

        // HPDDM does the same : KSPConvergedDefault cannot handle several initial norms
        if(ksp->converged == KSPConvergedDefault) PetscCall(KSPConvergedDefaultSetUIRNorm(ksp));
        const bool defaultTest = ksp->converged == KSPConvergedDefault;

        ksp->its = 0;
        ksp->reason = KSP_CONVERGED_ITERATING;
        if(ksp->guess_zero) {
          PetscCall(MatCopy(Bd, V[0], SAME_NONZERO_PATTERN));
        }
        else {
          PetscCall(applyOperator(ksp, Xd, V[0]));
          PetscCall(MatAYPX(V[0], -1., Bd, SAME_NONZERO_PATTERN));
        }
        PetscCall(ops.norms(vPtr(0), m, tmp, beta));
        for(PetscInt c = 0; c < p; ++c) norm0[c] = res[c] = beta[c];
        auto columnTolerance = [&](PetscInt c) { return std::max(ksp->rtol * norm0[c], ksp->abstol); };
        auto noneActive = [&]() { return std::none_of(active.begin(), active.end(), [](char a) { return a; }); };
        for(PetscInt c = 0; c < p; ++c) active[c] = beta[c] > columnTolerance(c);
        PetscCall(monitorAndTest(ksp, *std::max_element(res.begin(), res.end())));
        // The default test compares max_c ||r_c|| to rtol max_c ||b_c|| : it would stop before the
        // columns with a small RHS reach their own tolerance, so only the per column test converges
        auto keepColumnCriterion = [&]() {
          if(defaultTest && ksp->reason > 0) ksp->reason = KSP_CONVERGED_ITERATING;
        };
        keepColumnCriterion();
        if(!ksp->reason && noneActive()) ksp->reason = KSP_CONVERGED_RTOL;

        while(!ksp->reason) {
          for(PetscInt c = 0; c < p; ++c) {
            k[c] = 0;
            s[c] = active[c] ? PetscScalar(1. / beta[c]) : PetscScalar(0.);
            if(active[c]) {
              std::fill(g[c].begin(), g[c].end(), Complex(0.));
              g[c][0] = beta[c];
            }
          }
          PetscCall(ops.scale(vPtr(0), m, s));
          PetscCall(PetscObjectStateIncrease((PetscObject)V[0]));

          for(PetscInt j = 0; j < restart && !ksp->reason; ++j) {
            PetscCall(applyOperator(ksp, V[j], V[j + 1]));
            // Classical Gram-Schmidt for all columns at once, 2 reductions per iteration whatever p
            // (+ 1 when reorthogonalized). The inactive columns are computed too (their v_j is
            // zero) and dropped by the scaling below.
            const PetscInt n = j + 1, n1 = n + 1;
            PetscScalar *w = vPtr(j + 1);
            PetscCall(PetscLogEventBegin(evOrthog, 0, 0, 0, 0));
            // w is column n of each basis : projecting on n + 1 columns also gives ||w||^2
            PetscCall(ops.dots(Vbase, ldBasis, m, n1, w, m, h.data()));
            PetscCall(ops.axpy(Vbase, ldBasis, m, n, h.data(), n1, -1., w, m));
            // Reorthogonalize when w' keeps less than ~5.5% of ||w||^2 (PETSc's "wnrm < 1.0286
            // hnrm" test). ||w'|| itself is always reduced explicitly : ||w||^2 - |h|^2 drifts,
            // its error is amplified at every iteration through the normalization of the basis.
            bool lost = false;
            for(PetscInt c = 0; c < p && !lost; ++c) {
              if(!active[c]) continue;
              const double w2 = PetscRealPart(h[c * n1 + n]);
              double proj2 = 0.;
              for(PetscInt i = 0; i < n; ++i) proj2 += std::norm(std::complex< double >(PetscRealPart(h[c * n1 + i]), PetscImaginaryPart(h[c * n1 + i])));
              lost = w2 - proj2 < (1. - 1. / (1.0286 * 1.0286)) * w2;
            }
            std::fill(h2.begin(), h2.end(), PetscScalar(0.));
            if(gm->refine == REFINE_ALWAYS || (gm->refine == REFINE_IFNEEDED && lost)) {
              PetscCall(ops.dots(Vbase, ldBasis, m, n, w, m, h2.data()));
              PetscCall(ops.axpy(Vbase, ldBasis, m, n, h2.data(), n, -1., w, m));
              ++nReorth;
            }
            PetscCall(ops.norms(w, m, tmp, hn));

            for(PetscInt c = 0; c < p; ++c) {
              s[c] = 0.;
              if(!active[c]) continue;
              if(hn[c] > 0.) s[c] = 1. / hn[c];

              Complex *Hj = H[c].data() + j * ldh;
              for(PetscInt i = 0; i <= j; ++i) {
                const PetscScalar hi = h[c * n1 + i] + h2[c * n + i];
                Hj[i] = Complex(PetscRealPart(hi), PetscImaginaryPart(hi));
              }
              Hj[j + 1] = hn[c];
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
              if(res[c] <= columnTolerance(c) || hn[c] == 0.) active[c] = false; // hn == 0 : exact solution in the space
            }
            PetscCall(ops.scale(w, m, s));
            PetscCall(PetscObjectStateIncrease((PetscObject)V[j + 1]));
            PetscCall(PetscLogEventEnd(evOrthog, 0, 0, 0, 0));
            ++ksp->its;
            sampleUsed();
            PetscCall(monitorAndTest(ksp, *std::max_element(res.begin(), res.end())));
            keepColumnCriterion();
            if(!ksp->reason && noneActive()) ksp->reason = KSP_CONVERGED_RTOL;
            if(!ksp->reason && ksp->its >= ksp->max_it) ksp->reason = KSP_DIVERGED_ITS;
          }

          // x_c += V_c y_c, with R y_c = g_c (R : the rotated Hessenberg, upper triangular).
          // One batched gemv : y_c is padded with zeros up to the largest k.
          PetscCall(PetscLogEventBegin(evUpdate, 0, 0, 0, 0));
          const PetscInt kMax = *std::max_element(k.begin(), k.end());
          if(kMax > 0) {
            std::fill(h.begin(), h.begin() + kMax * p, PetscScalar(0.));
            for(PetscInt c = 0; c < p; ++c) {
              const PetscInt kc = k[c];
              std::vector< Complex > yc(kc);
              for(PetscInt i = kc - 1; i >= 0; --i) {
                Complex sum = g[c][i];
                for(PetscInt l = i + 1; l < kc; ++l) sum -= H[c][i + l * ldh] * yc[l];
                yc[i] = sum / H[c][i + i * ldh];
              }
              for(PetscInt i = 0; i < kc; ++i) h[c * kMax + i] = PetscScalar(yc[i].real(), yc[i].imag());
            }
            PetscScalar *xa;
            PetscMemType mt;
            PetscInt ldx;
            PetscCall(MatDenseGetLDA(Xd, &ldx));
            PetscCall(MatDenseGetArrayAndMemType(Xd, &xa, &mt));
            PetscCall(ops.axpy(Vbase, ldBasis, m, kMax, h.data(), kMax, 1., xa, ldx));
            PetscCall(MatDenseRestoreArrayAndMemType(Xd, &xa));
          }
          PetscCall(PetscLogEventEnd(evUpdate, 0, 0, 0, 0));
          if(ksp->reason) break;

          // Restart from the true residual of the columns still running
          PetscCall(applyOperator(ksp, Xd, V[0]));
          PetscCall(MatAYPX(V[0], -1., Bd, SAME_NONZERO_PATTERN));
          PetscCall(ops.norms(vPtr(0), m, tmp, hn));
          for(PetscInt c = 0; c < p; ++c) {
            if(!active[c]) continue;
            beta[c] = res[c] = hn[c];
            active[c] = beta[c] > columnTolerance(c);
          }
          if(noneActive()) ksp->reason = KSP_CONVERGED_RTOL;
        }

        PetscCall(PetscInfo(ksp, "%" PetscInt_FMT " iterations, %" PetscInt_FMT " reorthogonalized\n", ksp->its, nReorth));
        {
          double loc[2] = {usedAfterBasis, usedPeak}, mx[2], mn[2];
          PetscCallMPI(MPIU_Allreduce(loc, mx, 2, MPI_DOUBLE, MPI_MAX, comm));
          PetscCallMPI(MPIU_Allreduce(loc, mn, 2, MPI_DOUBLE, MPI_MIN, comm));
          const double MiB = 1024. * 1024., basis = double(sizeof(PetscScalar)) * m * p * (restart + 1);
          PetscCall(PetscPrintf(comm, "gpugmres : GPU memory used (MemGetInfo, max over ranks) : %.0f MiB after allocating the Krylov basis (min %.0f ; basis on rank 0 : %.0f MiB), peak %.0f MiB during the iterations (min %.0f)\n", mx[0] / MiB, mn[0] / MiB, basis / MiB, mx[1] / MiB, mn[1] / MiB));
        }
        for(Mat &Vi : V) PetscCall(MatDestroy(&Vi));
        PetscCall(PetscDeviceFree(ops.dctx, Vbase));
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
        // Unprefixed -ksp_gmres_restart (the single RHS solver option) as default, -ddm_ksp_gmres_restart wins
        PetscCall(PetscOptionsGetInt(((PetscObject)ksp)->options, nullptr, "-ksp_gmres_restart", &gm->restart, nullptr));
        PetscOptionsHeadBegin(PetscOptionsObject, "KSP gpugmres options");
        PetscCall(PetscOptionsInt("-ksp_gmres_restart", "Number of Krylov directions before restart", "", gm->restart, &gm->restart, nullptr));
        PetscCall(PetscOptionsEnum("-ksp_orthogonalization_cgs_refinement_type", "Reorthogonalization of the classical Gram-Schmidt", "", cgsRefineTypes, (PetscEnum)gm->refine, (PetscEnum *)&gm->refine, nullptr));
        PetscOptionsHeadEnd();
        PetscFunctionReturn(PETSC_SUCCESS);
      }

      PetscErrorCode KSPView_GPUGMRES(KSP ksp, PetscViewer viewer)
      {
        PetscFunctionBegin;
        KSP_GPUGMRES *gm = static_cast< KSP_GPUGMRES * >(ksp->data);
        PetscCall(PetscViewerASCIIPrintf(viewer, "  restart=%" PetscInt_FMT ", CGS refinement %s, block operator %s\n", gm->restart, cgsRefineTypes[gm->refine], gm->blockOp ? "set" : "not set (column by column MatMult)"));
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
        PetscCall(PetscLogEventRegister("GPUGMRES Orthog", KSP_CLASSID, &evOrthog));
        PetscCall(PetscLogEventRegister("GPUGMRES Update", KSP_CLASSID, &evUpdate));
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

#else

namespace gmshddm
{
  namespace problem
  {
    PetscErrorCode KSPGPUGMRESRegister() { return PETSC_SUCCESS; }
    PetscErrorCode KSPGPUGMRESSetBlockOperator(KSP, KSPGPUGMRESBlockOperator) { return PETSC_SUCCESS; }
  } // namespace problem
} // namespace gmshddm

#endif // GMSHDDM_HAVE_GPUGMRES
