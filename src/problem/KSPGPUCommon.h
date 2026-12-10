// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

// Shared by the GPU multi-RHS Krylov solvers (gpugmres, gpubcgs). Internal : include from their .cpp only.

#ifndef H_GMSHDDM_KSPGPUCOMMON
#define H_GMSHDDM_KSPGPUCOMMON

#include "KSPGPUBlockOperator.h"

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
#include <type_traits>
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
    namespace gpuksp
    {
      // PetscDeviceMalloc/Calloc gained an alignment argument in PETSc 0f360c28cd4 without a version bump :
      // call the function behind them with the arity it has (F dependent, so the other branch is not compiled)
      template< class T, class F = decltype(&PetscDeviceAllocate_Private) >
      PetscErrorCode deviceAllocate(PetscDeviceContext dctx, PetscBool zero, size_t n, T **ptr)
      {
        F alloc = &PetscDeviceAllocate_Private;
        if constexpr(std::is_invocable_v< F, PetscDeviceContext, PetscBool, PetscMemType, size_t, size_t, size_t, void ** >)
          return alloc(dctx, zero, PETSC_MEMTYPE_DEVICE, n * sizeof(T), (size_t)PETSC_DECIDE, alignof(T), (void **)ptr);
        else
          return alloc(dctx, zero, PETSC_MEMTYPE_DEVICE, n * sizeof(T), alignof(T), (void **)ptr);
      }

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
          PetscCall(deviceAllocate(dctx, PETSC_FALSE, (size_t)maxN * p, &dCoef));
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

        // dst_c = src_c, one column
        PetscErrorCode copyColumn(const PetscScalar *src, PetscScalar *dst, PetscInt ld, PetscInt c)
        {
          PetscFunctionBegin;
          if(m > 0) PetscCheck(BLAS(copy)(handle, m, BlasPtr{src + (size_t)c * ld}, 1, BlasPtr{dst + (size_t)c * ld}, 1) == 0, comm, PETSC_ERR_LIB, "copy failed");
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

      inline PetscErrorCode applyOperator(KSP ksp, KSPGPUBlockOperator blockOp, Mat in, Mat out)
      {
        PetscFunctionBegin;
        Mat A;
        PetscCall(KSPGetOperators(ksp, &A, nullptr));
        if(blockOp) {
          PetscCall(blockOp(A, in, out));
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

      inline PetscErrorCode monitorAndTest(KSP ksp, PetscReal rnorm)
      {
        PetscFunctionBegin;
        ksp->rnorm = rnorm;
        PetscCall(KSPLogResidualHistory(ksp, rnorm));
        PetscCall(KSPMonitor(ksp, ksp->its, rnorm));
        PetscCall((*ksp->converged)(ksp, ksp->its, rnorm, &ksp->reason, ksp->cnvP));
        PetscFunctionReturn(PETSC_SUCCESS);
      }
    } // namespace gpuksp
  } // namespace problem
} // namespace gmshddm

#endif // GMSHDDM_HAVE_GPUGMRES
#endif // H_GMSHDDM_KSPGPUCOMMON
