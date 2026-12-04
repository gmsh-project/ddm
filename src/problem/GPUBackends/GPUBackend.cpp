#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "GPUBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cublas_v2.h>
#include <petscdevice_cuda.h>
#elif defined(USE_HIP)
#include <hip/hip_runtime_api.h>
#endif

void gpumemset(void* ptr, int value, size_t numBytes) {
  #ifdef USE_CUDA
  cudaError_t err = cudaMemset(ptr, value, numBytes);
  if (err != cudaSuccess) {
    throw gmshfem::common::Exception("CUDA memset failed: " + std::string(cudaGetErrorString(err)));
  }
  #elif defined(USE_HIP)
  hipError_t err = hipMemset(ptr, value, numBytes);
  if (err != hipSuccess) {
    throw gmshfem::common::Exception("HIP memset failed: " + std::string(hipGetErrorString(err)));
  }
  #else
  throw gmshfem::common::Exception("USE_CUDA AND USE_HIP are not defined, cannot perform GPU memset");
  #endif
}

// Direction deduced from the pointers (unified addressing). Synchronized on both sides since
// PETSc works on its own stream, which the default-stream copy does not order against.
void gpumemcpy(void* dst, const void* src, size_t numBytes) {
  #ifdef USE_CUDA
  cudaDeviceSynchronize();
  cudaError_t err = cudaMemcpy(dst, src, numBytes, cudaMemcpyDefault);
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    throw gmshfem::common::Exception("CUDA memcpy failed: " + std::string(cudaGetErrorString(err)));
  }
  #elif defined(USE_HIP)
  hipDeviceSynchronize();
  hipError_t err = hipMemcpy(dst, src, numBytes, hipMemcpyDefault);
  if (err == hipSuccess) err = hipDeviceSynchronize();
  if (err != hipSuccess) {
    throw gmshfem::common::Exception("HIP memcpy failed: " + std::string(hipGetErrorString(err)));
  }
  #else
  throw gmshfem::common::Exception("USE_CUDA AND USE_HIP are not defined, cannot perform GPU memcpy");
  #endif
}

// height blocks of width bytes, pitches in bytes. Same synchronization as gpumemcpy
void gpumemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
  if (width == 0 || height == 0) return;
  #ifdef USE_CUDA
  cudaDeviceSynchronize();
  cudaError_t err = cudaMemcpy2D(dst, dpitch, src, spitch, width, height, cudaMemcpyDefault);
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    throw gmshfem::common::Exception("CUDA memcpy2D failed: " + std::string(cudaGetErrorString(err)));
  }
  #elif defined(USE_HIP)
  hipDeviceSynchronize();
  hipError_t err = hipMemcpy2D(dst, dpitch, src, spitch, width, height, hipMemcpyDefault);
  if (err == hipSuccess) err = hipDeviceSynchronize();
  if (err != hipSuccess) {
    throw gmshfem::common::Exception("HIP memcpy2D failed: " + std::string(hipGetErrorString(err)));
  }
  #else
  throw gmshfem::common::Exception("USE_CUDA AND USE_HIP are not defined, cannot perform GPU memcpy2D");
  #endif
}

bool isDeviceDense(Mat A)
{
  PetscBool flg = PETSC_FALSE;
  PetscObjectTypeCompareAny((PetscObject)A, &flg, MATSEQDENSECUDA, MATMPIDENSECUDA, MATSEQDENSEHIP, MATMPIDENSEHIP, "");
  return flg;
}

PetscErrorCode createDeviceDense(MPI_Comm comm, PetscInt m, PetscInt n, PetscInt M, PetscInt N, Mat *A, PetscScalar *data)
{
  PetscFunctionBegin;
#if defined(USE_CUDA)
  PetscCall(MatCreateDenseCUDA(comm, m, n, M, N, data, A));
#elif defined(USE_HIP)
  PetscCall(MatCreateDenseHIP(comm, m, n, M, N, data, A));
#else
  SETERRQ(comm, PETSC_ERR_SUP, "Device dense matrix needs CUDA or HIP");
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

// New device dense matrix with the same layout as like
PetscErrorCode deviceDenseLike(Mat like, Mat *dev)
{
  PetscFunctionBegin;
  PetscInt m, n, M, N;
  PetscCall(MatGetLocalSize(like, &m, &n));
  PetscCall(MatGetSize(like, &M, &N));
  PetscCall(createDeviceDense(PetscObjectComm((PetscObject)like), m, n, M, N, dev));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Local blocks of two dense matrices with the same layout, host or device on either side
PetscErrorCode copyDense(Mat src, Mat dst)
{
  PetscFunctionBegin;
  PetscInt m, N, ldaSrc, ldaDst;
  PetscCall(MatGetLocalSize(src, &m, nullptr));
  PetscCall(MatGetSize(src, nullptr, &N));
  PetscCall(MatDenseGetLDA(src, &ldaSrc));
  PetscCall(MatDenseGetLDA(dst, &ldaDst));
  const PetscScalar *s;
  PetscScalar *d;
  PetscMemType sType, dType;
  PetscCall(MatDenseGetArrayReadAndMemType(src, &s, &sType));
  PetscCall(MatDenseGetArrayWriteAndMemType(dst, &d, &dType));
  gpumemcpy2D(d, (size_t)ldaDst * sizeof(PetscScalar), s, (size_t)ldaSrc * sizeof(PetscScalar), (size_t)m * sizeof(PetscScalar), N);
  PetscCall(MatDenseRestoreArrayWriteAndMemType(dst, &d));
  PetscCall(MatDenseRestoreArrayReadAndMemType(src, &s));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode sfBcastVec(PetscSF sf, Vec x, Vec y)
{
  PetscFunctionBeginUser;
  const PetscScalar *xa;
  PetscScalar *ya;
  PetscMemType xm, ym;
  PetscCall(VecGetArrayReadAndMemType(x, &xa, &xm));
  PetscCall(VecGetArrayAndMemType(y, &ya, &ym));
  PetscCall(PetscSFBcastWithMemTypeBegin(sf, MPIU_SCALAR, xm, xa, ym, ya, MPI_REPLACE));
  PetscCall(PetscSFBcastEnd(sf, MPIU_SCALAR, xa, ya, MPI_REPLACE));
  PetscCall(VecRestoreArrayAndMemType(y, &ya));
  PetscCall(VecRestoreArrayReadAndMemType(x, &xa));
  PetscFunctionReturn(PETSC_SUCCESS);
}

#ifdef USE_CUDA
namespace
{
  // C (rows x cols, ld rows) = A^T, A cols x rows with ld cols
  cublasStatus_t transposeOnDevice(cublasHandle_t h, int rows, int cols, const PetscScalar *A, PetscScalar *C)
  {
#if defined(PETSC_USE_COMPLEX) && defined(PETSC_USE_REAL_SINGLE)
    const cuComplex one = {1.f, 0.f}, zero = {0.f, 0.f};
    return cublasCgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cols, &one, (const cuComplex *)A, cols, &zero, (const cuComplex *)C, rows, (cuComplex *)C, rows);
#elif defined(PETSC_USE_COMPLEX)
    const cuDoubleComplex one = {1., 0.}, zero = {0., 0.};
    return cublasZgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cols, &one, (const cuDoubleComplex *)A, cols, &zero, (const cuDoubleComplex *)C, rows, (cuDoubleComplex *)C, rows);
#elif defined(PETSC_USE_REAL_SINGLE)
    const float one = 1.f, zero = 0.f;
    return cublasSgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cols, &one, A, cols, &zero, C, rows, C, rows);
#else
    const double one = 1., zero = 0.;
    return cublasDgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cols, &one, A, cols, &zero, C, rows, C, rows);
#endif
  }
  // C = alpha A + beta B, no transposition
  cublasStatus_t axpbyOnDevice(cublasHandle_t h, int m, int n, PetscScalar alpha, const PetscScalar *A, int lda, PetscScalar beta, const PetscScalar *B, int ldb, PetscScalar *C, int ldc)
  {
#if defined(PETSC_USE_COMPLEX) && defined(PETSC_USE_REAL_SINGLE)
    const cuComplex a = {PetscRealPart(alpha), PetscImaginaryPart(alpha)}, b = {PetscRealPart(beta), PetscImaginaryPart(beta)};
    return cublasCgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &a, (const cuComplex *)A, lda, &b, (const cuComplex *)B, ldb, (cuComplex *)C, ldc);
#elif defined(PETSC_USE_COMPLEX)
    const cuDoubleComplex a = {PetscRealPart(alpha), PetscImaginaryPart(alpha)}, b = {PetscRealPart(beta), PetscImaginaryPart(beta)};
    return cublasZgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &a, (const cuDoubleComplex *)A, lda, &b, (const cuDoubleComplex *)B, ldb, (cuDoubleComplex *)C, ldc);
#elif defined(PETSC_USE_REAL_SINGLE)
    return cublasSgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &alpha, A, lda, &beta, B, ldb, C, ldc);
#else
    return cublasDgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &alpha, A, lda, &beta, B, ldb, C, ldc);
#endif
  }
} // namespace
#endif

#ifdef USE_CUDA
namespace {
  cusparseHandle_t gatherHandle = nullptr;
} // namespace
#endif

PetscErrorCode gpuGatherInit()
{
  PetscFunctionBeginUser;
#ifdef USE_CUDA
  if(gatherHandle == nullptr) PetscCheck(cusparseCreate(&gatherHandle) == CUSPARSE_STATUS_SUCCESS, PETSC_COMM_SELF, PETSC_ERR_LIB, "cusparseCreate failed");
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode gpuGatherVec(const PetscScalar *dense, size_t denseSize, const int *idx, PetscScalar *vals, size_t n)
{
  PetscFunctionBeginUser;
#ifdef USE_CUDA
  if(n == 0) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(gpuGatherInit());
  cusparseHandle_t handle = gatherHandle;
  cudaStream_t stream;
  PetscCall(PetscGetCurrentCUDAStream(&stream));
  cusparseSetStream(handle, stream);
#if defined(PETSC_USE_COMPLEX) && defined(PETSC_USE_REAL_SINGLE)
  const cudaDataType type = CUDA_C_32F;
#elif defined(PETSC_USE_COMPLEX)
  const cudaDataType type = CUDA_C_64F;
#elif defined(PETSC_USE_REAL_SINGLE)
  const cudaDataType type = CUDA_R_32F;
#else
  const cudaDataType type = CUDA_R_64F;
#endif
  cusparseSpVecDescr_t x;
  cusparseDnVecDescr_t y;
  cusparseStatus_t st = cusparseCreateSpVec(&x, (int64_t)denseSize, (int64_t)n, (void *)idx, (void *)vals, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, type);
  if(st == CUSPARSE_STATUS_SUCCESS) st = cusparseCreateDnVec(&y, (int64_t)denseSize, (void *)dense, type);
  if(st == CUSPARSE_STATUS_SUCCESS) st = cusparseGather(handle, y, x);
  cusparseDestroySpVec(x);
  cusparseDestroyDnVec(y);
  PetscCheck(st == CUSPARSE_STATUS_SUCCESS, PETSC_COMM_SELF, PETSC_ERR_LIB, "cusparseGather failed: %s", cusparseGetErrorString(st));
  PetscFunctionReturn(PETSC_SUCCESS);
#else
  (void)dense; (void)denseSize; (void)idx; (void)vals; (void)n;
  PetscFunctionReturn(PETSC_ERR_SUP);
#endif
}

PetscErrorCode deviceAminusB(PetscInt m, PetscInt n, const PetscScalar *A, PetscInt lda, const PetscScalar *B, PetscInt ldb, PetscScalar *C, PetscInt ldc)
{
  PetscFunctionBeginUser;
#ifdef USE_CUDA
  if(m == 0 || n == 0) PetscFunctionReturn(PETSC_SUCCESS);
  cublasHandle_t h;
  PetscCall(PetscCUBLASGetHandle(&h));
  cublasPointerMode_t mode;
  cublasGetPointerMode(h, &mode);
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
  const cublasStatus_t st = axpbyOnDevice(h, (int)m, (int)n, PetscScalar(1.), A, (int)lda, PetscScalar(-1.), B, (int)ldb, C, (int)ldc);
  cublasSetPointerMode(h, mode);
  PetscCheck(st == CUBLAS_STATUS_SUCCESS, PETSC_COMM_SELF, PETSC_ERR_LIB, "cublas geam failed");
  PetscFunctionReturn(PETSC_SUCCESS);
#else
  (void)m; (void)n; (void)A; (void)lda; (void)B; (void)ldb; (void)C; (void)ldc;
  PetscFunctionReturn(PETSC_ERR_SUP);
#endif
}

PetscErrorCode sfBcastColumnsTransposed(PetscSF sf1, PetscInt m, PetscInt n, const PetscScalar *g, Vec y)
{
  PetscFunctionBeginUser;
#ifdef USE_CUDA
  // Kept between calls : the scatter runs at every GMRES iteration
  static PetscScalar *tg = nullptr, *ty = nullptr;
  static size_t capacity = 0;
  static MPI_Datatype unit = MPI_DATATYPE_NULL;
  static PetscInt unitCols = 0;
  static PetscSF fullChecked = nullptr;
  static bool allLeaves = false;
  const size_t size = (size_t)m * (size_t)n;
  if(size > capacity) {
    if(tg) PetscCallCUDA(cudaFree(tg));
    if(ty) PetscCallCUDA(cudaFree(ty));
    PetscCallCUDA(cudaMalloc((void **)&tg, size * sizeof(PetscScalar)));
    PetscCallCUDA(cudaMalloc((void **)&ty, size * sizeof(PetscScalar)));
    capacity = size;
  }
  if(unitCols != n) {
    if(unit != MPI_DATATYPE_NULL) PetscCallMPI(MPI_Type_free(&unit));
    PetscCallMPI(MPI_Type_contiguous((PetscMPIInt)n, MPIU_SCALAR, &unit));
    PetscCallMPI(MPI_Type_commit(&unit));
    unitCols = n;
  }
  // Rows of y that are no leaf must keep their value : only skip copying y in when every row is a leaf
  if(fullChecked != sf1) {
    PetscInt nroots, nleaves;
    const PetscInt *ilocal;
    PetscCall(PetscSFGetGraph(sf1, &nroots, &nleaves, &ilocal, nullptr));
    bool full = nleaves == m;
    if(full && ilocal) {
      std::vector< char > seen(m, 0);
      for(PetscInt k = 0; k < nleaves && full; ++k) full = ilocal[k] >= 0 && ilocal[k] < m && !seen[ilocal[k]]++;
    }
    allLeaves = full;
    fullChecked = sf1;
  }
  cublasHandle_t h;
  PetscCall(PetscCUBLASGetHandle(&h));
  cublasPointerMode_t mode;
  cublasGetPointerMode(h, &mode);
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
  PetscScalar *ya;
  PetscCall(VecCUDAGetArray(y, &ya));
  PetscCheck(transposeOnDevice(h, (int)n, (int)m, g, tg) == CUBLAS_STATUS_SUCCESS, PETSC_COMM_SELF, PETSC_ERR_LIB, "cublas geam failed");
  if(!allLeaves) PetscCheck(transposeOnDevice(h, (int)n, (int)m, ya, ty) == CUBLAS_STATUS_SUCCESS, PETSC_COMM_SELF, PETSC_ERR_LIB, "cublas geam failed");
  PetscCall(PetscSFBcastWithMemTypeBegin(sf1, unit, PETSC_MEMTYPE_DEVICE, tg, PETSC_MEMTYPE_DEVICE, ty, MPI_REPLACE));
  PetscCall(PetscSFBcastEnd(sf1, unit, tg, ty, MPI_REPLACE));
  PetscCheck(transposeOnDevice(h, (int)m, (int)n, ty, ya) == CUBLAS_STATUS_SUCCESS, PETSC_COMM_SELF, PETSC_ERR_LIB, "cublas geam failed");
  PetscCall(VecCUDARestoreArray(y, &ya));
  cublasSetPointerMode(h, mode);
  PetscFunctionReturn(PETSC_SUCCESS);
#else
  (void)sf1; (void)m; (void)n; (void)g; (void)y;
  PetscFunctionReturn(PETSC_ERR_SUP);
#endif
}

bool gpuScatterAvailable() {
  #ifdef USE_CUDA
  return true;
  #else
  return false;
  #endif
}

#ifdef USE_CUDA
namespace {
  // gather = false : dense[idx[k]] = vals[k], gather = true : vals[k] = dense[idx[k]]
  void gpuScatterGather(bool gather, void* dense, size_t denseSize, const int64_t* idx, const void* vals, size_t nnz, int valueType, void* stream) {
    if (nnz == 0) return;
    static cusparseHandle_t handle = nullptr;
    if (handle == nullptr && cusparseCreate(&handle) != CUSPARSE_STATUS_SUCCESS)
      throw gmshfem::common::Exception("cusparseCreate failed");
    cusparseSetStream(handle, (cudaStream_t)stream);
    static const cudaDataType types[4] = {CUDA_C_32F, CUDA_C_64F, CUDA_R_32F, CUDA_R_64F};
    cusparseSpVecDescr_t x;
    cusparseDnVecDescr_t y;
    cusparseStatus_t st = cusparseCreateSpVec(&x, (int64_t)denseSize, (int64_t)nnz, (void*)idx, (void*)vals, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_BASE_ZERO, types[valueType]);
    if (st == CUSPARSE_STATUS_SUCCESS) st = cusparseCreateDnVec(&y, (int64_t)denseSize, dense, types[valueType]);
    if (st == CUSPARSE_STATUS_SUCCESS) st = gather ? cusparseGather(handle, y, x) : cusparseScatter(handle, x, y);
    cusparseDestroySpVec(x);
    cusparseDestroyDnVec(y);
    if (st != CUSPARSE_STATUS_SUCCESS)
      throw gmshfem::common::Exception(std::string(gather ? "cusparseGather" : "cusparseScatter") + " failed: " + cusparseGetErrorString(st));
  }
} // namespace
#endif

void gpuScatter(void* dense, size_t denseSize, const int64_t* idx, const void* vals, size_t nnz, int valueType, void* stream) {
  #ifdef USE_CUDA
  gpuScatterGather(false, dense, denseSize, idx, vals, nnz, valueType, stream);
  #else
  throw gmshfem::common::Exception("gpuScatter needs CUDA");
  #endif
}

void gpuGather(const void* dense, size_t denseSize, const int64_t* idx, void* vals, size_t nnz, int valueType, void* stream) {
  #ifdef USE_CUDA
  gpuScatterGather(true, (void*)dense, denseSize, idx, vals, nnz, valueType, stream);
  #else
  throw gmshfem::common::Exception("gpuGather needs CUDA");
  #endif
}

#ifdef HAVE_MAGMA
magma_int_t magma_zgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaDoubleComplex **dA_array, magma_int_t* ldda, magmaDoubleComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue){

  // solve LY=B, where Y = UX
  magmablas_ztrsm_vbatched(MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit, n, nrhs, MAGMA_Z_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  // solve UX = B
  magmablas_ztrsm_vbatched(MagmaLeft, MagmaUpper, MagmaNoTrans, MagmaNonUnit, n, nrhs, MAGMA_Z_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  return 0;
}

magma_int_t magma_cgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaFloatComplex **dA_array, magma_int_t* ldda, magmaFloatComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue){
  // solve LY=B, where Y = UX
  magmablas_ctrsm_vbatched(MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit, n, nrhs, MAGMA_C_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  // solve UX = B
  magmablas_ctrsm_vbatched(MagmaLeft, MagmaUpper, MagmaNoTrans, MagmaNonUnit, n, nrhs, MAGMA_C_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  return 0;
}
#endif // HAVE_MAGMA

namespace gmshddm 
{
  namespace problem 
  {

    template< class T_Scalar >
    bool GPUBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
      return false;
    }

    template< class T_Scalar >
    bool GPUBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat > &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
      return false;
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::setNumRhs(unsigned numRhs)
    {
      // Most backends only need numRhs at uploadLocalSystemRHS
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::factAndSolve()
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::solve()
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::scatterToInterface(Mat Y)
    {
      throw gmshfem::common::Exception("Multi RHS is not supported by this GPU backend yet.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, 
                                                      std::unordered_map< unsigned, unsigned >& _interfaceSizes,
                                                      std::map<unsigned, IS>& _interfaceIndices,
                                                      std::map<unsigned, IS> &_shiftedIdentity,
                                                      unsigned localGSize,
                                                      Vec &outgoingGVolumeVec,
                                                      std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, 
                                             std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, 
                                             std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::computeFlops()
    {
      // avg holds the running sum: keep it intact so a repeated call prints the same mean
      const double avg = (itCount > 0) ? this->avg / double(itCount) : this->avg;
      gmshfem::msg::info << "GPU Backend timings over " << itCount << " iterations : min = " << min << " sec, max = " << max << " sec, avg = " << avg << " sec." << gmshfem::msg::endl;
      // In FLOP/S
      double flopPerByte = this->gflops / (data / 1e9);
      gmshfem::msg::info << "GPU Backend performance : AVG : " << this->gflops / avg << " GFLOP/s, MIN : " << this->gflops / max << " GFLOP/s, MAX : " << this->gflops / min << " GFLOP/s, FLOP/Byte : " << flopPerByte << " GFLOP/Byte." << gmshfem::msg::endl;

    }

    template class GPUBackend<std::complex<double>>;
    template class GPUBackend<std::complex<float>>;
    
  } // namespace problem
} // namespace gmshddm
