#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "MagmaBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <petsc.h>
#include <chrono>
#include <algorithm>

#ifdef HAVE_MAGMA
namespace
{
  // Same names for both precisions. The _max_nocheck variants avoid MAGMA's host syncs at each call.
  magma_int_t vbGetrf(magma_int_t *m, magma_int_t *n, magmaFloatComplex **A, magma_int_t *ld, magma_int_t *info, magma_int_t bc, magma_queue_t q) { return magma_cgetrf_nopiv_vbatched(m, n, A, ld, info, bc, q); }
  magma_int_t vbGetrf(magma_int_t *m, magma_int_t *n, magmaDoubleComplex **A, magma_int_t *ld, magma_int_t *info, magma_int_t bc, magma_queue_t q) { return magma_zgetrf_nopiv_vbatched(m, n, A, ld, info, bc, q); }
  void vbTrsm(magma_side_t s, magma_trans_t t, magma_int_t maxM, magma_int_t maxN, magma_int_t *m, magma_int_t *n, magmaFloatComplex **A, magma_int_t *lda, magmaFloatComplex **B, magma_int_t *ldb, magma_int_t bc, magma_queue_t q) { magmablas_ctrsm_vbatched_max_nocheck(s, MagmaLower, t, MagmaNonUnit, maxM, maxN, m, n, MAGMA_C_ONE, A, lda, B, ldb, bc, q); }
  void vbTrsm(magma_side_t s, magma_trans_t t, magma_int_t maxM, magma_int_t maxN, magma_int_t *m, magma_int_t *n, magmaDoubleComplex **A, magma_int_t *lda, magmaDoubleComplex **B, magma_int_t *ldb, magma_int_t bc, magma_queue_t q) { magmablas_ztrsm_vbatched_max_nocheck(s, MagmaLower, t, MagmaNonUnit, maxM, maxN, m, n, MAGMA_Z_ONE, A, lda, B, ldb, bc, q); }
  // y -= op(A) x
  void vbGemv(magma_trans_t t, magma_int_t *m, magma_int_t *n, magmaFloatComplex **A, magma_int_t *lda, magmaFloatComplex **x, magma_int_t *inc, magmaFloatComplex **y, magma_int_t bc, magma_int_t maxM, magma_int_t maxN, magma_queue_t q) { magmablas_cgemv_vbatched_max_nocheck(t, m, n, MAGMA_C_NEG_ONE, A, lda, x, inc, MAGMA_C_ONE, y, inc, bc, maxM, maxN, q); }
  void vbGemv(magma_trans_t t, magma_int_t *m, magma_int_t *n, magmaDoubleComplex **A, magma_int_t *lda, magmaDoubleComplex **x, magma_int_t *inc, magmaDoubleComplex **y, magma_int_t bc, magma_int_t maxM, magma_int_t maxN, magma_queue_t q) { magmablas_zgemv_vbatched_max_nocheck(t, m, n, MAGMA_Z_NEG_ONE, A, lda, x, inc, MAGMA_Z_ONE, y, inc, bc, maxM, maxN, q); }
  // C -= op(A) op(B). _core : gemm_vbatched_max_nocheck has not the same argument order in MAGMA's header and source
  void vbGemm(magma_trans_t ta, magma_trans_t tb, magma_int_t maxM, magma_int_t maxN, magma_int_t maxK, magma_int_t *m, magma_int_t *n, magma_int_t *k, magmaFloatComplex **A, magma_int_t *lda, magmaFloatComplex **B, magma_int_t *ldb, magmaFloatComplex **C, magma_int_t *ldc, magma_int_t bc, magma_queue_t q) { magmablas_cgemm_vbatched_core(ta, tb, maxM, maxN, maxK, m, n, k, MAGMA_C_NEG_ONE, A, 0, 0, lda, B, 0, 0, ldb, MAGMA_C_ONE, C, 0, 0, ldc, bc, q); }
  void vbGemm(magma_trans_t ta, magma_trans_t tb, magma_int_t maxM, magma_int_t maxN, magma_int_t maxK, magma_int_t *m, magma_int_t *n, magma_int_t *k, magmaDoubleComplex **A, magma_int_t *lda, magmaDoubleComplex **B, magma_int_t *ldb, magmaDoubleComplex **C, magma_int_t *ldc, magma_int_t bc, magma_queue_t q) { magmablas_zgemm_vbatched_core(ta, tb, maxM, maxN, maxK, m, n, k, MAGMA_Z_NEG_ONE, A, 0, 0, lda, B, 0, 0, ldb, MAGMA_Z_ONE, C, 0, 0, ldc, bc, q); }
  void gpuCopy(magma_int_t n, magmaFloatComplex *x, magma_int_t incx, magmaFloatComplex *y, magma_int_t incy, magma_queue_t q) { magma_ccopy(n, x, incx, y, incy, q); }
  void gpuCopy(magma_int_t n, magmaDoubleComplex *x, magma_int_t incx, magmaDoubleComplex *y, magma_int_t incy, magma_queue_t q) { magma_zcopy(n, x, incx, y, incy, q); }
  // A <- A diag(d), n x n
  #ifdef USE_CUDA
  void scaleColumns(magma_int_t n, magmaFloatComplex *A, magma_int_t ld, magmaFloatComplex *d, magma_queue_t q) { cublasCdgmm(magma_queue_get_cublas_handle(q), CUBLAS_SIDE_RIGHT, n, n, A, ld, d, 1, A, ld); }
  void scaleColumns(magma_int_t n, magmaDoubleComplex *A, magma_int_t ld, magmaDoubleComplex *d, magma_queue_t q) { cublasZdgmm(magma_queue_get_cublas_handle(q), CUBLAS_SIDE_RIGHT, n, n, A, ld, d, 1, A, ld); }
  #elif defined(USE_HIP)
  void scaleColumns(magma_int_t n, magmaFloatComplex *A, magma_int_t ld, magmaFloatComplex *d, magma_queue_t q) { hipblasCdgmm(magma_queue_get_hipblas_handle(q), HIPBLAS_SIDE_RIGHT, n, n, (hipblasComplex *)A, ld, (hipblasComplex *)d, 1, (hipblasComplex *)A, ld); }
  void scaleColumns(magma_int_t n, magmaDoubleComplex *A, magma_int_t ld, magmaDoubleComplex *d, magma_queue_t q) { hipblasZdgmm(magma_queue_get_hipblas_handle(q), HIPBLAS_SIDE_RIGHT, n, n, (hipblasDoubleComplex *)A, ld, (hipblasDoubleComplex *)d, 1, (hipblasDoubleComplex *)A, ld); }
  #endif
  // B <- B A (A lower triangular, here a dense diagonal matrix)
  void vbTrmm(magma_int_t maxN, magma_int_t *n, magmaFloatComplex **A, magma_int_t *lda, magmaFloatComplex **B, magma_int_t *ldb, magma_int_t bc, magma_queue_t q) { magmablas_ctrmm_vbatched_max_nocheck(MagmaRight, MagmaLower, MagmaNoTrans, MagmaNonUnit, maxN, maxN, n, n, MAGMA_C_ONE, A, lda, B, ldb, bc, q); }
  void vbTrmm(magma_int_t maxN, magma_int_t *n, magmaDoubleComplex **A, magma_int_t *lda, magmaDoubleComplex **B, magma_int_t *ldb, magma_int_t bc, magma_queue_t q) { magmablas_ztrmm_vbatched_max_nocheck(MagmaRight, MagmaLower, MagmaNoTrans, MagmaNonUnit, maxN, maxN, n, n, MAGMA_Z_ONE, A, lda, B, ldb, bc, q); }
  void gpuZero(magma_int_t n, magmaFloatComplex *x, magma_queue_t q) { magmablas_claset(MagmaFull, n, 1, MAGMA_C_ZERO, MAGMA_C_ZERO, x, std::max<magma_int_t>(1, n), q); }
  void gpuZero(magma_int_t n, magmaDoubleComplex *x, magma_queue_t q) { magmablas_zlaset(MagmaFull, n, 1, MAGMA_Z_ZERO, MAGMA_Z_ZERO, x, std::max<magma_int_t>(1, n), q); }
  // valueType of gpuScatter / gpuGather
  template< class T > int scalarCode() { return std::is_same_v<T, std::complex<float>> ? 0 : std::is_same_v<T, std::complex<double>> ? 1 : std::is_same_v<T, float> ? 2 : 3; }
  void *cudaStreamOf(magma_queue_t q)
  {
    #ifdef USE_CUDA
    return magma_queue_get_cuda_stream(q);
    #else
    (void)q;
    return nullptr;
    #endif
  }
} // namespace
#endif // HAVE_MAGMA

namespace gmshddm 
{
  namespace problem 
  {
    template< class T_Scalar >
    MagmaBackend<T_Scalar>::MagmaBackend(int MPI_RANK)
    {
      this->needsVolumeSizes = true;
      #ifdef HAVE_MAGMA
      _MPI_RANK = MPI_RANK;
      PetscDevice _device;
#ifdef USE_CUDA
      PetscDeviceCreate(PETSC_DEVICE_CUDA, PETSC_DECIDE, &_device);
#elif defined(USE_HIP)
      PetscDeviceCreate(PETSC_DEVICE_HIP, PETSC_DECIDE, &_device);
#endif
      PetscDeviceView(_device, NULL);
      magma_init();

      // Determine the device ID to use given the current MPI rank
      PetscInt myDeviceID;
      PetscDeviceGetDeviceId(_device, &myDeviceID); // If there is only one device, use it
      std::cout << "Rank " << _MPI_RANK << " using device " << myDeviceID << std::endl;
      magma_queue_create( myDeviceID, &_queue );
      magma_setdevice(myDeviceID); // ???
      // Sanity check
      int settedDeviceID;
      magma_getdevice(&settedDeviceID);
      //std::cout << "Rank " << _MPI_RANK << " setted device " << settedDeviceID << std::endl;
      if (settedDeviceID != myDeviceID) {
        throw gmshfem::common::Exception("MAGMA device ID mismatch");
      }
      
      #endif // HAVE_MAGMA
    }

    template< class T_Scalar >
    MagmaBackend<T_Scalar>::~MagmaBackend()
    {
      // Free memory
      #ifdef HAVE_MAGMA
      magma_free( _d_A );
      magma_free( _d_B );
      magma_free( _d_info_array );
      magma_free( _d_n );
      magma_free( _d_ldn );
      magma_free( _d_nrhs );
      magma_free( _d_lddx );
      magma_free( _d_X );
      magma_free( _d_T );
      _symC.free();
      _symM.free();
      magma_free_cpu( _h_n );
      magma_free_cpu( _h_ldn );
      magma_free( _dA_array );
      magma_free( _dX_array );
      magma_free( _d_a );
      magma_free( _d_b );
      magma_free( _d_ones );
      magma_free( _d_lda );
      magma_free( _d_ldb );
      magma_free( _dD_array );
      magma_free( _dL_array );
      magma_free( _dXb_array );
      magma_free_cpu( _h_a );
      magma_finalize();
      delete _ids;
      delete _vectorSize;
      #endif // HAVE_MAGMA
    }

    template< class T_Scalar >
    bool MagmaBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      // vbatched routines : no padding, each matrix keeps its own size (same layout as MagmaSchurBackend)
      this->_numMatrices = _mats.size();
      _ids = new unsigned[this->_numMatrices];
      _vectorSize = new unsigned[this->_numMatrices];
      // TODO -> arreter avec le système des _ids et juste faire le même ordre que dans petsc -> Mes doms dans l'ordre croissant
      size_t position = 0;

      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      magma_imalloc_cpu(&_h_n, this->_numMatrices);
      // MAGMA's getrf/trsm checkers reject ld = 0 (METIS can produce empty partitions)
      magma_imalloc_cpu(&_h_ldn, this->_numMatrices);
      magma_imalloc_cpu(&_h_a, this->_numMatrices);

      size_t maxN = 0;
      this->gflops = 0;
      for (size_t i = 0; i < this->_numMatrices; i++){
        auto &matrix = _mats[_ids[i]];
        _vectorSize[i] = matrix.size(1); // Pur pari (c'est des matrices carrées sale poire de Roland)
        _h_n[i] = matrix.size(0);
        _h_ldn[i] = std::max<magma_int_t>(1, _h_n[i]);
        _h_a[i] = std::min<magma_int_t>(_h_n[i], (magma_int_t)indices[_ids[i]]);
        _nStartPos.push_back(_nTotal);
        _nTotal += _h_n[i];
        maxN = std::max<size_t>(maxN, _h_n[i]);
      }

      // operator[] of the map may insert : not in the parallel loops
      std::vector<gmshfem::algebra::MatrixCRS<T_Scalar> *> mats(this->_numMatrices);
      for (size_t m = 0; m < this->_numMatrices; m++) mats[m] = &_mats[_ids[m]];
      const long long nMatLL = this->_numMatrices;

      // Block LU needs the (volume, interface) block to be empty
      size_t nnzVolItf = 0;
      #pragma omp parallel for reduction(+:nnzVolItf) schedule(dynamic)
      for (long long m = 0; m < nMatLL; m++){
        auto &matrix = *mats[m];
        for (long long unsigned i = 0; i < (long long unsigned)_h_a[m]; ++i)
          for (long long unsigned j = matrix.ai()[i]; j < (long long unsigned)matrix.ai()[i + 1]; ++j)
            if ((magma_int_t)matrix.aj()[j] >= _h_a[m] && matrix.a()[j] != T_Scalar(0)) nnzVolItf++;
      }
      _blockLU = nnzVolItf == 0 && !getenv("GMSHDDM_MAGMA_FULL_LU");
      // The coupling block L is never factorized : sparse, unless GMSHDDM_MAGMA_DENSE_L=1
      if (_blockLU) {
        _lI.assign(_nTotal + 1, 0);
        size_t nnzL = 0;
        #pragma omp parallel for reduction(+:nnzL) schedule(dynamic)
        for (long long m = 0; m < nMatLL; m++){
          auto &matrix = *mats[m];
          for (size_t i = _h_a[m]; i < (size_t)_h_n[m]; ++i)
            for (size_t j = matrix.ai()[i]; j < (size_t)matrix.ai()[i + 1]; ++j)
              if ((magma_int_t)matrix.aj()[j] < _h_a[m]) {
                _lI[_nStartPos[m] + i + 1]++;
                nnzL++;
              }
        }
        _nnzL = nnzL;
      }
      _sparseL = _blockLU && _nnzL + _nTotal < (size_t)std::numeric_limits<PetscInt>::max() && !(getenv("GMSHDDM_MAGMA_DENSE_L") && std::atoi(getenv("GMSHDDM_MAGMA_DENSE_L")));
      if (_sparseL) {
        for (size_t r = 0; r < _nTotal; ++r) {
          // Explicit zero on the empty rows : PETSc's cuSPARSE SpMM rejects compressed rows
          if (_numRhs > 1 && _lI[r + 1] == 0) _lI[r + 1] = 1;
          _lI[r + 1] += _lI[r];
        }
        _lJ.resize(_lI.back());
        _lV.resize(_lI.back());
      } else {
        std::vector<PetscInt>().swap(_lI);
      }
      _symmetric = _sparseL && getenv("GMSHDDM_MAGMA_SYMMETRIC") && std::atoi(getenv("GMSHDDM_MAGMA_SYMMETRIC"));
      if (_symmetric) {
        if (getenv("GMSHDDM_MAGMA_SYMMETRIC_P")) _symP = std::max(1, std::atoi(getenv("GMSHDDM_MAGMA_SYMMETRIC_P")));
        double asym = 0.;
        #pragma omp parallel for reduction(max:asym) schedule(dynamic)
        for (long long i = 0; i < nMatLL; i++) asym = std::max(asym, asymmetry(*mats[i], _h_a[i]));
        const double tol = std::is_same_v<T_Scalar, std::complex<float>> ? 1e-5 : 1e-10;
        gmshfem::msg::info << "MagmaBackend : LL^T with " << _symP << " block columns, max |A - A^T| / |A| of C and M = " << asym << gmshfem::msg::endl;
        if (!(asym <= tol)) {
          gmshfem::msg::warning << "MagmaBackend : C or M is not symmetric, back to LU" << gmshfem::msg::endl;
          _symmetric = false;
        }
      }
      if (_symmetric) {
        std::vector<magma_int_t> na(_h_a, _h_a + this->_numMatrices), nb(this->_numMatrices);
        for (size_t i = 0; i < this->_numMatrices; i++) nb[i] = _h_n[i] - _h_a[i];
        _symC.layout(na, _symP, 0);
        _symM.layout(nb, _symP, _symC.elems);
      }
      gmshfem::msg::info << "MagmaBackend : block LU " << (_blockLU ? "on" : "off") << " (" << nnzVolItf << " nonzeros in the (volume, interface) blocks)" << gmshfem::msg::endl;
      // Block LU stores C (a x a), L (b x a) and M (b x b) back to back, without the zero block
      for (size_t i = 0; i < this->_numMatrices; i++){
        const size_t a = _h_a[i], b = _h_n[i] - _h_a[i];
        _AStartPos.push_back(_AElems);
        if (!_symmetric) _AElems += _blockLU ? a * a + (_sparseL ? 0 : b * a) + b * b : (size_t)_h_n[i] * (size_t)_h_n[i];
        // complex gemm : 8 flops per multiply-add
        this->gflops += (_blockLU ? FLOPS_ZGETRS((double)a, 1) + (_sparseL ? 0. : 8. * a * b) + FLOPS_ZGETRS((double)b, 1) : FLOPS_ZGETRS(_h_n[i], 1)) * std::max(1u, _numRhs) / 1e9;
      }

      if (_symmetric) _AElems = _symC.elems + _symM.elems;
      if (_sparseL) this->gflops += 8. * _nnzL * std::max(1u, _numRhs) / 1e9;
      gmshfem::msg::info << "MagmaBackend : " << (_sparseL ? "sparse" : "dense") << " coupling block L (" << _nnzL << " nonzeros)" << gmshfem::msg::endl;

      std::cout << " - max size : " << maxN << " mean size : " << (this->_numMatrices ? _nTotal / this->_numMatrices : 0) << std::endl;

      // Kept for the logs / base class, the batched kernels only use the per matrix sizes
      this->_lda = maxN;
      this->_ldda = magma_roundup(maxN, 32);

      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = _AElems * sizeof(Magma_Scalar) + _nTotal * sizeof(Magma_Scalar);
      if (_sparseL) requiredMemory += _lJ.size() * (sizeof(Magma_Scalar) + sizeof(PetscInt)) + _lI.size() * sizeof(PetscInt);
      this->data = requiredMemory;
      std::cout << " - Required memory : " << requiredMemory / 1e9 << " (padded would be " << (double)this->_ldda * maxN * this->_numMatrices * sizeof(Magma_Scalar) / 1e9 << ")" << std::endl;
      _requiredMemory += requiredMemory;

      // Allocate device memory
      magma_malloc( (magma_ptr*) &_d_A, _AElems*sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_info_array, this->_numMatrices*sizeof(magma_int_t) );
      magma_malloc( (void**) &_dA_array,    this->_numMatrices * sizeof(Magma_Scalar*) );

      magma_imalloc(&_d_n, this->_numMatrices + 1); // vbatched routines write the max in the last slot
      magma_imalloc(&_d_ldn, this->_numMatrices + 1);
      magma_setvector(this->_numMatrices, sizeof(magma_int_t), _h_n, 1, _d_n, 1, _queue);
      magma_setvector(this->_numMatrices, sizeof(magma_int_t), _h_ldn, 1, _d_ldn, 1, _queue);

      // Calls emit(position in _d_A, value) for the dense entries of matrix m, the sparse L entries go to _lJ, _lV if writeL
      auto scanMatrix = [&](size_t m, bool writeL, auto &&emit) {
        auto &matrix = *mats[m];
        const auto *ai = matrix.ai().data();
        const auto *aj = matrix.aj().data();
        const auto *va = matrix.a().data();
        const size_t ld = _h_n[m];
        const size_t a = _h_a[m], b = ld - a, lda = std::max<size_t>(1, a), ldb = std::max<size_t>(1, b);
        const size_t A0 = _AStartPos[m], L0 = A0 + a * a, M0 = _sparseL ? L0 : L0 + b * a;
        for (size_t i = 0; i < ld; ++i) {
          size_t l = _sparseL ? (size_t)_lI[_nStartPos[m] + i] : 0;
          if (writeL && _sparseL && (size_t)_lI[_nStartPos[m] + i + 1] > l) _lJ[l] = (PetscInt)(_nStartPos[m] + i); // overwritten unless the row is empty
          for (size_t j = ai[i]; j < (size_t)ai[i + 1]; ++j) {
            const size_t col = aj[j];
            size_t dst;
            if (!_blockLU) dst = A0 + col * ld + i;
            else if (_sparseL && i >= a && col < a) {
              if (writeL) {
                _lJ[l] = (PetscInt)(_nStartPos[m] + col);
                _lV[l] = PetscScalar(va[j]);
              }
              l++;
              continue;
            }
            else if (_symmetric) {
              if ((i < a) != (col < a)) continue; // explicit zero of the (volume, interface) block
              const SymFactor &f = i < a ? _symC : _symM;
              const size_t row = i < a ? i : i - a, c = i < a ? col : col - a;
              const int k = f.blockOf(m, c);
              const size_t o = f.h_o[k][m];
              if (row < o) continue;
              dst = f.start + f.pos[k][m] + (c - o) * f.ld(k, m) + (row - o);
            }
            else if (col < a) dst = i < a ? A0 + col * lda + i : L0 + col * ldb + (i - a);
            else if (i >= a) dst = M0 + (col - a) * ldb + (i - a);
            else continue; // explicit zero of the (volume, interface) block
            emit(dst, va[j]);
          }
        }
      };
      auto toMagma = [](const T_Scalar &v) {
        Magma_Scalar r;
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) r = MAGMA_Z_MAKE(v.real(), v.imag());
        else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) r = MAGMA_C_MAKE(v.real(), v.imag());
        else r = v;
        return r;
      };
      std::vector<size_t> cnt(this->_numMatrices + 1, 0);
      #pragma omp parallel for schedule(dynamic)
      for (long long m = 0; m < nMatLL; m++) {
        size_t c = 0;
        scanMatrix(m, false, [&](size_t, const T_Scalar &) { ++c; });
        cnt[m + 1] = c;
      }
      size_t nnz = 0;
      for (size_t m = 0; m < this->_numMatrices; m++) nnz += cnt[m + 1];

      if (gpuScatterAvailable()) {
        // No dense copy on the host (it was the size of _d_A per rank) : (index, value) pairs scattered on the device, by groups of matrices
        for (size_t o = 0; o < _AElems; o += (size_t)1 << 30) gpuZero((magma_int_t)std::min<size_t>((size_t)1 << 30, _AElems - o), _d_A + o, _queue); // on the queue, unlike cudaMemset
        const size_t cap = (size_t)1 << 22; // temporary GPU buffers kept small : the largest runs were sized without them
        size_t bufSize = 0;
        std::vector<size_t> groups(1, 0);
        while (groups.back() < this->_numMatrices) {
          size_t m = groups.back(), total = 0;
          while (m < this->_numMatrices && (m == groups.back() || total + cnt[m + 1] <= cap)) total += cnt[++m];
          bufSize = std::max(bufSize, total);
          groups.push_back(m);
        }
        std::vector<int64_t> idx(bufSize);
        std::vector<Magma_Scalar> val(bufSize);
        int64_t *d_idx = NULL;
        Magma_Scalar *d_val = NULL;
        if (bufSize && (magma_malloc((void **)&d_idx, bufSize * sizeof(int64_t)) != MAGMA_SUCCESS || magma_malloc((void **)&d_val, bufSize * sizeof(Magma_Scalar)) != MAGMA_SUCCESS))
          throw gmshfem::common::Exception("MagmaBackend : out of GPU memory for the scatter buffers");
        for (size_t g = 0; g + 1 < groups.size(); ++g) {
          const long long m0 = groups[g], m1 = groups[g + 1];
          std::vector<size_t> off(m1 - m0 + 1, 0);
          for (long long m = m0; m < m1; m++) off[m - m0 + 1] = off[m - m0] + cnt[m + 1];
          #pragma omp parallel for schedule(dynamic)
          for (long long m = m0; m < m1; m++) {
            size_t k = off[m - m0];
            scanMatrix(m, true, [&](size_t d, const T_Scalar &v) { idx[k] = (int64_t)d; val[k++] = toMagma(v); });
          }
          const size_t c = off.back();
          if (c == 0) continue;
          magma_setvector(c, sizeof(int64_t), idx.data(), 1, d_idx, 1, _queue); // synchronous : the host buffers are free after
          magma_setvector(c, sizeof(Magma_Scalar), val.data(), 1, d_val, 1, _queue);
          gpuScatter(_d_A, _AElems, d_idx, d_val, c, scalarCode<T_Scalar>(), cudaStreamOf(_queue));
        }
        magma_queue_sync(_queue);
        magma_free(d_idx);
        magma_free(d_val);
      } else {
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _AElems);
        if (_h_A == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for h_A");
        }
        #pragma omp parallel for schedule(dynamic)
        for (long long m = 0; m < nMatLL; m++)
          scanMatrix(m, true, [&](size_t d, const T_Scalar &v) { _h_A[d] = toMagma(v); });
        if constexpr (sizeof(magma_int_t) >= 8) { // ILP64 MAGMA: the count cannot overflow (hopefully !)
          magma_setvector(_AElems, sizeof(Magma_Scalar), _h_A, 1, _d_A, 1, _queue);
        } else {
          // 32-bit magma_int_t: a single call silently overflows past 2^31 elements, copy in chunks
          const size_t copyChunk = (size_t)1 << 30;
          for (size_t offset = 0; offset < _AElems; offset += copyChunk) {
            magma_setvector((magma_int_t)std::min(copyChunk, _AElems - offset), sizeof(Magma_Scalar), _h_A + offset, 1, _d_A + offset, 1, _queue);
          }
        }
      }
      std::cout << " Mean matrix fill : " << static_cast<double>(nnz) / static_cast<double>(_AElems) * 100 << " %" << std::endl;
      Magma_Scalar **hA_array = (Magma_Scalar **)malloc(this->_numMatrices * sizeof(Magma_Scalar*));
      for (size_t i = 0; i < this->_numMatrices; i++){
        hA_array[i] = _d_A + _AStartPos[i];
      }
      magma_setvector(this->_numMatrices, sizeof(Magma_Scalar*), hA_array, 1, _dA_array, 1, _queue);
      if (_blockLU) {
        std::vector<magma_int_t> h_b(this->_numMatrices), h_lda(this->_numMatrices), h_ldb(this->_numMatrices);
        Magma_Scalar **hD_array = (Magma_Scalar **)malloc(this->_numMatrices * sizeof(Magma_Scalar*));
        Magma_Scalar **hL_array = (Magma_Scalar **)malloc(this->_numMatrices * sizeof(Magma_Scalar*));
        for (size_t i = 0; i < this->_numMatrices; i++){
          const size_t a = _h_a[i];
          h_b[i] = _h_n[i] - _h_a[i];
          h_lda[i] = std::max<magma_int_t>(1, _h_a[i]);
          h_ldb[i] = std::max<magma_int_t>(1, h_b[i]);
          hL_array[i] = hA_array[i] + a * a;
          hD_array[i] = hL_array[i] + (_sparseL ? 0 : (size_t)h_b[i] * a);
        }
        magma_imalloc(&_d_lda, this->_numMatrices + 1);
        magma_imalloc(&_d_ldb, this->_numMatrices + 1);
        magma_setvector(this->_numMatrices, sizeof(magma_int_t), h_lda.data(), 1, _d_lda, 1, _queue);
        magma_setvector(this->_numMatrices, sizeof(magma_int_t), h_ldb.data(), 1, _d_ldb, 1, _queue);
        magma_imalloc(&_d_a, this->_numMatrices + 1);
        magma_imalloc(&_d_b, this->_numMatrices + 1);
        magma_setvector(this->_numMatrices, sizeof(magma_int_t), _h_a, 1, _d_a, 1, _queue);
        magma_setvector(this->_numMatrices, sizeof(magma_int_t), h_b.data(), 1, _d_b, 1, _queue);
        std::vector<magma_int_t> h_ones(this->_numMatrices, 1);
        magma_imalloc(&_d_ones, this->_numMatrices + 1);
        magma_setvector(this->_numMatrices, sizeof(magma_int_t), h_ones.data(), 1, _d_ones, 1, _queue);
        magma_malloc( (void**) &_dD_array, this->_numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dL_array, this->_numMatrices * sizeof(Magma_Scalar*) );
        magma_setvector(this->_numMatrices, sizeof(Magma_Scalar*), hD_array, 1, _dD_array, 1, _queue);
        magma_setvector(this->_numMatrices, sizeof(Magma_Scalar*), hL_array, 1, _dL_array, 1, _queue);
        free(hD_array);
        free(hL_array);
      }
      free(hA_array);
      if (_symmetric) {
        uploadSym(_symC);
        uploadSym(_symM);
      }
      if (_sparseL) {
        MatCreateSeqAIJWithArrays(PETSC_COMM_SELF, (PetscInt)_nTotal, (PetscInt)_nTotal, _lI.data(), _lJ.data(), _lV.data(), &_Lmat);
        #ifdef USE_CUDA
        MatConvert(_Lmat, MATSEQAIJCUSPARSE, MAT_INPLACE_MATRIX, &_Lmat);
        #elif defined(USE_HIP)
        MatConvert(_Lmat, MATSEQAIJHIPSPARSE, MAT_INPLACE_MATRIX, &_Lmat);
        #endif
      }
      std::cout << "convertMatrixCrsVectorToBatchedDenseMatrix end" <<std::endl;

      // h_A will never be used again ! -> we can free it now
      std::cout << "Freeing h_A" << std::endl;
      free(_h_A);
      _h_A = NULL;
      timer.tock();

      size_t internalDofs = 0;
      size_t interfaceDofs = 0;
      for (size_t i = 0; i < this->_numMatrices; i++){
        internalDofs += indices[_ids[i]];
      }
      for (size_t i = 0; i < this->_numMatrices; i++){
        auto matrix = _mats[_ids[i]];
        interfaceDofs += matrix.size(0) - indices[_ids[i]];
      }
      gmshfem::msg::info << "Physical DOFs : "<< internalDofs - 0.5 * interfaceDofs << " Internal DOFs : " << internalDofs << " Interface DOFs : " << interfaceDofs << gmshfem::msg::endl;
      
      gmshfem::msg::info << "uploadLocalSystemMatrices executed in " << timer << " s" << gmshfem::msg::endl;
      return true;
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Creating outgoing global volumes" << std::endl;
      // Create "Full" PetscMPIVector
      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _nTotal, (PetscScalar*)_d_X, &outgoingGVolumeVec);
      #elif defined(USE_HIP)
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _nTotal, (PetscScalar*)_d_X, &outgoingGVolumeVec);
      #else
      // Should not be possible and will break itself in like 15 instructions
      throw gmshfem::common::Exception("Niether CUDA or HIP detected but I'm in GPUMRES for some reason ???");
      #endif
      _outgoingGVolumeVec = &outgoingGVolumeVec;
      for (size_t i = 0; i < this->_numMatrices; i++){
        #ifdef USE_CUDA
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _vectorSize[i], (PetscScalar*)_d_X + _nStartPos[i], &outgoingGVolumes[_ids[i]]);
        #elif defined(USE_HIP)
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _vectorSize[i], (PetscScalar*)_d_X + _nStartPos[i], &outgoingGVolumes[_ids[i]]);
        #else
        // Should be even less possible
        throw gmshfem::common::Exception("Niether CUDA or HIP detected but I'm in GPUMRES for some reason ???");
        #endif
      }
      
      //VecView(outgoingGVolumes[0], PETSC_VIEWER_STDOUT_WORLD);
      // Create global scatter
      IS superInterfaceIndices;
      IS superShiftedIdentity;
      Vec localGout;
      std::vector<PetscInt> interfIndices;
      std::vector<PetscInt> shiftedIndices;
      #ifdef USE_CUDA
      VecCreateSeqCUDA(MPI_COMM_SELF, localGsize, &localGout);
      #elif defined(USE_HIP)
      VecCreateSeqHIP(MPI_COMM_SELF, localGsize, &localGout);
      #else
      // Should be even less possible
      throw gmshfem::common::Exception("Niether CUDA or HIP detected but I'm in GPUMRES for some reason ???");
      #endif
      for (size_t i = 0; i < this->_numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++){
          interfIndices.push_back(indices[j] + _nStartPos[i]);
        }
        ISRestoreIndices(currentInterface, &indices);

        IS currentShift = _shiftedIdentity[_ids[i]];
        ISGetIndices(currentShift, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++){
          shiftedIndices.push_back(indices[j]);
        }
        ISRestoreIndices(currentShift, &indices);

        ISDestroy(&currentInterface);
        ISDestroy(&currentShift);
      }

      ISCreateGeneral(MPI_COMM_SELF, interfIndices.size(), interfIndices.data(), PETSC_COPY_VALUES, &superInterfaceIndices);
      ISCreateGeneral(MPI_COMM_SELF, shiftedIndices.size(), shiftedIndices.data(), PETSC_COPY_VALUES, &superShiftedIdentity);

      VecScatterCreate(outgoingGVolumeVec, superInterfaceIndices, localGout, superShiftedIdentity, &fromVolumeToInterfaceScatter);

      ISDestroy(&superInterfaceIndices);
      ISDestroy(&superShiftedIdentity);
      VecDestroy(&localGout);
      _interfIndices = std::move(interfIndices);
      _shiftedIndices = std::move(shiftedIndices);
      _localGsize = localGsize;

      this->freeMagmaCPUArrays(); // Free the CPU arrays as they are not needed anymore
      timer.tock();
      gmshfem::msg::info << "createOutgoingGVolumes executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      _numRhs = numRhs;
      _sizeX = _nTotal * numRhs;
      std::cout << " Size X : " << _sizeX << " numRhs : " << numRhs << " this->_numMatrices : " << this->_numMatrices << std::endl;
      // Allocate host memory
      _sizeB = (unsigned long long)_ldb *(unsigned long long)numRhs * (unsigned long long)this->_numMatrices;
      _h_B = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeB);
      _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeX);
      // Allocate device memory
      _requiredMemory += _sizeX * sizeof(Magma_Scalar);
      magma_malloc( (magma_ptr*) &_d_X, _sizeX*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_dX_array,    this->_numMatrices * sizeof(Magma_Scalar*) );

      magma_imalloc(&_d_nrhs, this->_numMatrices + 1);
      std::vector<magma_int_t> h_nrhs(this->_numMatrices, numRhs);
      magma_setvector(this->_numMatrices, sizeof(magma_int_t), h_nrhs.data(), 1, _d_nrhs, 1, _queue);
      // Every matrix sees X with the same ld (_nTotal)
      magma_imalloc(&_d_lddx, this->_numMatrices + 1);
      std::vector<magma_int_t> h_lddx(this->_numMatrices, std::max<magma_int_t>(1, (magma_int_t)_nTotal));
      magma_setvector(this->_numMatrices, sizeof(magma_int_t), h_lddx.data(), 1, _d_lddx, 1, _queue);

      gpumemset(_d_B, 0, (size_t)_lddb*numRhs*this->_numMatrices*sizeof(Magma_Scalar));

      Magma_Scalar **hX_array = (Magma_Scalar **)malloc(this->_numMatrices * sizeof(Magma_Scalar*));
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _rhs[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n, lda; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        MatDenseGetLDA(matrix, &lda);
        const PetscScalar *array;
        MatDenseGetArrayRead(matrix, &array);
        for (PetscInt j = 0; j < n; ++j) {
          Magma_Scalar *X = _h_X + (size_t)j * _nTotal + _nStartPos[i];
          for (PetscInt k = 0; k < m; ++k) {
            const PetscScalar value = array[(size_t)j * lda + k];
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              X[k] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              X[k] = MAGMA_C_MAKE(value.real(), value.imag());
            } else {
              X[k] = value;
            }
          }
        }
        MatDenseRestoreArrayRead(matrix, &array);
        hX_array[i] = _d_X + _nStartPos[i];
      }

      magma_setvector(_sizeX, sizeof(Magma_Scalar), _h_X, 1, _d_X, 1, _queue);
      magma_setvector(this->_numMatrices, sizeof(Magma_Scalar*), hX_array, 1, _dX_array, 1, _queue);
      if (_blockLU) {
        for (size_t i = 0; i < this->_numMatrices; ++i) hX_array[i] += _h_a[i];
        if (_dXb_array == NULL) magma_malloc( (void**) &_dXb_array, this->_numMatrices * sizeof(Magma_Scalar*) );
        magma_setvector(this->_numMatrices, sizeof(Magma_Scalar*), hX_array, 1, _dXb_array, 1, _queue);
      }
      free(hX_array);
      if (_symmetric) {
        std::vector<size_t> rowC(_nStartPos), rowM(_nStartPos);
        for (size_t i = 0; i < this->_numMatrices; ++i) rowM[i] += _h_a[i];
        setSymX(_symC, rowC);
        setSymX(_symM, rowM);
      }

      // Flat view of X for scatterToInterface, also used by a single RHS sent through gpugmres (-blockSolve)
      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, (PetscInt)_sizeX, (PetscScalar*)_d_X, &_XallVec);
      #elif defined(USE_HIP)
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, (PetscInt)_sizeX, (PetscScalar*)_d_X, &_XallVec);
      #endif
      if (_numRhs > 1) {
        // SpMM output
        #ifdef USE_CUDA
        MatCreateSeqDenseCUDA(PETSC_COMM_SELF, _nTotal, _numRhs, (PetscScalar*)_d_X, &_Xmat);
        #elif defined(USE_HIP)
        MatCreateSeqDenseHIP(PETSC_COMM_SELF, _nTotal, _numRhs, (PetscScalar*)_d_X, &_Xmat);
        #endif
        MatAssemblyBegin(_Xmat, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(_Xmat, MAT_FINAL_ASSEMBLY);
        _multiProductReady = false;
      }
      if (_sparseL) {
        _requiredMemory += _sizeX * sizeof(Magma_Scalar);
        magma_malloc( (magma_ptr*) &_d_T, _sizeX*sizeof(Magma_Scalar) );
        #ifdef USE_CUDA
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, (PetscInt)_sizeX, (PetscScalar*)_d_T, &_TallVec);
        if (_numRhs > 1) MatCreateSeqDenseCUDA(PETSC_COMM_SELF, _nTotal, _numRhs, (PetscScalar*)_d_T, &_Tmat);
        #elif defined(USE_HIP)
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, (PetscInt)_sizeX, (PetscScalar*)_d_T, &_TallVec);
        if (_numRhs > 1) MatCreateSeqDenseHIP(PETSC_COMM_SELF, _nTotal, _numRhs, (PetscScalar*)_d_T, &_Tmat);
        #endif
        if (_numRhs > 1) {
          MatAssemblyBegin(_Tmat, MAT_FINAL_ASSEMBLY);
          MatAssemblyEnd(_Tmat, MAT_FINAL_ASSEMBLY);
        }
        _lProductReady = false;
      }
      timer.tock();
      gmshfem::msg::info << "uploadLocalSystemRHS executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto vector = _updatedRHS[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *array;
        VecGetSize(vector, &n);
        VecGetArray(vector, &array);
        for (PetscInt j = 0; j < n; ++j) {
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            _h_B[i*_ldb + j] = MAGMA_Z_MAKE(array[j].real(), array[j].imag()); 
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            _h_B[i*_ldb + j] = MAGMA_C_MAKE(array[j].real(), array[j].imag());
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            _h_B[i*_ldb + j] = array[j];
          } else {
            _h_B[i*_ldb + j] = array[j];
          }
        }
      }
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      } else {
        magma_ssetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      }
      timer.tock();
      gmshfem::msg::info << "uploadMultiplicationRHS executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _updatedRHS[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < m; ++j) {
          for (PetscInt k = 0; k < n; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_B[i*_ldb*_numRhs + j*_ldb + k] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_B[i*_ldb*_numRhs + j*_ldb + k] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_B[i*_ldb*_numRhs + j*_ldb + k] = value;
            } else {
              _h_B[i*_ldb*_numRhs + j*_ldb + k] = value;
            }
          }
        }
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zsetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_csetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          magma_dsetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        } else {
          magma_ssetmatrix( _ldb, _numRhs*this->_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        }
      }
      timer.tock();
      gmshfem::msg::info << "uploadMultiplicationRHS executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // freeMagmaCPUArrays (end of the preprocessing) released the host copy : the final solution needs it again
      if (_h_X == NULL) _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeX);
      // Fetch array from device
      magma_getvector(_sizeX, sizeof(Magma_Scalar), _d_X, 1, _h_X, 1, _queue);
      
      // Deal with the paddin
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < n; ++j) {
          const Magma_Scalar &v = _h_X[_nStartPos[i] + j];
          petscArray[j] = PetscScalar(v.x, v.y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // freeMagmaCPUArrays (end of the preprocessing) released the host copy : the final solution needs it again
      if (_h_X == NULL) _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeX);
      // Fetch array from device
      magma_getvector(_sizeX, sizeof(Magma_Scalar), _d_X, 1, _h_X, 1, _queue);
      // Deal with the padding
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n, lda; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        MatDenseGetLDA(matrix, &lda);
        m = std::min<PetscInt>(m, _h_n[i]);
        n = std::min<PetscInt>(n, std::max(1u, _numRhs));
        PetscScalar *array;
        MatDenseGetArray(matrix, &array);
        for (PetscInt j = 0; j < n; ++j) {
          const Magma_Scalar *X = _h_X + (size_t)j * _nTotal + _nStartPos[i];
          for (PetscInt k = 0; k < m; ++k) {
            array[(size_t)j * lda + k] = PetscScalar(X[k].x, X[k].y);
          }
        }
        MatDenseRestoreArray(matrix, &array);
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "setRHSMatrix" << std::endl;
      // Get the size of the matrices
      PetscInt m, n;
      m = 0;
      n = 0;
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
        MatGetSize(matrix, &m, &n);
        if (n > _rhsMat_n) {
          _rhsMat_n = n;
        }
      }
      _ldb = _rhsMat_n;
      _lddb = magma_roundup(_rhsMat_n, 32);
      std::cout << " - ldb :  " << _ldb << std::endl;
      std::cout << " - lddb :  " << _lddb << std::endl;
      std::cout << " - numRhs :  " << _numRhs << std::endl;

      // _numRhs comes from setNumRhs, called before the matrices are uploaded
      const size_t nbCols = std::max(1u, _numRhs);
      _requiredMemory += _lddb * nbCols * this->_numMatrices * sizeof(Magma_Scalar); // For the multiplication
      std::cout << " TOTAL MEM USAGE : " << _requiredMemory / 1e9 << std::endl;
      magma_malloc( (magma_ptr*) &_d_B, _lddb*nbCols*this->_numMatrices*sizeof(Magma_Scalar) );

      MatCreate(PETSC_COMM_SELF, &_sparseFullMatrix);
      #ifdef USE_CUDA
          MatSetType(_sparseFullMatrix, MATSEQAIJCUSPARSE);
      #elif defined(USE_HIP)
          MatSetType(_sparseFullMatrix, MATSEQAIJHIPSPARSE);
      #else
          throw gmshfem::common::Exception("Neither CUDA nor HIP detected");
      #endif

      PetscInt M = (PetscInt)_nTotal;
      PetscInt N = (PetscInt)_lddb    * (PetscInt)this->_numMatrices;
      MatSetSizes(_sparseFullMatrix, M, N, PETSC_DECIDE, PETSC_DECIDE);

      std::vector<PetscInt> d_nnz(M, 0);
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        Mat sub = rhsMatricesSparsified[_ids[i]];
        PetscInt m, n;
        MatGetSize(sub, &m, &n);

        const PetscInt *ia, *ja;
        PetscBool done;
        MatGetRowIJ(sub, 0, PETSC_FALSE, PETSC_FALSE, &m, &ia, &ja, &done);
        for (PetscInt r = 0; r < m; ++r)
          d_nnz[_nStartPos[i] + r] = std::max<PetscInt>(_numRhs > 1 ? 1 : 0, ia[r + 1] - ia[r]); // + explicit zero, see below
        MatRestoreRowIJ(sub, 0, PETSC_FALSE, PETSC_FALSE, &m, &ia, &ja, &done);
      }

      MatSeqAIJSetPreallocation(_sparseFullMatrix, 0, d_nnz.data());
      MatSetUp(_sparseFullMatrix);

      for (size_t i = 0; i < this->_numMatrices; ++i) {
        Mat sub = rhsMatricesSparsified[_ids[i]];
        PetscInt m, n;
        MatGetSize(sub, &m, &n);

        const PetscInt    *ia, *ja;
        const PetscScalar *va;
        PetscBool done;
        MatGetRowIJ(sub, 0, PETSC_FALSE, PETSC_FALSE, &m, &ia, &ja, &done);
        // Need values too — use MatSeqAIJGetArray
        PetscScalar *vals;
        MatSeqAIJGetArray(sub, &vals);

        PetscInt col_offset = (PetscInt)i * (PetscInt)_lddb;
        PetscInt row_offset = (PetscInt)_nStartPos[i];

        for (PetscInt r = 0; r < m; ++r) {
          PetscInt nnz_r = ia[r + 1] - ia[r];
          // Most rows are empty : PETSc would then switch to compressed rows, which its cuSPARSE SpMM (multi RHS) rejects
          if (nnz_r == 0 && _numRhs > 1) {
            PetscInt grow = row_offset + r;
            PetscScalar zero = 0.;
            MatSetValues(_sparseFullMatrix, 1, &grow, 1, &col_offset, &zero, INSERT_VALUES);
          }
          if (nnz_r == 0) continue;

          // Shift column indices to global block position
          std::vector<PetscInt> gcols(nnz_r);
          for (PetscInt k = 0; k < nnz_r; ++k)
            gcols[k] = col_offset + ja[ia[r] + k];

          PetscInt grow = row_offset + r;
          MatSetValues(_sparseFullMatrix, 1, &grow, nnz_r, gcols.data(), &vals[ia[r]], INSERT_VALUES);
        }

        MatSeqAIJRestoreArray(sub, &vals);
        MatRestoreRowIJ(sub, 0, PETSC_FALSE, PETSC_FALSE, &m, &ia, &ja, &done);
      }

      MatAssemblyBegin(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);
      MatAssemblyEnd(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);

      // Column 0 view, also the template of the Gread -> padded scatters
      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _lddb * this->_numMatrices, (PetscScalar*)_d_B, &_multRHS);
      #elif defined(USE_HIP)
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _lddb * this->_numMatrices, (PetscScalar*)_d_B, &_multRHS);
      #else
      throw gmshfem::common::Exception("Niether CUDA or HIP detected but I'm in GPUMRES for some reason ???");
      #endif
      if (_numRhs > 1) {
        #ifdef USE_CUDA
        MatCreateSeqDenseCUDA(PETSC_COMM_SELF, _lddb * this->_numMatrices, _numRhs, (PetscScalar*)_d_B, &_multRHSMat);
        #elif defined(USE_HIP)
        MatCreateSeqDenseHIP(PETSC_COMM_SELF, _lddb * this->_numMatrices, _numRhs, (PetscScalar*)_d_B, &_multRHSMat);
        #endif
        MatAssemblyBegin(_multRHSMat, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(_multRHSMat, MAT_FINAL_ASSEMBLY);
      }
      
      timer.tock();
      gmshfem::msg::info << "uploadRHSMatrix executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      //std::cout << "updateRHS" << std::endl;
      // Juste faire d_Mult * d_B -> d_X (avec d_B uploaded from host)
      // Should I use vbatched ??? 

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   //magma_zprint_gpu(_lddb, _numRhs*this->_numMatrices, _d_B, _lddb, _queue);
      // }

      PetscInt readSize;
      VecGetLocalSize(Gread, &readSize);
      if (_numRhs > 1 && (size_t)readSize == _localGsize * _numRhs) {
        // superG (all the columns) : each column into its padded column of _d_B, then one SpMM into X
        const size_t ldB = (size_t)_lddb * this->_numMatrices;
        const PetscScalar *gArray;
        #ifdef USE_CUDA
        VecCUDAGetArrayRead(Gread, &gArray);
        #elif defined(USE_HIP)
        VecHIPGetArrayRead(Gread, &gArray);
        #endif
        for (unsigned c = 0; c < _numRhs; ++c) {
          #ifdef USE_CUDA
          VecCUDAPlaceArray(_gColWrap, gArray + (size_t)c * _localGsize);
          VecCUDAPlaceArray(_bColWrap, (PetscScalar *)_d_B + c * ldB);
          #elif defined(USE_HIP)
          VecHIPPlaceArray(_gColWrap, gArray + (size_t)c * _localGsize);
          VecHIPPlaceArray(_bColWrap, (PetscScalar *)_d_B + c * ldB);
          #endif
          VecScatterBegin(_colToPadded, _gColWrap, _bColWrap, INSERT_VALUES, SCATTER_FORWARD);
          VecScatterEnd(_colToPadded, _gColWrap, _bColWrap, INSERT_VALUES, SCATTER_FORWARD);
          #ifdef USE_CUDA
          VecCUDAResetArray(_gColWrap);
          VecCUDAResetArray(_bColWrap);
          #elif defined(USE_HIP)
          VecHIPResetArray(_gColWrap);
          VecHIPResetArray(_bColWrap);
          #endif
        }
        #ifdef USE_CUDA
        VecCUDARestoreArrayRead(Gread, &gArray);
        #elif defined(USE_HIP)
        VecHIPRestoreArrayRead(Gread, &gArray);
        #endif
        if (!_multiProductReady) {
          // C already has the right type and size, so PETSc keeps our buffer
          MatProductCreateWithMat(_sparseFullMatrix, _multRHSMat, nullptr, _Xmat);
          MatProductSetType(_Xmat, MATPRODUCT_AB);
          MatProductSetFromOptions(_Xmat);
          MatProductSymbolic(_Xmat);
          _multiProductReady = true;
        }
        MatProductNumeric(_Xmat);
      } else {
        VecScatterBegin(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
        MatMult(_sparseFullMatrix, _multRHS, *_outgoingGVolumeVec);
      }
      //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);
      
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   if (_MPI_RANK == 0) {
      //     magma_zprint_gpu( _lddx, this->_numMatrices, _d_X, _lddx, _queue);
      //   }
      // }
      magma_int_t info = 0;
      // No gesv_nopiv_vbatched in MAGMA : getrf then our trsm based getrs (from MagmaSchurBackend)
      std::cout << " - MAGMA NUMRHS :  " << _numRhs << std::endl;
      if (_symmetric) {
        factSym(_symC);
        factSym(_symM);
      }
      else if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        if (_blockLU) {
          info = magma_zgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, this->_numMatrices, _queue);
          if (info == 0) info = magma_zgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, this->_numMatrices, _queue);
        } else {
          info = magma_zgetrf_nopiv_vbatched(_d_n, _d_n, _dA_array, _d_ldn, _d_info_array, this->_numMatrices, _queue);
        }
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        if (_blockLU) {
          info = magma_cgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, this->_numMatrices, _queue);
          if (info == 0) info = magma_cgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, this->_numMatrices, _queue);
        } else {
          info = magma_cgetrf_nopiv_vbatched(_d_n, _d_n, _dA_array, _d_ldn, _d_info_array, this->_numMatrices, _queue);
        }
      } else {
        throw gmshfem::common::Exception("MagmaBackend only supports complex scalars");
      }
      solveLocal();
      if (info != 0) {
        printf("magma_getrf_nopiv_vbatched returned argument error %lld: %s.\n", (long long) info, magma_strerror( info ));
      }
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   if (_MPI_RANK == 0) {
      //     magma_zprint_gpu( _lddx, this->_numMatrices, _d_X, _lddx, _queue);
      //   }
      // }
      size_t freeMem, totalMem;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      timer.tock();
      std::cout << "factAndSolve executed in " << timer.time() << " s" << std::endl;
      std::cout << "Peak GPU memory usage : " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB" << std::endl;
      std::cout << "MAGMABackend::factAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      #endif
    }

    #ifdef HAVE_MAGMA
    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::SymFactor::layout(const std::vector<magma_int_t> &sizes, int nBlocks, size_t first)
    {
      n = sizes;
      p = nBlocks;
      start = first;
      elems = 0;
      h_o.assign(p + 1, std::vector<magma_int_t>(n.size()));
      pos.assign(p, std::vector<size_t>(n.size()));
      maxW.assign(p, 0);
      maxRem.assign(p, 0);
      for (int k = 0; k <= p; ++k)
        for (size_t i = 0; i < n.size(); ++i) h_o[k][i] = (magma_int_t)((long long)n[i] * k / p);
      for (int k = 0; k < p; ++k) {
        for (size_t i = 0; i < n.size(); ++i) {
          pos[k][i] = elems;
          elems += (size_t)(n[i] - h_o[k][i]) * w(k, i);
          maxW[k] = std::max<magma_int_t>(maxW[k], w(k, i));
          maxRem[k] = std::max<magma_int_t>(maxRem[k], n[i] - h_o[k + 1][i]);
        }
      }
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::SymFactor::free()
    {
      for (auto *v : {&d_w, &d_rem, &d_ld}) {
        for (auto ptr : *v) magma_free(ptr);
        v->clear();
      }
      for (auto *v : {&d_diag, &d_panel, &d_X, &d_Xrest}) {
        for (auto ptr : *v) magma_free(ptr);
        v->clear();
      }
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::uploadSym(SymFactor &f)
    {
      const magma_int_t nMat = this->_numMatrices;
      auto uploadInt = [&](const std::vector<magma_int_t> &h) {
        magma_int_t *d = NULL;
        magma_imalloc(&d, nMat + 1); // vbatched routines write the max in the last slot
        magma_setvector(nMat, sizeof(magma_int_t), h.data(), 1, d, 1, _queue);
        return d;
      };
      auto uploadPtr = [&](const std::vector<Magma_Scalar *> &h) {
        Magma_Scalar **d = NULL;
        magma_malloc( (void**) &d, std::max<magma_int_t>(1, nMat) * sizeof(Magma_Scalar*) );
        magma_setvector(nMat, sizeof(Magma_Scalar*), h.data(), 1, d, 1, _queue);
        return d;
      };
      for (int k = 0; k < f.p; ++k) {
        std::vector<magma_int_t> w(nMat), rem(nMat), ld(nMat);
        std::vector<Magma_Scalar *> diag(nMat), panel(nMat);
        for (magma_int_t i = 0; i < nMat; ++i) {
          w[i] = f.w(k, i);
          rem[i] = f.n[i] - f.h_o[k + 1][i];
          ld[i] = f.ld(k, i);
          diag[i] = _d_A + f.start + f.pos[k][i];
          panel[i] = diag[i] + w[i];
        }
        f.d_w.push_back(uploadInt(w));
        f.d_rem.push_back(uploadInt(rem));
        f.d_ld.push_back(uploadInt(ld));
        f.d_diag.push_back(uploadPtr(diag));
        f.d_panel.push_back(uploadPtr(panel));
      }
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::setSymX(SymFactor &f, const std::vector<size_t> &firstRow)
    {
      const magma_int_t nMat = this->_numMatrices;
      for (int k = 0; k < f.p; ++k) {
        for (int rest = 0; rest < 2; ++rest) {
          std::vector<Magma_Scalar *> h(nMat);
          for (magma_int_t i = 0; i < nMat; ++i) h[i] = _d_X + firstRow[i] + f.h_o[k + rest][i];
          Magma_Scalar **d = NULL;
          magma_malloc( (void**) &d, std::max<magma_int_t>(1, nMat) * sizeof(Magma_Scalar*) );
          magma_setvector(nMat, sizeof(Magma_Scalar*), h.data(), 1, d, 1, _queue);
          (rest ? f.d_Xrest : f.d_X).push_back(d);
        }
      }
    }

    // Largest |A - A^T|_F / |A|_F of the two diagonal blocks, a : size of the first one
    template< class T_Scalar >
    double MagmaBackend<T_Scalar>::asymmetry(gmshfem::algebra::MatrixCRS<T_Scalar> &matrix, size_t a)
    {
      const auto *ai = matrix.ai().data();
      const auto *aj = matrix.aj().data();
      const auto *va = matrix.a().data();
      using Idx = std::decay_t<decltype(*aj)>;
      const size_t n = matrix.size(0);
      bool sorted = true;
      for (size_t r = 0; r < n && sorted; ++r)
        for (size_t j = ai[r] + 1; j < (size_t)ai[r + 1]; ++j)
          if (aj[j] <= aj[j - 1]) { sorted = false; break; }
      double diff[2] = {0., 0.}, norm[2] = {0., 0.};
      for (size_t r = 0; r < n; ++r) {
        for (size_t j = ai[r]; j < (size_t)ai[r + 1]; ++j) {
          const size_t c = aj[j];
          if ((r < a) != (c < a)) continue;
          T_Scalar t = T_Scalar(0);
          const auto *b = aj + ai[c], *e = aj + ai[c + 1];
          const auto *l = sorted ? std::lower_bound(b, e, (Idx)r) : std::find(b, e, (Idx)r);
          if (l != e && (size_t)*l == r) t = va[l - aj];
          diff[r >= a] += std::norm(va[j] - t);
          norm[r >= a] += std::norm(va[j]);
        }
      }
      double res = 0.;
      for (int b = 0; b < 2; ++b)
        if (norm[b] > 0.) res = std::max(res, std::sqrt(diff[b] / norm[b]));
      return res;
    }

    // Right-looking A = L L^T by block columns. The diagonal tile is L U with U = D L^T : its lower part is scaled by sqrt(D).
    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::factSym(SymFactor &f)
    {
      using Real = typename T_Scalar::value_type;
      const magma_int_t nMat = this->_numMatrices;
      const size_t stride = nMat + 1; // vbatched routines may write the max in the last slot
      // Few matrices : the per-matrix copies / scalings cost less than the trmm and its temporaries (measured crossover ~65 matrices)
      const bool batched = gpuScatterAvailable() && nMat >= 64;
      void *stream = cudaStreamOf(_queue);
      size_t badPivots = 0;
      auto tile = [&](int k, magma_int_t i) { return _d_A + f.start + f.pos[k][i]; };

      // Pointers and rows of all the trailing updates A(j:, j) -= L(j:, k) L(j, k)^T, uploaded once
      std::vector<std::vector<size_t>> upd(f.p, std::vector<size_t>(f.p, 0));
      std::vector<Magma_Scalar *> hUpd;
      std::vector<magma_int_t> hRows;
      for (int k = 0; k < f.p; ++k)
        for (int j = k + 1; j < f.p; ++j) {
          upd[k][j] = hUpd.size();
          for (magma_int_t i = 0; i < nMat; ++i) {
            hUpd.push_back(tile(k, i) + (f.h_o[j][i] - f.h_o[k][i]));
            hRows.push_back(f.n[i] - f.h_o[j][i]);
          }
          hUpd.push_back(NULL);
          hRows.push_back(0);
        }
      Magma_Scalar **dUpd = NULL;
      magma_int_t *dRows = NULL;
      if (!hUpd.empty()) {
        magma_malloc( (void**) &dUpd, hUpd.size() * sizeof(Magma_Scalar*) );
        magma_imalloc(&dRows, hRows.size());
        magma_setvector(hUpd.size(), sizeof(Magma_Scalar*), hUpd.data(), 1, dUpd, 1, _queue);
        magma_setvector(hRows.size(), sizeof(magma_int_t), hRows.data(), 1, dRows, 1, _queue);
      }

      // Diagonals of block column k, and the dense diag(sqrt(d)) of a group of matrices for the batched scaling (trmm)
      size_t maxDiag = 0, maxSq = 0, maxOneSq = 0;
      for (int k = 0; k < f.p; ++k) {
        size_t sd = 0, sq = 0;
        for (magma_int_t i = 0; i < nMat; ++i) {
          const size_t w = f.w(k, i);
          sd += w;
          sq += w * w;
          maxOneSq = std::max(maxOneSq, w * w);
        }
        maxDiag = std::max(maxDiag, sd);
        maxSq = std::max(maxSq, sq);
      }
      const size_t sCap = std::max(maxOneSq, std::min(maxSq, (size_t)1 << 22));
      Magma_Scalar *dBuf = NULL, *dS = NULL, *dSVal = NULL, **dSPtr = NULL;
      int64_t *dDiagIdx = NULL, *dSIdx = NULL;
      magma_int_t *dSLd = NULL;
      magma_malloc( (magma_ptr*) &dBuf, std::max<size_t>(1, maxDiag) * sizeof(Magma_Scalar) );
      if (batched) {
        magma_malloc( (magma_ptr*) &dDiagIdx, std::max<size_t>(1, maxDiag) * sizeof(int64_t) );
        magma_malloc( (magma_ptr*) &dSIdx, std::max<size_t>(1, maxDiag) * sizeof(int64_t) );
        magma_malloc( (magma_ptr*) &dS, std::max<size_t>(1, sCap) * sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &dSVal, std::max<size_t>(1, maxDiag) * sizeof(Magma_Scalar) );
        magma_malloc( (void**) &dSPtr, std::max<magma_int_t>(1, nMat) * sizeof(Magma_Scalar*) );
        magma_imalloc(&dSLd, stride);
      }
      std::vector<int64_t> hIdx(maxDiag), hSIdx(maxDiag);
      std::vector<Magma_Scalar *> hSPtr(nMat);
      std::vector<magma_int_t> hSLd(nMat);

      for (int k = 0; k < f.p; ++k) {
        if (f.maxW[k] == 0) continue;
        const magma_int_t info = vbGetrf(f.d_w[k], f.d_w[k], f.d_diag[k], f.d_ld[k], _d_info_array, nMat, _queue);
        if (info != 0) throw gmshfem::common::Exception("MagmaBackend : getrf_nopiv_vbatched failed on a diagonal tile (" + std::to_string(info) + ")");

        std::vector<size_t> off(nMat + 1, 0);
        for (magma_int_t i = 0; i < nMat; ++i) off[i + 1] = off[i] + f.w(k, i);
        std::vector<T_Scalar> d(off[nMat]);
        if (batched) {
          for (magma_int_t i = 0; i < nMat; ++i)
            for (size_t c = 0; c < f.w(k, i); ++c) hIdx[off[i] + c] = (int64_t)(f.start + f.pos[k][i] + c * (f.ld(k, i) + 1));
          magma_setvector(d.size(), sizeof(int64_t), hIdx.data(), 1, dDiagIdx, 1, _queue);
          gpuGather(_d_A, _AElems, dDiagIdx, dBuf, d.size(), scalarCode<T_Scalar>(), stream);
        } else {
          for (magma_int_t i = 0; i < nMat; ++i)
            if (f.w(k, i)) gpuCopy(f.w(k, i), tile(k, i), f.ld(k, i) + 1, dBuf + off[i], 1, _queue);
        }
        magma_getvector(d.size(), sizeof(Magma_Scalar), dBuf, 1, d.data(), 1, _queue);
        for (auto &x : d) {
          badPivots += !(std::isfinite(x.real()) && std::isfinite(x.imag())) || std::abs(x) == Real(0);
          x = std::sqrt(x);
        }
        magma_setvector(d.size(), sizeof(Magma_Scalar), d.data(), 1, dBuf, 1, _queue);
        if (batched) {
          // tile <- tile diag(s) by groups of at most sCap entries of diag(s), then diag(tile) = s
          for (magma_int_t i0 = 0; i0 < nMat;) {
            magma_int_t i1 = i0, maxW = 0;
            size_t sq = 0;
            while (i1 < nMat && (i1 == i0 || sq + f.w(k, i1) * f.w(k, i1) <= sCap)) {
              const size_t w = f.w(k, i1);
              hSPtr[i1 - i0] = dS + sq;
              hSLd[i1 - i0] = std::max<magma_int_t>(1, w);
              for (size_t c = 0; c < w; ++c) hSIdx[off[i1] - off[i0] + c] = (int64_t)(sq + c * (w + 1));
              sq += w * w;
              maxW = std::max<magma_int_t>(maxW, w);
              i1++;
            }
            const size_t nd = off[i1] - off[i0];
            if (nd) {
              magma_setvector(i1 - i0, sizeof(Magma_Scalar*), hSPtr.data(), 1, dSPtr, 1, _queue);
              magma_setvector(i1 - i0, sizeof(magma_int_t), hSLd.data(), 1, dSLd, 1, _queue);
              magma_setvector(nd, sizeof(int64_t), hSIdx.data(), 1, dSIdx, 1, _queue);
              gpuZero(sq, dS, _queue);
              // cuSPARSE rejects the unaligned dBuf + off[i0]
              magma_copyvector_async(nd, sizeof(Magma_Scalar), dBuf + off[i0], 1, dSVal, 1, _queue);
              gpuScatter(dS, sq, dSIdx, dSVal, nd, scalarCode<T_Scalar>(), stream);
              vbTrmm(maxW, f.d_w[k] + i0, dSPtr, dSLd, f.d_diag[k] + i0, f.d_ld[k] + i0, i1 - i0, _queue);
            }
            i0 = i1;
          }
          gpuScatter(_d_A, _AElems, dDiagIdx, dBuf, d.size(), scalarCode<T_Scalar>(), stream);
        } else {
          for (magma_int_t i = 0; i < nMat; ++i) {
            if (!f.w(k, i)) continue;
            scaleColumns(f.w(k, i), tile(k, i), f.ld(k, i), dBuf + off[i], _queue);
            gpuCopy(f.w(k, i), dBuf + off[i], 1, tile(k, i), f.ld(k, i) + 1, _queue);
          }
        }

        if (f.maxRem[k] == 0) continue;
        vbTrsm(MagmaRight, MagmaTrans, f.maxRem[k], f.maxW[k], f.d_rem[k], f.d_w[k], f.d_diag[k], f.d_ld[k], f.d_panel[k], f.d_ld[k], nMat, _queue);

        for (int j = k + 1; j < f.p; ++j) {
          if (f.maxW[j] == 0) continue;
          Magma_Scalar **dA = dUpd + upd[k][j];
          vbGemm(MagmaNoTrans, MagmaTrans, f.maxRem[j - 1], f.maxW[j], f.maxW[k], dRows + upd[k][j], f.d_w[j], f.d_w[k], dA, f.d_ld[k], dA, f.d_ld[k], f.d_diag[j], f.d_ld[j], nMat, _queue);
        }
      }
      magma_queue_sync(_queue);
      for (void *ptr : {(void *)dUpd, (void *)dRows, (void *)dBuf, (void *)dS, (void *)dSVal, (void *)dSPtr, (void *)dDiagIdx, (void *)dSIdx, (void *)dSLd}) magma_free(ptr);
      if (badPivots) gmshfem::msg::warning << "MagmaBackend : " << badPivots << " zero or non finite pivots in the LL^T" << gmshfem::msg::endl;
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::solveSym(SymFactor &f)
    {
      const magma_int_t nMat = this->_numMatrices;
      const magma_int_t nrhs = std::max(1u, _numRhs);
      for (int k = 0; k < f.p; ++k) {
        if (f.maxW[k] == 0) continue;
        vbTrsm(MagmaLeft, MagmaNoTrans, f.maxW[k], nrhs, f.d_w[k], _d_nrhs, f.d_diag[k], f.d_ld[k], f.d_X[k], _d_lddx, nMat, _queue);
        if (f.maxRem[k] == 0) continue;
        if (nrhs == 1) vbGemv(MagmaNoTrans, f.d_rem[k], f.d_w[k], f.d_panel[k], f.d_ld[k], f.d_X[k], _d_ones, f.d_Xrest[k], nMat, f.maxRem[k], f.maxW[k], _queue);
        else vbGemm(MagmaNoTrans, MagmaNoTrans, f.maxRem[k], nrhs, f.maxW[k], f.d_rem[k], _d_nrhs, f.d_w[k], f.d_panel[k], f.d_ld[k], f.d_X[k], _d_lddx, f.d_Xrest[k], _d_lddx, nMat, _queue);
      }
      for (int k = f.p - 1; k >= 0; --k) {
        if (f.maxW[k] == 0) continue;
        if (f.maxRem[k] > 0) {
          if (nrhs == 1) vbGemv(MagmaTrans, f.d_rem[k], f.d_w[k], f.d_panel[k], f.d_ld[k], f.d_Xrest[k], _d_ones, f.d_X[k], nMat, f.maxRem[k], f.maxW[k], _queue);
          else vbGemm(MagmaTrans, MagmaNoTrans, f.maxW[k], nrhs, f.maxRem[k], f.d_w[k], _d_nrhs, f.d_rem[k], f.d_panel[k], f.d_ld[k], f.d_Xrest[k], _d_lddx, f.d_X[k], _d_lddx, nMat, _queue);
        }
        vbTrsm(MagmaLeft, MagmaTrans, f.maxW[k], nrhs, f.d_w[k], _d_nrhs, f.d_diag[k], f.d_ld[k], f.d_X[k], _d_lddx, nMat, _queue);
      }
    }
    #endif // HAVE_MAGMA

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::solveLocal()
    {
      #ifdef HAVE_MAGMA
      // Just solve the full LU system
      if (!_blockLU) {
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>)
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_n, _d_nrhs, _dA_array, _d_ldn, _dX_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
        else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>)
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_n, _d_nrhs, _dA_array, _d_ldn, _dX_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
        return;
      }
      // x_s -= L x_v. No explicit sync : PETSc is on the default stream, ordered with the MAGMA queue
      auto applySparseL = [&]() {
        if (_numRhs <= 1) {
          MatMult(_Lmat, _XallVec, _TallVec);
        } else {
          if (!_lProductReady) {
            MatProductCreateWithMat(_Lmat, _Xmat, nullptr, _Tmat);
            MatProductSetType(_Tmat, MATPRODUCT_AB);
            MatProductSetFromOptions(_Tmat);
            MatProductSymbolic(_Tmat);
            _lProductReady = true;
          }
          MatProductNumeric(_Tmat);
        }
        VecAXPY(_XallVec, PetscScalar(-1.0), _TallVec);
      };
      // x_v = C^-1 b_v, then x_s = M^-1 (b_s - L x_v)
      if (_symmetric) {
        solveSym(_symC);
        applySparseL();
        solveSym(_symM);
      }
      else if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, _dX_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
        // a gemm with a single column is much slower than the gemv
        if (_sparseL) applySparseL();
        else if (_numRhs <= 1) magmablas_zgemv_vbatched(MagmaNoTrans, _d_b, _d_a, MAGMA_Z_NEG_ONE, _dL_array, _d_ldb, _dX_array, _d_ones, MAGMA_Z_ONE, _dXb_array, _d_ones, this->_numMatrices, _queue);
        else magmablas_zgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_nrhs, _d_a, MAGMA_Z_NEG_ONE, _dL_array, _d_ldb, _dX_array, _d_lddx, MAGMA_Z_ONE, _dXb_array, _d_lddx, this->_numMatrices, _queue);
        magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_nrhs, _dD_array, _d_ldb, _dXb_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, _dX_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
        if (_sparseL) applySparseL();
        else if (_numRhs <= 1) magmablas_cgemv_vbatched(MagmaNoTrans, _d_b, _d_a, MAGMA_C_NEG_ONE, _dL_array, _d_ldb, _dX_array, _d_ones, MAGMA_C_ONE, _dXb_array, _d_ones, this->_numMatrices, _queue);
        else magmablas_cgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_nrhs, _d_a, MAGMA_C_NEG_ONE, _dL_array, _d_ldb, _dX_array, _d_lddx, MAGMA_C_ONE, _dXb_array, _d_lddx, this->_numMatrices, _queue);
        magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_nrhs, _dD_array, _d_ldb, _dXb_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      
      //std::cout << "solveOnly" << std::endl;
      magma_int_t info;
      auto start = std::chrono::high_resolution_clock::now();
      solveLocal();
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zdscal(_sizeX, -1.0, _d_X, 1, _queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csscal(_sizeX, -1.0, _d_X, 1, _queue);
      } else {
        throw gmshfem::common::Exception("MagmaBackend only supports complex scalars");
      }
      // test
      magma_queue_sync(_queue); // Hope it dosn't destroy perfs ... (Shouldn't)
      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> elapsed = end - start;
      auto time = elapsed.count();
      if (this->min > time) this->min = time;
      if (this->max < time) this->max = time;
      this->avg += time;
      //std::cout << " - MAGMA solve time : " << time << " s" << std::endl;
      this->itCount++;
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      PetscInt readSize;
      VecGetLocalSize(Gread, &readSize);
      if (_numRhs > 1 && (size_t)readSize == (size_t)localGSize * _numRhs) {
        // superG : one scatter for a single column, applied column by column in updateFactRHS
        std::vector< PetscInt > padded;
        for (size_t i = 0; i < this->_numMatrices; ++i)
          for (size_t j = 0; j < _localGsSize[_ids[i]]; ++j)
            padded.push_back(i * _lddb + j);
        if (padded.size() != (size_t)localGSize) {
          throw gmshfem::common::Exception("MagmaBackend::allocateGread : the interface blocks (" + std::to_string(padded.size()) + ") do not add up to localGSize (" + std::to_string(localGSize) + ")");
        }
        IS fromIS, toIS;
        ISCreateStride(PETSC_COMM_SELF, localGSize, 0, 1, &fromIS);
        ISCreateGeneral(PETSC_COMM_SELF, padded.size(), padded.data(), PETSC_COPY_VALUES, &toIS);
        #ifdef USE_CUDA
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, localGSize, nullptr, &_gColWrap);
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, (PetscInt)_lddb * this->_numMatrices, nullptr, &_bColWrap);
        #elif defined(USE_HIP)
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, localGSize, nullptr, &_gColWrap);
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, (PetscInt)_lddb * this->_numMatrices, nullptr, &_bColWrap);
        #endif
        VecScatterCreate(_gColWrap, fromIS, _bColWrap, toIS, &_colToPadded);
        ISDestroy(&fromIS);
        ISDestroy(&toIS);
        timer.tock();
        gmshfem::msg::info << "MagmaBackend::allocateGread executed in " << timer << " s" << gmshfem::msg::endl;
        return;
      }
      PetscScalar *petscArray;
      // Get array
      #ifdef USE_CUDA
      VecCUDAGetArray(Gread, &petscArray);
      #endif
      #ifdef USE_HIP
      //std::cout << "allocate Gread HIP" << std::endl;
      VecHIPGetArray(Gread, &petscArray);
      #endif
      // with sparse we need to pad -> use _localGsCudaPtr to determine the local sizes
      // Create _multRHS to Gread scatter (basically copy withoput the padding)
      std::vector< PetscInt > inputIndices;
      PetscInt rstart, rend;
      VecGetOwnershipRange(Gread, &rstart, &rend);
      PetscInt localSize = rend - rstart;
      // for (size_t i = 0; i < this->_numMatrices; ++i) {
      //   std::cout << " - local size (GRead) " << _ids[i] << " : " << _localGsSize[_ids[i]createOutgoingGVolumes] << std::endl;
      // }
      IS outIS;
      ISCreateStride(MPI_COMM_WORLD, localSize, rstart, 1, &outIS);

      for (size_t i = 0; i < this->_numMatrices; ++i) {
        for (size_t j = 0; j < _localGsSize[_ids[i]]; ++j) {
          inputIndices.push_back(i * _lddb + j);
        }
      }

      IS indexIS;
      ISCreateGeneral(MPI_COMM_WORLD, inputIndices.size(), inputIndices.data(), PETSC_COPY_VALUES, &indexIS);
      VecScatterCreate(Gread, outIS, _multRHS, indexIS, &_fromPetscToPadded);
      VecScatterCreate(_multRHS, indexIS, Gread, outIS, &_fromPaddedToPetsc);

      timer.tock();
      gmshfem::msg::info << "MagmaBackend::allocateGread executed in " << timer << " s" << gmshfem::msg::endl;
      
      #endif
      // d_B has the correct value here !!!
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::setNumRhs(unsigned numRhs)
    {
      // Needed before uploadRHSMatrix, which sizes _d_B
      _numRhs = numRhs;
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::scatterToInterface(Mat Y)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      PetscInt mloc, ncols, lda;
      MatGetLocalSize(Y, &mloc, nullptr);
      MatGetSize(Y, nullptr, &ncols);
      MatDenseGetLDA(Y, &lda);
      if ((size_t)mloc != _localGsize || (unsigned)ncols != _numRhs || lda != mloc) {
        throw gmshfem::common::Exception("MagmaBackend::scatterToInterface : Y is " + std::to_string(mloc) + " x " + std::to_string(ncols) + " (lda " + std::to_string(lda) + "), expected " + std::to_string(_localGsize) + " x " + std::to_string(_numRhs));
      }
      if (!_blockedToInterfaceScatter) {
        // Column c : X rows shifted by c*_nTotal, Y rows shifted by c*_localGsize
        const size_t nI = _interfIndices.size();
        std::vector<PetscInt> from(nI * _numRhs), to(nI * _numRhs);
        for (unsigned c = 0; c < _numRhs; ++c) {
          for (size_t j = 0; j < nI; ++j) {
            from[c * nI + j] = _interfIndices[j] + (PetscInt)(c * _nTotal);
            to[c * nI + j] = _shiftedIndices[j] + (PetscInt)(c * _localGsize);
          }
        }
        IS isFrom, isTo;
        Vec yTemplate;
        ISCreateGeneral(PETSC_COMM_SELF, from.size(), from.data(), PETSC_COPY_VALUES, &isFrom);
        ISCreateGeneral(PETSC_COMM_SELF, to.size(), to.data(), PETSC_COPY_VALUES, &isTo);
        #ifdef USE_CUDA
        VecCreateSeqCUDA(PETSC_COMM_SELF, (PetscInt)_localGsize * _numRhs, &yTemplate);
        #elif defined(USE_HIP)
        VecCreateSeqHIP(PETSC_COMM_SELF, (PetscInt)_localGsize * _numRhs, &yTemplate);
        #endif
        VecScatterCreate(_XallVec, isFrom, yTemplate, isTo, &_blockedToInterfaceScatter);
        ISDestroy(&isFrom);
        ISDestroy(&isTo);
        VecDestroy(&yTemplate);
      }
      // Y may live on the host or on the device, the scatter handles both
      PetscScalar *yArray;
      PetscMemType memType;
      Vec yLocal;
      MatDenseGetArrayAndMemType(Y, &yArray, &memType);
      if (PetscMemTypeDevice(memType)) {
        #ifdef USE_CUDA
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, mloc * ncols, yArray, &yLocal);
        #elif defined(USE_HIP)
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, mloc * ncols, yArray, &yLocal);
        #endif
      }
      else {
        VecCreateSeqWithArray(PETSC_COMM_SELF, 1, mloc * ncols, yArray, &yLocal);
      }
      VecScatterBegin(_blockedToInterfaceScatter, _XallVec, yLocal, INSERT_VALUES, SCATTER_FORWARD);
      VecScatterEnd(_blockedToInterfaceScatter, _XallVec, yLocal, INSERT_VALUES, SCATTER_FORWARD);
      VecDestroy(&yLocal);
      MatDenseRestoreArrayAndMemType(Y, &yArray);
      #endif
    }

    template< class T_Scalar >
    void MagmaBackend<T_Scalar>::freeMagmaCPUArrays(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      free(_h_X); // both come from calloc
      free(_h_B);
      _h_X = NULL;
      _h_B = NULL;
      #endif
    }
    
    template class MagmaBackend<std::complex<double>>;
    template class MagmaBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm

// General TODO : -> Try to not use copys when possible (use pointers) -> can't since I have to do some filling ?
// Sparse for the SPMV/SPMM ? -> Need to find libs that can handle it OR do it myself (omg)
// -> Need to find a way to handle the case where the memory is not enough for the batched magma routine (do multiple batch ?)