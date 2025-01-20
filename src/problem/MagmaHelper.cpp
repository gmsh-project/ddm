#include "MagmaHelper.h"

namespace gmshddm 
{
  namespace problem 
  {
    template< class T_Scalar >
    MagmaHelper<T_Scalar>::MagmaHelper()
    {
      magma_queue_create( 0, &_queue );
    }

    template< class T_Scalar >
    MagmaHelper<T_Scalar>::~MagmaHelper()
    {
      // Free memory
      magma_finalize();
    }

    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::convertMatrixCrsVectorToBatchedDenseMatrix(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Since magma need batched methods to have BOTH matrices of the same size AND number of RHS, we need to do some filling (they also need to be square . . .)
      _paddedMatrixSize = 0;
      _numMatrices = _mats.size();
      _ids = new unsigned long long[_numMatrices];
      // Get the max square matrix size
      size_t pos = 0;
      for (auto& [key, matrix]: _mats) {
        if (matrix.size(0) > _paddedMatrixSize) {
          _paddedMatrixSize = matrix.size(0);
        } else if (matrix.size(1) > _paddedMatrixSize) {
          _paddedMatrixSize = matrix.size(1);
        }
        _ids[pos] = key;
        pos++;
      }

      _lda = _paddedMatrixSize;
      _ldda = magma_roundup(_paddedMatrixSize, 32);

      _ldb = _lda;
      _lddb = _ldda;

      // Allocate host memory
      _sizeA = _lda*_lda*_numMatrices;
      _sizeIPIV = _paddedMatrixSize*_numMatrices;
      _sizeINFO = _numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = _ldda * _ldda * _numMatrices * sizeof(Magma_Scalar) + 2 * _ldda * _numMatrices * sizeof(Magma_Scalar);
      
      size_t avaialbeMemory = 0;
      size_t totalMemory = 0;
      magma_mem_info(&avaialbeMemory, &totalMemory);

      if (requiredMemory > avaialbeMemory) {
        // TODO : Find a way to handle this case without trowing an exception -> Do multiple batch ?
        throw gmshfem::common::Exception("Not enough memory available for the batched magma routine");
      }
      
      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)
      magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Magma_Scalar) );
      magma_malloc_cpu( (void**) &_ipiv, _sizeIPIV*sizeof(magma_int_t));
      magma_malloc_cpu( (void**) &_cpu_info, _sizeINFO*sizeof(magma_int_t));

      // Allocate device memory
      magma_malloc( (magma_ptr*) _d_A, _ldda*_paddedMatrixSize*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) _d_ipiv, _lda*_numMatrices*sizeof(magma_int_t) );
      magma_malloc( (magma_ptr*) _d_info_array, _numMatrices*sizeof(magma_int_t) );

      magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dipiv_array, _numMatrices * sizeof(magma_int_t*) );

      // Fill the arrays
      size_t matrix_num = 0
      for (auto& [key, matrix]: _mats) {
        for(auto i = 0ULL; i < matrix.size(0); ++i) {
          for(auto j = matrix.ai(i); j < matrix.ai(i + 1); ++j) {
            // Ligne i Colonne aj[j] Valeur a[j]
            h_A[matrix_num*_lda*_lda + i*_lda + matrix.aj(j)] = matrix.a(j);
          }
        }
        matrix_num++;
      }

      // Do the funky magma stuff -> Need to do if on template type (awful)
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_zset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_zsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_zset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else constexpr(std::is_same_v<T_Scalar, double>) {
        magma_zsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_zset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else constexpr(std::is_same_v<T_Scalar, float>) {
        /*
        magma_hsetmatrix( N, N*batchCount,    h_A, lda, d_A, ldda, queue );
        magma_hset_pointer( dA_array, d_A, ldda, 0, 0, ldda*N, batchCount, queue );
        */
      }
      
      magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, _lda, _numMatrices, _queue );
      return;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::convertRHSVectorToBatchedRHSMatrix(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      _sizeB = _ldb * numRhs * _numMatrices;
      // Allocate host memory
      magma_malloc_cpu( (void**) &_h_B, _sizeB*sizeof(Magma_Scalar) );
      // Allocate device memory
      magma_malloc( (magma_ptr*) _d_B, _lddb*numRhs*_numMatrices*sizeof(Magma_Scalar) );

      magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );

      // Fill the arrays
      size_t matrix_num = 0
      for (auto& [key, matrix]: _rhs) {
        PetscInt m, n;
        PetscCall(MatGetSize(matrix, &m, &n));
        for (auto i = 0ULL; i < matrix.size(0); ++i) {
          h_B[matrix_num*_ldb*numRhs + i*numRhs] = matrix.a(i);
        }
      }
    }
  } // namespace problem
} // namespace gmshddm

/*
template <typename T> MyClass::doSomething() {
    //this is what I want:
    std::string value = "17";
    if constexpr(std::is_same_v<T, int>) {
         int myInt = atoi(value.c_str());
    } else constexpr(std::is_same_v<T, std::string>) {
         std::string myString = value;
    }
}
*/