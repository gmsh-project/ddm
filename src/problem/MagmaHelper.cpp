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
      #ifdef HAVE_MAGMA
      magma_free_cpu( _h_A );
      magma_free_cpu( _h_B );
      magma_free_cpu( _h_X );
      magma_free_cpu( _h_Mult );
      magma_free( _d_A );
      magma_free( _d_B );
      magma_free( _d_Mult );
      magma_free_cpu( _ipiv );
      magma_free( _d_ipiv );
      magma_free( _d_info_array );
      magma_free( _dA_array );
      magma_free( _dB_array );
      magma_free( _dX_array );
      magma_free( _d_ipiv_array );
      magma_free( _d_Mult_array );
      magma_finalize();
      #endif // HAVE_MAGMA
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
      _nrhs = new unsigned[_numMatrices];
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

      // Allocate device memory
      magma_malloc( (magma_ptr*) _d_A, _ldda*_paddedMatrixSize*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) _d_ipiv, _lda*_numMatrices*sizeof(magma_int_t) );
      magma_malloc( (magma_ptr*) _d_info_array, _numMatrices*sizeof(magma_int_t) );

      magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_d_ipiv_array, _numMatrices * sizeof(magma_int_t*) );

      // Fill the arrays
      size_t matrix_num = 0;
      for (auto& [key, matrix]: _mats) {
        auto matrix_ai = matrix.ai();
        auto matrix_aj = matrix.aj();
        auto matrix_a = matrix.a();
        for(auto i = 0ULL; i < matrix.size(0); ++i) {
          for(auto j = matrix_ai.at(i); j < matrix_ai.at(i + 1); ++j) {
            // Ligne i Colonne aj[j] Valeur a[j]
            PetscScalar value = matrix_a.at(j);
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_A[matrix_num*_lda*_lda + i*_lda + matrix_aj.at(j)] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_A[matrix_num*_lda*_lda + i*_lda + matrix_aj.at(j)] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_A[matrix_num*_lda*_lda + i*_lda + matrix_aj.at(j)] = value;
            } else {
              _h_A[matrix_num*_lda*_lda + i*_lda + matrix_aj.at(j)] = value;
            }
          } 
        }
        matrix_num++;
      }

      // Do the funky magma stuff -> Need to do if on template type (awful)
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_zset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_cset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_dset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else {
        magma_dsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_dset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      }
      
      magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, _lda, _numMatrices, _queue );
      return;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::convertRHSVectorToBatchedRHSMatrix(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      _sizeB = _ldb * numRhs * _numMatrices;
      // Allocate host memory
      magma_malloc_cpu( (void**) &_h_B, _sizeB*sizeof(Magma_Scalar) );
      magma_malloc_cpu( (void**) &_h_X, _sizeB*sizeof(Magma_Scalar) );
      // Allocate device memory
      magma_malloc( (magma_ptr*) _d_B, _lddb*numRhs*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (magma_ptr*) _d_X, _lddb*numRhs*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );

      // Fill the arrays
      size_t matrix_num = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _rhs[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        _nrhs[i] = n;
        for (auto j = 0ULL; j < m; ++j) {
          for (auto k = 0ULL; k < n; ++k) {
            PetscScalar value;
            MatGetValue(matrix, j, k, &value);
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_B[matrix_num*_ldb*numRhs + j*_ldb + k] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_B[matrix_num*_ldb*numRhs + j*_ldb + k] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_B[matrix_num*_ldb*numRhs + j*_ldb + k] = value;
            } else {
              _h_B[matrix_num*_ldb*numRhs + j*_ldb + k] = value;
            }
          }
        }
      }
      _numRhs = numRhs;
      // Do the funky magma stuff -> Need to do if on template type (awful)
      // Do the funky magma stuff -> Need to do if on template type (awful)
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
        magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_X, _ldb, _d_X, _lddb, _queue );
        magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
        magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_X, _ldb, _d_X, _lddb, _queue );
        magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_dset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
        magma_dsetmatrix( _ldb, _numRhs*_numMatrices, _h_X, _ldb, _d_X, _lddb, _queue );
        magma_dset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      } else {
        magma_ssetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_sset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
        magma_ssetmatrix( _ldb, _numRhs*_numMatrices, _h_X, _ldb, _d_X, _lddb, _queue );
        magma_sset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::uploadRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      size_t matrix_num = 0;
      
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _updatedRHS[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *array;
        VecGetSize(vector, &n);
        VecGetArray(vector, &array);
        for (auto j = 0ULL; j < n; ++j) {
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            _h_B[matrix_num*_ldb*1/*numRHS ?*/ + j] = MAGMA_Z_MAKE(array[j].real(), array[j].imag());
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            _h_B[matrix_num*_ldb*1/*numRHS ?*/ + j] = MAGMA_C_MAKE(array[j].real(), array[j].imag());
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            _h_B[matrix_num*_ldb*1/*numRHS ?*/ + j] = array[j];
          } else {
            _h_B[matrix_num*_ldb*1/*numRHS ?*/ + j] = array[j];
          }
        }
        VecRestoreArray(_updatedRHS[_ids[i]], &array);
        matrix_num++;
      }
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      } else {
        magma_ssetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::uploadRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      size_t matrix_num = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _updatedRHS[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (auto j = 0ULL; j < m; ++j) {
          for (auto k = 0ULL; k < n; ++k) {
            PetscScalar value;
            MatGetValue(matrix, j, k, &value);
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_B[matrix_num*_ldb*_numRhs + j*_ldb + k] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_B[matrix_num*_ldb*_numRhs + j*_ldb + k] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_B[matrix_num*_ldb*_numRhs + j*_ldb + k] = value;
            } else {
              _h_B[matrix_num*_ldb*_numRhs + j*_ldb + k] = value;
            }
          }
        }
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          magma_dsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        } else {
          magma_ssetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        }
      }
      #endif
    }
    
    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Fetch array from device
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetmatrix( _ldb, _numRhs*_numMatrices, _d_X, _lddb, _h_X, _ldb, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetmatrix( _ldb, _numRhs*_numMatrices, _d_X, _lddb, _h_X, _ldb, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dgetmatrix( _ldb, _numRhs*_numMatrices, _d_X, _lddb, _h_X, _ldb, _queue );
      } else {
        magma_sgetmatrix( _ldb, _numRhs*_numMatrices, _d_X, _lddb, _h_X, _ldb, _queue );
      }
      
      // Deal with the paddin
      PetscScalar *petscArray;
      unsigned long long matrix_num = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (auto j = 0ULL; j < n; ++j) {
          petscArray[j] = PetscScalar(_h_X[matrix_num*_ldb + j].x, _h_X[matrix_num*_ldb + j].y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
        matrix_num++;
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Fetch array from device
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetmatrix(_ldb, _numRhs*_numMatrices, _d_B, _lddb, _h_B, _ldb,_queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetmatrix(_ldb, _numRhs*_numMatrices, _d_B, _lddb, _h_B, _ldb,_queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dgetmatrix(_ldb, _numRhs*_numMatrices, _d_B, _lddb, _h_B, _ldb,_queue );
      } else {
        magma_sgetmatrix(_ldb, _numRhs*_numMatrices, _d_B, _lddb, _h_B, _ldb,_queue );
      }
      // Deal with the padding
      unsigned long long matrix_num = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (auto j = 0ULL; j < m; ++j) {
          for (auto k = 0ULL; k < n; ++k) {
            PetscScalar value;
            MatSetValue(matrix, j, k, PetscScalar(_h_B[matrix_num*_ldb + k*_ldb + j].x, _h_B[matrix_num*_ldb + k*_ldb + j].y) , INSERT_VALUES);
          }
        }
        matrix_num++;
      }
      #endif
    }

    // TODO : Sparsify this
    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::setRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Get the size of the matrices
      PetscInt m, n;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
        MatGetSize(matrix, &m, &n);
        if (m > _rhsMat_m) {
          _rhsMat_m = m;
        }
        if (n > _rhsMat_n) {
          _rhsMat_n = n;
        }
      }
      if (_rhsMat_m != _paddedMatrixSize || _rhsMat_n != _paddedMatrixSize) {
        throw gmshfem::common::Exception("Je comprends pas comment c'est possible HAHAHA Roland tu dois réfléchir !");
      }

      // Allocate host memory
      magma_malloc_cpu( (void**) &_h_Mult, _sizeA*sizeof(Magma_Scalar) );
      // Fill the arrays
      size_t matrix_num = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
        for (auto j = 0ULL; j < m; ++j) {
          for (auto k = 0ULL; k < n; ++k) {
            PetscScalar value;
            MatGetValue(matrix, j, k, &value);
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_Mult[matrix_num*_lda*_lda + j*_lda + k] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_Mult[matrix_num*_lda*_lda + j*_lda + k] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_Mult[matrix_num*_lda*_lda + j*_lda + k] = value;
            } else {
              _h_Mult[matrix_num*_lda*_lda + j*_lda + k] = value;
            }
            
          }
        }
        matrix_num++;
      }

      // Allocate device memory
      magma_malloc( (magma_ptr*) _d_Mult, _ldda*_paddedMatrixSize*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_d_Mult_array,    _numMatrices * sizeof(Magma_Scalar*) );
      
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _lda, _lda*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_zset_pointer( _d_Mult_array, _d_Mult, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _lda, _lda*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_cset_pointer( _d_Mult_array, _d_Mult, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _lda, _lda*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_dset_pointer( _d_Mult_array, _d_Mult, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else {
        magma_ssetmatrix( _lda, _lda*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_sset_pointer( _d_Mult_array, _d_Mult, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::updateRHS()
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Juste faire d_Mult * d_B -> d_X (avec d_B uploaded from host)
      // Should I use vbatched ???

      if (_numRhs == 1){
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magmablas_zgemv_batched(MagmaNoTrans, _lda, _lda, MAGMA_Z_MAKE(-1.0,0.0), _d_Mult_array, _ldda, _dB_array, 1, MAGMA_Z_MAKE(0.0,0.0), _dX_array, 1, _numMatrices, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magmablas_cgemv_batched(MagmaNoTrans, _lda, _lda, MAGMA_C_MAKE(-1.0,0.0), _d_Mult_array, _ldda, _dB_array, 1, MAGMA_C_MAKE(0.0,0.0), _dX_array, 1, _numMatrices, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          magmablas_dgemv_batched(MagmaNoTrans, _lda, _lda, -1.0, _d_Mult_array, _ldda, _dB_array, 1, 0.0, _dX_array, 1, _numMatrices, _queue);
        } else {
          magmablas_sgemv_batched(MagmaNoTrans, _lda, _lda, -1.0, _d_Mult_array, _ldda, _dB_array, 1, 0.0, _dX_array, 1, _numMatrices, _queue);
        }
        
      } else {
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _lda, _lda, _lda, MAGMA_Z_MAKE(-1.0,0.0), _d_Mult_array, _ldda, _dB_array, _lddb, MAGMA_Z_MAKE(0.0,0.0), _dX_array, _lddb, _numMatrices, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_cgemm_batched(MagmaNoTrans, MagmaNoTrans, _lda, _lda, _lda, MAGMA_C_MAKE(-1.0,0.0), _d_Mult_array, _ldda, _dB_array, _lddb, MAGMA_C_MAKE(0.0,0.0), _dX_array, _lddb, _numMatrices, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          magma_dgemm_batched(MagmaNoTrans, MagmaNoTrans, _lda, _lda, _lda, -1.0, _d_Mult_array, _ldda, _dB_array, _lddb, 0.0, _dX_array, _lddb, _numMatrices, _queue);
        } else {
          magma_sgemm_batched(MagmaNoTrans, MagmaNoTrans, _lda, _lda, _lda, -1.0, _d_Mult_array, _ldda, _dB_array, _lddb, 0.0, _dX_array, _lddb, _numMatrices, _queue);
        }
        
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::factPlusSolve(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Just call zgesv_batched
      // je le fais sur dB pcq c'est plus simple
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dB_array, _lddb, _d_info_array, _numMatrices,_queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dB_array, _lddb, _d_info_array, _numMatrices,_queue);
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dB_array, _lddb, _d_info_array, _numMatrices,_queue);
      } else {
        magma_sgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dB_array, _lddb, _d_info_array, _numMatrices,_queue);
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaHelper<T_Scalar>::solveOnly()
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddb, _d_info_array, _numMatrices,_queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddb, _d_info_array, _numMatrices,_queue);
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddb, _d_info_array, _numMatrices,_queue);
      } else {
        magma_sgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddb, _d_info_array, _numMatrices,_queue);
      }
      #endif
    }
    
    template class MagmaHelper<std::complex<double>>;
    template class MagmaHelper<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm

// General TODO : -> Try to not use copys when possible (use pointers) -> can't since I have to do some filling ?
// Sparse for the SPMV/SPMM ? -> Need to find libs that can handle it OR do it myself (omg)
// -> Need to find a way to handle the case where the memory is not enough for the batched magma routine (do multiple batch ?)