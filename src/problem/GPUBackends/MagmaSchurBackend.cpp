#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "MagmaSchurBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <petsc.h>

namespace gmshddm 
{
  namespace problem 
  {
    template< class T_Scalar >
    MagmaSchurBackend<T_Scalar>::MagmaSchurBackend(int MPI_RANK)
    {
      #ifdef HAVE_MAGMA
      
      _MPI_RANK = MPI_RANK;
      _totalNDom = 0;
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
    MagmaSchurBackend<T_Scalar>::~MagmaSchurBackend()
    {
      // Free memory
      #ifdef HAVE_MAGMA
      magma_free( _d_A );
      magma_free( _d_B );
      magma_free( _d_Mult );
      //magma_free_cpu( _ipiv );
      magma_free( _d_ipiv );
      magma_free( _d_info_array );
      magma_free( _dA_array );
      magma_free( _dB_array );
      //magma_free_cpu( _hB_array );
      magma_free( _dX_array );
      magma_free( _d_ipiv_array );
      magma_free( _d_Mult_array );
      magma_finalize();
      delete _ids;
      delete _vectorSize;
      delete _Ds;
      #endif // HAVE_MAGMA
    }

    template< class T_Scalar >
    bool MagmaSchurBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Uploading local system matrices to MAGMA backend" << std::endl;
      // Since magma need batched methods to have BOTH matrices of the same size AND number of RHS, we need to do some filling (they also need to be square . . .)
      _paddedMatrixSize = 0;
      _numMatrices = _mats.size(); // ça c'est bon
      _ids = new unsigned[_numMatrices];
      _vectorSize = new unsigned[_numMatrices];
      _Ds = new Mat[_numMatrices];
      // Get the max square matrix size
      size_t position = 0;

      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      for (size_t i = 0; i < _numMatrices; i++){
        _ASizes.push_back(indices[_ids[i]]);
        if (indices[_ids[i]] > _ASize) {
          _ASize = indices[_ids[i]];
        }
      }

      //std::cout << "B Sizes : ";
      // What is the size of the last matrix actually ?
      for (size_t i = 0; i < _numMatrices; i++){
        auto matrix = _mats[_ids[i]];
        _BSizes.push_back(matrix.size(0) - indices[_ids[i]]);
        //std::cout << _BSizes[i] << " ";
        if (matrix.size(0) - indices[_ids[i]] > _BSize) {
          _BSize = matrix.size(0) - indices[_ids[i]];
        }
      }

      this->gflops = ( FLOPS_ZGEMV( _BSize, _BSize ) ) / 1e9 * _numMatrices; // Je crois ?
      //std::cout << std::endl;

      std::cout << "A Size : " << _ASize << " B Size : " << _BSize << std::endl;

      // Get the A matrices

      this->_lda = _ASize;
      this->_ldda = magma_roundup(_ASize, 32);

      _ldb = _BSize;
      _lddb = magma_roundup(_BSize, 32);

      _paddedMatrixSize = this->_lda;

      // Allocate host memory
      _sizeA = (size_t)this->_lda*(size_t)this->_lda*(size_t)_numMatrices;
      _sizeINFO = _numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = this->_ldda * _paddedMatrixSize * _numMatrices * sizeof(Magma_Scalar) + this->_ldda * _numMatrices * sizeof(Magma_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      std::cout << " this->_lda : " << this->_lda << " _numMatrices : " << _numMatrices << std::endl;
      std::cout << " Size A: " << _sizeA << std::endl;
      std::cout << " Size of Magma_Scalar : " << sizeof(Magma_Scalar) << std::endl;
      _requiredMemory += requiredMemory;
      
      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)

      //magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_dA_inv_array, _numMatrices * sizeof(Magma_Scalar*) );

      // Allocate device memory
      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
        //magma_malloc( (magma_ptr*) &_d_A_inv, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
        //magma_malloc( (magma_ptr*) &_d_X, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) ); // Used because getri is out of place
        magma_malloc( (magma_ptr*) &_d_info_array, _numMatrices*sizeof(magma_int_t) );

        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );

        void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices);
        if (zeroedA == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
        }
        magma_setvector(this->_ldda*_paddedMatrixSize*_numMatrices, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
        free(zeroedA);
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeA);
        _h_M12 = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _ASize * _numMatrices);
        size_t nnz = 0;
        size_t nnz_M21 = 0;
        // Fill the arrays
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto id = _ids[matrix_num];
          // I need 2 matrices, A and 2ikM12T, I will create 2 submatrix and construct them because otherwise it's complicated
          IS is_a;
          IS is_2ik_row;
          ISCreateStride(PETSC_COMM_WORLD, _ASizes[matrix_num], 0, 1, &is_a); // 0 -> ASize
          ISCreateStride(PETSC_COMM_WORLD, _BSizes[matrix_num], _ASizes[matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize
          // Sanity check
          // const PetscInt* indices;
          // ISGetIndices(is_a, &indices);
          // std::cout << "Indices for A matrix : ";
          // for (size_t i = 0; i < _ASizes[matrix_num]; i++){
          //   std::cout << indices[i] << " ";
          // }
          // std::cout << std::endl;
          // ISRestoreIndices(is_a, &indices);

          // ISGetIndices(is_2ik_row, &indices);
          // std::cout << "Indices for 2ik matrix : ";
          // for (size_t i = 0; i < _BSizes[matrix_num]; i++){
          //   std::cout << indices[i] << " ";
          // }
          // std::cout << std::endl;
          // ISRestoreIndices(is_2ik_row, &indices);

          auto matrix = _mats[id];
          Mat matrixPETSC = matrix.getPetsc();
          //MatView(matrixPETSC, PETSC_VIEWER_STDOUT_WORLD);

          Mat matrix_A; 
          MatCreateSubMatrix(matrixPETSC, is_a, is_a, MAT_INITIAL_MATRIX, &matrix_A);
          Mat matrix_2ik;
          MatCreateSubMatrix(matrixPETSC, is_2ik_row, is_a, MAT_INITIAL_MATRIX, &matrix_2ik);
          //MatView(matrix_2ik, PETSC_VIEWER_STDOUT_WORLD);

          // if (matrix_num == 1) {
          //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _ASizes[1], _ASizes[1], NULL, &identity);
          //   for (size_t i = 0; i < _ASizes[1]; i++){
          //     MatSetValue(identity, i, i, 1.0, INSERT_VALUES);
          //   }
          //   MatAssemblyBegin(identity, MAT_FINAL_ASSEMBLY);
          //   MatAssemblyEnd(identity, MAT_FINAL_ASSEMBLY);
          //   //MatView(identity, PETSC_VIEWER_STDOUT_WORLD);
          //   Mat temp;
          //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _ASizes[1], _ASizes[1], NULL, &temp);
          //   MatCopy(matrix_A, temp, DIFFERENT_NONZERO_PATTERN);
          //   MatLUFactor(temp, NULL, NULL, NULL);
          //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _ASizes[1], _ASizes[1], NULL, &A_test);
          //   MatMatSolve(temp, identity, A_test);
          //   MatView(A_test, PETSC_VIEWER_STDOUT_WORLD);

          //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _BSizes[1], _ASizes[1], NULL, &ik_test);
          //   MatCopy(matrix_2ik, ik_test, DIFFERENT_NONZERO_PATTERN);
          // }

          // I NEED TO SET EVERYTHING TO 0 BECAUSE OF THE PADDING !!!

          MatCreateSubMatrix(matrixPETSC, is_2ik_row, is_2ik_row, MAT_INITIAL_MATRIX, &_Ds[matrix_num]);

          // MatView(matrix_A, PETSC_VIEWER_STDOUT_WORLD);
          // MatView(matrix_2ik, PETSC_VIEWER_STDOUT_WORLD);
          //auto matrix = _mats[id];
          PetscInt m, n; // m = number of rows, n = number of columns
          MatGetSize(matrix_A, &m, &n);
          for (PetscInt k = 0; k < n; ++k) {
            for (PetscInt j = 0; j < m; ++j) {
              PetscScalar value;
              MatGetValue(matrix_A, j, k, &value);
              if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                } else {
                  _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                }
              }
            }
          }

          if (_ASizes[matrix_num] < this->_lda) { // We need to pad the X matrix with zeros
            for (size_t j = _ASizes[matrix_num]; j < this->_lda; j++){
              if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_Z_MAKE(1.0, 0.0);
              } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_C_MAKE(1.0, 0.0);
              } else if constexpr(std::is_same_v<T_Scalar, double>) {
                _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
              } else {
                _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
              }
            }
          }

          MatGetSize(matrix_2ik, &m, &n);
          for (PetscInt k = 0; k < n; ++k) {
            for (PetscInt j = 0; j < m; ++j) {
              PetscScalar value;
              MatGetValue(matrix_2ik, j, k, &value);
              if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = value;
                } else {
                  _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = value;
                }
              }
            }
          }
        }

        std::cout << " Mean matrix fill of the A matrix: " << static_cast<double>(nnz) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_lda) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;

        std::cout << " Mean matrix fill of the M12 matrix: " << static_cast<double>(nnz_M21) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_ldb) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          //magma_zset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_zgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          magma_zgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu
          //magma_zgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          //magma_zprint_gpu(this->_ldda, this->_lda*_numMatrices, _d_A, this->_ldda, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_csetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          magma_cgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          magma_cgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          magma_dsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, _numMatrices, _queue );

          magma_dgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, _numMatrices, _queue);
          magma_dgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
        } else {
          magma_dsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, _numMatrices, _queue );

          magma_fgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, _numMatrices, _queue);
          magma_fgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
        }
      } else {
        // I'll compute all Schur complements in multiple passes in uploadRHSMatrix, I just need to keep the system matrices for now
        _systemMatrices = _mats;
      }
     
      
      // Inv is in _DA !!!

      //Async because it should be fast and we have time before needing it
      //magma_copyvector_async(this->_ldda*this->_lda*_numMatrices, sizeof(Magma_Scalar), _d_A, 1, _d_A_inv, 1, _queue);

      //magma_free(_d_X);
      //magma_free_cpu(_h_X);
      

      // Need to get M21 but how ? -> It's matrix sparsified ? I'll get it from uploadRHSMatrix

      
      //magma_malloc( (magma_ptr*) &_d_X, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) ); // Used because getri is out of place

      std::cout << "convertMatrixCrsVectorToBatchedDenseMatrix end" <<std::endl;

      // h_A will never be used again ! -> we can free it now
      //std::cout << "Freeing h_A" << std::endl;
      //magma_free_cpu(_h_A);
      size_t freeMem, totalMem;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      std::cout << "MagmaSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      timer.tock();
      // auto now = std::chrono::system_clock::now();
      // auto secs = std::chrono::time_point_cast<std::chrono::seconds>(now);
      // auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - secs).count();

      // std::time_t t = std::chrono::system_clock::to_time_t(now);
      // std::tm tm = *std::localtime(&t);

      // char buf[64];
      // std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);

      // std::cout << "[MARK] " << buf << "." << ns << " AutoBusssse " << std::endl;
      size_t internalDofs = 0;
      size_t interfaceDofs = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        internalDofs += _ASizes[i];
        interfaceDofs += _BSizes[i];
      }
      gmshfem::msg::info << "Physical DOFs : "<< internalDofs - 0.5 * interfaceDofs << " Internal DOFs : " << internalDofs << " Interface DOFs : " << interfaceDofs << gmshfem::msg::endl;
      gmshfem::msg::info << "uploadLocalSystemMatrices executed in " << timer << " s" << gmshfem::msg::endl;
      return true;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      // Create Gread scatters
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      // I don't need outgoingGVolumes with Schur since I only consider interface unknowns
      std::cout << "Creating outgoing G volumes for Magma Schur backend" << std::endl;
      
      std::vector<PetscInt> interfIndices;
      std::vector<PetscInt> shiftedIndices;
      std::cout << " - Number of rhs : " << this->_numRhs << std::endl;
      
      for (size_t i = 0; i < this->_numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++) {
          interfIndices.push_back(indices[j] + i*_lddx - _ASizes[i]);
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

      ISCreateGeneral(MPI_COMM_SELF, interfIndices.size(), interfIndices.data(), PETSC_COPY_VALUES, &_paddedToPetscIN);
      ISCreateGeneral(MPI_COMM_SELF, shiftedIndices.size(), shiftedIndices.data(), PETSC_COPY_VALUES, &_paddedToPetscOUT);
      timer.tock();
      gmshfem::msg::info << "createOutgoingGVolumes executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Uploading local system RHS to MAGMA backend" << std::endl;
      _numRhs = numRhs;
      
      // Allocate host memory
      _sizeB = (unsigned long long)_ldb *(unsigned long long)numRhs * (unsigned long long)_numMatrices;
      _h_B = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeB);
      _h_gin = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_lda* _numRhs * _numMatrices);

      magma_malloc( (magma_ptr*) &_d_gin, this->_ldda*_numRhs*_numMatrices*sizeof(Magma_Scalar) );
      //magma_malloc( (magma_ptr*) &_d_u, this->_ldda*_numRhs*_numMatrices*sizeof(Magma_Scalar) );
      
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _rhs[_ids[i]]; // Make sure that the order is correct
        //MatView(matrix, PETSC_VIEWER_STDOUT_WORLD);
        PetscInt m, n; // m = number of rows, n = number of columns
        // M is ldb, N is nrhs
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) { // _numRhs
          for (PetscInt k = 0; k < _ASizes[i]; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            //std::cout << value.real() << " " << value.imag() << std::endl;
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_gin[i*this->_lda*numRhs + j*this->_lda + k] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_gin[i*this->_lda*numRhs + j*this->_lda + k] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_gin[i*this->_lda*numRhs + j*this->_lda + k] = value;
            } else {
              _h_gin[i*this->_lda*numRhs + j*this->_lda + k] = value;
            }
          }
          for (PetscInt k = _ASizes[i]; k < m; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            //std::cout << value.real() << " " << value.imag() << std::endl;
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_B[i*_ldx*numRhs + j*_ldx + (k - _ASizes[i])] = MAGMA_Z_MAKE(-1.0*value.real(), -1.0*value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_B[i*_ldx*numRhs + j*_ldx + (k - _ASizes[i])] = MAGMA_C_MAKE(-1.0*value.real(), -1.0*value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_B[i*_ldx*numRhs + j*_ldx + (k - _ASizes[i])] = -1.0*value;
            } else {
              _h_B[i*_ldx*numRhs + j*_ldx + (k - _ASizes[i])] = -1.0*value;
            }
          }
        }
      }

      //magma_free(_dX_array);
      magma_malloc( (magma_ptr*) &_d_B, _lddb * _numRhs * _numMatrices * sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_X, _lddb * _numRhs * _numMatrices * sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_dgin_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
      // Malloc gin and gout

      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
        magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );

        magma_zsetmatrix( this->_lda, _numRhs*_numMatrices, _h_gin, this->_lda, _d_gin, this->_ldda, _queue );
        magma_zset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
        //magma_zset_pointer( _du_array, _d_u, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
        //magma_zprint_gpu(_lddb, _numRhs*_numMatrices, _d_B, _lddb, _queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
        magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );

        magma_csetmatrix( this->_lda, _numRhs*_numMatrices, _h_gin, this->_lda, _d_gin, this->_ldda, _queue );
        magma_cset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
        //magma_cset_pointer( _du_array, _d_u, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        //
      } else {
        //
      }

      size_t freeMem, totalMem;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      timer.tock();
      gmshfem::msg::info << "uploadLocalSystemRHS executed in " << timer << " s" << gmshfem::msg::endl;
      std::cout << "MagmaSchurBackend::uploadLocalSystemRHS : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;

      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Nothing to do here I think
      gmshfem::msg::info << "uploadMultiplicationRHS executed in 0.0 s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Nothing to do here I think
      gmshfem::msg::info << "uploadMultiplicationRHS executed in 0.0 s" << gmshfem::msg::endl;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Fetching solution from MAGMA backend" << std::endl;
      _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _numRhs * _numMatrices);
      // Fetch array from device
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dgetmatrix(_lddx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      } else {
        magma_sgetmatrix(_lddx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      }

      // Deal with the paddin
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = _ASizes[i]; j < n; ++j) {
          petscArray[j] = PetscScalar(_h_X[i*_ldx + (j - _ASizes[i])].x, _h_X[i*_ldx + (j - _ASizes[i])].y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      magma_free_cpu(_h_X);
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _numRhs * _numMatrices);
      // Fetch array from device
      std::cout << "_lddx : " << _lddx << " _BSize : " << _BSize << " _numRhs : " << _numRhs << " _numMatrices : " << _numMatrices << " _ldx : " << _ldx << std::endl;
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      } else {
        magma_sgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      }
      // Deal with the padding
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = _ASizes[i]; k < m; ++k) {
            MatSetValue(matrix, k, j, PetscScalar(_h_X[i*_ldx*_numRhs + j*_ldx + (k - _ASizes[i])].x, _h_X[i*_ldx*_numRhs + j*_ldx + (k - _ASizes[i])].y) , INSERT_VALUES);
          }
        }
      }
      magma_free_cpu(_h_X);
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "uploadRHSMatrix" << std::endl;
      // Get the size of the matrices
      
      _ldb = _BSize;
      _lddb = magma_roundup(_BSize, 32);
      _sizeMult = (unsigned long long)this->_lda * (unsigned long long)_BSize * (unsigned long long)_numMatrices; // Ici on a une matrice rectangulaire !!!
      std::cout << " - ldb :  " << _ldb << std::endl;
      std::cout << " - lddb :  " << _lddb << std::endl;
      std::cout << " - ldMult :  " << this->_lda << std::endl;
      std::cout << " - lddMult :  " << this->_ldda << std::endl;
      std::cout << " - sizeMult :  " << _sizeMult << std::endl;

      size_t requiredMemory = _sizeMult * sizeof(Magma_Scalar) + _BSize * _numMatrices * sizeof(Magma_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      
      std::cout << "Allocaiton ..." << std::endl;
      // Allocate host memory

      // auto now = std::chrono::system_clock::now();
      // auto secs = std::chrono::time_point_cast<std::chrono::seconds>(now);
      // auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - secs).count();

      // std::time_t t = std::chrono::system_clock::to_time_t(now);
      // std::tm tm = *std::localtime(&t);

      // char buf[64];
      // std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);

      // std::cout << "[MARK] " << buf << "." << ns << " AutoBusssse " << std::endl;

      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_Mult, this->_ldda*_ldb*_numMatrices*sizeof(Magma_Scalar) );
        magma_malloc( (void**) &_d_Mult_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dE_array,    _numMatrices * sizeof(Magma_Scalar*) );

        // now = std::chrono::system_clock::now();
        // secs = std::chrono::time_point_cast<std::chrono::seconds>(now);
        // ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - secs).count();

        // t = std::chrono::system_clock::to_time_t(now);
        // tm = *std::localtime(&t);

        // std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);

        // std::cout << "[MARK] " << buf << "." << ns << " AutoBusssse " << std::endl;

        void* zeroedDMULT = calloc(sizeof(Magma_Scalar), this->_ldda*_ldb*_numMatrices);
        if (zeroedDMULT == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedDMULT");
        }
        
        magma_setvector(this->_ldda*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedDMULT, 1, _d_Mult, 1, _queue);
        free(zeroedDMULT);

        _h_Mult = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeMult); // HMult c'est M21
        //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Magma_Scalar) );
        
        std::cout << "Allocation done" << std::endl;
        // Fill the arrays
        size_t sparseCount = 0;
        
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto matrix = rhsMatricesSparsified[_ids[matrix_num]]; // Make sure that the order is correct
          //std::cout << "Full matrix:" << std::endl;
          IS is_M21_row;
          IS is_M21_col;
          IS zero_to_bsize;
          ISCreateStride(PETSC_COMM_WORLD, _ASizes[matrix_num], 0, 1, &is_M21_row); // 0 -> ASize
          ISCreateStride(PETSC_COMM_WORLD, _BSizes[matrix_num], 0, 1, &is_M21_col); // 0 -> BSize
          ISCreateStride(PETSC_COMM_WORLD, _BSizes[matrix_num], _ASizes[matrix_num], 1, &zero_to_bsize); // ASize -> End
          Mat matrix_M21; 
          MatCreateSubMatrix(matrix, is_M21_row, is_M21_col, MAT_INITIAL_MATRIX, &matrix_M21);
          // if (matrix_num == 1) {
          //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _ASizes[1], _BSizes[1], NULL, &M21_test);
          //   MatCopy(matrix_M21, M21_test, DIFFERENT_NONZERO_PATTERN);
          // }
          // MatView(matrix_M21, PETSC_VIEWER_STDOUT_WORLD);
          PetscInt m, n; // m = number of rows, n = number of columns
          MatGetSize(matrix_M21, &m, &n); // En théorie N c'est déjà BSizes[i]
          for (PetscInt k = 0; k < n; ++k) {
            for (PetscInt j = 0; j < m; ++j) {
              PetscScalar value;
              MatGetValue(matrix_M21, j, k, &value);
              if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                } else {
                  _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                }
              }
            }
          }
        }

        std::cout << "Required sparse memory : " << sparseCount * (sizeof(Magma_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;

        // Matrices filled

        // Allocate device memory
        
        //magma_malloc( (magma_ptr*) &_d_B, this->_ldda*_ldb*_numMatrices*sizeof(Magma_Scalar) );
        //magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );

        std::cout << " - padded size :  " << _paddedMatrixSize << std::endl;
        std::cout << " - rhsMat_m :  " << this->_lda << std::endl;
        std::cout << " - rhsMat_n :  " << _ldb << std::endl;
        std::cout << "_ldda : " << this->_ldda << std::endl;
        std::cout << "_lddb : " << _lddb << std::endl;
        std::cout << "_lda : " << this->_lda << std::endl;
        std::cout << "_ldb : " << _ldb << std::endl;
        std::cout << "_ASize : " << _ASize << std::endl;
        std::cout << "_BSize : " << _BSize << std::endl;

        // Je vais utiliser B pour stocker "C"

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
          magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          //magma_zset_pointer( _dB_array, _d_B, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );

          //magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _ASize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dA_array, this->_ldda, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dB_array, this->_ldda, _numMatrices, _queue);
          magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, this->_numMatrices ,_queue);
          // OK
          magma_zgetmatrix(this->_lda, (size_t)_ldb*(size_t)_numMatrices, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
          magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, this->_numMatrices ,_queue);
          magma_cgetmatrix(this->_lda, (size_t)_ldb*(size_t)_numMatrices, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }
        
        //magma_free(_d_Mult);
        magma_free(_d_A);
        
        magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );
        //magma_malloc( (void**) &_dM21_array, _numMatrices * sizeof(Magma_Scalar*) );

        std::cout << "Allocating : " << ((size_t)this->_ldb*(size_t)_numMatrices*(size_t)sizeof(magma_int_t) + _lddb * _ldb * _numMatrices * sizeof(Magma_Scalar) + 2 * _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar)) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

        magma_malloc( (magma_ptr*) &_d_ipiv, (size_t)this->_ldb*(size_t)_numMatrices*(size_t)sizeof(magma_int_t) );
        magma_malloc( (magma_ptr*) &_d_A, _lddb * _ldb * _numMatrices * sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_X, _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar) );
        
        //magma_malloc( (magma_ptr*) &_d_M21, _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar) );

        void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)this->_ldb*(size_t)_numMatrices);
        if (zeroedA == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
        }
        magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
        free(zeroedA);

        zeroedM12 = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)this->_lda*(size_t)_numMatrices);
        if (zeroedM12 == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedM12");
        }
        magma_setvector(this->_lddb*this->_lda*_numMatrices, sizeof(Magma_Scalar), zeroedM12, 1, _d_X, 1, _queue);
        free(zeroedM12);


        // Write to _hMult to save it for final solution !

        // B -> A^-1 * M21
        // A -> A^-1 -> Reutiliser pour T ig ? -> Realloc en BxB
        // Mult -> M21 -> peux désallouer trql
        // X -> 2ikM12

        // Cursed shit to use less VRAM : 
        // I'll split the gemm into two computation to reduce the peak VRAM consumption at the cost of more RAM used -> need to use less RAM because LUMI is not cool >:(
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          
          magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, _numMatrices, _queue );
          magma_zsetmatrix(_ldb, (size_t)this->_lda * (size_t)_numMatrices, _h_M12, _ldb, _d_X, _lddb, _queue);;
          magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          
          //magma_zset_pointer( _dM21_array, _d_M21, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );

          magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dX_array, _lddb, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dA_array, _lddb, _numMatrices, _queue);
          // OK pour de vrai
          // MatMatMult(ik_test, A_fois_M21, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &ik_A_fois_M21);
          // std::cout << "ik Ammp ?" << std::endl;
          // MatView(ik_test, PETSC_VIEWER_STDOUT_WORLD);
          // magma_zprint_gpu( this->_lddb, this->_lda*_numMatrices, _d_X, this->_lddb, _queue);
          // std::cout << "ik A_fois_M21 mp ?" << std::endl;
          // MatView(A_fois_M21, PETSC_VIEWER_STDOUT_WORLD);
          // magma_zprint_gpu( this->_ldda, _ldb*_numMatrices, _d_B, this->_ldda, _queue);
          // std::cout << "ik A_fois_M21 gpu ?" << std::endl;
          // MatView(ik_A_fois_M21, PETSC_VIEWER_STDOUT_WORLD);
          // magma_zprint_gpu( this->_lddb, _ldb*_numMatrices, _d_A, this->_lddb, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          
          magma_cset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, _numMatrices, _queue );
          magma_csetmatrix(_ldb, (size_t)this->_lda * (size_t)_numMatrices, _h_M12, _ldb, _d_X, _lddb, _queue);
          magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*(size_t)this->_lda, _numMatrices, _queue );

          magmablas_cgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_C_MAKE(1.0,0.0), _dX_array, _lddb, _d_Mult_array, this->_ldda, MAGMA_C_MAKE(0.0,0.0),  _dA_array, _lddb, _numMatrices, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }

        magma_free(_d_Mult);
        magma_free(_d_X);

        //magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
        //magma_malloc( (magma_ptr*) &_d_Mult, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
        magma_malloc( (void**) &_dD_array, _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dD_inv_array, _numMatrices * sizeof(Magma_Scalar*) );

        //magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_D, 1, _queue);
        
        //magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_D_inv, 1, _queue);
        //magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_Mult, 1, _queue);
        magma_malloc( (magma_ptr*) &_d_E, this->_lddb*_ldb*_numMatrices*sizeof(Magma_Scalar) );
        void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices);
        if (zeroedD == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
        }
        magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_E, 1, _queue);
        free(zeroedD);

        _h_E = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _BSize * _numMatrices);

        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto matrix = rhsMatricesSparsified[_ids[matrix_num]]; // Make sure that the order is correct
          //std::cout << "Full matrix:" << std::endl;
          IS is_M21_row;
          IS is_M21_col;
          IS zero_to_bsize;
          ISCreateStride(PETSC_COMM_WORLD, _ASizes[matrix_num], 0, 1, &is_M21_row); // 0 -> ASize
          ISCreateStride(PETSC_COMM_WORLD, _BSizes[matrix_num], 0, 1, &is_M21_col); // 0 -> BSize
          ISCreateStride(PETSC_COMM_WORLD, _BSizes[matrix_num], _ASizes[matrix_num], 1, &zero_to_bsize); // ASize -> End

          PetscInt m, n; // m = number of rows, n = number of columns

          Mat matrix_E;
          MatCreateSubMatrix(matrix, zero_to_bsize, is_M21_col, MAT_INITIAL_MATRIX, &matrix_E);
          //MatView(matrix_E, PETSC_VIEWER_STDOUT_WORLD);
          MatGetSize(matrix_E, &m, &n); // En théorie N c'est déjà BSizes[i]
          // if (matrix_num == 1) {
          //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _BSizes[1], _BSizes[1], NULL, &E_test);
          //   MatCopy(matrix_E, E_test, DIFFERENT_NONZERO_PATTERN);
          // }
          
          for (PetscInt k = 0; k < n; ++k) {
            for (PetscInt j = 0; j < m; ++j) {
              PetscScalar value;
              MatGetValue(matrix_E, j, k, &value);
              if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  //std::cout << "Setting E " << matrix_num*this->_ldb*_ldb + k*this->_ldb + j << " to " << value.real() << " + i " << value.imag() << std::endl;
                  _h_E[matrix_num*this->_ldb*_ldb + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_E[matrix_num*this->_ldb*_ldb + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_E[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                } else {
                  _h_E[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                }
              }
            }
          }
        }

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zsetmatrix( this->_ldb, _ldb*_numMatrices, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
          free(_h_E);
          magma_zset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, _numMatrices, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_csetmatrix( this->_ldb, _ldb*_numMatrices, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
          free(_h_E);
          magma_cset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, _numMatrices, _queue );
        }

        _h_D = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ldb * _ldb * _numMatrices);
        size_t nnz_D = 0;
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto matrix = _Ds[matrix_num]; // Make sure that the order is correct
          
          PetscInt m, n; // m = number of rows, n = number of columns
          MatGetSize(matrix, &m, &n); // En théorie N c'est déjà BSizes[i]
          for (PetscInt k = 0; k < n; ++k) {
            for (PetscInt j = 0; j < m; ++j) {
              PetscScalar value;
              MatGetValue(matrix, j, k, &value);
              if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  nnz_D++;
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  nnz_D++;
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = value;
                  nnz_D++;
                } else {
                  _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = value;
                  nnz_D++;
                }
              }
            }
          }
          if (_BSizes[matrix_num] < this->_ldb) { // We need to pad the D matrix with 1s on the diagonal
            for (size_t j = _BSizes[matrix_num]; j < this->_ldb; j++){
              if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = MAGMA_Z_MAKE(1.0, 0.0);
                nnz_D++;
              } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = MAGMA_C_MAKE(1.0, 0.0);
                nnz_D++;
              } else if constexpr(std::is_same_v<T_Scalar, double>) {
                _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = 1.0;
                nnz_D++;
              } else {
                _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = 1.0;
                nnz_D++;
              }
            }
          }
        }

        std::cout << "Mean fill-in of D : " << (double)nnz_D / (double)(_ldb * _ldb * _numMatrices) * 100 << " %" << std::endl;
        
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magmablas_zgeadd_batched(_BSize, _BSize, MAGMA_Z_MAKE(-1.0,0.0), _dE_array, this->_lddb, _dA_array, this->_lddb, _numMatrices, _queue);
          
          magma_free(_dE_array);
          magma_free(_d_E);
          //magma_free(_d_D); // 942
          magma_malloc( (magma_ptr*) &_d_D, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
          magma_zsetmatrix( this->_ldb, this->_ldb*_numMatrices, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
          magma_zset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );

          magma_zgetrf_nopiv_batched( this->_ldb, this->_ldb, _dD_array, this->_lddb, _d_info_array, _numMatrices, _queue);
          magma_zgetmatrix(this->_ldb, this->_ldb*_numMatrices, _d_D, this->_lddb, _h_D, this->_ldb, _queue); // h_A has Alu
          magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _BSize, _BSize, _dD_array, this->_lddb, _dA_array, this->_lddb, _d_info_array, this->_numMatrices ,_queue);
          magma_zdscal((size_t)this->_numMatrices * (size_t)_ldb * (size_t)_lddb, -1.0, _d_A, 1, _queue);
          magma_free(_d_D);
          
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magmablas_cgeadd_batched(_BSize, _BSize, MAGMA_C_MAKE(-1.0,0.0), _dE_array, this->_lddb, _dA_array, this->_lddb, _numMatrices, _queue);
          
          magma_free(_dE_array);
          magma_free(_d_E);
          //magma_free(_d_D); 942
          magma_malloc( (magma_ptr*) &_d_D, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
          magma_csetmatrix( this->_ldb, this->_ldb*_numMatrices, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
          magma_cset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );

          magma_cgetrf_nopiv_batched( this->_ldb, this->_ldb, _dD_array, this->_lddb, _d_info_array, _numMatrices, _queue);
          magma_cgetmatrix(this->_ldb, this->_ldb*_numMatrices, _d_D, this->_lddb, _h_D, this->_ldb, _queue); // h_A has Alu
          magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _BSize, _BSize, _dD_array, this->_lddb, _dA_array, this->_lddb, _d_info_array, this->_numMatrices ,_queue);
          magma_csscal((size_t)this->_numMatrices * (size_t)_ldb * (size_t)_lddb, -1.0, _d_A, 1, _queue);
          magma_free(_d_D);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          magma_dsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_dset_pointer( _dA_array, _d_A, this->_lddb, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, _numMatrices, _queue );

          magma_dgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, _numMatrices, _queue);
          magma_dgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          magma_cgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _BSize, MAGMA_C_MAKE(1.0,0.0), _dA_array, _lddb, _d_Mult_array, this->_lddb, MAGMA_C_MAKE(1.0,0.0),  _dD_array, this->_lddb, _numMatrices, _queue);
        } else {
          magma_dsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, _numMatrices, _queue );

          magma_fgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, _numMatrices, _queue);
          magma_fgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
        }
        
      } else {
        // Allocate the schur array on the gpu ?

        _h_Schur = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_ldb*this->_ldb * _numMatrices);
        // Will probably remove them since I also need to cut down on RAM usage
        //_h_A_inv = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_lda * this->_lda * _numMatrices);
        //_h_D_inv = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_ldb * this->_ldb * _numMatrices);
        // Split the computation of the Schur complement into multiple (how much ?) batches 
        _numberOfPreproBatches = 3; // Semble legit mais je dois trouver un heuristique pour que le peak de memoire soit inférieur à la mémoire lors des
        // Allocate all GPU arrays (That I will reuse for each batch) -> Not sure actally ? Less memory is needed if I realloc it each time but it WILL be slower
        // I'll try first to realloc then optimise if needed
        _preproBatchSizes.resize(_numberOfPreproBatches);
        size_t rest = _numMatrices % _numberOfPreproBatches;

        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          if (batch_num < rest) {
            _preproBatchSizes[batch_num] = _numMatrices / _numberOfPreproBatches + 1;
          } else {
            _preproBatchSizes[batch_num] = _numMatrices / _numberOfPreproBatches;
          }
        }

        size_t batch_start = 0;
        size_t batch_end = 0;
        size_t currBatchSize;

        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          currBatchSize = _preproBatchSizes[batch_num];
          batch_end = batch_start + _preproBatchSizes[batch_num];
          std::cout << "Processing batch " << batch_num + 1 << " / " << _numberOfPreproBatches << " (matrices " << batch_start << " to " << batch_end - 1 << ")" << std::endl;
          std::cout << "The current batch size is " << currBatchSize << std::endl;
          magma_malloc( (magma_ptr*) &_d_A, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
          magma_malloc( (magma_ptr*) &_d_info_array, currBatchSize*sizeof(magma_int_t) );

          magma_malloc( (void**) &_dA_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dX_array,    currBatchSize * sizeof(Magma_Scalar*) );

          void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize);
          if (zeroedA == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
          }
          magma_setvector(this->_ldda*_paddedMatrixSize*currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
          free(zeroedA);
          _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_lda*(size_t)this->_lda*(size_t)currBatchSize);
          _h_M12 = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _ASize * currBatchSize);
          size_t nnz = 0;
          size_t nnz_M21 = 0;
          // Fill the arrays
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            IS is_a;
            IS is_2ik_row;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_a); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize

            _rhsMatrices[id] = rhsMatricesSparsified[id]; // Make sure that the order is correct
            auto matrix = _systemMatrices[id]; // Make sure that the order is correct
            Mat matrixPETSC = matrix.getPetsc();

            Mat matrix_A; 
            MatCreateSubMatrix(matrixPETSC, is_a, is_a, MAT_INITIAL_MATRIX, &matrix_A);
            Mat matrix_2ik;
            MatCreateSubMatrix(matrixPETSC, is_2ik_row, is_a, MAT_INITIAL_MATRIX, &matrix_2ik);

            MatCreateSubMatrix(matrixPETSC, is_2ik_row, is_2ik_row, MAT_INITIAL_MATRIX, &_Ds[global_matrix_num]);

            PetscInt m, n; // m = number of rows, n = number of columns
            MatGetSize(matrix_A, &m, &n);
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_A, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                    nnz++;
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                    nnz++;
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                    nnz++;
                  } else {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                    nnz++;
                  }
                }
              }
            }

            if (_ASizes[global_matrix_num] < this->_lda) { // We need to pad the X matrix with zeros
              for (size_t j = _ASizes[global_matrix_num]; j < this->_lda; j++){
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_Z_MAKE(1.0, 0.0);
                  nnz++;
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_C_MAKE(1.0, 0.0);
                  nnz++;
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                  nnz++;
                } else {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                  nnz++;
                }
              }
            }

            MatGetSize(matrix_2ik, &m, &n);
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_2ik, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                      nnz_M21++;
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                    nnz_M21++;
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = value;
                    nnz_M21++;
                  } else {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = value;
                    nnz_M21++;
                  }
                }
              }
            }
          }

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            //magma_zset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            
            magma_zgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            //magma_zgetmatrix(this->_lda, this->_lda*currBatchSize, _d_A, this->_ldda, _h_A_inv + batch_start * this->_lda * this->_lda, this->_lda, _queue); // h_A has Alu
            
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_csetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_cgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            //magma_cgetmatrix(this->_lda, this->_lda*currBatchSize, _d_A, this->_ldda, _h_A_inv + batch_start * this->_lda * this->_lda, this->_lda, _queue); // h_A has Alu

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            magma_dsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, currBatchSize, _queue );

            magma_dgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, currBatchSize, _queue);
            magma_dgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
          } else {
            magma_dsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, currBatchSize, _queue );

            magma_fgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, currBatchSize, _queue);
            magma_fgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
          }

          // Correct untill here

          magma_malloc( (magma_ptr*) &_d_Mult, this->_ldda*_ldb*currBatchSize*sizeof(Magma_Scalar) );
          magma_malloc( (void**) &_d_Mult_array,    currBatchSize * sizeof(Magma_Scalar*) );

          magma_malloc( (void**) &_dE_array,    currBatchSize * sizeof(Magma_Scalar*) );

          void* zeroedDMULT = calloc(sizeof(Magma_Scalar), this->_ldda*_ldb*currBatchSize);
          if (zeroedDMULT == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedDMULT");
          }
          
          magma_setvector(this->_ldda*_ldb*currBatchSize, sizeof(Magma_Scalar), zeroedDMULT, 1, _d_Mult, 1, _queue);
          free(zeroedDMULT);

          _h_Mult = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeMult); // HMult c'est M21
          //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Magma_Scalar) );

          // Fill the arrays
          size_t sparseCount = 0;
          
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto matrix = rhsMatricesSparsified[_ids[global_matrix_num]]; // Make sure that the order is correct
            //std::cout << "Full matrix:" << std::endl;
            IS is_M21_row;
            IS is_M21_col;
            IS zero_to_bsize;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_M21_row); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], 0, 1, &is_M21_col); // 0 -> BSize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &zero_to_bsize); // ASize -> End
            Mat matrix_M21; 
            MatCreateSubMatrix(matrix, is_M21_row, is_M21_col, MAT_INITIAL_MATRIX, &matrix_M21);
            // if (matrix_num == 1) {
            //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _ASizes[1], _BSizes[1], NULL, &M21_test);
            //   MatCopy(matrix_M21, M21_test, DIFFERENT_NONZERO_PATTERN);
            // }
            // MatView(matrix_M21, PETSC_VIEWER_STDOUT_WORLD);
            PetscInt m, n; // m = number of rows, n = number of columns
            MatGetSize(matrix_M21, &m, &n); // En théorie N c'est déjà BSizes[i]
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_M21, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  } else {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  }
                }
              }
            }
          }
          
          //magma_malloc( (magma_ptr*) &_d_B, this->_ldda*_ldb*currBatchSize*sizeof(Magma_Scalar) );

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zsetmatrix( this->_lda, _ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            free(_h_Mult);
            magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );
            //magma_zset_pointer( _dB_array, _d_B, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );

            //magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _ASize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dA_array, this->_ldda, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dB_array, this->_ldda, currBatchSize, _queue);
            magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            // OK
            // This is A^-1 * P -> I'll have to recompute it at the end ? Bruh
            //magma_zgetmatrix(this->_lda, (size_t)_ldb*(size_t)currBatchSize, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_csetmatrix( this->_lda, _ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            free(_h_Mult);
            magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );
            magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            //magma_cgetmatrix(this->_lda, (size_t)_ldb*(size_t)currBatchSize, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }
          
          //magma_free(_d_Mult);
          magma_free(_d_A);
          
          //magma_malloc( (void**) &_dM21_array, currBatchSize * sizeof(Magma_Scalar*) );

          std::cout << "Allocating : " << ((size_t)this->_ldb*(size_t)currBatchSize*(size_t)sizeof(magma_int_t) + _lddb * _ldb * currBatchSize * sizeof(Magma_Scalar) + 2 * _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar)) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

          magma_malloc( (magma_ptr*) &_d_ipiv, (size_t)this->_ldb*(size_t)currBatchSize*(size_t)sizeof(magma_int_t) );
          magma_malloc( (magma_ptr*) &_d_A, _lddb * _ldb * currBatchSize * sizeof(Magma_Scalar) );
          magma_malloc( (magma_ptr*) &_d_X, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );
          
          //magma_malloc( (magma_ptr*) &_d_M21, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );

          zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)this->_ldb*(size_t)currBatchSize);
          if (zeroedA == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
          }
          magma_setvector(this->_lddb*_ldb*currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
          free(zeroedA);

          zeroedM12 = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)this->_lda*(size_t)currBatchSize);
          if (zeroedM12 == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedM12");
          }
          magma_setvector(this->_lddb*this->_lda*currBatchSize, sizeof(Magma_Scalar), zeroedM12, 1, _d_X, 1, _queue);
          free(zeroedM12);

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, currBatchSize, _queue );
            magma_zsetmatrix(_ldb, (size_t)this->_lda * (size_t)currBatchSize, _h_M12, _ldb, _d_X, _lddb, _queue);;
            magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*this->_lda, currBatchSize, _queue );

            magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dX_array, _lddb, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dA_array, _lddb, currBatchSize, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            
            magma_cset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, currBatchSize, _queue );
            magma_csetmatrix(_ldb, (size_t)this->_lda * (size_t)currBatchSize, _h_M12, _ldb, _d_X, _lddb, _queue);
            magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*(size_t)this->_lda, currBatchSize, _queue );

            magmablas_cgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_C_MAKE(1.0,0.0), _dX_array, _lddb, _d_Mult_array, this->_ldda, MAGMA_C_MAKE(0.0,0.0),  _dA_array, _lddb, currBatchSize, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }

          magma_free(_d_Mult);
          magma_free(_d_X);

          magma_malloc( (void**) &_dD_array, currBatchSize * sizeof(Magma_Scalar*) );
          //magma_malloc( (void**) &_dD_inv_array, currBatchSize * sizeof(Magma_Scalar*) );

          magma_malloc( (magma_ptr*) &_d_E, this->_lddb*_ldb*currBatchSize*sizeof(Magma_Scalar) );
          void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize);
          if (zeroedD == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
          }
          magma_setvector(this->_lddb*_ldb*currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_E, 1, _queue);
          free(zeroedD);

          _h_E = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _BSize * currBatchSize);

          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto matrix = rhsMatricesSparsified[_ids[global_matrix_num]]; // Make sure that the order is correct
            //std::cout << "Full matrix:" << std::endl;
            IS is_M21_row;
            IS is_M21_col;
            IS zero_to_bsize;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_M21_row); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], 0, 1, &is_M21_col); // 0 -> BSize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &zero_to_bsize); // ASize -> End

            PetscInt m, n; // m = number of rows, n = number of columns

            Mat matrix_E;
            MatCreateSubMatrix(matrix, zero_to_bsize, is_M21_col, MAT_INITIAL_MATRIX, &matrix_E);
            MatGetSize(matrix_E, &m, &n);
            
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_E, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    //std::cout << "Setting E " << matrix_num*this->_ldb*_ldb + k*this->_ldb + j << " to " << value.real() << " + i " << value.imag() << std::endl;
                    _h_E[matrix_num*this->_ldb*_ldb + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_E[matrix_num*this->_ldb*_ldb + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_E[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  } else {
                    _h_E[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  }
                }
              }
            }
          }

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zsetmatrix( this->_ldb, _ldb*currBatchSize, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
            free(_h_E);
            magma_zset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, currBatchSize, _queue );
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_csetmatrix( this->_ldb, _ldb*currBatchSize, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
            free(_h_E);
            magma_cset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, currBatchSize, _queue );
          }

          _h_D = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ldb * _ldb * currBatchSize);
          size_t nnz_D = 0;
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto matrix = _Ds[global_matrix_num]; // Make sure that the order is correct
            
            PetscInt m, n; // m = number of rows, n = number of columns
            MatGetSize(matrix, &m, &n); // En théorie N c'est déjà BSizes[i]
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                    nnz_D++;
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                    nnz_D++;
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = value;
                    nnz_D++;
                  } else {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = value;
                    nnz_D++;
                  }
                }
              }
            }
            if (_BSizes[global_matrix_num] < this->_ldb) { // We need to pad the D matrix with 1s on the diagonal
              for (size_t j = _BSizes[global_matrix_num]; j < this->_ldb; j++){
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = MAGMA_Z_MAKE(1.0, 0.0);
                  nnz_D++;
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = MAGMA_C_MAKE(1.0, 0.0);
                  nnz_D++;
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = 1.0;
                  nnz_D++;
                } else {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = 1.0;
                  nnz_D++;
                }
              }
            }
          }

          std::cout << "Mean fill-in of D : " << (double)nnz_D / (double)(_ldb * _ldb * currBatchSize) * 100 << " %" << std::endl;
          
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magmablas_zgeadd_batched(_BSize, _BSize, MAGMA_Z_MAKE(-1.0,0.0), _dE_array, this->_lddb, _dA_array, this->_lddb, currBatchSize, _queue);
            
            magma_free(_dE_array);
            magma_free(_d_E);

            magma_malloc( (magma_ptr*) &_d_D, (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            magma_zsetmatrix( this->_ldb, this->_ldb*currBatchSize, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
            magma_zset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, currBatchSize, _queue );

            magma_zgetrf_nopiv_batched( this->_ldb, this->_ldb, _dD_array, this->_lddb, _d_info_array, currBatchSize, _queue);
            //magma_zgetmatrix(this->_ldb, this->_ldb*currBatchSize, _d_D, this->_lddb, _h_D_inv + batch_start * this->_ldb * this->_ldb, this->_ldb, _queue); // h_A has Alu
            magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _BSize, _BSize, _dD_array, this->_lddb, _dA_array, this->_lddb, _d_info_array, currBatchSize ,_queue);
            magma_zdscal((size_t)currBatchSize * (size_t)_ldb * (size_t)_lddb, -1.0, _d_A, 1, _queue);
            magma_free(_d_D);
            
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magmablas_cgeadd_batched(_BSize, _BSize, MAGMA_C_MAKE(-1.0,0.0), _dE_array, this->_lddb, _dA_array, this->_lddb, currBatchSize, _queue);
            
            magma_free(_dE_array);
            magma_free(_d_E);

            magma_malloc( (magma_ptr*) &_d_D, (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            magma_csetmatrix( this->_ldb, this->_ldb*currBatchSize, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
            magma_cset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, currBatchSize, _queue );

            magma_cgetrf_nopiv_batched( this->_ldb, this->_ldb, _dD_array, this->_lddb, _d_info_array, currBatchSize, _queue);
            //magma_cgetmatrix(this->_ldb, this->_ldb*currBatchSize, _d_D, this->_lddb, _h_D_inv + batch_start * this->_ldb * this->_ldb, this->_ldb, _queue); // h_A has Alu
            magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _BSize, _BSize, _dD_array, this->_lddb, _dA_array, this->_lddb, _d_info_array, currBatchSize ,_queue);
            magma_csscal((size_t)currBatchSize * (size_t)_ldb * (size_t)_lddb, -1.0, _d_A, 1, _queue);
            magma_free(_d_D);

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            magma_dsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_dset_pointer( _dA_array, _d_A, this->_lddb, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, currBatchSize, _queue );

            magma_dgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, currBatchSize, _queue);
            magma_dgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_cgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _BSize, MAGMA_C_MAKE(1.0,0.0), _dA_array, _lddb, _d_Mult_array, this->_lddb, MAGMA_C_MAKE(1.0,0.0),  _dD_array, this->_lddb, currBatchSize, _queue);
          } else {
            magma_dsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, currBatchSize, _queue );

            magma_fgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, currBatchSize, _queue);
            magma_fgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
          }

          // Copy _d_A to the CPU to save the curr batch of Schur complements
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zgetmatrix(this->_ldb, (size_t)_ldb*(size_t)currBatchSize, _d_A, this->_lddb, _h_Schur + batch_start * this->_ldb * this->_ldb, this->_ldb, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_cgetmatrix(this->_ldb, (size_t)_ldb*(size_t)currBatchSize, _d_A, this->_lddb, _h_Schur + batch_start * this->_ldb * this->_ldb, this->_ldb, _queue);
          }
          
          magma_queue_sync( _queue );
          batch_start = batch_end;
          // Free everything for the next batch
          magma_free(_d_A);
          magma_free(_d_ipiv);
          magma_free(_dA_array);
          magma_free(_dX_array);
          magma_free(_d_info_array);
          magma_free(_d_Mult_array);
          magma_free(_dD_array);
          //magma_free(_dD_inv_array);
          magma_free(_d_ipiv_array);
          free(_h_A);
          free(_h_D);
          free(_h_M12);
        }
        magma_malloc( (magma_ptr*) &_d_A, _lddb * _ldb * _numMatrices * sizeof(Magma_Scalar) );
        void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)this->_ldb*(size_t)_numMatrices);
        if (zeroedA == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
        }
        magma_setvector(this->_ldda*this->_lda*_numMatrices, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
        magma_malloc( (magma_ptr*) &_d_ipiv, (size_t)this->_ldb*(size_t)_numMatrices*(size_t)sizeof(magma_int_t) );
        if constexpr (std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zsetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_Schur, this->_ldb, _d_A, this->_lddb, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_csetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_Schur, this->_ldb, _d_A, this->_lddb, _queue);
        }
        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        //magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (magma_ptr*) &_d_info_array, _numMatrices*sizeof(magma_int_t) );
        magma_malloc( (void**) &_d_Mult_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dD_array,    _numMatrices * sizeof(Magma_Scalar*) );
        //magma_malloc( (void**) &_dD_inv_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zset_pointer( _dA_array, _d_A, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_cset_pointer( _dA_array, _d_A, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );
        }
      }

      // pretty sure both _d_A are equal ?

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zprint_gpu( this->_lddb, this->_ldb, _d_A + (_numMatrices-1)*this->_lddb*this->_ldb, this->_lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu( this->_lddb, this->_ldb, _d_A + (_numMatrices-1)*this->_lddb*this->_ldb, this->_lddb, _queue);
      // }
      
      _lddx = _lddb;
      _ldx = _ldb;
      std::cout << " - ldx :  " << _ldx << std::endl;
      std::cout << " - lddx :  " << _lddx << std::endl;
      std::cout << "- _lddb : " << _lddb << std::endl;
      std::cout << "- _ldb : " << _ldb << std::endl;
      std::cout << "- _numRhs : " << _numRhs << std::endl;
      std::cout << "setRHSMatrix end" <<std::endl;

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zprint_gpu( this->_lddb, _ldb * _numMatrices, _d_A, this->_lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu(this->_lddb, _ldb * _numMatrices, _d_A, this->_lddb, _queue);
      // }
      
      size_t freeMem, totalMem;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      std::cout << "MagmaSchurBackend::uploadRHSMatrix : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      timer.tock();
      gmshfem::msg::info << "uploadRHSMatrix executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // GRead is GIN -> I will link it with _d_B
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();

      // Actually ... we need to compute the first U thanks to A^-1 (only and not A^-1*M21) 
      //_d_gin -> has g_in
      // We'll put u in _d_u duh
      

      // TODO BATCH PROCESS THIS !!! Otherwise the saving in memory is basically useless

      if(!_batchPreprocessing) {
        void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices);
        if (zeroedA == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
        }
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          //magma_free(_d_A_inv); 1076
          magma_malloc( (magma_ptr*) &_d_A_inv, (size_t)this->_ldda*(size_t)this->_lda*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
          magma_setvector(this->_ldda*this->_lda*_numMatrices, sizeof(Magma_Scalar), zeroedA, 1, _d_A_inv, 1, _queue);
          free(zeroedA);
          magma_zsetmatrix(this->_lda, this->_lda * _numMatrices, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
          //magma_zprint( this->_lda, this->_lda, _h_A, this->_lda);
          magma_free_cpu(_h_A);
          magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, this->_numMatrices ,_queue);
          //magma_zgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, this->_numMatrices,_queue);
          magma_free(_d_A_inv);
          
          magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
          void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices);
          if (zeroedD == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
          }
          magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_D_inv, 1, _queue);
          free(zeroedD);
          magma_zsetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
          //magma_zprint( this->_ldb, this->_ldb, _h_D, this->_ldb);
          magma_free_cpu(_h_D);
          magma_zset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );
          //magma_free(_d_M12); 1113
          magma_malloc( (magma_ptr*) &_d_M12, _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar) );
          //magma_setvector(this->_lddb*this->_lda*_numMatrices, sizeof(Magma_Scalar), zeroedM12, 1, _d_M12, 1, _queue);
          magma_zsetmatrix(this->_ldb, this->_lda * _numMatrices, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
          free(_h_M12);
          magma_zset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _BSize, _ASize, _dD_inv_array, this->_lddb, _dM12_array, this->_lddb, _d_info_array, this->_numMatrices ,_queue);
          magma_free(_d_D_inv);

          magmablas_zgemm_batched(
            magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
            _BSize, _numRhs, _ASize,
            MAGMA_Z_MAKE(-1.0, 0.0),
            _dM12_array, this->_lddb, _dgin_array,
            this->_ldda, MAGMA_Z_MAKE(0.0, 0.0),
            _dX_array, _lddb,
            _numMatrices, _queue
          );

          magma_free(_d_M12);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          //magma_free(_d_A_inv);
          magma_malloc( (magma_ptr*) &_d_A_inv, (size_t)this->_ldda*(size_t)this->_lda*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
          magma_setvector(this->_ldda*this->_lda*_numMatrices, sizeof(Magma_Scalar), zeroedA, 1, _d_A_inv, 1, _queue);
          free(zeroedA);
          magma_csetmatrix(this->_lda, this->_lda * _numMatrices, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
          magma_free_cpu(_h_A);
          magma_cset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, this->_numMatrices ,_queue);
          
          magma_free(_d_A_inv);

          magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
          void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices);
          if (zeroedD == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
          }
          magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_D_inv, 1, _queue);
          free(zeroedD);
          magma_csetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
          magma_free_cpu(_h_D);
          magma_cset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );

          magma_malloc( (magma_ptr*) &_d_M12, _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar) );
          //magma_setvector(this->_lddb*this->_lda*_numMatrices, sizeof(Magma_Scalar), zeroedM12, 1, _d_M12, 1, _queue);
          magma_csetmatrix(this->_ldb, this->_lda * _numMatrices, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
          free(_h_M12);
          magma_cset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _BSize, _ASize, _dD_inv_array, this->_lddb, _dM12_array, this->_lddb, _d_info_array, this->_numMatrices ,_queue);
          magma_free(_d_D_inv);

          magmablas_cgemm_batched(
            magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
            _BSize, _numRhs, _ASize,
            MAGMA_C_MAKE(-1.0, 0.0),
            _dM12_array, this->_lddb, _dgin_array,
            this->_ldda, MAGMA_C_MAKE(0.0, 0.0),
            _dX_array, _lddb,
            _numMatrices, _queue
          );

          magma_free(_d_M12);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }
      } else {
        // I don't have _d_A_inv and _d_D_inv anymore, I have to recompute them for the current batch ...
        size_t batch_start = 0;
        size_t batch_end = 0;
        size_t currBatchSize;

        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          currBatchSize = _preproBatchSizes[batch_num];
          batch_end = batch_start + _preproBatchSizes[batch_num];
          std::cout << "Processing factAndsolve batch " << batch_num + 1 << " / " << _numberOfPreproBatches << " (matrices " << batch_start << " to " << batch_end - 1 << ")" << std::endl;
          std::cout << "The current factAndsolve batch size is " << currBatchSize << std::endl;
          
          _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_lda*(size_t)this->_lda*(size_t)currBatchSize);
          _h_D = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_ldb*(size_t)this->_ldb*(size_t)currBatchSize);
          _h_M12 = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)_BSize*(size_t)_ASize*(size_t)currBatchSize);
          
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            IS is_a;
            IS is_2ik_row;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_a); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize

            auto matrix = _systemMatrices[id]; // Make sure that the order is correct
            Mat matrixPETSC = matrix.getPetsc();

            Mat matrix_A; 
            MatCreateSubMatrix(matrixPETSC, is_a, is_a, MAT_INITIAL_MATRIX, &matrix_A);
            Mat matrix_2ik;
            MatCreateSubMatrix(matrixPETSC, is_2ik_row, is_a, MAT_INITIAL_MATRIX, &matrix_2ik);

            PetscInt m, n; // m = number of rows, n = number of columns
            // TODO CAN BE MORE OPTIMIZED BY ONLY GETTING THE NEEDED MATRICES WHEN THEY ARE NEEDED LATER IN THE LOOP BODY
            MatGetSize(matrix_A, &m, &n);
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_A, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                  } else {
                    _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                  }
                }
              }
            }

            if (_ASizes[global_matrix_num] < this->_lda) { // We need to pad the X matrix with zeros
              for (size_t j = _ASizes[global_matrix_num]; j < this->_lda; j++){
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_Z_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_C_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                } else {
                  _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                }
              }
            }
            MatGetSize(matrix_2ik, &m, &n);
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_2ik, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = value;
                  } else {
                    _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = value;
                  }
                }
              }
            }

            auto matrixD = _Ds[global_matrix_num]; // Make sure that the order is correct
            MatGetSize(matrixD, &m, &n); // En théorie N c'est déjà BSizes[i]
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrixD, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = value;
                  } else {
                    _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = value;
                  }
                }
              }
            }
            if (_BSizes[global_matrix_num] < this->_ldb) { // We need to pad the D matrix with 1s on the diagonal
              for (size_t j = _BSizes[global_matrix_num]; j < this->_ldb; j++){
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = MAGMA_Z_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = MAGMA_C_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = 1.0;
                } else {
                  _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = 1.0;
                }
              }
            }
          }

          //magma_free(_dD_inv_array);
          magma_free(_dgin_array);
          magma_free(_dA_inv_array);
          magma_malloc( (void**) &_dgin_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dD_inv_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dX_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dA_inv_array, currBatchSize * sizeof(Magma_Scalar*) );

          void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize);
          if (zeroedA == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
          }
          
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            //magma_free(_d_A_inv); 1076
            magma_zset_pointer( _dgin_array, _d_gin + batch_start * this->_ldda*_numRhs, this->_ldda, 0, 0, this->_ldda*_numRhs, currBatchSize, _queue );
            magma_malloc( (magma_ptr*) &_d_A_inv, (size_t)this->_ldda*(size_t)this->_lda*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            magma_setvector(this->_ldda*this->_lda*currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A_inv, 1, _queue);
            free(zeroedA);
            magma_zsetmatrix(this->_lda, this->_lda * currBatchSize, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
            magma_free_cpu(_h_A);
            magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_zgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            
            magma_free(_d_A_inv);
            magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize);
            if (zeroedD == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
            }
            magma_setvector(this->_lddb*_ldb*currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_D_inv, 1, _queue);
            free(zeroedD);
            magma_zsetmatrix(this->_ldb, this->_ldb * currBatchSize, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
            //magma_zprint( this->_ldb, this->_ldb, _h_D, this->_ldb);
            magma_free_cpu(_h_D_inv);
            magma_zset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, currBatchSize, _queue );
            //magma_free(_d_M12); 1113
            magma_malloc( (magma_ptr*) &_d_M12, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );
            zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)this->_lda*(size_t)currBatchSize);
            if (zeroedD == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
            }
            magma_setvector(this->_lddb*this->_lda*currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_M12, 1, _queue);
            free(zeroedD);
            //magma_setvector(this->_lddb*this->_lda*currBatchSize, sizeof(Magma_Scalar), zeroedM12, 1, _d_M12, 1, _queue);
            magma_zsetmatrix(this->_ldb, this->_lda * currBatchSize, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
            free(_h_M12);
            magma_zset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, currBatchSize, _queue );
            magma_zgesv_nopiv_batched(_BSize, _ASize, _dD_inv_array, this->_lddb, _dM12_array, this->_lddb, _d_info_array, currBatchSize ,_queue);
            magma_free(_d_D_inv);
            magma_zset_pointer( _dX_array, _d_X + batch_start * this->_lddb*_numRhs, this->_lddb, 0, 0, this->_lddb*_numRhs, currBatchSize, _queue );

            magmablas_zgemm_batched(
              magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
              _BSize, _numRhs, _ASize,
              MAGMA_Z_MAKE(-1.0, 0.0),
              _dM12_array, this->_lddb, _dgin_array,
              this->_ldda, MAGMA_Z_MAKE(0.0, 0.0),
              _dX_array, _lddb,
              currBatchSize, _queue
            );

            magma_free(_d_M12);

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            //magma_free(_d_A_inv);
            magma_cset_pointer( _dgin_array, _d_gin + batch_start * this->_ldda*_numRhs, this->_ldda, 0, 0, this->_ldda*_numRhs, currBatchSize, _queue );
            magma_malloc( (magma_ptr*) &_d_A_inv, (size_t)this->_ldda*(size_t)this->_lda*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            magma_setvector(this->_ldda*this->_lda*currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A_inv, 1, _queue);
            free(zeroedA);
            magma_csetmatrix(this->_lda, this->_lda * currBatchSize, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
            magma_free_cpu(_h_A);
            magma_cset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            
            magma_cgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            
            magma_free(_d_A_inv);

            magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize);
            if (zeroedD == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
            }
            magma_setvector(this->_lddb*_ldb*currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_D_inv, 1, _queue);
            free(zeroedD);
            magma_csetmatrix(this->_ldb, this->_ldb * currBatchSize, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
            magma_free_cpu(_h_D);
            magma_cset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, currBatchSize, _queue );

            magma_malloc( (magma_ptr*) &_d_M12, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );

            magma_csetmatrix(this->_ldb, this->_lda * currBatchSize, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
            free(_h_M12);
            magma_cset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, currBatchSize, _queue );
            magma_cgesv_nopiv_batched(_BSize, _ASize, _dD_inv_array, this->_lddb, _dM12_array, this->_lddb, _d_info_array, currBatchSize ,_queue);
            magma_free(_d_D_inv);

            magma_cset_pointer( _dX_array, _d_X + batch_start * this->_lddb*_numRhs, this->_lddb, 0, 0, this->_lddb*_numRhs, currBatchSize, _queue );

            magmablas_cgemm_batched(
              magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
              _BSize, _numRhs, _ASize,
              MAGMA_C_MAKE(-1.0, 0.0),
              _dM12_array, this->_lddb, _dgin_array,
              this->_ldda, MAGMA_C_MAKE(0.0, 0.0),
              _dX_array, _lddb,
              currBatchSize, _queue
            );

            magma_free(_d_M12);
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }
          batch_start += currBatchSize;
        }
        magma_free(_dgin_array);
        magma_free(_dX_array);
        magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dgin_array,    _numMatrices * sizeof(Magma_Scalar*) );
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          magma_zset_pointer( _dX_array, _d_X, this->_lddb, 0, 0, this->_lddb*_numRhs, _numMatrices, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_cset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          magma_cset_pointer( _dX_array, _d_X, this->_lddb, 0, 0, this->_lddb*_numRhs, _numMatrices, _queue );
        }
      }

      //magma_free(_d_B);

      // magma_free(_d_M12);
      // magma_free(_d_D);
      // magma_free(_d_E);
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zprint_gpu( this->_ldda, _numRhs*_numMatrices, _d_gin, this->_ldda, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu( this->_ldda, _numRhs*_numMatrices, _d_gin, this->_ldda, _queue );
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
      std::cout << "Peak GPU memory usage : " << (2 * (size_t)_ASize * (size_t)_BSize + (size_t)_BSize * (size_t)_BSize) * (size_t)_numMatrices * (size_t)sizeof(T_Scalar) / 1e6 << " MB" << std::endl;
      std::cout << "MagmaSchurBackend::factAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      //std::cout << "solveOnly" << std::endl;
      
      // Gread (gin) -> _d_B
      // Gread (after solve = gout) -> _d_X
      // if (first) {
      //   if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //     magma_zprint_gpu( this->_lddb, _ldb * 10, _d_A + (_numMatrices-10)*this->_lddb*this->_ldb, this->_lddb, _queue);
      //   } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //     magma_cprint_gpu(this->_lddb, _ldb * 10, _d_A + (_numMatrices-10)*this->_lddb*this->_ldb, this->_lddb, _queue);
      //   }
      //   first = false;
      // }
      VecScatterBegin(_fromPetscToPadded, *_Gread, _d_B_Petsc, INSERT_VALUES, SCATTER_FORWARD);
      VecScatterEnd(_fromPetscToPadded, *_Gread, _d_B_Petsc, INSERT_VALUES, SCATTER_FORWARD);
      // Vec x;
      // Vec sol;
      // IS temps;
      // ISCreateStride(PETSC_COMM_WORLD, _BSizes[1], _BSizes[0], 1, &temps); // 0 -> BSize
      // VecGetSubVector(*_Gread, temps, &x);
      // VecView(x, PETSC_VIEWER_STDOUT_WORLD);
      // VecDuplicate(x, &sol);
      // VecSet(sol, 0.0);
      // MatMult(temp2, x, sol);
      // VecView(sol, PETSC_VIEWER_STDOUT_WORLD);
      // VecRestoreSubVector(*_Gread, temps, &x);
      
      //std::cout << "Solve Gread" << std::endl;
      //VecView(*_Gread, PETSC_VIEWER_STDOUT_WORLD);

      auto start = std::chrono::high_resolution_clock::now();
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        //magma_zprint_gpu(this->_lddb, _ldb*_numMatrices, _d_D, this->_lddb, _queue);
        if (_numRhs == 1) {
          magmablas_zgemv_batched(magma_trans_t::MagmaNoTrans, _BSize, _BSize, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, this->_lddb, _dB_array, 1, MAGMA_Z_MAKE(0.0, 0.0), _dX_array, 1, _numMatrices, _queue);
        } else {
          magmablas_zgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _BSize, _numRhs, _BSize, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, this->_lddb, _dB_array, _lddx, MAGMA_Z_MAKE(0.0, 0.0), _dX_array, _lddb, _numMatrices, _queue);
        }

      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        if (_numRhs == 1) {
          magmablas_cgemv_batched(magma_trans_t::MagmaNoTrans, _BSize, _BSize, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, this->_lddb, _dB_array, 1, MAGMA_C_MAKE(0.0, 0.0), _dX_array, 1, _numMatrices, _queue);
        } else {
          magmablas_cgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _BSize, _numRhs, _BSize, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, this->_lddb, _dB_array, _lddx, MAGMA_C_MAKE(0.0, 0.0), _dX_array, _lddb, _numMatrices, _queue);
        }
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        //
      } else {
        //
      }
      magma_queue_sync(_queue); // Hope it dosn't destroy perfs ... (Shouldn't)
      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> elapsed = end - start;
      auto time = elapsed.count();
      if (this->min > time) this->min = time;
      if (this->max < time) this->max = time;
      this->avg += time;
      this->itCount++;
      
      VecScatterBegin(_fromPaddedToPetsc, _d_X_Petsc, *_Gread, INSERT_VALUES, SCATTER_FORWARD);
      VecScatterEnd(_fromPaddedToPetsc, _d_X_Petsc, *_Gread, INSERT_VALUES, SCATTER_FORWARD);
      
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else

      gmshfem::common::Timer timer;
      timer.tick();

      _Gread = &Gread;
      std::cout << " - localGSize :  " << localGSize << std::endl;
      magma_free(_d_X);
      //magma_free(_d_B); 1303
      magma_malloc( (magma_ptr*) &_d_X, (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices * sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_B, (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices * sizeof(Magma_Scalar) );

      void* zeroedX = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_numRhs*(size_t)_numMatrices);
      if (zeroedX == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedX");
      }
      magma_setvector((size_t)this->_lddb*(size_t)_numRhs*(size_t)_numMatrices, sizeof(Magma_Scalar), zeroedX, 1, _d_X, 1, _queue);
      magma_setvector((size_t)this->_lddb*(size_t)_numRhs*(size_t)_numMatrices, sizeof(Magma_Scalar), zeroedX, 1, _d_B, 1, _queue);
      free(zeroedX);

      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
        magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
        magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
      }
      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1,  (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices, (PetscScalar*)_d_X, &_d_X_Petsc);
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1,  (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices, (PetscScalar*)_d_B, &_d_B_Petsc);
      #endif
      #ifdef USE_HIP
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1,  (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices, (PetscScalar*)_d_X, &_d_X_Petsc);
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1,  (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices, (PetscScalar*)_d_B, &_d_B_Petsc);
      #endif


      std::vector< PetscInt > inputIndices;
      PetscInt rstart, rend;
      VecGetOwnershipRange(Gread, &rstart, &rend);
      PetscInt localSize = rend - rstart;
      std::cout << " - Gread local size :  " << localSize << std::endl;
      // for (size_t i = 0; i < this->_numMatrices; ++i) {
      //   std::cout << " - local size (GRead) " << _ids[i] << " : " << _localGsSize[_ids[i]createOutgoingGVolumes] << std::endl;
      // }
      IS outIS;
      ISCreateStride(MPI_COMM_WORLD, localSize, rstart, 1, &outIS);
      // TODO ADAPT TO MULTI RHS !!!!!
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        for (size_t j = 0; j < _localGsSize[_ids[i]]; ++j) {
          inputIndices.push_back(i * (size_t)_lddb + j);
        }
      }

      std::cout << " - inputIndices size :  " << inputIndices.size() << std::endl;
      IS indexIS;
      ISCreateGeneral(MPI_COMM_WORLD, inputIndices.size(), inputIndices.data(), PETSC_COPY_VALUES, &indexIS);
      VecScatterCreate(Gread, outIS, _d_B_Petsc, indexIS, &_fromPetscToPadded);
      Vec localGout;
      #ifdef USE_CUDA
      VecCreateSeqCUDA(MPI_COMM_SELF, localSize, &localGout);
      #elif defined(USE_HIP)
      VecCreateSeqHIP(MPI_COMM_SELF, localSize, &localGout);
      #else
      // Should be even less possible
      throw gmshfem::common::Exception("Niether CUDA or HIP detected but I'm in GPUMRES for some reason ???");
      #endif
      VecScatterCreate(_d_X_Petsc, _paddedToPetscIN, localGout, _paddedToPetscOUT, &_fromPaddedToPetsc);

      VecDestroy(&localGout);
      ISDestroy(&_paddedToPetscIN);
      ISDestroy(&_paddedToPetscOUT);

      size_t freeMem, totalMem;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      std::cout << "MagmaSchurBackend::allocateGread : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;

      std::cout << " - Gread allocated" << std::endl;
      timer.tock();
      gmshfem::msg::info << "allocateGread executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
      // d_B has the correct value here !!!
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::freeMagmaCPUArrays(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // if (_h_Mult != NULL) {
      //   magma_free_cpu(_h_Mult);
      // }
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // WALLAH _numRHS c'est 1 !!!!!!! (sinon ... oulalalala)
      std::cout << "Getting final transmission solution Vec" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting final total solution" << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now  
      
      magma_free(_d_A);

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zprint_gpu(this->_lddb, _numRhs*_numMatrices, _d_X, this->_lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu(this->_lddb, _numRhs*_numMatrices, _d_X, this->_lddb, _queue);
      // }

      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, this->_ldda*_ldb*_numMatrices*sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_Mult,  this->_ldda * _numRhs * _numMatrices * sizeof(Magma_Scalar));
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_lda*_numRhs * _numMatrices);
        magma_int_t info;
        // d_mult is probably 0 I hope ...
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_zgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, this->_ldda, _dB_array, _lddb, MAGMA_Z_MAKE(0.0, 0.0), _d_Mult_array, this->_ldda, _numMatrices, _queue);
          magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_cgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, this->_ldda, _dB_array, _lddb, MAGMA_C_MAKE(0.0, 0.0), _d_Mult_array, this->_ldda, _numMatrices, _queue);
          magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
          // magma_cprint_gpu(this->_ldda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }

        free(_h_Mult);
      } else {
        // Need to compute A⁻1*M21*g
        size_t batch_start = 0;
        size_t batch_end = 0;
        size_t currBatchSize;

        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_lda*(size_t)this->_numRhs*(size_t)_numMatrices);

        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          currBatchSize = _preproBatchSizes[batch_num];
          batch_end = batch_start + _preproBatchSizes[batch_num];
          std::cout << "Processing finalSolution batch " << batch_num + 1 << " / " << _numberOfPreproBatches << " (matrices " << batch_start << " to " << batch_end - 1 << ")" << std::endl;
          std::cout << "The current finalSolution batch size is " << currBatchSize << std::endl;
          
          _h_A_inv = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_lda*(size_t)this->_lda*(size_t)currBatchSize);
          _h_Mult = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)_ASize *(size_t)_ldb * (size_t)currBatchSize);
          
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            IS is_a;
            IS is_2ik_row;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_a); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize

            auto matrix = _systemMatrices[id]; // Make sure that the order is correct
            Mat matrixPETSC = matrix.getPetsc();

            Mat matrix_A; 
            MatCreateSubMatrix(matrixPETSC, is_a, is_a, MAT_INITIAL_MATRIX, &matrix_A);

            PetscInt m, n; // m = number of rows, n = number of columns
            // TODO CAN BE MORE OPTIMIZED BY ONLY GETTING THE NEEDED MATRICES WHEN THEY ARE NEEDED LATER IN THE LOOP BODY
            MatGetSize(matrix_A, &m, &n);
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_A, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                  } else {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                  }
                }
              }
            }

            if (_ASizes[global_matrix_num] < this->_lda) { // We need to pad the X matrix with zeros
              for (size_t j = _ASizes[global_matrix_num]; j < this->_lda; j++){
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_Z_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_C_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                } else {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                }
              }
            }

            auto matrix_sparse = _rhsMatrices[_ids[global_matrix_num]]; // Make sure that the order is correct
            //std::cout << "Full matrix:" << std::endl;
            IS is_M21_row;
            IS is_M21_col;
            IS zero_to_bsize;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_M21_row); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], 0, 1, &is_M21_col); // 0 -> BSize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &zero_to_bsize); // ASize -> End
            Mat matrix_M21; 
            MatCreateSubMatrix(matrix_sparse, is_M21_row, is_M21_col, MAT_INITIAL_MATRIX, &matrix_M21);
            // if (matrix_num == 1) {
            //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _ASizes[1], _BSizes[1], NULL, &M21_test);
            //   MatCopy(matrix_M21, M21_test, DIFFERENT_NONZERO_PATTERN);
            // }
            // MatView(matrix_M21, PETSC_VIEWER_STDOUT_WORLD);
            MatGetSize(matrix_M21, &m, &n); // En théorie N c'est déjà BSizes[i]
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_M21, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  } else {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  }
                }
              }
            }

          }

          //magma_free(_dD_inv_array);
          magma_free(_dB_array);
          magma_free(_dA_array);
          magma_free(_d_Mult_array);
          magma_malloc( (void**) &_dB_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dA_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_d_Mult_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (magma_ptr*) &_d_A, this->_ldda*this->_lda*currBatchSize*sizeof(Magma_Scalar) );
          magma_malloc( (magma_ptr*) &_d_Mult,  this->_ldda * this->_ldb * currBatchSize * sizeof(Magma_Scalar));

          void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize);
          if (zeroedA == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
          }
          
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zset_pointer( _dB_array, _d_B + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magma_setvector((size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_ldb*(size_t)currBatchSize);
            if (zeroedD == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
            }
            magma_setvector((size_t)this->_ldda*(size_t)_ldb*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_Mult, 1, _queue);
            free(zeroedD);
            magma_zsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_zsetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            
            magma_zgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_numRhs*(size_t)currBatchSize);
            if (zeroedA == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
            }
            magma_malloc( (magma_ptr*) &_d_A, this->_ldda*_numRhs*currBatchSize*sizeof(Magma_Scalar) );
            magma_setvector((size_t)this->_ldda*(size_t)_numRhs*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            magma_malloc( (magma_ptr*) &_dA_array, currBatchSize * sizeof(Magma_Scalar*) );
            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_numRhs, currBatchSize, _queue );
            magmablas_zgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_Z_MAKE(-1.0, 0.0), _d_Mult_array, this->_ldda, _dB_array, _lddb, MAGMA_Z_MAKE(0.0, 0.0), _dA_array, this->_ldda, currBatchSize, _queue);
            magma_zgetmatrix( this->_lda, _numRhs*currBatchSize, _d_A, this->_ldda, _h_A + batch_start * this->_lda * this->_numRhs, this->_lda, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_cset_pointer( _dB_array, _d_B + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magma_setvector((size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_ldb*(size_t)currBatchSize);
            if (zeroedD == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
            }
            magma_setvector((size_t)this->_ldda*(size_t)_ldb*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_Mult, 1, _queue);
            free(zeroedD);
            magma_csetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_csetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            magma_cgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_numRhs*(size_t)currBatchSize);
            if (zeroedA == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
            }
            magma_malloc( (magma_ptr*) &_d_A, (size_t)this->_ldda*(size_t)_numRhs*(size_t)currBatchSize*sizeof(Magma_Scalar) );
            magma_setvector((size_t)this->_ldda*(size_t)_numRhs*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            magma_malloc( (magma_ptr*) &_dA_array, (size_t)currBatchSize * sizeof(Magma_Scalar*) );
            magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, (size_t)this->_ldda*(size_t)_numRhs, (size_t)currBatchSize, _queue );
            magmablas_cgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_C_MAKE(-1.0, 0.0), _d_Mult_array, this->_ldda, _dB_array, _lddb, MAGMA_C_MAKE(0.0, 0.0), _dA_array, this->_ldda, (size_t)currBatchSize, _queue);
            //magma_cprint_gpu(this->_ldda, _numRhs*currBatchSize, _d_A, this->_ldda, _queue);
            magma_cgetmatrix( this->_lda, _numRhs*currBatchSize, _d_A, this->_ldda, _h_A + batch_start * this->_lda * this->_numRhs, this->_lda, _queue);
          }
          batch_start += currBatchSize;
          free(_h_A_inv);
          free(_h_Mult);
        }
        
        magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
        }

      }

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_A[i*this->_lda + j].x, _h_A[i*this->_lda + j].y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      free(_h_A);
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt){
      // PROBLEME DE SIGNE QUELQUE PART ICI
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Getting final transmission solution" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting final total solution" << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now
      magma_free(_d_A);

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zprint_gpu(this->_lddb, _numRhs*_numMatrices, _d_X, this->_lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu(this->_lddb, _numRhs*_numMatrices, _d_X, this->_lddb, _queue);
      // }

      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, this->_ldda*_ldb*_numMatrices*sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_Mult,  this->_ldda * _numRhs * _numMatrices * sizeof(Magma_Scalar));
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_lda*_numRhs * _numMatrices);
        magma_int_t info;
        // d_mult is probably 0 I hope ...
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          magma_zset_pointer( _d_Mult_array, _d_Mult, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
          magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_zgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_Z_MAKE(1.0, 0.0), _dA_array, this->_ldda, _dX_array, _lddx, MAGMA_Z_MAKE(0.0, 0.0), _d_Mult_array, this->_ldda, _numMatrices, _queue);
          magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          magma_cset_pointer( _d_Mult_array, _d_Mult, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
          magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_cgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_C_MAKE(1.0, 0.0), _dA_array, this->_ldda, _dX_array, _lddx, MAGMA_C_MAKE(0.0, 0.0), _d_Mult_array, this->_ldda, _numMatrices, _queue);
          magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }

        free(_h_Mult);
      } else {
        // Need to compute A⁻1*M21*g
        size_t batch_start = 0;
        size_t batch_end = 0;
        size_t currBatchSize;

        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_lda*(size_t)this->_numRhs*(size_t)_numMatrices);
        magma_free(_dX_array);

        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          currBatchSize = _preproBatchSizes[batch_num];
          batch_end = batch_start + _preproBatchSizes[batch_num];
          std::cout << "Processing finalSolution batch " << batch_num + 1 << " / " << _numberOfPreproBatches << " (matrices " << batch_start << " to " << batch_end - 1 << ")" << std::endl;
          std::cout << "The current finalSolution batch size is " << currBatchSize << std::endl;
          
          _h_A_inv = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_lda*(size_t)this->_lda*(size_t)currBatchSize);
          _h_Mult = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs * currBatchSize);
          
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            IS is_a;
            IS is_2ik_row;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_a); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize

            auto matrix = _systemMatrices[id]; // Make sure that the order is correct
            Mat matrixPETSC = matrix.getPetsc();

            Mat matrix_A; 
            MatCreateSubMatrix(matrixPETSC, is_a, is_a, MAT_INITIAL_MATRIX, &matrix_A);

            PetscInt m, n; // m = number of rows, n = number of columns
            // TODO CAN BE MORE OPTIMIZED BY ONLY GETTING THE NEEDED MATRICES WHEN THEY ARE NEEDED LATER IN THE LOOP BODY
            MatGetSize(matrix_A, &m, &n);
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_A, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                  } else {
                    _h_A_inv[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = value;
                  }
                }
              }
            }

            if (_ASizes[global_matrix_num] < this->_lda) { // We need to pad the X matrix with zeros
              for (size_t j = _ASizes[global_matrix_num]; j < this->_lda; j++){
                if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_Z_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = MAGMA_C_MAKE(1.0, 0.0);
                } else if constexpr(std::is_same_v<T_Scalar, double>) {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                } else {
                  _h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = 1.0;
                }
              }
            }

            auto matrix_sparse = _rhsMatrices[_ids[global_matrix_num]]; // Make sure that the order is correct
            //std::cout << "Full matrix:" << std::endl;
            IS is_M21_row;
            IS is_M21_col;
            IS zero_to_bsize;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_M21_row); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], 0, 1, &is_M21_col); // 0 -> BSize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &zero_to_bsize); // ASize -> End
            Mat matrix_M21; 
            MatCreateSubMatrix(matrix_sparse, is_M21_row, is_M21_col, MAT_INITIAL_MATRIX, &matrix_M21);
            // if (matrix_num == 1) {
            //   MatCreateSeqDenseCUDA(PETSC_COMM_WORLD, _ASizes[1], _BSizes[1], NULL, &M21_test);
            //   MatCopy(matrix_M21, M21_test, DIFFERENT_NONZERO_PATTERN);
            // }
            // MatView(matrix_M21, PETSC_VIEWER_STDOUT_WORLD);
            MatGetSize(matrix_M21, &m, &n); // En théorie N c'est déjà BSizes[i]
            for (PetscInt k = 0; k < n; ++k) {
              for (PetscInt j = 0; j < m; ++j) {
                PetscScalar value;
                MatGetValue(matrix_M21, j, k, &value);
                if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                  if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
                  } else if constexpr(std::is_same_v<T_Scalar, double>) {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  } else {
                    _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = value;
                  }
                }
              }
            }

          }

          //magma_free(_dD_inv_array);
          
          free(_dA_array);
          free(_d_Mult_array);
          magma_malloc( (void**) &_dX_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dA_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_d_Mult_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (magma_ptr*) &_d_A, this->_ldda*this->_lda*currBatchSize*sizeof(Magma_Scalar) );
          magma_malloc( (magma_ptr*) &_d_Mult,  this->_ldda * this->_ldb * currBatchSize * sizeof(Magma_Scalar));

          void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize);
          if (zeroedA == NULL) {
            throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
          }
          
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zset_pointer( _dX_array, _d_X + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magma_setvector((size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_ldb*(size_t)currBatchSize);
            if (zeroedD == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
            }
            magma_setvector(this->_ldda*_ldb*currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_Mult, 1, _queue);
            free(zeroedD);
            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            magma_zsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_zsetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_zgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_numRhs*(size_t)currBatchSize);
            if (zeroedA == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
            }
            magma_malloc( (magma_ptr*) &_d_A, this->_lddb*_numRhs*currBatchSize*sizeof(Magma_Scalar) );
            magma_setvector((size_t)this->_lddb*(size_t)_numRhs*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            magma_malloc( (magma_ptr*) &_dA_array, currBatchSize * sizeof(Magma_Scalar*) );
            magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_numRhs, currBatchSize, _queue );
            magmablas_zgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_Z_MAKE(1.0, 0.0), _d_Mult_array, this->_ldda, _dX_array, _lddx, MAGMA_Z_MAKE(0.0, 0.0), _dA_array, this->_ldda, _numMatrices, _queue);
            magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A + batch_start * this->_lda * this->_numRhs, this->_lda, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_cset_pointer( _dX_array, _d_X + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magma_setvector((size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            void* zeroedD = calloc(sizeof(Magma_Scalar), (size_t)this->_ldda*(size_t)_ldb*(size_t)currBatchSize);
            if (zeroedD == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
            }
            magma_setvector(this->_ldda*_ldb*currBatchSize, sizeof(Magma_Scalar), zeroedD, 1, _d_Mult, 1, _queue);
            free(zeroedD);
            magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            magma_csetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_csetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_cgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            zeroedA = calloc(sizeof(Magma_Scalar), (size_t)this->_lddb*(size_t)_numRhs*(size_t)currBatchSize);
            if (zeroedA == NULL) {
              throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
            }
            magma_malloc( (magma_ptr*) &_d_A, this->_lddb*_numRhs*currBatchSize*sizeof(Magma_Scalar) );
            magma_setvector((size_t)this->_lddb*(size_t)_numRhs*(size_t)currBatchSize, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
            free(zeroedA);
            magma_malloc( (magma_ptr*) &_dA_array, currBatchSize * sizeof(Magma_Scalar*) );
            magma_cset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_numRhs, currBatchSize, _queue );
            magmablas_cgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_C_MAKE(1.0, 0.0), _d_Mult_array, this->_ldda, _dX_array, _lddx, MAGMA_C_MAKE(0.0, 0.0), _dA_array, this->_ldda, _numMatrices, _queue);
            magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A + batch_start * this->_lda * this->_numRhs, this->_lda, _queue);
          }
          batch_start += currBatchSize;
          free(_h_A_inv);
          free(_h_Mult);
          free(_dX_array);
        }
        magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
        }

      }
      // _d_A has G

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < _ASizes[i]; ++k) {
            PetscScalar value;
            MatSetValue(matrix, k, j, PetscScalar(_h_A[i*this->_lda*_numRhs + j*this->_lda + k].x, _h_A[i*this->_lda*_numRhs + j*this->_lda + k].y) , INSERT_VALUES);
          }
        }
      }
      free(_h_A);

      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Getting first transmission solutiodsdn" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting first total solution" << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now

      std::cout << "_numRhs : " << _numRhs << std::endl;
      _h_u = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_lda* _numRhs * _numMatrices);

      magma_int_t info;
      // d_mult is probably 0 I hope ...
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        //
      } else {
        //
      }

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_u[i*this->_lda + j].x, _h_u[i*this->_lda + j].y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      free(_h_u);
      timer.tock();
      gmshfem::msg::info << "getFirstSolution executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Getting first transmission solutiondd" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting first total solution" << std::endl;

      std::cout << "_numRhs : " << _numRhs << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now
      _h_u = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_lda* _numRhs * _numMatrices);
      magma_int_t info;
      // d_mult is probably 0 I hope ...
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
        //magma_zprint_gpu(this->_ldda, _numRhs*_numMatrices, _d_u, this->_ldda, _queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        //
      } else {
        //
      }

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < _ASizes[i]; ++k) {
            MatSetValue(matrix, k, j, PetscScalar(_h_u[i*this->_lda*_numRhs + j*this->_lda + k].x, _h_u[i*this->_lda*_numRhs + j*this->_lda + k].y) , INSERT_VALUES);
          }
        }
      }
      free(_h_u);
      timer.tock();
      gmshfem::msg::info << "getFirstSolution executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }
    
    template class MagmaSchurBackend<std::complex<double>>;
    template class MagmaSchurBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm
