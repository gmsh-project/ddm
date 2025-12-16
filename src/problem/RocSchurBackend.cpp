#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "RocSchurBackend.h"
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
    RocSchurBackend<T_Scalar>::RocSchurBackend(bool GPUMRES, bool sparseMult, int MPI_RANK)
    {
      #ifdef HAVE_ROCM
      useGPUMRES = GPUMRES;
      if (useGPUMRES){
        useSparseMult = sparseMult;
      } else {
        useSparseMult = false;
      }
      
      _MPI_RANK = MPI_RANK;
      _totalNDom = 0;
      PetscDevice _device;
      PetscDeviceCreate(PETSC_DEVICE_HIP, PETSC_DECIDE, &_device);
      PetscDeviceView(_device, NULL);

      // Determine the device ID to use given the current MPI rank
      PetscInt myDeviceID;
      PetscDeviceGetDeviceId(_device, &myDeviceID); // If there is only one device, use it
      std::cout << "Rank " << _MPI_RANK << " using device " << myDeviceID << std::endl;
      
      // I guess that Petsc uses hipSetDevice behind the scene when creating a HIP PetscDevice so no need to do it again here
      rocblas_create_handle(&_queue);
      
      #endif // HAVE_ROCM
    }

    template< class T_Scalar >
    RocSchurBackend<T_Scalar>::~RocSchurBackend()
    {
      // Free memory
      #ifdef HAVE_ROCM
      if (!useGPUMRES)
        this->freeMagmaCPUArrays();
      hipFree( _d_A );
      hipFree( _d_B );
      hipFree( _d_Mult );
      //magma_free_cpu( _ipiv );
      hipFree( _d_ipiv );
      hipFree( _d_info_array );
      hipFree( _dA_array );
      hipFree( _dB_array );
      //magma_free_cpu( _hB_array );
      hipFree( _dX_array );
      hipFree( _d_ipiv_array );
      hipFree( _d_Mult_array );
      rocblas_destroy_handle(_queue);
      delete _ids;
      delete _vectorSize;
      delete _Ds;
      #endif // HAVE_ROCM
    }

    template< class T_Scalar >
    bool RocSchurBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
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
        std::cout << _ASizes[i] << " ";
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

      this->gflops = ( FLOPS_ZGETRS( _BSize, 1 ) ) / 1e9 * _numMatrices;
      //std::cout << std::endl;

      std::cout << "A Size : " << _ASize << " B Size : " << _BSize << std::endl;

      // Get the A matrices

      this->_lda = _ASize;
      this->_ldda = _ASize;

      _ldb = _BSize;
      _lddb = _BSize;

      _paddedMatrixSize = this->_lda;

      // Allocate host memory
      _sizeA = (size_t)this->_lda*(size_t)this->_lda*(size_t)_numMatrices;
      _sizeINFO = _numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = this->_ldda * _paddedMatrixSize * _numMatrices * sizeof(Rocm_Scalar) + this->_ldda * _numMatrices * sizeof(Rocm_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      std::cout << " this->_lda : " << this->_lda << " _numMatrices : " << _numMatrices << std::endl;
      std::cout << " Size A: " << _sizeA << std::endl;
      std::cout << " Size of Rocm_Scalar : " << sizeof(Rocm_Scalar) << std::endl;
      _requiredMemory += requiredMemory;
      
      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)

      //magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Rocm_Scalar) );

      // Allocate device memory
      hipMalloc( (void**)&_d_A, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
      //magma_malloc( (magma_ptr*) &_d_A_inv, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
      //magma_malloc( (magma_ptr*) &_d_X, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) ); // Used because getri is out of place
      hipMalloc( (void**)&_d_info_array, _numMatrices*sizeof(rocblas_int) );

      void* zeroedA = calloc(sizeof(Rocm_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices);
      if (zeroedA == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
      }
      hipMemcpy( _d_A, zeroedA, this->_ldda*_paddedMatrixSize*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      free(zeroedA);
      _h_A = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _sizeA);
      _h_M12 = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _BSize * _ASize * _numMatrices);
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
              _h_A[matrix_num*this->_lda*this->_lda + k*this->_lda + j] = Rocm_Scalar(value.real(), value.imag());
            }
          }
        }

        if (_ASizes[matrix_num] < this->_lda) { // We need to pad the X matrix with zeros
          for (size_t j = _ASizes[matrix_num]; j < this->_lda; j++){
            _h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j] = Rocm_Scalar(1.0, 0.0);
          }
        }

        MatGetSize(matrix_2ik, &m, &n);
        for (PetscInt k = 0; k < n; ++k) {
          for (PetscInt j = 0; j < m; ++j) {
            PetscScalar value;
            MatGetValue(matrix_2ik, j, k, &value);
            if (!(value.real() == 0.0 && value.imag() == 0.0)) {
              _h_M12[matrix_num*this->_ldb*this->_lda + k*this->_ldb + j] = Rocm_Scalar(value.real(), value.imag());
            }
          }
        }
      }

      hipMemcpy( _d_A, _h_A, this->_ldda*this->_lda*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      hipMalloc( (void**)&_d_ipiv_A, (size_t)this->_lda*(size_t)this->_numMatrices*(size_t)sizeof(rocblas_int) );

      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        rocsolver_zgetrf_strided_batched(_queue, this->_lda, this->_lda, _d_A, this->_ldda, this->_lda*this->_lda, _d_ipiv_A, this->_lda, _d_info_array, _numMatrices);
      } else {
        rocsolver_cgetrf_strided_batched(_queue, this->_lda, this->_lda, _d_A, this->_ldda, this->_lda*this->_lda, _d_ipiv_A, this->_lda, _d_info_array, _numMatrices);
      }

      hipMemcpy( _h_A, _d_A, this->_lda*this->_lda*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      

      std::cout << "convertMatrixCrsVectorToBatchedDenseMatrix end" <<std::endl;

      size_t freeMem, totalMem;
      hipMemGetInfo(&freeMem, &totalMem);
      std::cout << "RocSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      return true;
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      // Create Gread scatters
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Creating outgoing G volumes for Magma Schur backend" << std::endl;
      
      std::vector<PetscInt> interfIndices;
      std::vector<PetscInt> shiftedIndices;
      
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

      #endif
    }
    
    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Uploading local system RHS to MAGMA backend" << std::endl;
      _numRhs = numRhs;
      
      // Allocate host memory
      _sizeB = (unsigned long long)_ldb *(unsigned long long)numRhs * (unsigned long long)_numMatrices;
      _h_B = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _sizeB);
      _h_gin = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), this->_lda* _numRhs * _numMatrices);

      hipMalloc( (void**)&_d_gin, (size_t)this->_ldda*(size_t)_numRhs*(size_t)_numMatrices*sizeof(Rocm_Scalar) );
      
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
            _h_gin[i*this->_lda*numRhs + j*this->_lda + k] = Rocm_Scalar(value.real(), value.imag());
          }
          for (PetscInt k = _ASizes[i]; k < m; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            //std::cout << value.real() << " " << value.imag() << std::endl;
            _h_B[i*_ldx*numRhs + j*_ldx + (k - _ASizes[i])] = Rocm_Scalar(-1.0*value.real(), -1.0*value.imag());
          }
        }
      }

      hipMalloc( (void**)&_d_B, (size_t)_lddb*(size_t)numRhs*(size_t)_numMatrices*sizeof(Rocm_Scalar) );
      hipMalloc( (void**)&_d_X, (size_t)_lddb*(size_t)numRhs*(size_t)_numMatrices*sizeof(Rocm_Scalar) );

      hipMemcpy( _d_B, _h_B, _ldb * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      hipMemcpy(_d_gin, _h_gin, this->_lda * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );

      size_t freeMem, totalMem;
      hipMemGetInfo(&freeMem, &totalMem);
      std::cout << "RocSchurBackend::uploadLocalSystemRHS : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;

      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Nothing to do here I think
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Nothing to do here I think
      #endif
    }
    
    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Fetching solution from rocm backend" << std::endl;
      _h_X = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _BSize * _numRhs * _numMatrices);
      // Fetch array from device
      hipMemcpy(_h_X, _d_X, _ldx * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );

      // Deal with the paddin
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = _ASizes[i]; j < n; ++j) {
          petscArray[j] = PetscScalar(_h_X[i*_ldx + (j - _ASizes[i])].real(), _h_X[i*_ldx + (j - _ASizes[i])].imag());
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      free(_h_X);
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      _h_X = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _BSize * _numRhs * _numMatrices);
      // Fetch array from device
      hipMemcpy(_h_X, _d_X, _ldx * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      for (size_t i = 0; i < _ldx * _numRhs * this->_numMatrices; i++){
        std::cout << _h_X[i].real() << " " << _h_X[i].imag() << std::endl;
      }

      // Deal with the padding
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = _ASizes[i]; k < m; ++k) {
            MatSetValue(matrix, k, j, PetscScalar(_h_X[i*_ldx*_numRhs + j*_ldx + (k - _ASizes[i])].real(), _h_X[i*_ldx*_numRhs + j*_ldx + (k - _ASizes[i])].imag()) , INSERT_VALUES);
          }
        }
      }
      free(_h_X);
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "uploadRHSMatrix" << std::endl;
      // Get the size of the matrices
      
      _ldb = _BSize;
      _lddb = _BSize;
      _sizeMult = (unsigned long long)this->_lda * (unsigned long long)_BSize * (unsigned long long)_numMatrices; // Ici on a une matrice rectangulaire !!!
      std::cout << " - ldb :  " << _ldb << std::endl;
      std::cout << " - lddb :  " << _lddb << std::endl;
      std::cout << " - ldMult :  " << this->_lda << std::endl;
      std::cout << " - lddMult :  " << this->_ldda << std::endl;
      std::cout << " - sizeMult :  " << _sizeMult << std::endl;

      size_t requiredMemory = _sizeMult * sizeof(Rocm_Scalar) + _BSize * _numMatrices * sizeof(Rocm_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      
      std::cout << "Allocaiton ..." << std::endl;
      // Allocate host memory

      _h_Mult = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _sizeMult); // HMult c'est M21
      //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Rocm_Scalar) );
      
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
              _h_Mult[matrix_num*this->_lda*_ldb + k*this->_lda + j] = Rocm_Scalar(value.real(), value.imag());
            }
          }
        }
      }

      std::cout << "Required sparse memory : " << sparseCount * (sizeof(Rocm_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;

      // Matrices filled

      // Allocate device memory
      hipMalloc( (void**)&_d_Mult, this->_ldda*_ldb*_numMatrices*sizeof(Rocm_Scalar) );
      void* zeroedDMULT = calloc(sizeof(Rocm_Scalar), this->_ldda*_ldb*_numMatrices);
      if (zeroedDMULT == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedDMULT");
      }
      hipMemcpy( _d_Mult, zeroedDMULT, this->_ldda*_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      free(zeroedDMULT);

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

      hipMemcpy( _d_Mult, _h_Mult, this->_lda*_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );

      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        rocsolver_zgetrs_strided_batched(_queue, rocblas_operation_none, _ASize, _BSize, _d_A, this->_lda, this->_lda*_paddedMatrixSize, _d_ipiv_A, this->_lda, _d_Mult, this->_ldda, this->_ldda*_BSize, this->_numMatrices);
      } else {
        rocsolver_cgetrs_strided_batched(_queue, rocblas_operation_none, _ASize, _BSize, _d_A, this->_lda, this->_lda*_paddedMatrixSize, _d_ipiv_A, this->_lda, _d_Mult, this->_ldda, this->_ldda*_BSize, this->_numMatrices);
      }
      
      hipFree(_d_A);
      hipMalloc( (void**) &_d_ipiv, (size_t)this->_ldb*(size_t)_numMatrices*(size_t)sizeof(rocblas_int) );
      hipMalloc( (void**) &_d_A, _lddb * _ldb * _numMatrices * sizeof(Rocm_Scalar) );
      hipMalloc( (void**) &_d_X, _lddb * this->_lda * _numMatrices * sizeof(Rocm_Scalar) );

      void* zeroedA = calloc(sizeof(Rocm_Scalar), (size_t)this->_lddb*(size_t)this->_ldb*(size_t)_numMatrices);
      if (zeroedA == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
      }
      hipMemcpy( _d_A, zeroedA, this->_lddb*_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      free(zeroedA);

      zeroedM12 = calloc(sizeof(Rocm_Scalar), (size_t)this->_lddb*(size_t)this->_lda*(size_t)_numMatrices);
      if (zeroedM12 == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedM12");
      }
      hipMemcpy( _d_X, zeroedM12, this->_lddb*this->_lda*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      free(zeroedM12);

      hipMemcpy(_h_Mult, _d_Mult, this->_lda*_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      hipMemcpy(_d_X, _h_M12, this->_lddb*this->_lda*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      Rocm_Scalar alpha_z = Rocm_Scalar(1.0, 0.0);
      Rocm_Scalar beta_z = Rocm_Scalar(0.0, 0.0);

      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        rocblas_zgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _BSize, _ASize, &alpha_z, _d_X, _lddb, _lddb*_ASize, _d_Mult, this->_ldda, this->_ldda*_BSize, &beta_z, _d_A, _lddb, _lddb*_BSize, _numMatrices);
        //magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dX_array, _lddb, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dA_array, _lddb, _numMatrices, _queue);
      } else {
        rocblas_cgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _BSize, _ASize, &alpha_z, _d_X, _lddb, _lddb*_ASize, _d_Mult, this->_ldda, this->_ldda*_BSize, &beta_z, _d_A, _lddb, _lddb*_BSize, _numMatrices);
      }

      hipFree(_d_Mult);
      hipFree(_d_X);

      hipMalloc( (void**)&_d_E, this->_lddb*_ldb*_numMatrices*sizeof(Rocm_Scalar) );
      void* zeroedD = calloc(sizeof(Rocm_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices);
      if (zeroedD == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
      }
      hipMemcpy( _d_E, zeroedD, this->_lddb*_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      free(zeroedD);

      _h_E = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _BSize * _BSize * _numMatrices);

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
              _h_E[matrix_num*this->_ldb*_ldb + k*this->_ldb + j] = Rocm_Scalar(value.real(), value.imag());
            }
          }
        }
      }

      hipMemcpy( _d_E, _h_E, this->_ldb*_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      free(_h_E);

      _h_D = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _ldb * _ldb * _numMatrices);

      for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
        auto matrix = _Ds[matrix_num]; // Make sure that the order is correct
        
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n); // En théorie N c'est déjà BSizes[i]
        for (PetscInt k = 0; k < n; ++k) {
          for (PetscInt j = 0; j < m; ++j) {
            PetscScalar value;
            MatGetValue(matrix, j, k, &value);
            if (!(value.real() == 0.0 && value.imag() == 0.0)) {
              _h_D[matrix_num*this->_ldb*this->_ldb + k*this->_ldb + j] = Rocm_Scalar(value.real(), value.imag());
            }
          }
        }
        if (_BSizes[matrix_num] < this->_ldb) { // We need to pad the D matrix with 1s on the diagonal
          for (size_t j = _BSizes[matrix_num]; j < this->_ldb; j++){
            _h_D[matrix_num*this->_ldb*this->_ldb + j*this->_ldb + j] = Rocm_Scalar(1.0, 0.0);
          }
        }
      }
      Rocm_Scalar moins_un = Rocm_Scalar(-1.0, 0.0);      
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {

        // C'est une addition 
        rocblas_zgeam_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _BSize, &moins_un, _d_E, this->_lddb, this->_lddb * _BSize, &alpha_z, _d_A, this->_lddb, this->_lddb * _BSize, _d_E, this->_lddb, this->_lddb*_BSize, this->_numMatrices);
        //magmablas_zgeadd_batched(_BSize, _BSize, MAGMA_Z_MAKE(-1.0,0.0), _dE_array, this->_lddb, _dA_array, this->_lddb, _numMatrices, _queue);
        hipFree(_d_E);
        hipMalloc( (void**)&_d_D, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*sizeof(Rocm_Scalar) );
        hipMemcpy( _d_D, _h_D, this->_ldb * this->_ldb * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
        
        // Je peux juste faire un gesv non ???
        rocsolver_zgesv_strided_batched(_queue, _BSize, _BSize, _d_D, this->_ldb, this->_ldb*_BSize, _d_ipiv, this->_ldb, _d_A, _ldb, _ldb*_ldb, _d_info_array, this->_numMatrices);
        
        double moins_un_real = -1.0;
        rocblas_zdscal(_queue, _ldb * this->_numMatrices, &moins_un_real, _d_A, 1);
        hipMemcpy( _h_D, _d_D, this->_ldb * this->_ldb * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
        hipFree(_d_D);
        // for (size_t i = 0; i < this->_ldb; i++) {
        //   for (size_t j = 0; j < this->_ldb; j++) {
        //     std::cout << _h_D[j*this->_ldb + i] << " ";
        //   }
        //   std::cout << std::endl;
        // }
      
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        rocblas_cgeam_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _BSize, &moins_un, _d_E, this->_lddb, this->_lddb * _BSize, &alpha_z, _d_A, this->_lddb, this->_lddb * _BSize, _d_E, this->_lddb, this->_lddb*_BSize, this->_numMatrices);
        //magmablas_zgeadd_batched(_BSize, _BSize, MAGMA_Z_MAKE(-1.0,0.0), _dE_array, this->_lddb, _dA_array, this->_lddb, _numMatrices, _queue);
        hipFree(_d_E);
        hipMalloc( (void**)&_d_D, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*sizeof(Rocm_Scalar) );
        hipMemcpy( _d_D, _h_D, this->_ldb * this->_ldb * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
        
        // Je peux juste faire un gesv non ???
        rocsolver_cgetrf_strided_batched(_queue, this->_ldb, this->_ldb, _d_D, this->_lddb, this->_ldb*this->_ldb, _d_ipiv, this->_ldb, _d_info_array, _numMatrices);
        hipMemcpy( _h_D, _d_D, this->_ldb*this->_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );

        rocsolver_cgetrs_strided_batched(_queue, rocblas_operation_none, _BSize, _BSize, _d_D, this->_ldb, this->_ldb*_BSize, _d_ipiv, this->_ldb, _d_A, _lddb, _lddb*_BSize, this->_numMatrices);
        float moins_un_real = -1.0f;
        rocblas_csscal(_queue, _ldb * this->_numMatrices, &moins_un_real, _d_A, 1);
        hipFree(_d_D);

      }

      _lddx = _lddb;
      _ldx = _ldb;
      std::cout << " - ldx :  " << _ldx << std::endl;
      std::cout << " - lddx :  " << _lddx << std::endl;
      std::cout << "- _lddb : " << _lddb << std::endl;
      std::cout << "- _ldb : " << _ldb << std::endl;
      std::cout << "- _numRhs : " << _numRhs << std::endl;
      std::cout << "setRHSMatrix end" <<std::endl;

      size_t freeMem, totalMem;
      hipMemGetInfo(&freeMem, &totalMem);
      std::cout << "RocSchurBackend::uploadRHSMatrix : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;

      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // GRead is GIN -> I will link it with _d_B
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "factAndSolve start" <<std::endl;

      // Actually ... we need to compute the first U thanks to A^-1 (only and not A^-1*M21) 
      //_d_gin -> has g_in
      // We'll put u in _d_u duh
      void* zeroedA = calloc(sizeof(Rocm_Scalar), (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices);
      if (zeroedA == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
      }

      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {

        hipMalloc( (void**)&_d_A_inv, (size_t)this->_ldda*(size_t)this->_lda*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
        hipMemcpy( _d_A_inv, zeroedA, this->_ldda*this->_lda*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
        free(zeroedA);
        hipMemcpy(_d_A_inv, _h_A, this->_lda * this->_lda * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
        free(_h_A);

        rocsolver_zgetrs_strided_batched(_queue, rocblas_operation_none, _ASize, _numRhs, _d_A_inv, this->_ldda, this->_lda*this->_lda, _d_ipiv_A, this->_lda, _d_gin, this->_ldda, this->_ldda*_numRhs, this->_numMatrices);
        hipFree(_d_A_inv);

        hipMalloc( (void**)&_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
        void* zeroedD = calloc(sizeof(Rocm_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices);
        if (zeroedD == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
        }
        hipMemcpy(_d_D_inv, zeroedD, this->_lddb*this->_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice);
        free(zeroedD);
        hipMemcpy(_d_D_inv, _h_D, this->_ldb * this->_ldb * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
        for (size_t i = 0; i < this->_numMatrices; i++) {
          std::cout << "M12 matrix " << i << ":" << std::endl;
          for (size_t row = 0; row < this->_lddb; row++) {
            for (size_t col = 0; col < this->_lda; col++) {
              std::cout << _h_D[i*this->_ldb*this->_ldb + col*this->_lddb + row].real() << "+" << _h_D[i*this->_ldb*this->_ldb + col*this->_lddb + row].imag() << "j ";
            }
            std::cout << std::endl;
          }
        }
        free(_h_D);
        //magma_free(_d_M12); 1113
        hipMalloc( (void**)&_d_M12, (size_t)this->_lddb*(size_t)this->_lda*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
        hipMemcpy(_d_M12, _h_M12, this->_lddb * this->_lda * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice);
        free(_h_M12);
        
        rocsolver_zgetrs_strided_batched(_queue, rocblas_operation_none, _BSize, _ASize, _d_D_inv, this->_lddb, this->_ldb*this->_ldb, _d_ipiv, this->_ldb, _d_M12, this->_lddb, this->_lddb*_ASize, this->_numMatrices);
        
        // hipMemcpy(_h_M12, _d_M12, this->_lddb*this->_lda*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
        // for (size_t i = 0; i < this->_numMatrices; i++) {
        //   std::cout << "M12 matrix " << i << ":" << std::endl;
        //   for (size_t row = 0; row < this->_lddb; row++) {
        //     for (size_t col = 0; col < this->_lda; col++) {
        //       std::cout << _h_M12[i*this->_lddb*this->_lda + col*this->_lddb + row].real() << "+" << _h_M12[i*this->_lddb*this->_lda + col*this->_lddb + row].imag() << "j ";
        //     }
        //     std::cout << std::endl;
        //   }
        // }
        
        hipFree(_d_D_inv);
        Rocm_Scalar minus_one = Rocm_Scalar(-1.0, 0.0);
        Rocm_Scalar zero = Rocm_Scalar(0.0, 0.0);
        rocblas_zgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _numRhs, _ASize, &minus_one, _d_M12, this->_lddb, this->_lddb*_ASize, _d_gin, this->_ldda, this->_ldda*_numRhs, &zero, _d_X, _lddb, _lddb*_numRhs, this->_numMatrices);
        hipFree(_d_M12);

      } else {
        hipMalloc( (void**)&_d_A_inv, (size_t)this->_ldda*(size_t)this->_lda*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
        hipMemcpy( _d_A_inv, zeroedA, this->_ldda*this->_lda*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
        free(zeroedA);
        hipMemcpy(_h_A, _d_A, this->_lda * this->_lda * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
        free(_h_A);

        rocsolver_cgetrs_strided_batched(_queue, rocblas_operation_none, _ASize, _numRhs, _d_A_inv, this->_ldda, this->_lda*this->_lda, _d_ipiv_A, this->_lda, _d_gin, this->_ldda, this->_ldda*_numRhs, this->_numMatrices);
        hipFree(_d_A_inv);

        hipMalloc( (void**)&_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
        void* zeroedD = calloc(sizeof(Rocm_Scalar), (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices);
        if (zeroedD == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedD");
        }
        hipMemcpy(_d_D_inv, zeroedD, this->_lddb*this->_ldb*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice);
        free(zeroedD);
        hipMemcpy(_h_D, _d_D, this->_ldb * this->_ldb * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
        free(_h_D);
        //magma_free(_d_M12); 1113
        hipMalloc( (void**)&_d_M12, (size_t)this->_lddb*(size_t)this->_lda*(size_t)_numMatrices*(size_t)sizeof(Rocm_Scalar) );
        hipMemcpy(_d_M12, _h_M12, this->_lddb * this->_lda * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice);
        free(_h_M12);

        rocsolver_cgetrs_strided_batched(_queue, rocblas_operation_none, _BSize, _ASize, _d_D_inv, this->_lddb, this->_ldb*this->_lda, _d_ipiv, this->_ldb, _d_M12, this->_lddb, this->_lddb*_ASize, this->_numMatrices);
        hipFree(_d_D_inv);

        Rocm_Scalar minus_one = Rocm_Scalar(-1.0, 0.0);
        Rocm_Scalar zero = Rocm_Scalar(0.0, 0.0);
        
        rocblas_cgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _numRhs, _ASize, &minus_one, _d_M12, this->_lddb, this->_lddb*_ASize, _d_gin, this->_ldda, this->_ldda*_numRhs, &zero, _d_X, _lddb, _lddb*_numRhs, this->_numMatrices);
        hipFree(_d_M12);
      }

      hipFree(_d_B);
      // magma_free(_d_M12);
      // magma_free(_d_D);
      // magma_free(_d_E);

      size_t freeMem, totalMem;
      hipMemGetInfo(&freeMem, &totalMem);
      std::cout << "RocSchurBackend::factAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "solveOnly" << std::endl;
      
      // Gread (gin) -> _d_B
      // Gread (after solve = gout) -> _d_X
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
      
      // std::cout << "Solve Gread" << std::endl;
      // VecView(*_Gread, PETSC_VIEWER_STDOUT_WORLD);
      Rocm_Scalar minus_one = Rocm_Scalar(-1.0, 0.0);
      Rocm_Scalar zero = Rocm_Scalar(0.0, 0.0);

      auto start = std::chrono::high_resolution_clock::now();
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        //magma_zprint_gpu(this->_lddb, _ldb*_numMatrices, _d_D, this->_lddb, _queue);
        if (_numRhs == 1) {
          rocblas_zgemv_strided_batched(_queue, rocblas_operation_none, _BSize, _BSize, &minus_one, _d_A, this->_lddb, this->_lddb * this->_lddb, _d_B, 1, this->_lddb, &zero, _d_X, 1, this->_lddb, _numMatrices);
        } else {
          rocblas_zgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _numRhs, _BSize, &minus_one, _d_A, this->_lddb, this->_lddb*_BSize, _d_B, _lddx, _lddx*_numRhs, &zero, _d_X, _lddb, _lddb*_numRhs, this->_numMatrices);
        }

      } else {
        if (_numRhs == 1) {
          rocblas_cgemv_strided_batched(_queue, rocblas_operation_none, _BSize, _BSize, &minus_one, _d_A, this->_lddb, this->_lddb * this->_lddb, _d_B, 1, this->_lddb, &zero, _d_X, 1, this->_lddb, _numMatrices);
        } else {
          rocblas_cgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _BSize, _numRhs, _BSize, &minus_one, _d_A, this->_lddb, this->_lddb*_BSize, _d_B, _lddx, _lddx*_numRhs, &zero, _d_X, _lddb, _lddb*_numRhs, this->_numMatrices);
        }
      }
      hipStream_t stream;
      rocblas_get_stream(_queue, &stream);
      hipStreamSynchronize(stream); 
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
    void RocSchurBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "allocateGread start" <<std::endl;

      _Gread = &Gread;
      std::cout << " - localGSize :  " << localGSize << std::endl;
      hipFree(_d_X);
      //magma_free(_d_B); 1303
      hipMalloc( (void**) &_d_X, (size_t)this->_lddb * (size_t)_numRhs * (size_t)_numMatrices * sizeof(Rocm_Scalar) );
      hipMalloc( (void**) &_d_B, (size_t)this->_lddb * (size_t)_numRhs * (size_t)_numMatrices * sizeof(Rocm_Scalar) );
      void* zeroedX = calloc(sizeof(Rocm_Scalar), (size_t)this->_lddb*(size_t)_numRhs*(size_t)_numMatrices);
      if (zeroedX == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedX");
      }
      hipMemcpy( _d_X, zeroedX, this->_lddb*_numRhs*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      hipMemcpy( _d_B, zeroedX, this->_lddb*_numRhs*_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      free(zeroedX);
      
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1,  (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices, (PetscScalar*)_d_X, &_d_X_Petsc);
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1,  (size_t)_lddb * (size_t)_numRhs * (size_t)_numMatrices, (PetscScalar*)_d_B, &_d_B_Petsc);

      std::vector< PetscInt > inputIndices; // Might be an overflow here ...
      PetscInt rstart, rend;
      VecGetOwnershipRange(Gread, &rstart, &rend);
      PetscInt localSize = rend - rstart;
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
      VecCreateSeqHIP(MPI_COMM_SELF, localSize, &localGout);

      VecScatterCreate(_d_X_Petsc, _paddedToPetscIN, localGout, _paddedToPetscOUT, &_fromPaddedToPetsc);
      
      VecDestroy(&localGout);
      ISDestroy(&_paddedToPetscIN);
      ISDestroy(&_paddedToPetscOUT);

      size_t freeMem, totalMem;
      hipMemGetInfo(&freeMem, &totalMem);
      std::cout << "RocSchurBackend::allocateGread : Used GPU memory after factorization: " << (totalMem - freeMem) / 1e6 << " MB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;

      std::cout << " - Gread allocated" << std::endl;

      #endif
      // d_B has the correct value here !!!
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::freeMagmaCPUArrays(){
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // if (_h_Mult != NULL) {
      //   magma_free_cpu(_h_Mult);
      // }
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt){
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // WALLAH _numRHS c'est 1 !!!!!!! (sinon ... oulalalala)
      std::cout << "Getting final transmission solution" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting final total solution" << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now  
      
      hipFree(_d_A);
      //magma_free(_d_Mult);
      // _d_A has G
      hipMalloc( (void**) &_d_A, (size_t)this->_ldda * (size_t)_ldb * (size_t)_numMatrices * sizeof(Rocm_Scalar) );
      hipMalloc( (void**) &_d_Mult, (size_t)this->_ldda * (size_t)_numRhs * (size_t)_numMatrices * sizeof(Rocm_Scalar) );
      _h_A = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), this->_lda* _numRhs * _numMatrices);
      rocblas_int info;
      Rocm_Scalar minus = Rocm_Scalar(-1.0, 0.0);
      Rocm_Scalar zero = Rocm_Scalar(0.0, 0.0);
      // d_mult is probably 0 I hope ...
      hipMemcpy( _d_A, _h_Mult, this->_lda * this->_ldb * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        rocblas_zgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _ASize, _numRhs, _BSize, &minus, _d_A, this->_ldda, this->_ldda*_BSize, _d_B, _lddb, _lddb*_numRhs, &zero, _d_Mult, this->_ldda, this->_ldda*_numRhs, this->_numMatrices);
      } else {
        rocblas_cgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _ASize, _numRhs, _BSize, &minus, _d_A, this->_ldda, this->_ldda*_BSize, _d_B, _lddb, _lddb*_numRhs, &zero, _d_Mult, this->_ldda, this->_ldda*_numRhs, this->_numMatrices);
      }
      hipMemcpy( _h_A, _d_Mult, this->_lda * this->_numRhs * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      free(_h_Mult);

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_A[i*this->_lda + j].real(), _h_A[i*this->_lda + j].imag());
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      free(_h_A);
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt){
      // PROBLEME DE SIGNE QUELQUE PART ICI
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Getting final transmission solution" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting final total solution" << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now
      hipFree(_d_A);
      // _d_A has G
      hipMalloc( (void**) &_d_A, this->_ldda*_ldb*_numMatrices*sizeof(Rocm_Scalar) );
      hipMalloc( (void**) &_d_Mult,  this->_ldda * _numRhs * _numMatrices * sizeof(Rocm_Scalar));
      _h_A = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), this->_lda*_numRhs * _numMatrices);
      rocblas_int info;
      Rocm_Scalar minus = Rocm_Scalar(-1.0, 0.0);
      Rocm_Scalar zero = Rocm_Scalar(0.0, 0.0);
      // d_mult is probably 0 I hope ...
      hipMemcpy( _d_A, _h_Mult, this->_lda * this->_ldb * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        rocblas_zgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _ASize, _numRhs, _BSize, &minus, _d_A, this->_ldda, this->_ldda*_BSize, _d_B, _lddb, _lddb*_numRhs, &zero, _d_Mult, this->_ldda, this->_ldda*_numRhs, this->_numMatrices);
      } else {
        rocblas_cgemm_strided_batched(_queue, rocblas_operation_none, rocblas_operation_none, _ASize, _numRhs, _BSize, &minus, _d_A, this->_ldda, this->_ldda*_BSize, _d_B, _lddb, _lddb*_numRhs, &zero, _d_Mult, this->_ldda, this->_ldda*_numRhs, this->_numMatrices);
      }
      hipMemcpy( _h_A, _d_Mult, this->_lda * this->_numRhs * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      free(_h_Mult);

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < _ASizes[i]; ++k) {
            PetscScalar value;
            MatSetValue(matrix, k, j, PetscScalar(_h_A[i*this->_lda*_numRhs + j*this->_lda + k].real(), _h_A[i*this->_lda*_numRhs + j*this->_lda + k].imag()) , INSERT_VALUES);
          }
        }
      }
      free(_h_A);

      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt){
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // WALLAH _numRHS c'est 1 !!!!!!! (sinon ... oulalalala)
      std::cout << "Getting first transmission solutiodsdn" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting first total solution" << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now

      std::cout << "_numRhs : " << _numRhs << std::endl;
      _h_u = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), this->_lda* _numRhs * _numMatrices);

      hipMemcpy( _h_u, _d_gin, this->_lda * _numRhs * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_u[i*this->_lda + j].real(), _h_u[i*this->_lda + j].imag());
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      free(_h_u);
      #endif
    }

    template< class T_Scalar >
    void RocSchurBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt){
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Getting first transmission solutiondd" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting first total solution" << std::endl;

      std::cout << "_numRhs : " << _numRhs << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now
      _h_u = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), this->_lda* _numRhs * _numMatrices);
      rocblas_int info;
      // d_mult is probably 0 I hope ...
      hipMemcpy( _h_u, _d_gin, this->_lda * _numRhs * _numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      for (size_t i = 0; i < this->_lda * _numRhs * _numMatrices; ++i) {
        std::cout << "_h_u[" << i << "] = " << _h_u[i] << std::endl;
      }
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < _ASizes[i]; ++k) {
            MatSetValue(matrix, k, j, PetscScalar(_h_u[i*this->_lda*_numRhs + j*this->_lda + k].real(), _h_u[i*this->_lda*_numRhs + j*this->_lda + k].imag()) , INSERT_VALUES);
          }
        }
      }
      free(_h_u);
      #endif
    }
    
    template class RocSchurBackend<std::complex<double>>;
    template class RocSchurBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm
