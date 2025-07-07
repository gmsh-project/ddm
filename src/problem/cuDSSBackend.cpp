#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "cuDSSBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <petsc.h>

namespace gmshddm 
{
  namespace problem 
  {
    // I'll go from the principle that cuDSS uses GPUMRES and sparseMult
    template< class T_Scalar >
    cuDSSBackend<T_Scalar>::cuDSSBackend(int MPI_RANK)
    {
      #ifdef HAVE_CUDSS
      _MPI_RANK = MPI_RANK;
      _totalNDom = 0;
      PetscDevice _device;
      // If we use cuDSS, we assume we use CUDA
      PetscDeviceCreate(PETSC_DEVICE_CUDA, PETSC_DECIDE, &_device);
      PetscDeviceView(_device, NULL);
      int myDeviceID;
      PetscDeviceGetDeviceId(_device, &myDeviceID); // If there is only one device, use it
      std::cout << "Rank " << _MPI_RANK << " using device " << myDeviceID << std::endl;
      // TODO How do I select the cuda device to use in cuDSS? -> Petsc calls cudaSetDevice internally, so I don't need to do it here (I think)

      cudssCreate(&_cudssHandle);
      cudaStreamCreate(&_stream);
      cudssSetStream(_cudssHandle, _stream);
      cudssConfigCreate(&_solverConfig);
      cudssDataCreate(_cudssHandle, &_solverData);
      #endif // HAVE_CUDSS
    }

    template< class T_Scalar >
    cuDSSBackend<T_Scalar>::~cuDSSBackend()
    {
      // Free memory
      #ifdef HAVE_CUDSS
      
      #endif // HAVE_CUDSS
    }

    template< class T_Scalar >
    bool cuDSSBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      // No need to pad the matrix size since cuDSS allows for non-unifrorm matrix sizes
      _numMatrices = _mats.size();
      _ids = new unsigned[_numMatrices];
      _vectorSize = new unsigned[_numMatrices];
      _n = new int[_numMatrices];
      _nnz = new int[_numMatrices];
      _nrhs = new int[_numMatrices];

      size_t position = 0;
      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      // This are the data arrays themselves
      int** csr_offsets_h = new int*[_numMatrices];
      int** csr_columns_h = new int*[_numMatrices];
      Cuda_Scalar** csr_values_h = new Cuda_Scalar*[_numMatrices];

      // This is arrays of device pointers on the host
      int** batch_csr_offsets_h = new int*[_numMatrices];
      int** batch_csr_columns_h = new int*[_numMatrices];
      Cuda_Scalar** batch_csr_values_h = new Cuda_Scalar*[_numMatrices];
      
      void **batch_csr_offsets_d = NULL;
      void **batch_csr_columns_d = NULL;
      void **batch_csr_values_d = NULL;
      
      for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
        auto id = _ids[matrix_num];
        auto matrix = _mats[id];
        auto matrix_ai = matrix.ai();
        auto matrix_aj = matrix.aj();
        auto matrix_a = matrix.a();

        _n[matrix_num] = static_cast<int>(matrix.size(0));
        _totalN += _n[matrix_num];
        _nnz[matrix_num] = static_cast<int>(matrix_a.size());

        csr_offsets_h[matrix_num] = new int[matrix_ai.size()];
        csr_columns_h[matrix_num] = new int[matrix_aj.size()];
        csr_values_h[matrix_num] = new Cuda_Scalar[matrix_a.size()];

        // I need to do casting :(
        for (size_t i = 0; i < matrix_ai.size(); i++) {
          csr_offsets_h[matrix_num][i] = static_cast<int>(matrix_ai[i]);
        }

        for (size_t i = 0; i < matrix_aj.size(); i++) {
          csr_columns_h[matrix_num][i] = static_cast<int>(matrix_aj[i]);
        }
        for (size_t i = 0; i < matrix_a.size(); i++) {
          csr_values_h[matrix_num][i].x = matrix_a[i].real();
          csr_values_h[matrix_num][i].y = matrix_a[i].imag();
        }

        cudaMalloc(&batch_csr_offsets_h[matrix_num], (_n[matrix_num] + 1) * sizeof(int));
        cudaMalloc(&batch_csr_columns_h[matrix_num], _nnz[matrix_num] * sizeof(int));
        cudaMalloc(&batch_csr_values_h[matrix_num], _nnz[matrix_num] * sizeof(Cuda_Scalar));

        cudaMemcpy(batch_csr_offsets_h[matrix_num], csr_offsets_h[matrix_num], (_n[matrix_num] + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(batch_csr_columns_h[matrix_num], csr_columns_h[matrix_num], _nnz[matrix_num] * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(batch_csr_values_h[matrix_num], csr_values_h[matrix_num], _nnz[matrix_num] * sizeof(Cuda_Scalar), cudaMemcpyHostToDevice);
      }

        /* Allocate device memory for batch pointers of A, x and b */
      cudaMalloc(&batch_csr_offsets_d, _numMatrices * sizeof(int*));
      cudaMalloc(&batch_csr_columns_d, _numMatrices * sizeof(int*));
      cudaMalloc(&batch_csr_values_d, _numMatrices * sizeof(Cuda_Scalar*));

      /* Copy host batch pointers to device */
      cudaMemcpy(batch_csr_offsets_d, batch_csr_offsets_h, _numMatrices * sizeof(int*), cudaMemcpyHostToDevice);
      cudaMemcpy(batch_csr_columns_d, batch_csr_columns_h, _numMatrices * sizeof(int*), cudaMemcpyHostToDevice);
      cudaMemcpy(batch_csr_values_d, batch_csr_values_h, _numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);

      cudssMatrixCreateBatchCsr(&_A, _numMatrices, _n, _n, _nnz, batch_csr_offsets_d, NULL, batch_csr_columns_d, batch_csr_values_d, CUDA_R_32I, CUDA_C_64F, CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO);

      // Can delete all the host arrays for the csr matrices
      for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++) {
        delete[] csr_offsets_h[matrix_num];
        delete[] csr_columns_h[matrix_num];
        delete[] csr_values_h[matrix_num];
      }
      delete[] csr_offsets_h;
      delete[] csr_columns_h;
      delete[] csr_values_h;
      
      return true;

      #endif
      return false;
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _totalN, (PetscScalar*)_batch_x_pointers_h[0], &outgoingGVolumeVec);
      _outgoingGVolumeVec = &outgoingGVolumeVec;
      for (size_t i = 0; i < _numMatrices; i++){
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _n[i], (PetscScalar*)_batch_x_pointers_h[i], &outgoingGVolumes[_ids[i]]);
      }

      IS superInterfaceIndices;
      IS superShiftedIdentity;
      Vec localGout;
      std::vector<PetscInt> interfIndices;
      std::vector<PetscInt> shiftedIndices;
      VecCreateSeqCUDA(MPI_COMM_SELF, localGsize, &localGout);

      size_t position = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++)
          interfIndices.push_back(indices[j] + position);
        ISRestoreIndices(currentInterface, &indices);

        IS currentShift = _shiftedIdentity[_ids[i]];
        ISGetIndices(currentShift, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++)
          shiftedIndices.push_back(indices[j]);
        ISRestoreIndices(currentShift, &indices);

        ISDestroy(&currentInterface);
        ISDestroy(&currentShift);
        position += _n[i];

      }

      ISCreateGeneral(MPI_COMM_SELF, interfIndices.size(), interfIndices.data(), PETSC_COPY_VALUES, &superInterfaceIndices);
      ISCreateGeneral(MPI_COMM_SELF, shiftedIndices.size(), shiftedIndices.data(), PETSC_COPY_VALUES, &superShiftedIdentity);

      VecScatterCreate(outgoingGVolumeVec, superInterfaceIndices, localGout, superShiftedIdentity, &fromVolumeToInterfaceScatter);

      ISDestroy(&superInterfaceIndices);
      ISDestroy(&superShiftedIdentity);

      #endif
    }
    
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else

      _numRhs = numRhs;
      
      _batch_x_pointers_h = new Cuda_Scalar*[_numMatrices];
      _batch_x_pointers_d = NULL;

      // Do a single malloc for the batch_x_values and then fill batch_x_values_h with the correct pointers
      cudaMalloc(&_batch_x_values_d, (size_t)_totalN * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar));

      _batch_x_values_h = (Cuda_Scalar*) calloc(sizeof(Cuda_Scalar), (size_t)_totalN * (size_t)_numRhs);
      _batch_b_values_h = (Cuda_Scalar*) calloc(sizeof(Cuda_Scalar), (size_t)_totalN * (size_t)_numRhs);
      size_t position = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        _batch_x_pointers_h[i] = (Cuda_Scalar*) _batch_x_values_d + position;
        _batch_b_pointers_h[i] = (Cuda_Scalar*) _batch_b_values_d + position;
        auto matrix = _rhs[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        // M is ldb, N is nrhs
        MatGetSize(matrix, &m, &n);
        // only 1 RHS so I can ignore j
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < m; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _batch_b_values_h[position + k].x = value.real();
              _batch_b_values_h[position + k].y = value.imag();
            }
          }
        }
        position += _n[i] * _nrhs[i] * sizeof(Cuda_Scalar);
      }

      cudaMemcpy(_batch_x_pointers_d, _batch_x_pointers_h, _numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);
      cudaMemcpy(_batch_b_pointers_d, _batch_b_pointers_h, _numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);

      cudaMemcpy(_batch_b_values_d, _batch_b_values_h, (size_t)_totalN * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyHostToDevice);

      cudssMatrixCreateBatchDn(&_X, _numMatrices, _n, _nrhs, _n, _batch_x_pointers_d, CUDA_R_32I, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR);
      cudssMatrixCreateBatchDn(&_B, _numMatrices, _n, _nrhs, _n, _batch_b_pointers_d, CUDA_R_32I, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR);

      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      throw gmshfem::common::Exception("cuDSS uses sparse mult and gpumres so this function is not used");
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else

      // Mult RHS -> TODO

      #endif
    }
    
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else

      cudaMemcpy(_batch_x_values_h, _batch_x_pointers_d[0], (size_t)_totalN * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyDeviceToHost);
      size_t position = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto id = _ids[i];
        auto vector = _whereToPutIt[id];
        PetscInt n;
        PetscScalar *array;
        VecGetSize(vector, &n);
        VecGetArray(vector, &array);
        for (PetscInt j = 0; j < n; ++j) {
          array[j] = PetscScalar(_batch_x_values_h[position + j].x, _batch_x_values_h[position + j].y);
        }
        VecRestoreArray(_whereToPutIt[id], &array);
        position += _n[i] * _nrhs[i];
      }
 
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
    
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else

      _batch_b_pointers_h = new Cuda_Scalar*[_numMatrices];
      _batch_b_pointers_d = NULL;
      cudaMalloc(&_batch_b_values_d, (size_t)_totalN * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar)); // There is padding here !!!
      /*
      B : ...............(M).........(N) -> Used up to M for the multiplicaiton and up to N for the LU solve
      This is done because cuDSS doesn't to the solving in place whereas MAGMA does it in place.
      This allows me to only allocate 2 vectors in total instead of 3
      kinda cursed sry
      Issue with scatter ... I might need to create 3 vectors ...
      I think the issue is that with MAGMA, X is reused for the solve and is changed at each iteration with the scatter from B 
      So I can either : switch B and X at each iteration to avoid a copy OR make a thrid vector that stores the last iteration of the solve ...
      Bruh
      */

      _m_total = 0;
      _n_total = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto id = _ids[i];
        auto matrix = rhsMatricesSparsified[id];
        PetscInt m, n;
        MatGetSize(matrix, &m, &n);
        _m_total += m;
        _n_total += n;
      }

      size_t curr_m = 0;
      size_t curr_n = 0;

      MatCreate(PETSC_COMM_SELF, &_sparseFullMatrix);
      MatSetType(_sparseFullMatrix, MATSEQAIJCUSPARSE);
      MatSetSizes(_sparseFullMatrix, _m_total, _n_total, PETSC_DECIDE, PETSC_DECIDE);
      size_t sparseCount = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        PetscInt m, n;
        auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
        MatGetSize(matrix, &m, &n);
        for (size_t j = 0; j < m; ++j) {
          for (size_t k = 0; k < n; ++k) {
            PetscScalar value;
            MatGetValue(matrix, j, k, &value);
            if (!(value.real() == 0.0 && value.imag() == 0.0)) {
              sparseCount++;
              MatSetValue(_sparseFullMatrix, curr_m + j, curr_n + k, value, INSERT_VALUES); // Awful
            }
          }
        }
        curr_n += n;
        curr_m += m;
      }
      
      MatAssemblyBegin(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);
      MatAssemblyEnd(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);
      std::cout << "curr_m = " << curr_m << ", curr_n = " << curr_n << std::endl;
      std::cout << "m_total = " << _m_total << ", n_total = " << _n_total << std::endl;
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _m_total, (PetscScalar*)_batch_b_values_d, &_multRHS);
      std::cout << "Required sparse memory : " << sparseCount * (sizeof(Cuda_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;
     
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      VecScatterBegin(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
      VecScatterEnd(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
      MatMult(_sparseFullMatrix, _multRHS, *_outgoingGVolumeVec);
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      cudssExecute(_cudssHandle, CUDSS_PHASE_ANALYSIS, _solverConfig, _solverData, _A, _X, _B);
      cudssExecute(_cudssHandle, CUDSS_PHASE_FACTORIZATION, _solverConfig, _solverData, _A, _X, _B);
      cudssExecute(_cudssHandle, CUDSS_PHASE_SOLVE, _solverConfig, _solverData, _A, _X, _B);
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      cudssExecute(_cudssHandle, CUDSS_PHASE_SOLVE, _solverConfig, _solverData, _A, _X, _B);
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      PetscScalar *petscArray;
      VecCUDAGetArray(Gread, &petscArray);
      std::vector< PetscInt > inputIndices;
      PetscInt rstart, rend;
      VecGetOwnershipRange(Gread, &rstart, &rend);
      PetscInt localSize = rend - rstart;
      IS outIS;
      ISCreateStride(MPI_COMM_WORLD, localSize, rstart, 1, &outIS);

      size_t position = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        for (size_t j = 0; j < _localGsSize[_ids[i]]; ++j) {
          inputIndices.push_back(position + j);
        }
        position += _localGsSize[_ids[i]];
      }

      IS indexIS;
      ISCreateGeneral(MPI_COMM_WORLD, inputIndices.size(), inputIndices.data(), PETSC_COPY_VALUES, &indexIS);
      VecScatterCreate(Gread, outIS, _multRHS, indexIS, &_fromPetscToPadded);
      VecScatterCreate(_multRHS, indexIS, Gread, outIS, &_fromPaddedToPetsc);

      #endif
    }
    
    template class cuDSSBackend<std::complex<double>>;
    template class cuDSSBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm

// General TODO : -> Try to not use copys when possible (use pointers) -> can't since I have to do some filling ?
// Sparse for the SPMV/SPMM ? -> Need to find libs that can handle it OR do it myself (omg)
// -> Need to find a way to handle the case where the memory is not enough for the batched magma routine (do multiple batch ?)