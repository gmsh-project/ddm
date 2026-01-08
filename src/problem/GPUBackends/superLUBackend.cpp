#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "superLUBackend.h"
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
    // I'll go from the principle that superLU uses GPUMRES and sparseMult
    template< class T_Scalar >
    superLUBackend<T_Scalar>::superLUBackend(int MPI_RANK)
    {
      #ifdef HAVE_SUPERLUDIST
      _MPI_RANK = MPI_RANK;
      _totalNDom = 0;
      PetscDevice _device;
      // If we use superLU, we assume we use CUDA
      PetscDeviceCreate(PETSC_DEVICE_CUDA, PETSC_DECIDE, &_device);
      PetscDeviceView(_device, NULL);
      int myDeviceID;
      PetscDeviceGetDeviceId(_device, &myDeviceID); // If there is only one device, use it
      std::cout << "Rank " << _MPI_RANK << " using device " << myDeviceID << std::endl;
      // TODO How do I select the cuda device to use in superLU? -> Petsc calls cudaSetDevice internally, so I don't need to do it here (I think)

      superLUStatus_t status;

      status = superLUCreate(&_superLUHandle);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to create handle with status: " + std::to_string(status));
      }

      cudaError_t cudaStatus = cudaStreamCreate(&_stream);
      if (cudaStatus != cudaSuccess) {
        throw gmshfem::common::Exception("CUDA failed to create stream with status: " + std::to_string(cudaStatus));
      }

      status = superLUSetStream(_superLUHandle, _stream);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to set stream with status: " + std::to_string(status));
      }

      status = superLUConfigCreate(&_solverConfig);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to create config with status: " + std::to_string(status));
      }

      status = superLUDataCreate(_superLUHandle, &_solverData);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to create solver data with status: " + std::to_string(status));
      }
      #endif // HAVE_SUPERLUDIST
    }

    template< class T_Scalar >
    superLUBackend<T_Scalar>::~superLUBackend()
    {
      // Free memory
      #ifdef HAVE_SUPERLUDIST
      
      #endif // HAVE_SUPERLUDIST
    }

    template< class T_Scalar >
    bool superLUBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else
      // No need to pad the matrix size since superLU allows for non-unifrorm matrix sizes
      _numMatrices = _mats.size();
      _ids = new unsigned[_numMatrices];
      _vectorSize = new unsigned[_numMatrices];
      _m = new int[_numMatrices];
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

        //std::cout << "Matrix " << matrix_num << " : " << id << ", m = " << matrix.size(0) << ", nnz = " << matrix_a.size() << std::endl;

        _m[matrix_num] = static_cast<int>(matrix.size(0));
        _nnz[matrix_num] = static_cast<int>(matrix_a.size());
        _nrhs[matrix_num] = 1; // superLU only supports one RHS at a time (TODO: support multiple RHS)
        _numRhs = 1; // superLU only supports one RHS at a time (TODO: support multiple RHS)

        csr_offsets_h[matrix_num] = new int[matrix_ai.size()];
        csr_columns_h[matrix_num] = new int[matrix_aj.size()];
        csr_values_h[matrix_num] = new Cuda_Scalar[matrix_a.size()];

        // I need to do casting :(
        for (size_t i = 0; i < matrix_ai.size(); i++) {
          csr_offsets_h[matrix_num][i] = static_cast<int>(matrix_ai[i]);
          //std::cout << "csr_offsets_h[" << matrix_num << "][" << i << "] = " << csr_offsets_h[matrix_num][i] << std::endl; // Looks good ?
        }

        for (size_t i = 0; i < matrix_aj.size(); i++) {
          csr_columns_h[matrix_num][i] = static_cast<int>(matrix_aj[i]);
          //std::cout << "csr_columns_h[" << matrix_num << "][" << i << "] = " << csr_columns_h[matrix_num][i] << std::endl; // Looks good ?
        }
        for (size_t i = 0; i < matrix_a.size(); i++) {
          csr_values_h[matrix_num][i].x = matrix_a[i].real();
          csr_values_h[matrix_num][i].y = matrix_a[i].imag();
        }

        cudaMalloc(&batch_csr_offsets_h[matrix_num], (_m[matrix_num] + 1) * sizeof(int));
        cudaMalloc(&batch_csr_columns_h[matrix_num], _nnz[matrix_num] * sizeof(int));
        cudaMalloc(&batch_csr_values_h[matrix_num], _nnz[matrix_num] * sizeof(Cuda_Scalar));

        cudaMemcpy(batch_csr_offsets_h[matrix_num], csr_offsets_h[matrix_num], (_m[matrix_num] + 1) * sizeof(int), cudaMemcpyHostToDevice);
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

      superLUStatus_t status;
      status = superLUMatrixCreateBatchCsr(&_A, _numMatrices, _m, _m, _nnz, batch_csr_offsets_d, NULL, batch_csr_columns_d, batch_csr_values_d, CUDA_R_32I, CUDA_C_64F, superLU_MTYPE_GENERAL, superLU_MVIEW_FULL, superLU_BASE_ZERO);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to create batch matrix A with status: " + std::to_string(status));
      }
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
    void superLUBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _m_total, (PetscScalar*)_batch_x_values_d, &outgoingGVolumeVec);
      _outgoingGVolumeVec = &outgoingGVolumeVec;
      size_t position = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _m[i], (PetscScalar*)_batch_x_values_d + position, &outgoingGVolumes[_ids[i]]);
        position += _m[i]; // I don't have to multiply by sizeof(Cuda_Scalar) because I cast the pointer to (PetscScalar*)
      }
      std::cout << "superLUBackend::createOutgoingGVolumes : outgoingGVolumeVec created with size " << _m_total << " and position " << position << std::endl;

      IS superInterfaceIndices;
      IS superShiftedIdentity;
      Vec localGout;
      std::vector<PetscInt> interfIndices;
      std::vector<PetscInt> shiftedIndices;
      VecCreateSeqCUDA(MPI_COMM_SELF, localGsize, &localGout);

      position = 0;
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
        position += _m[i];

      }

      ISCreateGeneral(MPI_COMM_SELF, interfIndices.size(), interfIndices.data(), PETSC_COPY_VALUES, &superInterfaceIndices);
      ISCreateGeneral(MPI_COMM_SELF, shiftedIndices.size(), shiftedIndices.data(), PETSC_COPY_VALUES, &superShiftedIdentity);

      VecScatterCreate(outgoingGVolumeVec, superInterfaceIndices, localGout, superShiftedIdentity, &fromVolumeToInterfaceScatter);

      ISDestroy(&superInterfaceIndices);
      ISDestroy(&superShiftedIdentity);

      #endif
    }
    
    template< class T_Scalar >
    void superLUBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else

      _numRhs = numRhs;
      
      _batch_x_pointers_h = new Cuda_Scalar*[_numMatrices];
      _batch_x_pointers_d = NULL;

      // _batch_sol_pointers_h = new Cuda_Scalar*[_numMatrices];
      // _batch_sol_pointers_d = NULL;

      cudaMalloc(&_batch_x_pointers_d, _numMatrices * sizeof(Cuda_Scalar*));
      //cudaMalloc(&_batch_sol_pointers_d, _numMatrices * sizeof(Cuda_Scalar*));

      // Do a single malloc for the batch_x_values and then fill batch_x_values_h with the correct pointers
      cudaMalloc(&_batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar));
      //cudaMalloc(&_batch_sol_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar));
      std::cout << "m_total = " << _m_total << ", numRhs = " << _numRhs << std::endl;
      _batch_x_values_h = (Cuda_Scalar*) calloc(sizeof(Cuda_Scalar), (size_t)_m_total * (size_t)_numRhs);
      
      size_t position = 0; // Pointer position
      size_t index = 0; // Index position

      for (size_t i = 0; i < _numMatrices; ++i) {
        _batch_x_pointers_h[i] = (Cuda_Scalar*) _batch_x_values_d + position;
        //_batch_b_pointers_h[i] = (Cuda_Scalar*) _batch_b_values_d + position;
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
              _batch_x_values_h[index + k] = make_cuDoubleComplex(value.real(), value.imag());
              //std::cout << "superLUBackend::uploadLocalSystemRHS : _batch_x_values_h[" << position + k << "] = " << _batch_x_values_h[position + k].x << " + " << _batch_x_values_h[position + k].y << "i" << std::endl;
            }
          }
        }
        index += m;
        position += _m[i] * _nrhs[i];
      }

      cudaMemcpy(_batch_x_pointers_d, _batch_x_pointers_h, _numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);
      //cudaMemcpy(_batch_sol_pointers_d, _batch_sol_pointers_h, _numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);
      //cudaMemcpy(_batch_b_pointers_d, _batch_b_pointers_h, _numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);

      cudaMemcpy(_batch_x_values_d, _batch_x_values_h, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyHostToDevice);
      //cudaMemcpy(_batch_sol_values_d, _batch_sol_values_h, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyHostToDevice);

      superLUStatus_t status;

      status = superLUMatrixCreateBatchDn(&_X, _numMatrices, _m, _nrhs, _m, _batch_x_pointers_d, CUDA_R_32I, CUDA_C_64F, superLU_LAYOUT_COL_MAJOR);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to create batch matrix X with status: " + std::to_string(status));
      }
      // status = superLUMatrixCreateBatchDn(&_SOL, _numMatrices, _m, _nrhs, _m, _batch_sol_pointers_d, CUDA_R_32I, CUDA_C_64F, superLU_LAYOUT_COL_MAJOR);
      // if (status != superLU_STATUS_SUCCESS) {
      //   throw gmshfem::common::Exception("superLU failed to create batch matrix SOL with status: " + std::to_string(status));
      // }
      //superLUMatrixCreateBatchDn(&_B, _numMatrices, _n, _nrhs, _n, _batch_b_pointers_d, CUDA_R_32I, CUDA_C_64F, superLU_LAYOUT_COL_MAJOR);

      #endif
    }

    template< class T_Scalar >
    void superLUBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else
      throw gmshfem::common::Exception("superLU uses sparse mult and gpumres so this function is not used");
      #endif
    }

    template< class T_Scalar >
    void superLUBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else

      // Mult RHS -> TODO

      #endif
    }
    
    template< class T_Scalar >
    void superLUBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else

      cudaMemcpy(_batch_x_values_h, _batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyDeviceToHost);
      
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
        position += _m[i] * _nrhs[i];
      } 
 
      #endif
    }

    template< class T_Scalar >
    void superLUBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else

      cudaMemcpy(_batch_x_values_h, _batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyDeviceToHost);

      size_t position = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < m; ++k) {
            PetscScalar value;
            MatSetValue(matrix, k, j, PetscScalar(_batch_x_values_h[position + k].x, _batch_x_values_h[position + k].y) , INSERT_VALUES);
            //std::cout << "superLUBackend::getSolution : _batch_x_values_h[" << position + k << "] = " << _batch_x_values_h[position + k].x << " + " << _batch_x_values_h[position + k].y << "i" << std::endl;
          }
          position += _m[i]; // Move to the next column
        }
        //std::cout << "superLUBackend::getSolution : Finished matrix " << _ids[i] << " with position = " << position << std::endl;
      }

      #endif
    }

    template< class T_Scalar >
    void superLUBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else

      _batch_b_pointers_h = new Cuda_Scalar*[_numMatrices];
      _batch_b_pointers_d = NULL;

      _m_total = 0;
      _n_total = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto id = _ids[i];
        auto matrix = rhsMatricesSparsified[id];
        PetscInt m, n;
        MatGetSize(matrix, &m, &n);
        _m_total += m;
        _n_total += n;
        _n[i] = n; // Store the number of columns for each matrix
      }

      std::cout << "NUMRHS = " << _numRhs << std::endl;
      std::cout << "m_total = " << _m_total << ", n_total = " << _n_total << std::endl;

      cudaMalloc(&_batch_b_values_d, (size_t)_n_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar));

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
        //std::cout << "Matrix " << i << " : " << _ids[i] << ", m = " << m << ", n = " << n << std::endl;
        for (int j = 0; j < m; ++j) {
          for (int k = 0; k < n; ++k) {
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

      //MatView(_sparseFullMatrix, PETSC_VIEWER_STDOUT_WORLD);

      std::cout << "curr_m = " << curr_m << ", curr_n = " << curr_n << std::endl;
      std::cout << "m_total = " << _m_total << ", n_total = " << _n_total << std::endl;
      std::cout << "Required sparse memory : " << sparseCount * (sizeof(Cuda_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;
     
      #endif
    }

    template< class T_Scalar >
    void superLUBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else
      //VecView(Gread, PETSC_VIEWER_STDOUT_WORLD);
      MatMult(_sparseFullMatrix, Gread, *_outgoingGVolumeVec);
      //PetscInt localGSize;
      //VecGetLocalSize(*_outgoingGVolumeVec, &localGSize);
      //std::cout << "Size : " << localGSize << std::endl;
      //std::cout << "superLUBackend::updateFactRHS : MatMult done" << std::endl;
      //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);
      #endif
    }

    template< class T_Scalar >
    void superLUBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else

      superLUStatus_t status = superLUExecute(_superLUHandle, superLU_PHASE_ANALYSIS, _solverConfig, _solverData, _A, _X, _X);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to execute analysis phase with status: " + std::to_string(status));
      }
      std::cout << "superLUBackend::factAndSolve : Analysis phase executed" << std::endl;
      status = superLUExecute(_superLUHandle, superLU_PHASE_FACTORIZATION, _solverConfig, _solverData, _A, _X, _X);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to execute analysis phase with status: " + std::to_string(status));
      }
      std::cout << "superLUBackend::factAndSolve : Factorization phase executed" << std::endl;
      status = superLUExecute(_superLUHandle, superLU_PHASE_SOLVE, _solverConfig, _solverData, _A, _X, _X);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to execute analysis phase with status: " + std::to_string(status));
      }
      std::cout << "superLUBackend::factAndSolve : Solve phase executed" << std::endl;

      #endif
    }

    template< class T_Scalar >
    void superLUBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else

      //std::cout << "superLUBackend::solve : Solve phase started" << std::endl;
      //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);

      superLUStatus_t status;

      status = superLUExecute(_superLUHandle, superLU_PHASE_SOLVE, _solverConfig, _solverData, _A, _X, _X);
      if (status != superLU_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("superLU failed to execute solve phase with status: " + std::to_string(status));
      }

      VecScale(*_outgoingGVolumeVec, PetscScalar(-1.0, 0.0)); // Scale the solution by the number of matrices

      //std::cout << "superLUBackend::solve : Solve phase executed" << std::endl;
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void superLUBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_SUPERLUDIST
      throw gmshfem::common::Exception("superLU is not available");
      #else
      PetscScalar *petscArray;
      std::cout << "Local G size = " << localGSize << std::endl;
      VecCUDAGetArray(Gread, &petscArray);
      cudaMemcpy(_batch_b_values_d, petscArray, (size_t)2 * (size_t)localGSize * (size_t)sizeof(double), cudaMemcpyDeviceToDevice);
      VecCUDARestoreArray(Gread, &petscArray);
      VecDestroy(&Gread);
      std::cout << "superLUBackend::allocateGread : Allocating Gread with size " << localGSize << std::endl;
      VecCreateMPICUDAWithArray(PETSC_COMM_WORLD, 1, localGSize, PETSC_DECIDE, (PetscScalar*)_batch_b_values_d, &Gread);
      #endif
    }
    
    template class superLUBackend<std::complex<double>>;
    template class superLUBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm
