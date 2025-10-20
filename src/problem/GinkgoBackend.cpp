#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "GinkgoBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <petsc.h>

// Used for memcopies since Ginkgo is overly complex about it 
#ifdef HAVE_GINKGO
#ifdef USE_CUDA
#include <cuda_runtime.h>
#elif defined(USE_HIP)
#include <hip/hip_runtime.h>
#endif
#endif

namespace gmshddm 
{
  namespace problem 
  {
    // I'll go from the principle that superLU uses GPUMRES and sparseMult
    template< class T_Scalar >
    GinkgoBackend<T_Scalar>::GinkgoBackend(int MPI_RANK)
    {
      #ifdef HAVE_GINKGO
      _MPI_RANK = MPI_RANK;
      _totalNDom = 0;
      PetscDevice _device;

#ifdef USE_CUDA
      PetscDeviceCreate(PETSC_DEVICE_CUDA, PETSC_DECIDE, &_device);
#elif USE_HIP
      PetscDeviceCreate(PETSC_DEVICE_HIP, PETSC_DECIDE, &_device);
#endif
      PetscDeviceView(_device, NULL);

      int myDeviceID;
      PetscDeviceGetDeviceId(_device, &myDeviceID); // If there is only one device, use it
      std::cout << "Rank " << _MPI_RANK << " using device " << myDeviceID << std::endl;
      
      _executorCPU = gko::OmpExecutor::create();

#ifdef USE_CUDA
      _executorGPU = gko::CudaExecutor::create(myDeviceID, gko::OmpExecutor::create());
#elif USE_HIP
      _executorGPU = gko::HipExecutor::create(myDeviceID, gko::OmpExecutor::create());
#else
      throw gmshfem::common::Exception("Neither CUDA nor HIP detected ! Not possible with Ginkgo");
#endif
      
      #endif // HAVE_GINKGO
    }

    template< class T_Scalar >
    GinkgoBackend<T_Scalar>::~GinkgoBackend()
    {
      // Free memory
      #ifdef HAVE_GINKGO
      
      #endif // HAVE_GINKGO
    }

    template< class T_Scalar >
    bool GinkgoBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else
      // No need to pad the matrix since Ginkgo can't batch solve (I'll need to loop over the matrices)
      _numMatrices = _mats.size();
      _ids = new unsigned[_numMatrices];
      _vectorSize = new unsigned[_numMatrices];
      _m = new int[_numMatrices];
      _n = new int[_numMatrices];
      _nnz = new int[_numMatrices];
      _nrhs = new int[_numMatrices];

      _ginkgoMatrices.resize(_numMatrices);
      _ginkgoRHS.resize(_numMatrices);
      _ginkgoSolutions.resize(_numMatrices);

      size_t position = 0;
      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }
      
      for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
        auto id = _ids[matrix_num];
        auto matrix = _mats[id];
        auto matrix_ai = matrix.ai();
        auto matrix_aj = matrix.aj();
        auto matrix_a = matrix.a();

        //std::cout << "Matrix " << matrix_num << " : " << id << ", m = " << matrix.size(0) << ", nnz = " << matrix_a.size() << std::endl;

        _m[matrix_num] = static_cast<int>(matrix.size(0));
        _nnz[matrix_num] = static_cast<int>(matrix_a.size());
        _nrhs[matrix_num] = 1; // Ginkgo only supports one RHS at a time (TODO: support multiple RHS)
        _numRhs = 1; // Ginkgo only supports one RHS at a time (TODO: support multiple RHS)

        _ginkgoMatrices[matrix_num] = gko::matrix::Csr<T_Scalar, size_t>::create(_executorGPU, gko::dim<2>(matrix.size(0), matrix.size(1)), gko::array(_executorGPU, matrix_a.size(), matrix_ai.data()), gko::array(_executorGPU, matrix_aj.size(), matrix_aj.data()), gko::array(_executorGPU, matrix_ai.size(), matrix_ai.data()));
      
      }
      return true;

      #endif
      return false;
    }

    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else
#ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _m_total, (PetscScalar*)_batch_x_values_d, &outgoingGVolumeVec);
#elif defined(USE_HIP)
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _m_total, (PetscScalar*)_batch_x_values_d, &outgoingGVolumeVec);
#else
      // Should not be possible and will break itself in like 15 instructions
      throw gmshfem::common::Exception("Neither CUDA nor HIP detected but I'm in GinkgoBackend for some reason ???");
#endif
      _outgoingGVolumeVec = &outgoingGVolumeVec;
      size_t position = 0;
      for (size_t i = 0; i < _numMatrices; i++){
#ifdef USE_CUDA
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _m[i], (PetscScalar*)_batch_x_values_d + position, &outgoingGVolumes[_ids[i]]);
#elif defined(USE_HIP)
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _m[i], (PetscScalar*)_batch_x_values_d + position, &outgoingGVolumes[_ids[i]]);
#else
        // Should be even less possible
        throw gmshfem::common::Exception("Neither CUDA nor HIP detected but I'm in GinkgoBackend for some reason ???");
#endif
        position += _m[i]; // I don't have to multiply by sizeof(Cuda_Scalar) because I cast the pointer to (PetscScalar*)
      }
      std::cout << "GinkgoBackend::createOutgoingGVolumes : outgoingGVolumeVec created with size " << _m_total << " and position " << position << std::endl;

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
      throw gmshfem::common::Exception("Neither CUDA nor HIP detected but I'm in GinkgoBackend for some reason ???");
#endif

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
    void GinkgoBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else

      _numRhs = numRhs;
      
      _batch_x_pointers_h = new T_Scalar*[_numMatrices];
      // _batch_x_pointers_d = _executorGPU.alloc<T_Scalar>(_numMatrices);

      std::cout << "m_total = " << _m_total << ", numRhs = " << _numRhs << std::endl;
      _batch_x_values_h = (T_Scalar*) calloc(sizeof(T_Scalar), (size_t)_m_total * (size_t)_numRhs);
      _batch_x_values_d = _executorGPU.alloc<T_Scalar>((size_t)_m_total * (size_t)_numRhs);
      
      size_t position = 0; // Pointer position
      size_t index = 0; // Index position

      for (size_t i = 0; i < _numMatrices; ++i) {
        // Probably useless
        _batch_x_pointers_h[i] = (T_Scalar*) _batch_x_values_d + position;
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
            _batch_x_values_h[index + k] = T_Scalar(value.real(), value.imag());
          }
        }
        index += m;
        position += _m[i] * _nrhs[i];
      }

#ifdef USE_CUDA
      cudaMemcpy(_batch_x_values_d, _batch_x_values_h, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(T_Scalar), cudaMemcpyHostToDevice);
#elif defined(USE_HIP)
      hipMemcpy(_batch_x_values_d, _batch_x_values_h, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(T_Scalar), hipMemcpyHostToDevice);
#else
      // Should be even less possible
      throw gmshfem::common::Exception("Neither CUDA nor HIP detected but I'm in GinkgoBackend for some reason ???");
#endif

      for (size_t i = 0; i < _numMatrices; ++i) {
        _ginkgoRHS[i] = gko::matrix::Dense<T_Scalar>::create(_executorGPU, gko::dim<2>(_m[i], _nrhs[i]), gko::make_array_view(_executorGPU, _m[i] * _nrhs[i], _batch_x_pointers_h[i]));
      }

      #endif
    }

    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else
      throw gmshfem::common::Exception("Ginkgo uses sparse mult and gpumres so this function is not used");
      #endif
    }

    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else

      // Mult RHS -> TODO

      #endif
    }
    
    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else
#ifdef USE_CUDA
      cudaMemcpy(_batch_x_values_h, _batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyDeviceToHost);
#elif defined(USE_HIP)
      hipMemcpy(_batch_x_values_h, _batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), hipMemcpyDeviceToHost);
#else
      // Should be even less possible
      throw gmshfem::common::Exception("Neither CUDA nor HIP detected but I'm in GinkgoBackend for some reason ???");
#endif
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
    void GinkgoBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else

#ifdef USE_CUDA
      cudaMemcpy(_batch_x_values_h, _batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), cudaMemcpyDeviceToHost);
#elif defined(USE_HIP)
      hipMemcpy(_batch_x_values_h, _batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * (size_t)sizeof(Cuda_Scalar), hipMemcpyDeviceToHost);
#else
      // Should be even less possible
      throw gmshfem::common::Exception("Neither CUDA nor HIP detected but I'm in GinkgoBackend for some reason ???");
#endif
      size_t position = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < m; ++k) {
            PetscScalar value;
            MatSetValue(matrix, k, j, PetscScalar(_batch_x_values_h[position + k].x, _batch_x_values_h[position + k].y) , INSERT_VALUES);
            //std::cout << "GinkgoBackend::getSolution : _batch_x_values_h[" << position + k << "] = " << _batch_x_values_h[position + k].x << " + " << _batch_x_values_h[position + k].y << "i" << std::endl;
          }
          position += _m[i]; // Move to the next column
        }
        //std::cout << "GinkgoBackend::getSolution : Finished matrix " << _ids[i] << " with position = " << position << std::endl;
      }

      #endif
    }

    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else

      _batch_b_pointers_h = new T_Scalar*[_numMatrices];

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

      _batch_b_values_d = _executorGPU.alloc<T_Scalar>((size_t)_n_total * (size_t)_numRhs);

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
    void GinkgoBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else
      //VecView(Gread, PETSC_VIEWER_STDOUT_WORLD);
      MatMult(_sparseFullMatrix, Gread, *_outgoingGVolumeVec);
      //PetscInt localGSize;
      //VecGetLocalSize(*_outgoingGVolumeVec, &localGSize);
      //std::cout << "Size : " << localGSize << std::endl;
      //std::cout << "GinkgoBackend::updateFactRHS : MatMult done" << std::endl;
      //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);
      #endif
    }

    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _ginkgoMatrices[i];
        auto rhs = _ginkgoRHS[i];

        char solver = gko::experimental::solver::Direct< T_Scalar, size_t >::build()
                       .with_factorization( gko::experimental::factorization::Lu< double, int >::build() )
                       .on( _executorGPU );
      }

      #endif
    }

    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else

      //std::cout << "GinkgoBackend::solve : Solve phase started" << std::endl;
      //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);

      

      VecScale(*_outgoingGVolumeVec, PetscScalar(-1.0, 0.0)); // Scale the solution by the number of matrices

      //std::cout << "GinkgoBackend::solve : Solve phase executed" << std::endl;
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void GinkgoBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_GINKGO
      throw gmshfem::common::Exception("Ginkgo is not available");
      #else
      PetscScalar *petscArray;
      std::cout << "Local G size = " << localGSize << std::endl;
      VecCUDAGetArray(Gread, &petscArray);
      cudaMemcpy(_batch_b_values_d, petscArray, (size_t)2 * (size_t)localGSize * (size_t)sizeof(double), cudaMemcpyDeviceToDevice);
      VecCUDARestoreArray(Gread, &petscArray);
      VecDestroy(&Gread);
      std::cout << "GinkgoBackend::allocateGread : Allocating Gread with size " << localGSize << std::endl;
      VecCreateMPICUDAWithArray(PETSC_COMM_WORLD, 1, localGSize, PETSC_DECIDE, (PetscScalar*)_batch_b_values_d, &Gread);
      #endif
    }
    
    template class GinkgoBackend<std::complex<double>>;
    template class GinkgoBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm
