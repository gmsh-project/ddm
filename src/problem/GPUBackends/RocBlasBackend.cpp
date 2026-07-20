#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "RocBlasBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <petsc.h>
#include <chrono>

// If HIP is not detected, this cannot be used

namespace gmshddm 
{
  namespace problem 
  {
    template< class T_Scalar >
    RocBlasBackend<T_Scalar>::RocBlasBackend(bool GPUMRES, bool sparseMult, int MPI_RANK)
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
    RocBlasBackend<T_Scalar>::~RocBlasBackend()
    {
      // Free memory
      #ifdef HAVE_ROCM
      if (!useGPUMRES)
        this->freeMagmaCPUArrays();
      hipFree( _d_A );
      hipFree( _d_B );
      hipFree( _d_Mult );
      free( _ipiv );
      hipFree( _d_ipiv );
      hipFree( _d_info_array );
      hipFree( _dA_array );
      hipFree( _dB_array );
      free( _hB_array );
      hipFree( _dX_array );
      hipFree( _d_ipiv_array );
      hipFree( _d_Mult_array );
      rocblas_destroy_handle(_queue);
      delete _ids;
      delete _vectorSize;
      #endif // HAVE_ROCM
    }

    template< class T_Scalar >
    bool RocBlasBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      // Since magma need batched methods to have BOTH matrices of the same size AND number of RHS, we need to do some filling (they also need to be square . . .)
      _paddedMatrixSize = 0; // WITH MPI IT MIGHT NOT BE THE SAME FOR EVERYONE (DON'T KNOW IF IT'S A PROBLEM)
      this->_numMatrices = _mats.size();
      _ids = new unsigned[this->_numMatrices];
      _vectorSize = new unsigned[this->_numMatrices];
      // Get the max square matrix size
      // TODO -> arreter avec le système des _ids et juste faire le même ordre que dans petsc -> Mes doms dans l'ordre croissant
      size_t position = 0;

      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      // size_t _ASize = 0;

      // for (size_t i = 0; i < this->_numMatrices; i++){
      //   std::cout << indices[i] << " ";
      //   if (indices[i] > _ASize) {
      //     _ASize = indices[i];
      //   }
      // }

      // std::cout << " - A size :  " << _ASize << std::endl;

      for (size_t i = 0; i < this->_numMatrices; i++){
        auto matrix = _mats[_ids[i]];
        // if (i == 0)
        //   MatView(matrix.getPetsc(), PETSC_VIEWER_STDOUT_SELF);
        _vectorSize[i] = matrix.size(1); // Pur pari
        //std::cout << " - Matrix size :  " << _vectorSize[i] << std::endl;
        if (matrix.size(0) > (unsigned long long)_paddedMatrixSize) {
          _paddedMatrixSize = matrix.size(0);
        } else if (matrix.size(1) > (unsigned long long)_paddedMatrixSize) {
          _paddedMatrixSize = matrix.size(1);
        }
      }

      std::cout << " - padded size :  " << _paddedMatrixSize << std::endl;
      
      this->_lda = _paddedMatrixSize;
      this->_ldda = _paddedMatrixSize;

      _ldx = this->_lda;
      _lddx = this->_lda;

      this->gflops = ( FLOPS_ZGETRS( _ldx, 1 ) ) / 1e9 * this->_numMatrices;

      // Allocate host memory
      _sizeA = (size_t)this->_lda*(size_t)this->_lda*(size_t)this->_numMatrices;
      _sizeIPIV = _paddedMatrixSize*this->_numMatrices;
      _sizeINFO = this->_numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = this->_lda * this->_lda * this->_numMatrices * sizeof(Rocm_Scalar) + this->_lda * this->_numMatrices * sizeof(Rocm_Scalar);
      this->data = requiredMemory;
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      std::cout << " this->_lda : " << this->_lda << " this->_numMatrices : " << this->_numMatrices << std::endl;
      std::cout << " Size A: " << _sizeA << std::endl;
      std::cout << " Size of Rocm_Scalar : " << sizeof(Rocm_Scalar) << std::endl;
      _requiredMemory += requiredMemory;
      
      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)

      _h_A = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _sizeA);
      
      //magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Rocm_Scalar) );
      _ipiv = (rocblas_int *)calloc(sizeof(rocblas_int), _sizeIPIV);

      // Allocate device memory
      hipMalloc( (void**)&_d_A, (size_t)this->_lda*(size_t)_paddedMatrixSize*(size_t)this->_numMatrices*(size_t)sizeof(Rocm_Scalar) );
      hipMalloc( (void**)&_d_ipiv, (size_t)this->_lda*(size_t)this->_numMatrices*(size_t)sizeof(rocblas_int) );
      hipMalloc( (void**)&_d_info_array, this->_numMatrices*sizeof(rocblas_int) );

      hipMalloc( (void**) &_dA_array,    this->_numMatrices * sizeof(Rocm_Scalar*) );
      hipMalloc( (void**) &_d_ipiv_array, this->_numMatrices * sizeof(rocblas_int*) );

      void* zeroedA = calloc(sizeof(Rocm_Scalar), (size_t)this->_lda*(size_t)_paddedMatrixSize*(size_t)this->_numMatrices);
      if (zeroedA == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
      }
      hipMemcpy(_d_A, zeroedA, sizeof(Rocm_Scalar)*this->_lda*_paddedMatrixSize*this->_numMatrices, hipMemcpyHostToDevice);
      free(zeroedA);

      // Fill the arrays
      for (size_t matrix_num = 0; matrix_num < this->_numMatrices; matrix_num++){
        auto id = _ids[matrix_num];
        auto matrix = _mats[id];
        auto matrix_ai = matrix.ai();
        auto matrix_aj = matrix.aj();
        auto matrix_a = matrix.a();
        for(long long unsigned i = 0; i < matrix.size(0); ++i) {
          for(long long unsigned j = matrix_ai.at(i); j < matrix_ai.at(i + 1); ++j) {
            _h_A[matrix_num*this->_lda*this->_lda + matrix_aj.at(j)*this->_lda + i] = Rocm_Scalar(matrix_a.at(j).real(), matrix_a.at(j).imag());
          } 
        }
        // Padd the diagonals that aren't filled with ones
        if (matrix.size(0) < (long long unsigned)this->_lda) {
          for (long long unsigned i = matrix.size(0); i < (long long unsigned)this->_lda; ++i) {
            _h_A[matrix_num*this->_lda*this->_lda + i*this->_lda + i] = Rocm_Scalar(1.0, 1.0);
          }
        }
      }

      // Do the funky magma stuff -> Need to do if on template type (awful)
      hipMemcpy(_d_A, _h_A, sizeof(Rocm_Scalar)*this->_lda*this->_lda*this->_numMatrices, hipMemcpyHostToDevice );
      
      std::cout << "convertMatrixCrsVectorToBatchedDenseMatrix end" <<std::endl;

      // h_A will never be used again ! -> we can free it now
      std::cout << "Freeing h_A" << std::endl;
      free(_h_A);
      return true;
      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      std::cout << "Creating outgoing global volumes" << std::endl;
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, this->_numMatrices * _lddx, (PetscScalar*)_d_X, &outgoingGVolumeVec);
      _outgoingGVolumeVec = &outgoingGVolumeVec;
      for (size_t i = 0; i < this->_numMatrices; i++){
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _vectorSize[i], (PetscScalar*)_d_X + i * _lddx, &outgoingGVolumes[_ids[i]]);
      }
      
      //VecView(outgoingGVolumes[0], PETSC_VIEWER_STDOUT_WORLD);
      // Create global scatter
      IS superInterfaceIndices;
      IS superShiftedIdentity;
      Vec localGout;
      std::vector<PetscInt> interfIndices;
      std::vector<PetscInt> shiftedIndices;
      VecCreateSeqHIP(MPI_COMM_SELF, localGsize, &localGout);
      for (size_t i = 0; i < this->_numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++){
          interfIndices.push_back(indices[j] + i*_lddx);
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

      this->freeMagmaCPUArrays(); // Free the CPU arrays as they are not needed anymore

      #endif
    }
    
    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      _sizeX = _ldx * numRhs * this->_numMatrices;
      std::cout << " _ldx : " << _ldx << " _lddx : " << _lddx << " numRhs : " << numRhs << " this->_numMatrices : " << this->_numMatrices << std::endl;
      std::cout << " Size X : " << _sizeX << std::endl;
      // Allocate host memory
      _sizeB = (unsigned long long)_ldb *(unsigned long long)numRhs * (unsigned long long)this->_numMatrices;
      _h_B = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _sizeB);
      _h_X = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _sizeX);
      // magma_malloc_cpu( (void**) &_h_X, _sizeX*sizeof(Rocm_Scalar) );
      // magma_malloc_cpu( (void**) &_h_B, _sizeB*sizeof(Rocm_Scalar) );
      // Allocate device memory
      _requiredMemory += _lddx * _paddedMatrixSize * numRhs * this->_numMatrices * sizeof(Rocm_Scalar);
      hipMalloc( (void**)&_d_X, _lddx*numRhs*this->_numMatrices*sizeof(Rocm_Scalar) );

      // Stupid fix I hate everything
      void* zeroedDX = calloc(sizeof(Rocm_Scalar), _lddx*numRhs*this->_numMatrices);
      if (zeroedDX == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedDX");
      }
      hipMemcpy(_d_X, zeroedDX, _lddx*numRhs*this->_numMatrices*sizeof(Rocm_Scalar), hipMemcpyHostToDevice);
      free(zeroedDX);

      void* zeroedDB = calloc(sizeof(Rocm_Scalar), _lddb*numRhs*this->_numMatrices);
      if (zeroedDB == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedDB");
      }
      hipMemcpy(_d_B, zeroedDB, _lddb*numRhs*this->_numMatrices*sizeof(Rocm_Scalar), hipMemcpyHostToDevice);
      free(zeroedDB);

      // Fill the arrays
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _rhs[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        // M is ldb, N is nrhs
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < m; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            _h_X[i*_ldx*numRhs + j*_ldx + k] = Rocm_Scalar(value.real(), value.imag());
          }
        }
      }

      _numRhs = numRhs;

      hipMemcpy( _d_X, _h_X, _ldx * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      hipMemcpy( _d_B, _h_B, _ldb * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );

      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else

      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto vector = _updatedRHS[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *array;
        VecGetSize(vector, &n);
        VecGetArray(vector, &array);
        for (PetscInt j = 0; j < n; ++j) {
          _h_B[i*_ldb + j] = Rocm_Scalar(array[j].real(), array[j].imag()); 
        }
      }

      hipMemcpy( _d_B, _h_B, _ldb * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );

      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else

      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _updatedRHS[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < m; ++j) {
          for (PetscInt k = 0; k < n; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            _h_B[i*_ldb*_numRhs + j*_ldb + k] = Rocm_Scalar(value.real(), value.imag());
          }
        }
        hipMemcpy( _d_B, _h_B, _ldb * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
      }
      #endif
    }
    
    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      // Fetch array from device
      hipMemcpy(_h_X, _d_X, _ldx * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      
      // Deal with the padding
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < n; ++j) {
          petscArray[j] = PetscScalar(_h_X[i*_ldx + j].real(), _h_X[i*_ldx + j].imag());
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      // Fetch array from device
      hipMemcpy(_h_X, _d_X, _ldx * _numRhs * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyDeviceToHost );
      // Deal with the padding
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        //std::cout << " Matrix size : " << m << " x " << n << std::endl;
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < m; ++k) {
            PetscScalar value;
            MatSetValue(matrix, k, j, PetscScalar(_h_X[i*_ldx*_numRhs + j*_ldx + k].real(), _h_X[i*_ldx*_numRhs + j*_ldx + k].imag()) , INSERT_VALUES);
          }
        }
      }
      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      std::cout << "setRHSMatrix" << std::endl;
      // Get the size of the matrices
      PetscInt m, n;
      m = 0;
      n = 0;
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
        MatGetSize(matrix, &m, &n);
        if (m > _rhsMat_m) {
          _rhsMat_m = m;
        }
        if (n > _rhsMat_n) {
          _rhsMat_n = n;
        }
      }
      _ldMult = _rhsMat_m;
      _lddMult = _ldMult;
      _ldb = _rhsMat_n;
      _lddb = _ldb;
      _sizeMult = (unsigned long long)_ldMult * (unsigned long long)_rhsMat_n * (unsigned long long)this->_numMatrices; // Ici on a une matrice rectangulaire !!!
      std::cout << " - ldb :  " << _ldb << std::endl;
      std::cout << " - lddb :  " << _lddb << std::endl;
      std::cout << " - ldMult :  " << _ldMult << std::endl;
      std::cout << " - lddMult :  " << _lddMult << std::endl;
      std::cout << " - sizeMult :  " << _sizeMult << std::endl;

      size_t requiredMemory = _sizeMult * sizeof(Rocm_Scalar) + _rhsMat_n * this->_numMatrices * sizeof(Rocm_Scalar);
      std::cout << " - MatMult dense mem usage : " << requiredMemory / 1e9 << std::endl;

      // ONLY WORKS WITH 1 RHS
      _requiredMemory += _lddb * this->_numMatrices * sizeof(Rocm_Scalar); // For the multiplication
      std::cout << " TOTAL MEM USAGE : " << _requiredMemory / 1e9 << std::endl;
      hipMalloc( (void**)&_d_B, _lddb*1*this->_numMatrices*sizeof(Rocm_Scalar) );

      if (useSparseMult) { // Sparse
        MatCreate(PETSC_COMM_SELF, &_sparseFullMatrix);
        MatSetType(_sparseFullMatrix, MATSEQAIJHIPSPARSE);
        std::cout << "Matrix size : " << _lddMult * this->_numMatrices << " x " << _lddb * this->_numMatrices << std::endl; 
        MatSetSizes(_sparseFullMatrix, (size_t)_lddMult * (size_t)this->_numMatrices, (size_t)_lddb * (size_t)this->_numMatrices, PETSC_DECIDE, PETSC_DECIDE);
        size_t sparseCount = 0;
        for (size_t i = 0; i < this->_numMatrices; ++i) {
          auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
          MatGetSize(matrix, &m, &n);
          for (PetscInt j = 0; j < m; ++j) {
            for (PetscInt k = 0; k < n; ++k) {
              PetscScalar value;
              MatGetValue(matrix, j, k, &value);
              if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                sparseCount++;
                MatSetValue(_sparseFullMatrix, i * _lddMult + j, i * _lddb + k, value, INSERT_VALUES); // Awful
              }
            }
          }
        }
        MatAssemblyBegin(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _lddb * this->_numMatrices, (PetscScalar*)_d_B, &_multRHS);
        std::cout << "Required sparse memory : " << sparseCount * (sizeof(Rocm_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;
      } else {
        if (_rhsMat_m != _paddedMatrixSize) {
          throw gmshfem::common::Exception("Je comprends pas comment c'est possible HAHAHA Roland tu dois réfléchir !");
        }
        
        std::cout << "Allocaiton ..." << std::endl;
        // Allocate host memory

        _h_Mult = (Rocm_Scalar *)calloc(sizeof(Rocm_Scalar), _sizeMult);
        //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Rocm_Scalar) );
        
        std::cout << "Allocation done" << std::endl;
        // Fill the arrays
        size_t sparseCount = 0;
        for (size_t i = 0; i < this->_numMatrices; ++i) {
          auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
          PetscInt m, n; // m = number of rows, n = number of columns
          MatGetSize(matrix, &m, &n);
          // Would love to do a MatGetValues directly into _h_Mult but I don't think I can do std::complex -> Rocm_Scalar ?
          // Also _h_Mult must be padded pffffff
          for (PetscInt k = 0; k < n; ++k) {
            for (PetscInt j = 0; j < m; ++j) {
              PetscScalar value;
              MatGetValue(matrix, j, k, &value);
              if (!(value.real() == 0.0 && value.imag() == 0.0)) {
                sparseCount++;
              }
              _h_Mult[i*_ldMult*_rhsMat_n + k*_ldMult + j] = Rocm_Scalar(value.real(), value.imag());
            }
          }
        }

        std::cout << "Required sparse memory : " << sparseCount * (sizeof(Rocm_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;

        // Matrices filled

        // Allocate device memory
        hipMalloc( (void**)&_d_Mult, _lddMult*_rhsMat_n*this->_numMatrices*sizeof(Rocm_Scalar) );

        void* zeroedDMULT = calloc(sizeof(Rocm_Scalar), _lddMult*_rhsMat_n*this->_numMatrices);
        if (zeroedDMULT == NULL) {
          throw gmshfem::common::Exception("Failed to allocate memory for zeroedDMULT");
        }

        hipMemcpy(_d_Mult, zeroedDMULT, sizeof(Rocm_Scalar)*_lddMult*_rhsMat_n*this->_numMatrices, hipMemcpyHostToDevice);
        free(zeroedDMULT);
        hipMemcpy( _d_Mult, _h_Mult, _ldMult * _rhsMat_n * this->_numMatrices * sizeof(Rocm_Scalar), hipMemcpyHostToDevice );
        
        std::cout << " - padded size :  " << _paddedMatrixSize << std::endl;
        std::cout << " - rhsMat_m :  " << _rhsMat_m << std::endl;
        std::cout << " - rhsMat_n :  " << _rhsMat_n << std::endl;
        std::cout << "setRHSMatrix end" <<std::endl;
      }
      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      //std::cout << "updateRHS" << std::endl;
      // Juste faire d_Mult * d_B -> d_X (avec d_B uploaded from host)
      // Should I use vbatched ??? 

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   //magma_zprint_gpu(_lddb, _numRhs*this->_numMatrices, _d_B, _lddb, _queue);
      // }

      if (useSparseMult){
        VecScatterBegin(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
        MatMult(_sparseFullMatrix, _multRHS, *_outgoingGVolumeVec);
        //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);

      } else {
        // Dense multiplication not done because I am lazy
        throw gmshfem::common::Exception("Dense multiplication not implemented yet in RocBlasBackend");
      }
      
      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   if (_MPI_RANK == 0) {
      //     magma_zprint_gpu( _lddx, this->_numMatrices, _d_X, _lddx, _queue);
      //   }
      // }
      rocblas_status info;
      // Just call zgesv_batched
      std::cout << " - NUMRHS :  " << _numRhs << std::endl;
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        info = rocsolver_zgesv_strided_batched(_queue, _paddedMatrixSize, _numRhs, _d_A, this->_lda, this->_lda*_paddedMatrixSize, _d_ipiv, this->_lda, _d_X, _ldx, _ldx*_numRhs, _d_info_array, this->_numMatrices);
      } else {
        info = rocsolver_cgesv_strided_batched(_queue, _paddedMatrixSize, _numRhs, _d_A, this->_lda, this->_lda*_paddedMatrixSize, _d_ipiv, this->_lda, _d_X, _ldx, _ldx*_numRhs, _d_info_array, this->_numMatrices);
      }
      if (info != 0) {
        throw gmshfem::common::Exception("Error during RocBlasBackend::factAndSolve");
      }
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   if (_MPI_RANK == 0) {
      //     magma_zprint_gpu( _lddx, this->_numMatrices, _d_X, _lddx, _queue);
      //   }
      // }
      size_t freeMem, totalMem;
      hipMemGetInfo(&freeMem, &totalMem);
std::cout << "RocBlasBackend::factAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "% )" << std::endl;
      #endif
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      
      //std::cout << "solveOnly" << std::endl;
      rocblas_int info;
      auto start = std::chrono::high_resolution_clock::now();
      
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        double alpha = -1.0;
        info = rocsolver_zgetrs_strided_batched(_queue, rocblas_operation_none, _paddedMatrixSize, _numRhs, _d_A, this->_lda, this->_lda*_paddedMatrixSize, _d_ipiv, this->_lda, _d_X, _ldx, _ldx*_numRhs, this->_numMatrices);
        rocblas_zdscal(_queue, _lddx * this->_numMatrices, &alpha, _d_X, 1);
        //std::cout << " - after solveOnly" << std::endl;
        //magma_zprint_gpu( _lddx, this->_numMatrices, _d_X, _lddx, _queue);
      } else {
        float alpha = -1.0;  
        info = rocsolver_cgetrs_strided_batched(_queue, rocblas_operation_none, _paddedMatrixSize, _numRhs, _d_A, this->_lda, this->_lda*_paddedMatrixSize, _d_ipiv, this->_lda, _d_X, _ldx, _ldx*_numRhs, this->_numMatrices);
        rocblas_csscal(_queue, this->_numMatrices * _lddx, &alpha, _d_X, 1);
      }
      // test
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
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      PetscScalar *petscArray;
      // Get array
      VecHIPGetArray(Gread, &petscArray);

      // with sparse we need to pad -> use _localGsCudaPtr to determine the local sizes
      if (useSparseMult) { // Sparse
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

      } else {
        throw gmshfem::common::Exception("Dense multiplication not implemented yet in RocBlasBackend");
      }

      std::cout << "RocBlasBackend::allocateGread : Allocated Gread of size " << localGSize * sizeof(PetscScalar) / (1024.0 * 1024.0) << " MiB" << std::endl;
      
      #endif
      // d_B has the correct value here !!!
    }

    template< class T_Scalar >
    void RocBlasBackend<T_Scalar>::freeMagmaCPUArrays(){
      #ifndef HAVE_ROCM
      throw gmshfem::common::Exception("ROCM is not available");
      #else
      free(_h_X);
      free(_h_B);
      if (_h_Mult != NULL) {
        free(_h_Mult);
      }
      #endif
    }
    
    template class RocBlasBackend<std::complex<double>>;
    template class RocBlasBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm

// General TODO : -> Try to not use copys when possible (use pointers) -> can't since I have to do some filling ?
// Sparse for the SPMV/SPMM ? -> Need to find libs that can handle it OR do it myself (omg)
// -> Need to find a way to handle the case where the memory is not enough for the batched magma routine (do multiple batch ?)