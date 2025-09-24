#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "MagmaSchurBackend.h"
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
    template< class T_Scalar >
    MagmaSchurBackend<T_Scalar>::MagmaSchurBackend(bool GPUMRES, bool sparseMult, int MPI_RANK)
    {
      #ifdef HAVE_MAGMA
      useGPUMRES = GPUMRES;
      if (useGPUMRES){
        useSparseMult = sparseMult;
      } else {
        useSparseMult = false;
      }
      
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
      int myDeviceID;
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
      if (!useGPUMRES)
        this->freeMagmaCPUArrays();
      magma_free( _d_A );
      magma_free( _d_B );
      magma_free( _d_Mult );
      magma_free_cpu( _ipiv );
      magma_free( _d_ipiv );
      magma_free( _d_info_array );
      magma_free( _dA_array );
      magma_free( _dB_array );
      magma_free_cpu( _hB_array );
      magma_free( _dX_array );
      magma_free( _d_ipiv_array );
      magma_free( _d_Mult_array );
      magma_finalize();
      delete _ids;
      delete _vectorSize;
      #endif // HAVE_MAGMA
    }

    template< class T_Scalar >
    bool MagmaSchurBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::vector< PetscInt> & indices)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Since magma need batched methods to have BOTH matrices of the same size AND number of RHS, we need to do some filling (they also need to be square . . .)
      _paddedMatrixSize = 0; // WITH MPI IT MIGHT NOT BE THE SAME FOR EVERYONE (DON'T KNOW IF IT'S A PROBLEM)
      _numMatrices = _mats.size(); // ça c'est bon
      _ids = new unsigned[_numMatrices];
      _vectorSize = new unsigned[_numMatrices];
      // Get the max square matrix size
      size_t position = 0;

      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      for (size_t i = 0; i < _numMatrices; i++){
        _ASizes.push_back(_indices[i]);
        if (_indices[i] > _ASize) {
          _ASize = _indices[i];
        }
      }

      // What is the size of the last matrix actually ?
      for (size_t i = 0; i < _numMatrices; i++){
        auto matrix = _mats[_ids[i]];
        _BSizes.push_back(matrix.size(0) - _indices[i]);
        if (matrix.size(0) - _indices[i] > _BSize) {
          _BSize = matrix.size(0) - _indices[i];
        }
      }

      std::cout << "A Size : " << _ASize << " B Size : " << _BSize << std::endl;

      // Get the A matrices

      _lda = _ASize;
      _ldda = magma_roundup(_ASize, 32);

      _paddedMatrixSize = _lda;

      // Allocate host memory
      _sizeA = (size_t)_lda*(size_t)_lda*(size_t)_numMatrices;
      _sizeIPIV = _ASize*_numMatrices;
      _sizeINFO = _numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = _ldda * _paddedMatrixSize * _numMatrices * sizeof(Magma_Scalar) + _ldda * _numMatrices * sizeof(Magma_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      std::cout << " _lda : " << _lda << " _numMatrices : " << _numMatrices << std::endl;
      std::cout << " Size A: " << _sizeA << std::endl;
      std::cout << " Size of Magma_Scalar : " << sizeof(Magma_Scalar) << std::endl;
      _requiredMemory += requiredMemory;
      
      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)

      _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeA);
      _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _ASize * _numMatrices);
      
      //magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Magma_Scalar) );
      magma_malloc_cpu( (void**) &_ipiv, _sizeIPIV*sizeof(magma_int_t));

      // Allocate device memory
      magma_malloc( (magma_ptr*) &_d_A, (size_t)_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_X, (size_t)_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) ); // Used because getri is out of place
      magma_malloc( (magma_ptr*) &_d_ipiv, (size_t)_lda*(size_t)_numMatrices*(size_t)sizeof(magma_int_t) );
      magma_malloc( (magma_ptr*) &_d_info_array, _numMatrices*sizeof(magma_int_t) );

      magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_d_ipiv_array, _numMatrices * sizeof(magma_int_t*) );

      void* zeroedA = calloc(sizeof(Magma_Scalar), (size_t)_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices);
      if (zeroedA == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedA");
      }
      magma_setvector(_ldda*_paddedMatrixSize*_numMatrices, sizeof(Magma_Scalar), zeroedA, 1, _d_A, 1, _queue);
      free(zeroedA);

      // Fill the arrays
      for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
        auto id = _ids[matrix_num];
        auto matrix = _mats[id];
        auto matrix_ai = matrix.ai();
        auto matrix_aj = matrix.aj();
        auto matrix_a = matrix.a();
        for(long long unsigned i = 0; i < matrix.size(0); ++i) { // We only want the values in the ASize X ASize upper left block
          for(long long unsigned j = matrix_ai.at(i); j < matrix_ai.at(i + 1); ++j) {
            if (j > _ASizes[matrix_num])
              break; // We only want the values in the ASize X ASize upper left block
            // Ligne i Colonne aj[j] Valeur a[j]
            if (i < _ASizes[matrix_num]) { // Not sure at all
              if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                _h_A[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + i] = MAGMA_Z_MAKE(matrix_a.at(j).real(), matrix_a.at(j).imag());
              } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                _h_A[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + i] = MAGMA_C_MAKE(matrix_a.at(j).real(), matrix_a.at(j).imag());
              } else if constexpr(std::is_same_v<T_Scalar, double>) {
                _h_A[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + i] = matrix_a.at(j);
              } else {
                _h_A[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + i] = matrix_a.at(j);
              }
            } else {
              if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
                _h_X[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + (i - _ASize)] = MAGMA_Z_MAKE(matrix_a.at(j).real(), matrix_a.at(j).imag());
              } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
                _h_X[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + (i - _ASize)] = MAGMA_C_MAKE(matrix_a.at(j).real(), matrix_a.at(j).imag());
              } else if constexpr(std::is_same_v<T_Scalar, double>) {
                _h_X[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + (i - _ASize)] = matrix_a.at(j);
              } else {
                _h_X[matrix_num*_lda*_lda + matrix_aj.at(j)*_lda + (i - _ASize)] = matrix_a.at(j);
              }
            }
          }
        }
        // Padd the diagonals that aren't filled with ones
        if (_indices[matrix_num] < (long long unsigned)_lda) {
          for (long long unsigned i = _indices[matrix_num]; i < (long long unsigned)_lda; ++i) {
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_A[matrix_num*_lda*_lda + i*_lda + i] = MAGMA_Z_MAKE(1.0, 1.0);
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_A[matrix_num*_lda*_lda + i*_lda + i] = MAGMA_C_MAKE(1.0, 1.0);
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_A[matrix_num*_lda*_lda + i*_lda + i] = 1.0;
            } else {
              _h_A[matrix_num*_lda*_lda + i*_lda + i] = 1.0;
            }
          }
        }
      }


      // A -> in _d_X (becuse inv is not in place)
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_X, _ldda, _queue );
        magma_zset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
        magma_zset_pointer( _dX_array, _d_X, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_cset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
        magma_cset_pointer( _dX_array, _d_X, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_dset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
        magma_dset_pointer( _dX_array, _d_X, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      } else {
        magma_dsetmatrix( _lda, _lda*_numMatrices, _h_A, _lda, _d_A, _ldda, _queue );
        magma_dset_pointer( _dA_array, _d_A, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
        magma_dset_pointer( _dX_array, _d_X, _ldda, 0, 0, _ldda*_lda, _numMatrices, _queue );
      }
      
      magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, _lda, _numMatrices, _queue );

      magma_zgetrf_batched( _lda, _lda, _dX_array, _ldda, _d_ipiv_array, _d_info_array, _numMatrices, _queue);
      magma_zgetri_outofplace_batched( _lda, _lda, _dX_array, _ldda, _d_ipiv_array, _dA_array, _ldda, _d_info_array, _numMatrices, _queue);
      // Inv is in _DA !!!

      magma_free(_d_X);

      // J'ai A^-1
      // Let's get 2ik and mult it
      // I'll reuse _d_X Since I can ?

      // Need to get M21 but how ? -> It's matrix sparsified ? I'll get it from uploadRHSMatrix

      
      //magma_malloc( (magma_ptr*) &_d_X, (size_t)_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) ); // Used because getri is out of place

      std::cout << "convertMatrixCrsVectorToBatchedDenseMatrix end" <<std::endl;

      // h_A will never be used again ! -> we can free it now
      std::cout << "Freeing h_A" << std::endl;
      magma_free_cpu(_h_A);
      return true;
      #endif
    }

    //still og
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Create "Full" PetscMPIVector
      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _numMatrices * _lddx, (PetscScalar*)_d_X, &outgoingGVolumeVec);
      _outgoingGVolumeVec = &outgoingGVolumeVec;
      #elif defined(USE_HIP)
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _numMatrices * _lddx, (PetscScalar*)_d_X, &outgoingGVolumeVec);
      #else
      // Should not be possible and will break itself in like 15 instructions
      throw gmshfem::common::Exception("Niether CUDA or HIP detected but I'm in GPUMRES for some reason ???");
      #endif
      for (size_t i = 0; i < _numMatrices; i++){
        #ifdef USE_CUDA
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _vectorSize[i], (PetscScalar*)_d_X + i * _lddx, &outgoingGVolumes[_ids[i]]);
        #elif defined(USE_HIP)
        VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _vectorSize[i], (PetscScalar*)_d_X + i * _lddx, &outgoingGVolumes[_ids[i]]);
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
      for (size_t i = 0; i < _numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++)
          interfIndices.push_back(indices[j] + i*_lddx);
        ISRestoreIndices(currentInterface, &indices);

        IS currentShift = _shiftedIdentity[_ids[i]];
        ISGetIndices(currentShift, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++)
          shiftedIndices.push_back(indices[j]);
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
    void MagmaSchurBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      _sizeX = _ldx * numRhs * _numMatrices;
      std::cout << " _ldx : " << _ldx << " _lddx : " << _lddx << " numRhs : " << numRhs << " _numMatrices : " << _numMatrices << std::endl;
      std::cout << " Size X : " << _sizeX << std::endl;
      // Allocate host memory
      _sizeB = (unsigned long long)_ldb *(unsigned long long)numRhs * (unsigned long long)_numMatrices;
      _h_B = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeB);
      _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeX);
      // magma_malloc_cpu( (void**) &_h_X, _sizeX*sizeof(Magma_Scalar) );
      // magma_malloc_cpu( (void**) &_h_B, _sizeB*sizeof(Magma_Scalar) );
      // Allocate device memory
      _requiredMemory += _lddx * _paddedMatrixSize * numRhs * _numMatrices * sizeof(Magma_Scalar);
      magma_malloc( (magma_ptr*) &_d_X, _lddx*numRhs*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc_cpu( (void**) &_hB_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );

      // Stupid fix I hate everything
      void* zeroedDX = calloc(sizeof(Magma_Scalar), _lddx*numRhs*_numMatrices);
      if (zeroedDX == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedDX");
      }
      magma_setvector(_lddx*numRhs*_numMatrices, sizeof(Magma_Scalar), zeroedDX, 1, _d_X, 1, _queue);
      free(zeroedDX);

      void* zeroedDB = calloc(sizeof(Magma_Scalar), _lddb*numRhs*_numMatrices);
      if (zeroedDB == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedDB");
      }
      magma_setvector(_lddb*numRhs*_numMatrices, sizeof(Magma_Scalar), zeroedDB, 1, _d_B, 1, _queue);
      free(zeroedDB);

      // Fill the arrays
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _rhs[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        // M is ldb, N is nrhs
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < m; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_X[i*_ldx*numRhs + j*_ldx + k] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_X[i*_ldx*numRhs + j*_ldx + k] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_X[i*_ldx*numRhs + j*_ldx + k] = value;
            } else {
              _h_X[i*_ldx*numRhs + j*_ldx + k] = value;
            }
          }
        }
      }

      _numRhs = numRhs;

      // THERE IS NOTHING IN HB GRRRRRRR

      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _ldx, _numRhs*_numMatrices, _h_X, _ldx, _d_X, _lddx, _queue );
        magma_zset_pointer( _dX_array, _d_X, _lddx, 0, 0, _lddx*_numRhs, _numMatrices, _queue );
        magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _ldx, _numRhs*_numMatrices, _h_X, _ldx, _d_X, _lddx, _queue );
        magma_cset_pointer( _dX_array, _d_X, _lddx, 0, 0, _lddx*_numRhs, _numMatrices, _queue );
        magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _ldx, _numRhs*_numMatrices, _h_X, _ldx, _d_X, _lddx, _queue );
        magma_dset_pointer( _dX_array, _d_X, _lddx, 0, 0, _lddx*_numRhs, _numMatrices, _queue );
        magma_dsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_dset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      } else {
        magma_ssetmatrix( _ldx, _numRhs*_numMatrices, _h_X, _ldx, _d_X, _lddx, _queue );
        magma_sset_pointer( _dX_array, _d_X, _lddx, 0, 0, _lddx*_numRhs, _numMatrices, _queue );
        magma_ssetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
        magma_sset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      }

      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else

      for (size_t i = 0; i < _numMatrices; ++i) {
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
    void MagmaSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else

      for (size_t i = 0; i < _numMatrices; ++i) {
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
    void MagmaSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Fetch array from device
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetmatrix( _ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetmatrix( _ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dgetmatrix( _ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx, _queue );
      } else {
        magma_sgetmatrix( _ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx, _queue );
      }
      
      // Deal with the paddin
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < n; ++j) {
          petscArray[j] = PetscScalar(_h_X[i*_ldx + j].x, _h_X[i*_ldx + j].y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Fetch array from device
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
          for (PetscInt k = 0; k < m; ++k) {
            PetscScalar value;
            MatSetValue(matrix, k, j, PetscScalar(_h_X[i*_ldx*_numRhs + j*_ldx + k].x, _h_X[i*_ldx*_numRhs + j*_ldx + k].y) , INSERT_VALUES);
          }
        }
      }
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "setRHSMatrix" << std::endl;
      // Get the size of the matrices
      
      _ldb = _BSize;
      _lddb = magma_roundup(_BSize, 32);
      _sizeMult = (unsigned long long)_ldda * (unsigned long long)_BSize * (unsigned long long)_numMatrices; // Ici on a une matrice rectangulaire !!!
      std::cout << " - ldb :  " << _ldb << std::endl;
      std::cout << " - lddb :  " << _lddb << std::endl;
      std::cout << " - ldMult :  " << _lda << std::endl;
      std::cout << " - lddMult :  " << _ldda << std::endl;
      std::cout << " - sizeMult :  " << _sizeMult << std::endl;

      size_t requiredMemory = _sizeMult * sizeof(Magma_Scalar) + _BSize * _numMatrices * sizeof(Magma_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      
      std::cout << "Allocaiton ..." << std::endl;
      // Allocate host memory

      _h_Mult = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _sizeMult); // HMult c'est M21
      //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Magma_Scalar) );
      
      std::cout << "Allocation done" << std::endl;
      // Fill the arrays
      size_t sparseCount = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = rhsMatricesSparsified[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n); // En théorie N c'est déjà BSizes[i]
        for (PetscInt k = 0; k < n; ++k) {
          for (PetscInt j = 0; j < _ASizes[i]; ++j) {
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              _h_Mult[i*_lda*_ldb + k*_lda + j] = MAGMA_Z_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              _h_Mult[i*_lda*_ldb + k*_lda + j] = MAGMA_C_MAKE(value.real(), value.imag());
            } else if constexpr(std::is_same_v<T_Scalar, double>) {
              _h_Mult[i*_lda*_ldb + k*_lda + j] = value;
            } else {
              _h_Mult[i*_lda*_ldb + k*_lda + j] = value;
            }
          }
        }
      }

      std::cout << "Required sparse memory : " << sparseCount * (sizeof(Magma_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;

      // Matrices filled

      // Allocate device memory
      magma_malloc( (magma_ptr*) &_d_Mult, _ldda*_ldb*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_d_Mult_array,    _numMatrices * sizeof(Magma_Scalar*) );

      void* zeroedDMULT = calloc(sizeof(Magma_Scalar), _ldda*_ldb*_numMatrices);
      if (zeroedDMULT == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for zeroedDMULT");
      }
      magma_setvector(_ldda*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedDMULT, 1, _d_Mult, 1, _queue);
      free(zeroedDMULT);
      
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zsetmatrix( _lda, _ldb*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_zset_pointer( _d_Mult_array, _d_Mult, _lda, 0, 0, _ldda*_ldb, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_csetmatrix( _lda, _ldb*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_cset_pointer( _d_Mult_array, _d_Mult, _lda, 0, 0, _ldda*_ldb, _numMatrices, _queue );
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        magma_dsetmatrix( _lda, _ldb*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_dset_pointer( _d_Mult_array, _d_Mult, _lda, 0, 0, _ldda*_ldb, _numMatrices, _queue );
      } else {
        magma_ssetmatrix( _lda, _ldb*_numMatrices, _h_Mult, _lda, _d_Mult, _ldda, _queue );
        magma_sset_pointer( _d_Mult_array, _d_Mult, _lda, 0, 0, _ldda*_ldb, _numMatrices, _queue );
      }
      std::cout << " - padded size :  " << _paddedMatrixSize << std::endl;
      std::cout << " - rhsMat_m :  " << _lda << std::endl;
      std::cout << " - rhsMat_n :  " << _ldb << std::endl;

      // Je vais utiliser B pour stocker "C"

      magma_malloc( (magma_ptr*) &_d_B, _ldda*_ldb*_numMatrices*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_d_B_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_zset_pointer( _d_B_array, _d_B, _lda, 0, 0, _ldda*_ldb, _numMatrices, _queue );

      //_h_B = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ldda*_ldb*_numMatrices); // Can just write over h_mult actually
      
      magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _ASize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dA_array, _ldda, _d_Mult_array, _lddb, MAGMA_Z_MAKE(1.0,0.0),  _dB_array, _ldda, _numMatrices, _queue);
      magma_free(_d_Mult);
      magma_free(_d_A);
      // Write to _hMult to save it for final solution !
      magma_zgetmatrix(_ldda, _ldb*_numMatrices, _d_B, _ldda, _h_Mult, _lda, _queue);

      magma_malloc( _d_A, _lddb * _ldb * _numMatrices * sizeof(Magma_Scalar) );
      magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, _numMatrices, _queue );

      magma_malloc( _d_X, _lddb * _lda * _numMatrices * sizeof(Magma_Scalar) );
      magma_zsetmatrix(_lddb, _lda * _numMatrices, _h_X, _lddb, _d_X, _lddb, _queue);
      magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_lda, _numMatrices, _queue );

      // B -> A^-1 * M21
      // A -> A^-1 -> Reutiliser pour T ig ? -> Realloc en BxB
      // Mult -> M21 -> peux désallouer trql
      // X -> 2ikM12
      magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dX_array, _lddb, _dB_array, _ldda, MAGMA_Z_MAKE(1.0,0.0),  _dA_array, _lddb, _numMatrices, _queue);

      magma_free(_d_B);
      magma_free(_d_X);
      std::cout << "setRHSMatrix end" <<std::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      //std::cout << "updateRHS" << std::endl;
      // Juste faire d_Mult * d_B -> d_X (avec d_B uploaded from host)
      // Should I use vbatched ??? 

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   //magma_zprint_gpu(_lddb, _numRhs*_numMatrices, _d_B, _lddb, _queue);
      // }

      if (useSparseMult){
        VecScatterBegin(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(_fromPetscToPadded, Gread, _multRHS, INSERT_VALUES, SCATTER_FORWARD);
        MatMult(_sparseFullMatrix, _multRHS, *_outgoingGVolumeVec);
        //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);

      } else {
        if (_numRhs == 1){
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magmablas_zgemv_batched(MagmaNoTrans, _ldMult, _rhsMat_n, MAGMA_Z_MAKE(1.0,0.0), _d_Mult_array, _lddMult, _dB_array, 1, MAGMA_Z_MAKE(0.0,0.0), _dX_array, 1, _numMatrices, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magmablas_cgemv_batched(MagmaNoTrans, _ldMult, _rhsMat_n, MAGMA_C_MAKE(1.0,0.0), _d_Mult_array, _lddMult, _dB_array, 1, MAGMA_C_MAKE(0.0,0.0), _dX_array, 1, _numMatrices, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            magmablas_dgemv_batched(MagmaNoTrans, _ldMult, _rhsMat_n, 1.0, _d_Mult_array, _lddMult, _dB_array, 1, 0.0, _dX_array, 1, _numMatrices, _queue);
          } else {
            magmablas_sgemv_batched(MagmaNoTrans, _ldMult, _rhsMat_n, 1.0, _d_Mult_array, _lddMult, _dB_array, 1, 0.0, _dX_array, 1, _numMatrices, _queue);
          }
          
        } else {
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _ldMult, _rhsMat_n, _numRhs, MAGMA_Z_MAKE(1.0,0.0), _d_Mult_array, _lddMult, _dB_array, _lddb, MAGMA_Z_MAKE(0.0,0.0), _dX_array, _lddx, _numMatrices, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_cgemm_batched(MagmaNoTrans, MagmaNoTrans, _ldMult, _rhsMat_n, _numRhs, MAGMA_C_MAKE(1.0,0.0), _d_Mult_array, _lddMult, _dB_array, _lddb, MAGMA_C_MAKE(0.0,0.0), _dX_array, _lddx, _numMatrices, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            magma_dgemm_batched(MagmaNoTrans, MagmaNoTrans, _ldMult, _rhsMat_n, _numRhs, 1.0, _d_Mult_array, _lddMult, _dB_array, _lddb, 0.0, _dX_array, _lddx, _numMatrices, _queue);
          } else {
            magma_sgemm_batched(MagmaNoTrans, MagmaNoTrans, _ldMult, _rhsMat_n, _numRhs, 1.0, _d_Mult_array, _lddMult, _dB_array, _lddb, 0.0, _dX_array, _lddx, _numMatrices, _queue);
          }
        }
      }

      
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   if (_MPI_RANK == 0) {
      //     magma_zprint_gpu( _lddx, _numMatrices, _d_X, _lddx, _queue);
      //   }
      // }
      magma_int_t info;
      // Just call zgesv_batched
      std::cout << " - MAGMA NUMRHS :  " << _numRhs << std::endl;
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        info = magma_zgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices,_queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        info = magma_cgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices,_queue);
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        info = magma_dgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices,_queue);
      } else {
        info = magma_sgesv_nopiv_batched(_paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices,_queue);
      }
      if (info != 0) {
        printf("magma_zgesv_batched returned argument error %lld: %s.\n", (long long) info, magma_strerror( info ));
      }
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   if (_MPI_RANK == 0) {
      //     magma_zprint_gpu( _lddx, _numMatrices, _d_X, _lddx, _queue);
      //   }
      // }
      size_t freeMem, totalMem;
      cudaMemGetInfo(&freeMem, &totalMem);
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
      magma_int_t info;
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        info = magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices ,_queue);
        magma_zdscal(_numMatrices * _lddx, -1.0, _d_X, 1, _queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        info = magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices ,_queue);
        magma_csscal(_numMatrices * _lddx, -1.0, _d_X, 1, _queue);
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        info = magma_dgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices ,_queue);
      } else {
        info = magma_sgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _paddedMatrixSize, _numRhs, _dA_array, _ldda, _dX_array, _lddx, _d_info_array, _numMatrices ,_queue);
      }
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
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
      if (useSparseMult) { // Sparse
        // Create new padded Gread
        // size_t currPos = 0;
        // for (size_t i = 0; i < _numMatrices; ++i) {
        //   magma_copyvector_async(2 * _localGsCudaPtr[_ids[i]], sizeof(double), petscArray + currPos, 1, _d_B + i * _lddb, 1, _queue);
        //   currPos += _localGsSize[_ids[i]];
        // }
        // Create _multRHS to Gread scatter (basically copy withoput the padding)
        std::vector< PetscInt > inputIndices;
        PetscInt rstart, rend;
        VecGetOwnershipRange(Gread, &rstart, &rend);
        PetscInt localSize = rend - rstart;
        IS outIS;
        ISCreateStride(MPI_COMM_WORLD, localSize, rstart, 1, &outIS);

        for (size_t i = 0; i < _numMatrices; ++i) {
          for (size_t j = 0; j < _localGsSize[_ids[i]]; ++j) {
            inputIndices.push_back(i * _lddb + j);
          }
        }

        IS indexIS;
        ISCreateGeneral(MPI_COMM_WORLD, inputIndices.size(), inputIndices.data(), PETSC_COPY_VALUES, &indexIS);
        VecScatterCreate(Gread, outIS, _multRHS, indexIS, &_fromPetscToPadded);
      } else {
        magma_copyvector_async(2 * localGSize, sizeof(double), petscArray, 1, _d_B, 1, _queue);
        VecDestroy(&Gread);
        #ifdef USE_CUDA
        VecCreateMPICUDAWithArray(PETSC_COMM_WORLD, 1, localGSize, PETSC_DECIDE, (PetscScalar*)_d_B, &Gread);
        #endif
        #ifdef USE_HIP
        VecCreateMPIHIPWithArray(PETSC_COMM_WORLD, 1, localGSize, PETSC_DECIDE, (PetscScalar*)_d_B, &Gread);
        #endif
        for (size_t i = 0; i < _numMatrices; ++i) {
          auto pointer = reinterpret_cast<Magma_Scalar*>(_d_B + _localGsCudaPtr[_ids[i]]);
          // Yes, I'm technically doing a out of bounds access and yes I don't care 😎 -> I'm not anymore (I think ???)
          // I'm not in the sense that technically, _d_B is allocated to fully take the padding into account
          // But technically, when GEMV is called, it might fetch into other "RHS" (which are the ones of the other matrices)
          // (but it's ok since the matrix is padded with zeros)
          _hB_array[i] = pointer;
        }
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hB_array, 1, _dB_array, 1, _queue); 
      }
      
      #endif
      // d_B has the correct value here !!!
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::freeMagmaCPUArrays(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      magma_free_cpu(_h_X);
      magma_free_cpu(_h_B);
      if (_h_Mult != NULL) {
        magma_free_cpu(_h_Mult);
      }
      #endif
    }
    
    template class MagmaSchurBackend<std::complex<double>>;
    template class MagmaSchurBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm

// General TODO : -> Try to not use copys when possible (use pointers) -> can't since I have to do some filling ?
// Sparse for the SPMV/SPMM ? -> Need to find libs that can handle it OR do it myself (omg)
// -> Need to find a way to handle the case where the memory is not enough for the batched magma routine (do multiple batch ?)