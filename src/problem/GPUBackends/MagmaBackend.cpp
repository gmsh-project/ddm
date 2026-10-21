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

      // Block LU needs the (volume, interface) block to be empty
      size_t nnzVolItf = 0;
      for (size_t m = 0; m < this->_numMatrices; m++){
        auto &matrix = _mats[_ids[m]];
        for (long long unsigned i = 0; i < (long long unsigned)_h_a[m]; ++i)
          for (long long unsigned j = matrix.ai().at(i); j < matrix.ai().at(i + 1); ++j)
            if ((magma_int_t)matrix.aj().at(j) >= _h_a[m] && matrix.a().at(j) != T_Scalar(0)) nnzVolItf++;
      }
      _blockLU = nnzVolItf == 0 && !getenv("GMSHDDM_MAGMA_FULL_LU");
      gmshfem::msg::info << "MagmaBackend : block LU " << (_blockLU ? "on" : "off") << " (" << nnzVolItf << " nonzeros in the (volume, interface) blocks)" << gmshfem::msg::endl;
      // Block LU stores C (a x a), L (b x a) and M (b x b) back to back, without the zero block
      for (size_t i = 0; i < this->_numMatrices; i++){
        const size_t a = _h_a[i], b = _h_n[i] - _h_a[i];
        _AStartPos.push_back(_AElems);
        _AElems += _blockLU ? a * a + b * a + b * b : (size_t)_h_n[i] * (size_t)_h_n[i];
        // complex gemm : 8 flops per multiply-add
        this->gflops += (_blockLU ? FLOPS_ZGETRS((double)a, 1) + 8. * a * b + FLOPS_ZGETRS((double)b, 1) : FLOPS_ZGETRS(_h_n[i], 1)) * std::max(1u, _numRhs) / 1e9;
      }

      std::cout << " - max size : " << maxN << " mean size : " << (this->_numMatrices ? _nTotal / this->_numMatrices : 0) << std::endl;

      // Kept for the logs / base class, the batched kernels only use the per matrix sizes
      this->_lda = maxN;
      this->_ldda = magma_roundup(maxN, 32);

      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = _AElems * sizeof(Magma_Scalar) + _nTotal * sizeof(Magma_Scalar);
      this->data = requiredMemory;
      std::cout << " - Required memory : " << requiredMemory / 1e9 << " (padded would be " << (double)this->_ldda * maxN * this->_numMatrices * sizeof(Magma_Scalar) / 1e9 << ")" << std::endl;
      _requiredMemory += requiredMemory;

      _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _AElems);
      if (_h_A == NULL) {
        throw gmshfem::common::Exception("Failed to allocate memory for h_A");
      }

      // Allocate device memory
      magma_malloc( (magma_ptr*) &_d_A, _AElems*sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_info_array, this->_numMatrices*sizeof(magma_int_t) );
      magma_malloc( (void**) &_dA_array,    this->_numMatrices * sizeof(Magma_Scalar*) );

      magma_imalloc(&_d_n, this->_numMatrices + 1); // vbatched routines write the max in the last slot
      magma_imalloc(&_d_ldn, this->_numMatrices + 1);
      magma_setvector(this->_numMatrices, sizeof(magma_int_t), _h_n, 1, _d_n, 1, _queue);
      magma_setvector(this->_numMatrices, sizeof(magma_int_t), _h_ldn, 1, _d_ldn, 1, _queue);

      // Fill the arrays
      size_t nnz = 0;
      for (size_t matrix_num = 0; matrix_num < this->_numMatrices; matrix_num++){
        auto &matrix = _mats[_ids[matrix_num]];
        auto &matrix_ai = matrix.ai();
        auto &matrix_aj = matrix.aj();
        auto &matrix_a = matrix.a();
        Magma_Scalar *A = _h_A + _AStartPos[matrix_num];
        const size_t ld = _h_n[matrix_num];
        const size_t a = _h_a[matrix_num], b = ld - a, lda = std::max<size_t>(1, a), ldb = std::max<size_t>(1, b);
        Magma_Scalar *L = A + a * a, *M = L + b * a;
        for(long long unsigned i = 0; i < matrix.size(0); ++i) {
          for(long long unsigned j = matrix_ai.at(i); j < matrix_ai.at(i + 1); ++j) {
            // Ligne i Colonne aj[j] Valeur a[j]
            const size_t col = matrix_aj.at(j);
            Magma_Scalar *dst;
            if (!_blockLU) dst = &A[col*ld + i];
            else if (col < a) dst = i < a ? &A[col*lda + i] : &L[col*ldb + (i - a)];
            else if (i >= a) dst = &M[(col - a)*ldb + (i - a)];
            else continue; // explicit zero of the (volume, interface) block
            if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
              *dst = MAGMA_Z_MAKE(matrix_a.at(j).real(), matrix_a.at(j).imag());
            } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
              *dst = MAGMA_C_MAKE(matrix_a.at(j).real(), matrix_a.at(j).imag());
            } else {
              *dst = matrix_a.at(j);
            }
            nnz++;
          }
        }
      }
      std::cout << " Mean matrix fill : " << static_cast<double>(nnz) / static_cast<double>(_AElems) * 100 << " %" << std::endl;

      if constexpr (sizeof(magma_int_t) >= 8) { // ILP64 MAGMA: the count cannot overflow (hopefully !)
        magma_setvector(_AElems, sizeof(Magma_Scalar), _h_A, 1, _d_A, 1, _queue);
      } else {
        // 32-bit magma_int_t: a single call silently overflows past 2^31 elements, copy in chunks
        const size_t copyChunk = (size_t)1 << 30;
        for (size_t offset = 0; offset < _AElems; offset += copyChunk) {
          magma_setvector((magma_int_t)std::min(copyChunk, _AElems - offset), sizeof(Magma_Scalar), _h_A + offset, 1, _d_A + offset, 1, _queue);
        }
      }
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
          hD_array[i] = hL_array[i] + (size_t)h_b[i] * a;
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
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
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
      // x_v = C^-1 b_v, then x_s = M^-1 (b_s - L x_v)
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, _dX_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
        // a gemm with a single column is much slower than the gemv
        if (_numRhs <= 1) magmablas_zgemv_vbatched(MagmaNoTrans, _d_b, _d_a, MAGMA_Z_NEG_ONE, _dL_array, _d_ldb, _dX_array, _d_ones, MAGMA_Z_ONE, _dXb_array, _d_ones, this->_numMatrices, _queue);
        else magmablas_zgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_nrhs, _d_a, MAGMA_Z_NEG_ONE, _dL_array, _d_ldb, _dX_array, _d_lddx, MAGMA_Z_ONE, _dXb_array, _d_lddx, this->_numMatrices, _queue);
        magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_nrhs, _dD_array, _d_ldb, _dXb_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, _dX_array, _d_lddx, _d_info_array, this->_numMatrices, _queue);
        if (_numRhs <= 1) magmablas_cgemv_vbatched(MagmaNoTrans, _d_b, _d_a, MAGMA_C_NEG_ONE, _dL_array, _d_ldb, _dX_array, _d_ones, MAGMA_C_ONE, _dXb_array, _d_ones, this->_numMatrices, _queue);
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