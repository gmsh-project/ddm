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

struct RAMInfo {
  double usedGB;
  double totalGB;
  double percent;
};

RAMInfo getRAMInfo() {
  // --- Get process RSS (current usage) ---
  long rssKB = 0;
  {
      std::ifstream file("/proc/self/status");
      std::string line;
      while (std::getline(file, line)) {
          if (line.rfind("VmRSS:", 0) == 0) {
              sscanf(line.c_str(), "VmRSS: %ld kB", &rssKB);
              break;
          }
      }
  }

  // --- Get total system RAM ---
  long totalKB = 0;
  {
    std::ifstream file("/proc/meminfo");
    std::string line;
    while (std::getline(file, line)) {
      if (line.rfind("MemTotal:", 0) == 0) {
        sscanf(line.c_str(), "MemTotal: %ld kB", &totalKB);
        break;
      }
    }
  }

  RAMInfo info;
  info.usedGB  = rssKB  / (1024.0 * 1024.0);
  info.totalGB = totalKB / (1024.0 * 1024.0);
  info.percent = (totalKB > 0) ? (100.0 * rssKB / totalKB) : 0.0;
  return info;
}

#ifdef HAVE_MAGMA
magma_int_t magma_zgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaDoubleComplex **dA_array, magma_int_t* ldda, magmaDoubleComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue){

  // solve LY=B, where Y = UX
  magmablas_ztrsm_vbatched(MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit, n, nrhs, MAGMA_Z_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  // solve UX = B
  magmablas_ztrsm_vbatched(MagmaLeft, MagmaUpper, MagmaNoTrans, MagmaNonUnit, n, nrhs, MAGMA_Z_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  return 0;
}

magma_int_t magma_cgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaFloatComplex **dA_array, magma_int_t* ldda, magmaFloatComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue){
  // solve LY=B, where Y = UX
  magmablas_ctrsm_vbatched(MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit, n, nrhs, MAGMA_C_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  // solve UX = B
  magmablas_ctrsm_vbatched(MagmaLeft, MagmaUpper, MagmaNoTrans, MagmaNonUnit, n, nrhs, MAGMA_C_ONE, dA_array, ldda, dB_array, lddb, batchCount, queue );

  return 0;
}

void gpumemset(void* ptr, int value, size_t numBytes) {
  #ifdef USE_CUDA
  cudaError_t err = cudaMemset(ptr, value, numBytes);
  if (err != cudaSuccess) {
    throw gmshfem::common::Exception("CUDA memset failed: " + std::string(cudaGetErrorString(err)));
  }
  #elif defined(USE_HIP)
  hipError_t err = hipMemset(ptr, value, numBytes);
  if (err != hipSuccess) {
    throw gmshfem::common::Exception("HIP memset failed: " + std::string(hipGetErrorString(err)));
  }
  #else
  throw gmshfem::common::Exception("USE_CUDA AND USE_HIP are not defined, cannot perform GPU memset");
  #endif
}
#endif // HAVE_MAGMA

namespace gmshddm 
{
  namespace problem 
  {

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::setMagma(Magma_Scalar& dst, const PetscScalar& v) {
      if constexpr (std::is_same_v<T_Scalar, std::complex<double>>)
          dst = MAGMA_Z_MAKE(v.real(), v.imag());
      else if constexpr (std::is_same_v<T_Scalar, std::complex<float>>)
          dst = MAGMA_C_MAKE(v.real(), v.imag());
      else
          dst = v;
    };

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::setMagmaReal(Magma_Scalar& dst, double v) {
      if constexpr (std::is_same_v<T_Scalar, std::complex<double>>)
          dst = MAGMA_Z_MAKE(v, 0.0);
      else if constexpr (std::is_same_v<T_Scalar, std::complex<float>>)
          dst = MAGMA_C_MAKE(v, 0.0);
      else
          dst = static_cast<Magma_Scalar>(v);
    };


    template< class T_Scalar >
    MagmaSchurBackend<T_Scalar>::MagmaSchurBackend(int MPI_RANK, bool batchPreprocessing)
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

      if (batchPreprocessing) {
        std::cout << "Batch preprocessing enabled : will do the preprocessing in batches to reduce memory usage but it will increase the preprocessing time" << std::endl;
      } else {
        std::cout << "Batch preprocessing disabled : will do the preprocessing in one batch, this is faster but can lead to out of memory errors for large problems" << std::endl;
      }

      _batchPreprocessing = batchPreprocessing;
      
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

      _numMatrices = _mats.size();
      _ids = new unsigned[_numMatrices];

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
      _sizeINFO = _numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      size_t requiredMemory = this->_ldda * _paddedMatrixSize * _numMatrices * sizeof(Magma_Scalar) + this->_ldda * _numMatrices * sizeof(Magma_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      std::cout << "Schur memory requirements : " << std::endl;
      std::cout << this->_lddb << " (ldb) * " << this->_lddb << " (ldb) * " << _numMatrices << " (numMatrices) * " << sizeof(Magma_Scalar) << " (size of Magma_Scalar) / 1e9 = " << (size_t)this->_lddb*(size_t)this->_lddb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar)/1e9 << " GB for the Schur matrices" << std::endl;
      std::cout << " this->_lda : " << this->_lda << " _numMatrices : " << _numMatrices << std::endl;
      std::cout << " Size of Magma_Scalar : " << sizeof(Magma_Scalar) << std::endl;
      _requiredMemory += requiredMemory;
      
      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)

      //magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Magma_Scalar) );
      magma_malloc( (void**) &_dA_inv_array, _numMatrices * sizeof(Magma_Scalar*) );

      // Allocate device memory
      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_info_array, _numMatrices*sizeof(magma_int_t) );

        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        _hA_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)this->_lda*(size_t)this->_lda*(size_t)_numMatrices);
        _h_M12 = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _ASize * _numMatrices);
        size_t nnz = 0;
        size_t nnz_M21 = 0;

        // Fill the arrays
        #pragma omp parallel for
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto id = _ids[matrix_num];
          // I need 2 matrices, A and 2ikM12T, I will create 2 submatrix and construct them because otherwise it's complicated
          Mat matrixPETSC  = _mats[id].getPetsc();
          PetscInt aSize   = _ASizes[matrix_num];
          PetscInt bSize   = _BSizes[matrix_num];

          if (aSize < this->_lda) {
            for (PetscInt j = aSize; j < this->_lda; j++){
              setMagmaReal(_h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j], 1.0);
            }
          }

          PetscScalar *vals;
          const PetscInt    *ia, *ja;
          PetscInt nrows;
          PetscBool    done;

          MatSeqAIJGetArray(matrixPETSC, &vals);
          MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

          for (PetscInt row = 0; row < nrows; row++) {
            for (PetscInt kk = ia[row]; kk < ia[row+1]; kk++) {
              PetscInt col = ja[kk];
              if (row < aSize && col < aSize) {
                // --- Block A: rows [0, aSize) x cols [0, aSize) ---
                setMagma(_h_A[matrix_num * this->_lda * this->_lda + col * this->_lda + row], vals[kk]);

              } else if (row >= aSize && row < aSize + bSize && col < aSize) {
                // --- Block M12: rows [aSize, aSize+bSize) x cols [0, aSize) ---
                PetscInt local_row = row - aSize;
                setMagma(_h_M12[matrix_num * this->_ldb * this->_lda + col * this->_ldb + local_row], vals[kk]);
              }
              // Other blocks are ignored
            }
          }

          MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrixPETSC, &vals);
        }

        std::cout << " Mean matrix fill of the A matrix: " << static_cast<double>(nnz) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_lda) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;

        std::cout << " Mean matrix fill of the M12 matrix: " << static_cast<double>(nnz_M21) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_ldb) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magmablas_zlaset(MagmaFull, this->_ldda, (size_t)_paddedMatrixSize * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
          magma_zsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          //magma_zset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_zgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          magma_zgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu
          //magma_zgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          //magma_zprint_gpu(this->_ldda, this->_lda*_numMatrices, _d_A, this->_ldda, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magmablas_claset(MagmaFull, this->_ldda, (size_t)_paddedMatrixSize * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
          magma_csetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          magma_cgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          magma_cgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          // magma_dsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          // magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          // magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          // magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, _numMatrices, _queue );

          // magma_dgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, _numMatrices, _queue);
          // magma_dgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
        } else {
          // magma_dsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          // magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          // magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );

          // magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, _numMatrices, _queue );

          // magma_fgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, _numMatrices, _queue);
          // magma_fgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
        }
      }

      // I do this no matter the batch bool because I want to remove all MatSubMatrices and I need to remove the _Ds for that
      _systemMatrices = &_mats;
     
      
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
      size_t freeMem = 0.1, totalMem = 0.1;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      if (totalMem == 0)
        std::cout << "Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "MagmaSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)\n";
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
    bool MagmaSchurBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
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
      // Get the max square matrix size
      size_t position = 0;

      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      magma_imalloc_cpu(&_h_a, _numMatrices);
      magma_imalloc_cpu(&_h_b, _numMatrices);

      for (size_t i = 0; i < _numMatrices; i++){
        _AsqrdElemsStartPos.push_back(_AsqrdElems);
        _ASizes.push_back(indices[_ids[i]]);
        _h_a[i] = _ASizes[i];
        
        _ASize += indices[_ids[i]];
        _AsqrdElems += _ASizes[i] * _ASizes[i];
      }

      //std::cout << "B Sizes : ";
      // What is the size of the last matrix actually ?
      int matSize1 = 0;
      int matSize2 = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        _BsqrdElemsStartPos.push_back(_BsqrdElems);
        _ABElemsStartPos.push_back(_ABElems);
        auto matrix = _mats[_ids[i]];
        MatGetSize(matrix, &matSize1, &matSize2);
        _BSizes.push_back(matSize1 - indices[_ids[i]]);
        _BsqrdElems += _BSizes[i] * _BSizes[i];
        _ABElems += _ASizes[i] * _BSizes[i];
        _h_b[i] = _BSizes[i];
        _BSize += matSize1 - indices[_ids[i]];
      }

      // TODO : change for nopadding
      this->gflops = ( FLOPS_ZGEMV( _BSize, _BSize ) ) / 1e9 * _numMatrices; // Je crois ?
      //std::cout << std::endl;

      std::cout << "A Size : " << _ASize << " B Size : " << _BSize << std::endl;
      size_t meanASize = 0;
      size_t meanBSize = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        meanASize += _ASizes[i];
        meanBSize += _BSizes[i];
      }

      std::cout << "Mean A Size : " << meanASize / _numMatrices << " Mean B Size : " << meanBSize / _numMatrices << std::endl;

      // Get the A matrices

      //this->_lda = _ASize;
      //this->_ldda = magma_roundup(_ASize, 32);

      //_ldb = _BSize;
      //_lddb = magma_roundup(_BSize, 32);

      _paddedMatrixSize = this->_lda;

      // Allocate host memory
      _sizeINFO = _numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      std::cout << "AsqrdElems : " << _AsqrdElems << " BsqrdElems : " << _BsqrdElems << " ABElems : " << _ABElems << std::endl;

      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)

      //magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Magma_Scalar) );
      _hA_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
      magma_malloc( (void**) &_dA_inv_array, _numMatrices * sizeof(Magma_Scalar*) );

      // Allocate device memory
      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, (size_t)_AsqrdElems*(size_t)sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_info_array, _numMatrices*sizeof(magma_int_t) );

        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        _hA_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        _hX_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

        magma_imalloc(&_d_a, _numMatrices + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
        magma_imalloc(&_d_b, _numMatrices + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok

        magma_setvector(_numMatrices, sizeof(magma_int_t), _h_a, 1, _d_a, 1, _queue);
        magma_setvector(_numMatrices, sizeof(magma_int_t), _h_b, 1, _d_b, 1, _queue);

        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)_AsqrdElems);
        _h_M12 = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ABElems);
        size_t nnz = 0;
        size_t nnz_M21 = 0;

        // Fill the arrays
        #pragma omp parallel for
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto id = _ids[matrix_num];
          // I need 2 matrices, A and 2ikM12T, I will create 2 submatrix and construct them because otherwise it's complicated
          Mat matrixPETSC  = _mats[id];
          PetscInt aSize   = _ASizes[matrix_num];
          PetscInt bSize   = _BSizes[matrix_num];

          // if (aSize < this->_lda) {
          //   for (PetscInt j = aSize; j < this->_lda; j++){
          //     setMagmaReal(_h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j], 1.0);
          //   }
          // }

          PetscScalar *vals;
          const PetscInt    *ia, *ja;
          PetscInt nrows;
          PetscBool    done;

          MatSeqAIJGetArray(matrixPETSC, &vals);
          MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

          for (PetscInt row = 0; row < nrows; row++) {
            for (PetscInt kk = ia[row]; kk < ia[row+1]; kk++) {
              PetscInt col = ja[kk];
              if (row < aSize && col < aSize) {
                // --- Block A: rows [0, aSize) x cols [0, aSize) ---
                setMagma(_h_A[_AsqrdElemsStartPos[matrix_num] + col * aSize + row], vals[kk]);

              } else if (row >= aSize && row < aSize + bSize && col < aSize) {
                // --- Block M12: rows [aSize, aSize+bSize) x cols [0, aSize) ---
                PetscInt local_row = row - aSize;
                setMagma(_h_M12[_ABElemsStartPos[matrix_num] + col * bSize + local_row], vals[kk]);
              }
              // Other blocks are ignored
            }
          }

          MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrixPETSC, &vals);
        }

        std::cout << " Mean matrix fill of the A matrix: " << static_cast<double>(nnz) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_lda) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;

        std::cout << " Mean matrix fill of the M12 matrix: " << static_cast<double>(nnz_M21) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_ldb) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;
        
        gpumemset(_d_A, 0, _AsqrdElems * sizeof(T_Scalar));
        magma_setvector(_AsqrdElems, sizeof(T_Scalar), _h_A, 1, _d_A, 1, _queue);
        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        for (size_t i = 0; i < _numMatrices; i++){
          _hA_array[i] = _d_A + _AsqrdElemsStartPos[i];
        }
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hA_array, 1, _dA_array, 1, _queue);

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          //magmablas_zlaset(MagmaFull, this->_ldda, (size_t)_paddedMatrixSize * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
          //magma_zsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          //magma_zprint_gpu(_AsqrdElems, 1, _d_A, _AsqrdElems, _queue);

          //magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          //magma_zset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          magma_zgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_a, _d_info_array, _numMatrices, _queue);
          //magma_zgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu
          //magma_zgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, _numMatrices, _queue);
          //magma_zprint_gpu(this->_ldda, this->_lda*_numMatrices, _d_A, this->_ldda, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          //magmablas_claset(MagmaFull, this->_ldda, (size_t)_paddedMatrixSize * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
          //magma_csetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          //magma_cprint_gpu(_AsqrdElems, 1, _d_A, _AsqrdElems, _queue);
          //magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_cgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_a, _d_info_array, _numMatrices, _queue);
          //magma_cgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu
          //magma_cprint_gpu(_AsqrdElems, 1, _d_A, _AsqrdElems, _queue);

          // d_A looks correct here -> _dA_array thus correct and working !

        } else if constexpr(std::is_same_v<T_Scalar, double>) {

        } else {

        }
        magma_getvector(_AsqrdElems, sizeof(Magma_Scalar), _d_A, 1, _h_A, 1, _queue);
      }

      // I do this no matter the batch bool because I want to remove all MatSubMatrices and I need to remove the _Ds for that
      _systemMatricesPetsc = &_mats;
     
      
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
      size_t freeMem = 0.1, totalMem = 0.1;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      if (totalMem == 0)
        std::cout << "1 ! Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "MagmaSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)\n";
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
      size_t currPos = 0;
      
      for (size_t i = 0; i < this->_numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++) {
          interfIndices.push_back(indices[j] + currPos - _ASizes[i]);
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
        currPos += _BSizes[i] * _numRhs;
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
      _h_B = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _numRhs);
      _h_gin = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);
      _hB_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
      _hX_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
      _hgin_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

      magma_malloc( (magma_ptr*) &_d_gin, _ASize*_numMatrices*sizeof(Magma_Scalar) );
      //magma_malloc( (magma_ptr*) &_d_u, this->_ldda*_numRhs*_numMatrices*sizeof(Magma_Scalar) );

      magma_malloc( (magma_ptr*) &_d_B, _BSize * _numRhs * sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_X, _BSize * _numRhs * sizeof(Magma_Scalar) );
      
      PetscInt currA = 0;
      PetscInt currB = 0;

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
            setMagma(_h_gin[currA + j*_ASizes[i] + k], value);
          }
          for (PetscInt k = _ASizes[i]; k < m; ++k) {
            PetscScalar value;
            MatGetValue(matrix, k, j, &value);
            setMagma(_h_B[currB + j*_BSizes[i] + (k - _ASizes[i])], -value);
          }
        }
        _hB_array[i] = _d_B + currB;
        _hX_array[i] = _d_X + currB;
        _hgin_array[i] = _d_gin + currA;
        currA += _ASizes[i] * _numRhs;
        currB += _BSizes[i] * _numRhs;
      }

      //magma_free(_dX_array);


      magma_malloc( (void**) &_dgin_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
      // Malloc gin and gout

      magma_setvector(_BSize * _numRhs, sizeof(Magma_Scalar), _h_B, 1, _d_B, 1, _queue);
      magma_setvector(_ASize * _numRhs, sizeof(Magma_Scalar), _h_gin, 1, _d_gin, 1, _queue);

      magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hB_array, 1, _dB_array, 1, _queue);
      magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hX_array, 1, _dX_array, 1, _queue);
      magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hgin_array, 1, _dgin_array, 1, _queue);

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   //magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      //   magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      //   magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );

      //   magma_zsetmatrix( this->_lda, _numRhs*_numMatrices, _h_gin, this->_lda, _d_gin, this->_ldda, _queue );
      //   magma_zset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      //   //magma_zset_pointer( _du_array, _d_u, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      //   //magma_zprint_gpu(_lddb, _numRhs*_numMatrices, _d_B, _lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      //   magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      //   magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );

      //   magma_csetmatrix( this->_lda, _numRhs*_numMatrices, _h_gin, this->_lda, _d_gin, this->_ldda, _queue );
      //   magma_cset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      //   //magma_cset_pointer( _du_array, _d_u, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   //
      // } else {
      //   //
      // }

      size_t freeMem = 0.1, totalMem = 0.1;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      timer.tock();
      gmshfem::msg::info << "uploadLocalSystemRHS executed in " << timer << " s" << gmshfem::msg::endl;
      if (totalMem == 0)
        std::cout << "Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "MagmaSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)\n";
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
      _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _numRhs);
      magma_getvector(_BSize * _numRhs, sizeof(Magma_Scalar), _d_X, 1, _h_X, 1, _queue);
      // Fetch array from device
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   magma_dgetmatrix(_lddx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else {
      //   magma_sgetmatrix(_lddx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // }
      size_t currPos = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = _ASizes[i]; j < n; ++j) {
          // Could be switched with a single copy per column
          petscArray[j] = PetscScalar(_h_X[currPos + (j - _ASizes[i])].x, _h_X[currPos + (j - _ASizes[i])].y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
        currPos += _BSizes[i];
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
      magma_getvector(_BSize * _numRhs, sizeof(Magma_Scalar), _d_X, 1, _h_X, 1, _queue);
      std::cout << "_lddx : " << _lddx << " _BSize : " << _BSize << " _numRhs : " << _numRhs << " _numMatrices : " << _numMatrices << " _ldx : " << _ldx << std::endl;
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   magma_dgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else {
      //   magma_sgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // }
      // Deal with the padding
      size_t currPos = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt.at(_ids[i]); // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = _ASizes[i]; k < m; ++k) {
            // Could be switched with a single copy per column
            MatSetValue(matrix, k, j, PetscScalar(_h_X[currPos + j*_ldx + (k - _ASizes[i])].x, _h_X[currPos + j*_ldx + (k - _ASizes[i])].y) , INSERT_VALUES);
          }
        }
        currPos += _BSizes[i];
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

      size_t freeMem = 0, totalMem = 0.1;
      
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
        magma_malloc( (magma_ptr*) &_d_Mult, _ABElems *sizeof(Magma_Scalar) );
        _h_Mult_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        _hE_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        magma_malloc( (void**) &_d_Mult_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dE_array,    _numMatrices * sizeof(Magma_Scalar*) );

        magma_imalloc_cpu(&h_incx, _numMatrices);
        magma_imalloc_cpu(&h_incy, _numMatrices);
        
        magma_imalloc(&d_incx, _numMatrices+1);
        magma_imalloc(&d_incy, _numMatrices+1);

        _h_Mult = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ABElems); // HMult c'est M21
        //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Magma_Scalar) );
        
        std::cout << "Allocation done" << std::endl;
        // Fill the arrays
        size_t sparseCount = 0;
        size_t currPos = 0;
        
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          h_incx[matrix_num] = 1;
          h_incy[matrix_num] = 1;
          auto matrix  = rhsMatricesSparsified.at(_ids[matrix_num]);
          PetscInt m   = _ASizes[matrix_num];
          PetscInt n   = _BSizes[matrix_num];

          Magma_Scalar* dst = _h_Mult + currPos;

          // Get raw CSR arrays — no allocation, no copy
          PetscScalar  *vals;
          const PetscInt *ia, *ja;
          PetscInt nrows;
          PetscBool done;

          MatSeqAIJGetArray(matrix, &vals);
          MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE,&nrows, &ia, &ja, &done);

          // Scatter only the block [0..m) x [0..n) directly into h_Mult
          // col-major layout for MAGMA: dst[col * lda + row]
          for (PetscInt row = 0; row < m; row++) {
            for (PetscInt kk = ia[row]; kk < ia[row+1]; kk++) {
              PetscInt col = ja[kk];
              if (col >= n) break; // cols are sorted; skip outside block
              setMagma(dst[col * _ASizes[matrix_num] + row], vals[kk]);
            }
          }
          currPos += m * n;

          MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrix, &vals);
        }

        magma_setvector(_numMatrices, sizeof(magma_int_t), h_incx, 1, d_incx, 1, _queue);
        magma_setvector(_numMatrices, sizeof(magma_int_t), h_incy, 1, d_incy, 1, _queue);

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
        std::cout << "_ABElems : " << _ABElems << std::endl;

        currPos = 0;
        for (size_t i = 0; i < _numMatrices; ++i) {
          _h_Mult_array[i] = _d_Mult + currPos;
          currPos += _ASizes[i] * _BSizes[i];
        }

        // Je vais utiliser B pour stocker "C"
        gpumemset(_d_Mult, 0, _ABElems * sizeof(Magma_Scalar));
        magma_setvector(_ABElems, sizeof(Magma_Scalar), _h_Mult, 1, _d_Mult, 1, _queue);
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _h_Mult_array, 1, _d_Mult_array, 1, _queue);

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          //magmablas_zlaset(MagmaFull, this->_ldda, _ldb*_numMatrices, MAGMA_Z_MAKE(0.0,0.0), MAGMA_Z_MAKE(0.0,0.0), _d_Mult, this->_ldda, _queue);
          // magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
          // magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_b, _dA_array, _d_a, _d_Mult_array, _d_a, _d_info_array, this->_numMatrices, _queue);
          // OK
          //magma_zgetmatrix(this->_lda, (size_t)_ldb*(size_t)_numMatrices, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          // magmablas_claset(MagmaFull, this->_ldda, _ldb*_numMatrices, MAGMA_C_MAKE(0.0,0.0), MAGMA_C_MAKE(0.0,0.0), _d_Mult, this->_ldda, _queue);
          // magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
          // magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_b, _dA_array, _d_a, _d_Mult_array, _d_a, _d_info_array, this->_numMatrices ,_queue);
          //magma_cgetmatrix(this->_lda, (size_t)_ldb*(size_t)_numMatrices, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }

        magma_getvector(_ABElems, sizeof(Magma_Scalar), _d_Mult, 1, _h_Mult, 1, _queue);
        
        //magma_free(_d_Mult);
        magma_free(_d_A);
        
        magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );
        //magma_malloc( (void**) &_dM21_array, _numMatrices * sizeof(Magma_Scalar*) );

        std::cout << "Allocating : " << ((size_t)this->_ldb*(size_t)_numMatrices*(size_t)sizeof(magma_int_t) + _lddb * _ldb * _numMatrices * sizeof(Magma_Scalar) + 2 * _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar)) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

        magma_malloc( (magma_ptr*) &_d_ipiv, (size_t)this->_ldb*(size_t)_numMatrices*(size_t)sizeof(magma_int_t) );
        magma_malloc( (magma_ptr*) &_d_A, _BsqrdElems * sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_X, _ABElems * sizeof(Magma_Scalar) );

        gpumemset(_d_A, 0, _BsqrdElems * sizeof(Magma_Scalar));
        gpumemset(_d_X, 0, _ABElems * sizeof(Magma_Scalar));

        currPos = 0;
        size_t currPos2 = 0;

        for (size_t i = 0; i < _numMatrices; ++i) {
          _hA_array[i] = _d_A + currPos;
          _hX_array[i] = _d_X + currPos2;
          currPos += _BSizes[i] * _BSizes[i];y
          
          currPos2 += _BSizes[i] * _ASizes[i];
        }

        //magma_setvector(_BsqrdElems, sizeof(Magma_Scalar), _h_A, 1, _d_A, 1, _queue);
        magma_setvector(_ABElems, sizeof(Magma_Scalar), _h_M12, 1, _d_X, 1, _queue);
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hA_array, 1, _dA_array, 1, _queue);
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hX_array, 1, _dX_array, 1, _queue);

        //magma_malloc( (magma_ptr*) &_d_M21, _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar) );;

        // Write to _hMult to save it for final solution !

        // B -> A^-1 * M21
        // A -> A^-1 -> Reutiliser pour T ig ? -> Realloc en BxB
        // Mult -> M21 -> peux désallouer trql
        // X -> 2ikM12

        // Cursed shit to use less VRAM : 
        // I'll split the gemm into two computation to reduce the peak VRAM consumption at the cost of more RAM used -> need to use less RAM because LUMI is not cool >:(
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          // magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
          // magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
          // magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, _numMatrices, _queue );
          // magma_zsetmatrix(_ldb, (size_t)this->_lda * (size_t)_numMatrices, _h_M12, _ldb, _d_X, _lddb, _queue);;
          // magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          
          //magma_zset_pointer( _dM21_array, _d_M21, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );

          magmablas_zgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_b, _d_a, MAGMA_Z_MAKE(1.0,0.0), _dX_array, _d_b, _d_Mult_array, _d_a, MAGMA_Z_MAKE(0.0,0.0),  _dA_array, _d_b, _numMatrices, _queue);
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
          // magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
          // magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
          // magma_cset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, _numMatrices, _queue );
          // magma_csetmatrix(_ldb, (size_t)this->_lda * (size_t)_numMatrices, _h_M12, _ldb, _d_X, _lddb, _queue);

          //magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*(size_t)this->_lda, _numMatrices, _queue );

          magmablas_cgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_b, _d_a, MAGMA_C_MAKE(1.0,0.0), _dX_array, _d_b, _d_Mult_array, _d_a, MAGMA_C_MAKE(0.0,0.0),  _dA_array, _d_b, _numMatrices, _queue);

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
        magma_malloc( (magma_ptr*) &_d_E, _BsqrdElems * sizeof(Magma_Scalar) );

        _hE_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

        _h_E = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BsqrdElems);

        currPos = 0;

        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto matrix = rhsMatricesSparsified[_ids[matrix_num]]; // Make sure that the order is correct
          //std::cout << "Full matrix:" << std::endl;
          PetscInt aSize  = _ASizes[matrix_num];
          PetscInt bSize  = _BSizes[matrix_num];

          PetscInt m, n; // m = number of rows, n = number of columns

          PetscScalar *vals;
          const PetscInt    *ia, *ja;
          PetscInt nrows;
          PetscBool    done;
          MatSeqAIJGetArray(matrix, &vals);
          MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

          // Block E: rows [aSize, aSize+bSize) x cols [0, bSize)
          for (PetscInt row = aSize; row < aSize + bSize; row++) {
            PetscInt local_row = row - aSize;
            for (PetscInt kk = ia[row]; kk < ia[row+1]; kk++) {
              PetscInt col = ja[kk];
              if (col >= bSize) break; // cols are sorted; nothing further is in-block
              setMagma(_h_E[currPos + col * bSize + local_row], vals[kk]);
            }
          }

          currPos += bSize * bSize;

          MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrix, &vals);
        }

        gpumemset(_d_E, 0, _BsqrdElems * sizeof(Magma_Scalar));
        magma_setvector(_BsqrdElems, sizeof(Magma_Scalar), _h_E, 1, _d_E, 1, _queue);
        free(_h_E);
        currPos = 0;
        for (size_t i = 0; i < _numMatrices; ++i) {
          _hE_array[i] = _d_E + currPos;
          currPos += _BSizes[i] * _BSizes[i];
        }
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hE_array, 1, _dE_array, 1, _queue);
        // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        //   //magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_E, this->_lddb, _queue);
        //   magma_zsetmatrix( this->_ldb, _ldb*_numMatrices, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
        //   free(_h_E);
        //   magma_zset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, _numMatrices, _queue );
        // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        //   magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_E, this->_lddb, _queue);
        //   magma_csetmatrix( this->_ldb, _ldb*_numMatrices, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
        //   free(_h_E);
        //   magma_cset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, _numMatrices, _queue );
        // }

        _h_D = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BsqrdElems);
        size_t nnz_D = 0;
        std::vector<size_t> positions(_numMatrices, 0);
        currPos = 0;
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          positions[matrix_num] = currPos;
          currPos += _BSizes[matrix_num] * _BSizes[matrix_num];
        }

        #pragma omp parallel for
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto id = _ids[matrix_num];
          auto matrix = (*_systemMatricesPetsc)[id];
          PetscInt aSize             = _ASizes[matrix_num];
          PetscInt bSize             = _BSizes[matrix_num];
          
          // if (bSize < this->_ldb) {
          //   for (PetscInt j = bSize; j < this->_ldb; j++) {
          //     setMagmaReal(_h_D[positions[matrix_num] + j * bSize + j], 1.0);
          //   }
          // }

          PetscScalar *vals;
          const PetscInt    *ia, *ja;
          PetscInt           nrows;
          PetscBool          done;

          MatSeqAIJGetArray(matrix, &vals);
          MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE,&nrows, &ia, &ja, &done);

          for (PetscInt row = aSize; row < aSize + bSize; row++) {
            for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
              PetscInt col = ja[kk];
              if (col < aSize)          continue;
              if (col >= aSize + bSize) break;

              setMagma(_h_D[positions[matrix_num] + (col - aSize) * bSize + (row - aSize)], vals[kk]);
            }
          }

          MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrix, &vals);
        }


        std::cout << "Mean fill-in of D : " << (double)nnz_D / (double)(_ldb * _ldb * _numMatrices) * 100 << " %" << std::endl;
        
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magmablas_zgeadd_vbatched(_d_b, _d_b, MAGMA_Z_MAKE(-1.0,0.0), _dE_array, _d_b, _dA_array, _d_b, _numMatrices, _queue);
          
          magma_free(_dE_array);
          magma_free(_d_E);
          //magma_free(_d_D); // 942
          magma_malloc( (magma_ptr*) &_d_D, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          magma_setvector(_BsqrdElems, sizeof(Magma_Scalar), _h_D, 1, _d_D, 1, _queue);
          _hD_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

          currPos = 0;
          for (size_t i = 0; i < _numMatrices; ++i) {
            _hD_array[i] = _d_D + positions[i];
            currPos += _BSizes[i] * _BSizes[i];
          }

          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hD_array, 1, _dD_array, 1, _queue);

          // magma_zsetmatrix( this->_ldb, this->_ldb*_numMatrices, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
          // magma_zset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );

          magma_zgetrf_nopiv_vbatched( _d_b, _d_b, _dD_array, _d_b, _d_info_array, _numMatrices, _queue);

          magma_getvector(_BsqrdElems, sizeof(Magma_Scalar), _d_D, 1, _h_D, 1, _queue);
          //magma_zgetmatrix(this->_ldb, this->_ldb*_numMatrices, _d_D, this->_lddb, _h_D, this->_ldb, _queue); // h_A has Alu
          
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, _dD_array, _d_b, _dA_array,_d_b, _d_info_array, this->_numMatrices ,_queue);
          magma_zdscal(_BsqrdElems, -1.0, _d_A, 1, _queue);
          magma_free(_d_D);
          
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magmablas_cgeadd_vbatched(_d_b, _d_b, MAGMA_C_MAKE(-1.0,0.0), _dE_array, _d_b, _dA_array, _d_b, _numMatrices, _queue);

          magma_free(_dE_array);
          magma_free(_d_E);
          //magma_free(_d_D); // 942
          magma_malloc( (magma_ptr*) &_d_D, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          magma_setvector(_BsqrdElems, sizeof(Magma_Scalar), _h_D, 1, _d_D, 1, _queue);
          _hD_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

          currPos = 0;
          for (size_t i = 0; i < _numMatrices; ++i) {
            _hD_array[i] = _d_D + positions[i];
            currPos += _BSizes[i] * _BSizes[i];
          }

          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hD_array, 1, _dD_array, 1, _queue);

          // magma_zsetmatrix( this->_ldb, this->_ldb*_numMatrices, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
          // magma_zset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );

          magma_cgetrf_nopiv_vbatched( _d_b, _d_b, _dD_array, _d_b, _d_info_array, _numMatrices, _queue);

          magma_getvector(_BsqrdElems, sizeof(Magma_Scalar), _d_D, 1, _h_D, 1, _queue);
          //magma_zgetmatrix(this->_ldb, this->_ldb*_numMatrices, _d_D, this->_lddb, _h_D, this->_ldb, _queue); // h_A has Alu
          
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, _dD_array, _d_b, _dA_array, _d_b, _d_info_array, this->_numMatrices ,_queue);
          magma_csscal(_BsqrdElems, -1.0, _d_A, 1, _queue);
          magma_free(_d_D);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {

        } else {

        }
      } else {
        // Allocate the schur array on the gpu ?

        // HSchur will be used for all tem storage
        // As such it need to be big enough for the biggest (and last) batch !
        // So I need to to allocate the "last" batch to have enough size for the temp allocations

        
        // Will probably remove them since I also need to cut down on RAM usage
        //_h_A_inv = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_lda * this->_lda * _numMatrices);
        //_h_D_inv = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_ldb * this->_ldb * _numMatrices);
        // Split the computation of the Schur complement into multiple (how much ?) batches 
        _numberOfPreproBatches = 6; // Semble legit mais je dois trouver un heuristique pour que le peak de memoire soit inférieur à la mémoire lors des
        // Allocate all GPU arrays (That I will reuse for each batch) -> Not sure actally ? Less memory is needed if I realloc it each time but it WILL be slower
        // I'll try first to realloc then optimise if needed
        _preproBatchSizes.resize(_numberOfPreproBatches);
        size_t rest = _numMatrices % _numberOfPreproBatches;

        _maxBatchSize = 0;

        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          if (batch_num < rest) {
            _preproBatchSizes[batch_num] = _numMatrices / _numberOfPreproBatches + 1;
          } else {
            _preproBatchSizes[batch_num] = _numMatrices / _numberOfPreproBatches;
          }
        }

        _maxBatchSize = _preproBatchSizes[0]; // If there is a remainder, the first batches will be bigger by one matrix, so I can just take the first one to get the max batch size

        size_t mem1 = _maxBatchSize * _ldb * _ldb;
        size_t mem2 = _maxBatchSize * (this->_lda * this->_lda);
        size_t schurSize = 0;
        size_t lastBatchMem;
        if (mem1 > mem2) {
          _h_Schur = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), this->_ldb * this->_ldb * _numMatrices);
          lastBatchMem = mem1;
        } else {
          for (size_t batch_num = 0; batch_num < _numberOfPreproBatches - 1; batch_num++){
            schurSize += _preproBatchSizes[batch_num] * _ldb * _ldb;
            // The last prepro batch mem pool will be use for the temp memory allocations !
          }
          _h_Schur = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), schurSize + mem2);
          lastBatchMem = mem2;
          std::cout << "Schur array allocated on CPU with size " << (schurSize + mem2) * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;
        }
        std::cout << "Or " << (this->_ldb * this->_ldb * _numMatrices * sizeof(Magma_Scalar)) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;
        
        size_t batch_start = 0;
        size_t batch_end = 0;
        size_t currBatchSize;

        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          currBatchSize = _preproBatchSizes[batch_num];
          batch_end = batch_start + _preproBatchSizes[batch_num];
          std::cout << "Processing batch " << batch_num + 1 << " / " << _numberOfPreproBatches << " (matrices " << batch_start << " to " << batch_end - 1 << ")" << std::endl;
          std::cout << "The current batch size is " << currBatchSize << " and the maximum batch size is " << _maxBatchSize << std::endl;
          magma_malloc( (magma_ptr*) &_d_A, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
          magma_malloc( (magma_ptr*) &_d_info_array, currBatchSize*sizeof(magma_int_t) );

          magma_malloc( (void**) &_dA_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dX_array,    currBatchSize * sizeof(Magma_Scalar*) );

          _h_A = _h_Schur + batch_start * this->_ldb * this->_ldb;

          size_t nnz = 0;
          size_t nnz_M21 = 0;
          _rhsMatrices = &rhsMatricesSparsified; // Make sure that the order is correct
          // Fill the arrays
          // This is SLOW AF !
          // How could I fix this ???
          // pragma omp DOES NOT WORK ? ? ? ? ? ? ? ? ? ?? ? ? ? ?? ? ?  Fuck PETSc
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            Mat      matrixPETSC       = (*_systemMatricesPetsc)[id];
            PetscInt aSize             = _ASizes[global_matrix_num];
            PetscInt bSize             = _BSizes[global_matrix_num];

            if (aSize < this->_lda) {
              for (PetscInt j = aSize; j < this->_lda; j++) {
                setMagmaReal(_h_A[matrix_num * this->_lda * this->_lda + j * this->_lda + j], 1.0);
              }
            }
            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < nrows; row++) {
              if (row >= aSize + bSize) break; // nothing below interests us

              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (row < aSize && col < aSize) {
                  setMagma(_h_A[matrix_num * this->_lda * this->_lda + col * this->_lda + row], vals[kk]);
                } else if (row >= aSize && col < aSize) {
                  //setMagma(_h_M12[matrix_num * this->_ldb * this->_lda+ col * this->_ldb + (row - aSize)], vals[kk]);
                }
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
          }

          // for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
          //   size_t global_matrix_num = batch_start + matrix_num;
          //   size_t id = _ids[global_matrix_num];
          //   auto matrix = (*_systemMatrices)[id]; // Make sure that the order is correct
          //   Mat matrixPETSC = matrix.getPetsc();
          //   IS is_a;
          //   IS is_2ik_row;
          //   ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_a); // 0 -> ASize
          //   ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize
          //   MatCreateSubMatrix(matrixPETSC, is_2ik_row, is_2ik_row, MAT_INITIAL_MATRIX, &_Ds[global_matrix_num]);
          // }

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magmablas_zlaset(MagmaFull, this->_ldda, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
            magma_zsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            //magma_zset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            
            magma_zgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            //magma_zgetmatrix(this->_lda, this->_lda*currBatchSize, _d_A, this->_ldda, _h_A_inv + batch_start * this->_lda * this->_lda, this->_lda, _queue); // h_A has Alu
            
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magmablas_claset(MagmaFull, this->_ldda, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
            magma_csetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_cgetrf_nopiv_batched( this->_lda, this->_lda, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            //magma_cgetmatrix(this->_lda, this->_lda*currBatchSize, _d_A, this->_ldda, _h_A_inv + batch_start * this->_lda * this->_lda, this->_lda, _queue); // h_A has Alu

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            // magma_dsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            // magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            // magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            // magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, currBatchSize, _queue );

            // magma_dgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, currBatchSize, _queue);
            // magma_dgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
          } else {
            // magma_dsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A, this->_lda, _d_A, this->_ldda, _queue );
            // magma_dset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            // magma_dset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            // magma_iset_pointer( _d_ipiv_array, _d_ipiv, 1, 0, 0, this->_lda, currBatchSize, _queue );

            // magma_fgetrf_batched( this->_lda, this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _d_info_array, currBatchSize, _queue);
            // magma_fgetri_outofplace_batched( this->_lda, _dX_array, this->_ldda, _d_ipiv_array, _dA_array, this->_ldda, _d_info_array, currBatchSize, _queue);
          }

          // Correct untill here

          magma_malloc( (magma_ptr*) &_d_Mult, this->_ldda*_ldb*currBatchSize*sizeof(Magma_Scalar) );
          magma_malloc( (void**) &_d_Mult_array,    currBatchSize * sizeof(Magma_Scalar*) );

          magma_malloc( (void**) &_dE_array,    currBatchSize * sizeof(Magma_Scalar*) );

          memset(_h_A, 0, sizeof(Magma_Scalar) * this->_lda * this->_lda * currBatchSize); // I can reuse h_A for the multiplication, so I need to set it to zero since it's not fully overwritten in the next step
          _h_Mult = _h_Schur + batch_start * this->_ldb * this->_ldb;
          //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Magma_Scalar) );

          // Fill the arrays
          size_t sparseCount = 0;
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto matrix = rhsMatricesSparsified[_ids[global_matrix_num]]; // Make sure that the order is correct
            //std::cout << "Full matrix:" << std::endl;
            PetscInt aSize             = _ASizes[global_matrix_num];
            PetscInt bSize             = _BSizes[global_matrix_num];
            
            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;

            MatSeqAIJGetArray(matrix, &vals);
            MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < aSize; row++) {
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (col >= bSize) break; // cols sorted, nothing further in block
                setMagma(_h_Mult[matrix_num * this->_lda * this->_ldb + col * this->_lda + row], vals[kk]);
              }
            }

            MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrix, &vals);
          }
          
          //magma_malloc( (magma_ptr*) &_d_B, this->_ldda*_ldb*currBatchSize*sizeof(Magma_Scalar) );

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magmablas_zlaset(MagmaFull, this->_ldda, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue);
            magma_zsetmatrix( this->_lda, _ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );
            //magma_zset_pointer( _dB_array, _d_B, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );

            //magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _ASize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dA_array, this->_ldda, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dB_array, this->_ldda, currBatchSize, _queue);
            magma_zgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            // OK
            // This is A^-1 * P -> I'll have to recompute it at the end ? Bruh
            //magma_zgetmatrix(this->_lda, (size_t)_ldb*(size_t)currBatchSize, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magmablas_claset(MagmaFull, this->_ldda, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue);
            magma_csetmatrix( this->_lda, _ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );
            magma_cgetrs_nopiv_batched(magma_trans_t::MagmaNoTrans, _ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            //magma_cgetmatrix(this->_lda, (size_t)_ldb*(size_t)currBatchSize, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }
          memset(_h_Mult, 0, sizeof(Magma_Scalar) * (unsigned long long)this->_lda * (unsigned long long)_BSize * (unsigned long long)currBatchSize );
          
          //magma_free(_d_Mult);
          magma_free(_d_A);
          
          //magma_malloc( (void**) &_dM21_array, currBatchSize * sizeof(Magma_Scalar*) );

          std::cout << "Allocating : " << ((size_t)this->_ldb*(size_t)currBatchSize*(size_t)sizeof(magma_int_t) + _lddb * _ldb * currBatchSize * sizeof(Magma_Scalar) + 2 * _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar)) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

          magma_malloc( (magma_ptr*) &_d_ipiv, (size_t)this->_ldb*(size_t)currBatchSize*(size_t)sizeof(magma_int_t) );
          magma_malloc( (magma_ptr*) &_d_A, _lddb * _ldb * currBatchSize * sizeof(Magma_Scalar) );
          magma_malloc( (magma_ptr*) &_d_X, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );

          _h_M12 = _h_Schur + batch_start * this->_ldb * this->_ldb;
          
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            Mat      matrixPETSC       = (*_systemMatricesPetsc)[id];
            PetscInt aSize             = _ASizes[global_matrix_num];
            PetscInt bSize             = _BSizes[global_matrix_num];

            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < nrows; row++) {
              if (row >= aSize + bSize) break; // nothing below interests us

              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (row < aSize && col < aSize) {
                  //setMagma(_h_A[matrix_num * this->_lda * this->_lda + col * this->_lda + row], vals[kk]);
                } else if (row >= aSize && col < aSize) {
                  setMagma(_h_M12[matrix_num * this->_ldb * this->_lda+ col * this->_ldb + (row - aSize)], vals[kk]);
                }
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
          }
          
          //magma_malloc( (magma_ptr*) &_d_M21, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
            magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
            magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, currBatchSize, _queue );
            magma_zsetmatrix(_ldb, (size_t)this->_lda * (size_t)currBatchSize, _h_M12, _ldb, _d_X, _lddb, _queue);;
            magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*this->_lda, currBatchSize, _queue );

            magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dX_array, _lddb, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dA_array, _lddb, currBatchSize, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
            magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
            magma_cset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, currBatchSize, _queue );
            magma_csetmatrix(_ldb, (size_t)this->_lda * (size_t)currBatchSize, _h_M12, _ldb, _d_X, _lddb, _queue);
            magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*(size_t)this->_lda, currBatchSize, _queue );

            magmablas_cgemm_batched(MagmaNoTrans, MagmaNoTrans, _BSize, _BSize, _ASize, MAGMA_C_MAKE(1.0,0.0), _dX_array, _lddb, _d_Mult_array, this->_ldda, MAGMA_C_MAKE(0.0,0.0),  _dA_array, _lddb, currBatchSize, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }
          Magma_Scalar* schurBatch = _h_Schur + batch_start * this->_ldb * this->_ldb;
          memset(schurBatch, 0, sizeof(Magma_Scalar) * this->_lda * this->_ldb * currBatchSize);
          magma_free(_d_Mult);
          magma_free(_d_X);

          magma_malloc( (void**) &_dD_array, currBatchSize * sizeof(Magma_Scalar*) );
          //magma_malloc( (void**) &_dD_inv_array, currBatchSize * sizeof(Magma_Scalar*) );

          magma_malloc( (magma_ptr*) &_d_E, this->_lddb*_ldb*currBatchSize*sizeof(Magma_Scalar) );

          //_h_E = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _BSize * currBatchSize);
          _h_E = _h_Schur + batch_start * this->_ldb * this->_ldb; // I can directly write the schur complement in the right place in h_Schur to save some memory since I won't need h_E after that
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto matrix = rhsMatricesSparsified[_ids[global_matrix_num]]; // Make sure that the order is correct
            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrix, &vals);
            MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = _ASizes[global_matrix_num]; row < nrows; ++row) {
              PetscInt local_row = row - _ASizes[global_matrix_num];
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                PetscInt col = ja[kk];
                if (col >= _BSizes[global_matrix_num]) break; // cols are sorted; nothing further is in-block
                setMagma(_h_E[matrix_num * this->_ldb * this->_ldb + col * this->_ldb + local_row], vals[kk]);
              }
            }
            MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrix, &vals);
          }

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_E, this->_lddb, _queue);
            magma_zsetmatrix( this->_ldb, _ldb*currBatchSize, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
            //free(_h_E);
            magma_zset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, currBatchSize, _queue );
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_E, this->_lddb, _queue);
            magma_csetmatrix( this->_ldb, _ldb*currBatchSize, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
            //free(_h_E);
            magma_cset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, currBatchSize, _queue );
          }

          _h_D = _h_Schur + batch_start * this->_ldb * this->_ldb;
          memset(_h_D, 0, _ldb * _ldb * currBatchSize * sizeof(Magma_Scalar)); 
          size_t nnz_D = 0;
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            size_t id = _ids[global_matrix_num];
            Mat matrixPETSC = (*_systemMatricesPetsc)[id];
            PetscInt aSize = _ASizes[global_matrix_num];
            PetscInt bSize = _BSizes[global_matrix_num];

            if (bSize < this->_ldb) {
              for (PetscInt j = bSize; j < this->_ldb; j++)
                setMagmaReal(_h_D[matrix_num * this->_ldb * this->_ldb + j * this->_ldb + j], 1.0);
            }

            PetscScalar *vals;
            const PetscInt *ia, *ja;
            PetscInt nrows;
            PetscBool done;

            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

            for (PetscInt row = aSize; row < aSize + bSize; row++) {
              PetscInt local_row = row - aSize;
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (col < aSize) continue;
                if (col >= aSize + bSize) break;
                setMagma(_h_D[matrix_num * this->_ldb * this->_ldb + (col - aSize) * this->_ldb + local_row], vals[kk]);
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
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
            //
          } else {
            //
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
          //free(_h_A);
          //free(_h_D);
          //free(_h_M12);
        }
        magma_malloc( (magma_ptr*) &_d_A, _lddb * _ldb * _numMatrices * sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_ipiv, (size_t)this->_ldb*(size_t)_numMatrices*(size_t)sizeof(magma_int_t) );
        if constexpr (std::is_same_v<T_Scalar, std::complex<double>>) {
          magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
          magma_zsetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_Schur, this->_ldb, _d_A, this->_lddb, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
          magma_csetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_Schur, this->_ldb, _d_A, this->_lddb, _queue);
        }
        free(_h_Schur);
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
      

      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      if (totalMem == 0)
        std::cout << "UploadRHSMatrix : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "UploadRHSMatrix : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      timer.tock();
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)\n";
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

      size_t freeMem = 0.1, totalMem = 0.1;

      // Actually ... we need to compute the first U thanks to A^-1 (only and not A^-1*M21) 
      //_d_gin -> has g_in
      // We'll put u in _d_u duh

      magma_imalloc_cpu(&_h_nrhs, _numMatrices);

      for (size_t i = 0; i < _numMatrices; i++) {
        _h_nrhs[i] = _numRhs;
      }
      
      magma_imalloc(&_d_nrhs, _numMatrices + 1);
      magma_setvector(_numMatrices, sizeof(magma_int_t), _h_nrhs, 1, _d_nrhs, 1, _queue);

      // TODO BATCH PROCESS THIS !!! Otherwise the saving in memory is basically useless

      if(!_batchPreprocessing) {
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          //magma_free(_d_A_inv); 1076
          magma_malloc( (magma_ptr*) &_d_A_inv, _AsqrdElems * sizeof(T_Scalar) );
          gpumemset(_d_A_inv, 0, _AsqrdElems * sizeof(T_Scalar));
          magma_setvector(_AsqrdElems, sizeof(Magma_Scalar), _h_A, 1, _d_A_inv, 1, _queue);
          //magma_zsetmatrix(this->_lda, this->_lda * _numMatrices, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
          //magma_zprint( this->_lda, this->_lda, _h_A, this->_lda);
          magma_free_cpu(_h_A);
          size_t currPos = 0;
          _hA_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          for (size_t i = 0; i < _numMatrices; i++) {
            _hA_inv_array[i] = _d_A_inv + currPos;
            currPos += _ASizes[i] * _ASizes[i];
          }
          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hA_inv_array, 1, _dA_inv_array, 1, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_inv_array, _d_a, _dgin_array, _d_a, _d_info_array, this->_numMatrices ,_queue);
          //magma_zgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, this->_numMatrices,_queue);
          magma_free(_d_A_inv);
          
          magma_malloc( (magma_ptr*) &_d_D_inv, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          gpumemset(_d_D_inv, 0, _BsqrdElems * sizeof(Magma_Scalar));
          magma_setvector(_BsqrdElems, sizeof(Magma_Scalar), _h_D, 1, _d_D_inv, 1, _queue);
          //magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_D_inv, this->_lddb, _queue);
          //magma_zsetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
          //magma_zprint( this->_ldb, this->_ldb, _h_D, this->_ldb);
          magma_free_cpu(_h_D);

          magma_malloc( (magma_ptr*) &_d_M12, _ABElems * sizeof(Magma_Scalar) );

          _hD_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          _hM12_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          currPos = 0;
          size_t currPosM12 = 0;
          for (size_t i = 0; i < _numMatrices; i++) {
            _hD_inv_array[i] = _d_D_inv + currPos;
            _hM12_array[i] = _d_M12 + currPosM12;
            currPos += _BSizes[i] * _BSizes[i];
            currPosM12 += _BSizes[i] * _ASizes[i];
          }

          magma_malloc( (void**) &_dD_inv_array, _numMatrices * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );

          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hD_inv_array, 1, _dD_inv_array, 1, _queue);
          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hM12_array, 1, _dM12_array, 1, _queue);

          //magma_zset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );
          //magma_free(_d_M12); 1113
          
          magma_setvector(_ABElems, sizeof(Magma_Scalar), _h_M12, 1, _d_M12, 1, _queue);
          //magma_zsetmatrix(this->_ldb, this->_lda * _numMatrices, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
          free(_h_M12);
          //magma_zset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_a, _dD_inv_array, _d_b, _dM12_array, _d_b, _d_info_array, this->_numMatrices ,_queue);
          magma_free(_d_D_inv);

          magmablas_zgemm_vbatched(
            magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
            _d_b, _d_nrhs, _d_a,
            MAGMA_Z_MAKE(-1.0, 0.0),
            _dM12_array, _d_b, _dgin_array,
            _d_a, MAGMA_Z_MAKE(0.0, 0.0),
            _dX_array, _d_b,
            _numMatrices, _queue
          );

          #ifdef USE_CUDA
          cudaMemGetInfo(&freeMem, &totalMem);
          #endif
          #ifdef USE_HIP
          hipMemGetInfo(&freeMem, &totalMem);
          #endif
          if (totalMem == 0)
            std::cout << "FactAndSolve : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
          else
            std::cout << "FactAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
          RAMInfo ram = getRAMInfo();
          std::cout << std::fixed << std::setprecision(2);
          std::cout << "RAM usage : " << ram.usedGB  << " GB"
          << " / "          << ram.totalGB << " GB"
          << " ("           << ram.percent << "%)\n";
          magma_free(_d_M12);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          //magma_free(_d_A_inv); 1076
          magma_malloc( (magma_ptr*) &_d_A_inv, _AsqrdElems*(size_t)sizeof(Magma_Scalar) );
          gpumemset(_d_A_inv, 0, _AsqrdElems * sizeof(Magma_Scalar));
          magma_setvector(_AsqrdElems, sizeof(Magma_Scalar), _h_A, 1, _d_A_inv, 1, _queue);
          //magma_zsetmatrix(this->_lda, this->_lda * _numMatrices, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
          //magma_zprint( this->_lda, this->_lda, _h_A, this->_lda);
          magma_free_cpu(_h_A);
          size_t currPos = 0;
          _hA_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          for (size_t i = 0; i < _numMatrices; i++) {
            _hA_inv_array[i] = _d_A_inv + currPos;
            currPos += _ASizes[i] * _ASizes[i];
          }
          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hA_inv_array, 1, _dA_inv_array, 1, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_inv_array, _d_a, _dgin_array, _d_a, _d_info_array, this->_numMatrices ,_queue);
          //magma_zgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, this->_numMatrices,_queue);
          magma_free(_d_A_inv);
          
          magma_malloc( (magma_ptr*) &_d_D_inv, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          gpumemset(_d_D_inv, 0, _BsqrdElems * sizeof(Magma_Scalar));
          magma_setvector(_BsqrdElems, sizeof(Magma_Scalar), _h_D, 1, _d_D_inv, 1, _queue);
          //magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_D_inv, this->_lddb, _queue);
          //magma_zsetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
          //magma_zprint( this->_ldb, this->_ldb, _h_D, this->_ldb);
          magma_free_cpu(_h_D);

          magma_malloc( (magma_ptr*) &_d_M12, _ABElems * sizeof(Magma_Scalar) );
          
          _hD_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          _hM12_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          currPos = 0;
          size_t currPosM12 = 0;
          for (size_t i = 0; i < _numMatrices; i++) {
            _hD_inv_array[i] = _d_D_inv + currPos;
            _hM12_array[i] = _d_M12 + currPosM12;
            currPos += _BSizes[i] * _BSizes[i];
            currPosM12 += _BSizes[i] * _ASizes[i];
          }

          magma_malloc( (void**) &_dD_inv_array, _numMatrices * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );

          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hD_inv_array, 1, _dD_inv_array, 1, _queue);
          magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hM12_array, 1, _dM12_array, 1, _queue);
          //magma_zset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );
          //magma_free(_d_M12); 1113

          magma_setvector(_ABElems, sizeof(Magma_Scalar), _h_M12, 1, _d_M12, 1, _queue);
          //magma_zsetmatrix(this->_ldb, this->_lda * _numMatrices, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
          free(_h_M12);
          //magma_zset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_a, _dD_inv_array, _d_b, _dM12_array, _d_b, _d_info_array, this->_numMatrices ,_queue);
          magma_free(_d_D_inv);

          magmablas_cgemm_vbatched(
            magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
            _d_b, _d_nrhs, _d_a,
            MAGMA_C_MAKE(-1.0, 0.0),
            _dM12_array, _d_b, _dgin_array,
            _d_a, MAGMA_C_MAKE(0.0, 0.0),
            _dX_array, _d_b,
            _numMatrices, _queue
          );

          
          #ifdef USE_CUDA
          cudaMemGetInfo(&freeMem, &totalMem);
          #endif
          #ifdef USE_HIP
          hipMemGetInfo(&freeMem, &totalMem);
          #endif
          if (totalMem == 0)
            std::cout << "FactAndSolve : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
          else
            std::cout << "FactAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
          RAMInfo ram = getRAMInfo();
          std::cout << std::fixed << std::setprecision(2);
          std::cout << "RAM usage : " << ram.usedGB  << " GB"
          << " / "          << ram.totalGB << " GB"
          << " ("           << ram.percent << "%)\n";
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
          
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t   global_matrix_num = batch_start + matrix_num;
            size_t id = _ids[global_matrix_num];
            Mat matrixPETSC = (*_systemMatricesPetsc)[id];
            PetscInt aSize             = _ASizes[global_matrix_num];
            PetscInt bSize             = _BSizes[global_matrix_num];

            // Identity padding for A
            if (aSize < this->_lda) {
              for (PetscInt j = aSize; j < this->_lda; j++)
                setMagmaReal(_h_A[matrix_num * this->_lda * this->_lda + j * this->_lda + j], 1.0);
            }
            
            if (bSize < this->_ldb) {
              for (PetscInt j = bSize; j < this->_ldb; j++)
                setMagmaReal(_h_D[matrix_num * this->_ldb * this->_ldb + j * this->_ldb + j], 1.0);
            }

            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;

            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

            for (PetscInt row = 0; row < nrows; row++) {
              if (row >= aSize + bSize) break;
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (row < aSize) {
                  if (col < aSize)
                    setMagma(_h_A[matrix_num * this->_lda * this->_lda + col * this->_lda + row], vals[kk]);
                } else {
                  PetscInt local_row = row - aSize;
                  if (row >= aSize + bSize) break;
                  if (col < aSize)
                    setMagma(_h_M12[matrix_num * this->_ldb * this->_lda + col * this->_ldb + local_row], vals[kk]);
                  else if (col < aSize + bSize)
                    setMagma(_h_D[matrix_num * this->_ldb * this->_ldb + (col - aSize) * this->_ldb + local_row], vals[kk]);
                }
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
          }

          //magma_free(_dD_inv_array);
          magma_free(_dgin_array);
          magma_free(_dA_inv_array);
          magma_malloc( (void**) &_dgin_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dD_inv_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dX_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dA_inv_array, currBatchSize * sizeof(Magma_Scalar*) );
          
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            //magma_free(_d_A_inv); 1076
            magma_zset_pointer( _dgin_array, _d_gin + batch_start * this->_ldda*_numRhs, this->_ldda, 0, 0, this->_ldda*_numRhs, currBatchSize, _queue );
            magma_malloc( (magma_ptr*) &_d_A_inv, (size_t)this->_ldda*(size_t)this->_lda*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            magmablas_zlaset(MagmaFull, this->_ldda, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A_inv, this->_ldda, _queue);
            magma_zsetmatrix(this->_lda, this->_lda * currBatchSize, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
            magma_free_cpu(_h_A);
            magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );

            magma_zgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            
            magma_free(_d_A_inv);
            magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_D_inv, this->_lddb, _queue);
            magma_zsetmatrix(this->_ldb, this->_ldb * currBatchSize, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
            //magma_zprint( this->_ldb, this->_ldb, _h_D, this->_ldb);
            magma_free_cpu(_h_D_inv);
            magma_zset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, currBatchSize, _queue );
            //magma_free(_d_M12); 1113
            magma_malloc( (magma_ptr*) &_d_M12, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );
            magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_M12, this->_lddb, _queue);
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
            magmablas_claset(MagmaFull, this->_ldda, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A_inv, this->_ldda, _queue);
            magma_csetmatrix(this->_lda, this->_lda * currBatchSize, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
            magma_free_cpu(_h_A);
            magma_cset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue );
            
            magma_cgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, currBatchSize ,_queue);
            
            magma_free(_d_A_inv);

            magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)currBatchSize*(size_t)sizeof(Magma_Scalar) );
            magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_D_inv, this->_lddb, _queue);
            magma_csetmatrix(this->_ldb, this->_ldb * currBatchSize, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
            magma_free_cpu(_h_D);
            magma_cset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, currBatchSize, _queue );

            magma_malloc( (magma_ptr*) &_d_M12, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );
            magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_M12, this->_lddb, _queue);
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

            size_t freeMem = 0.1, totalMem = 0.1;
            #ifdef USE_CUDA
            cudaMemGetInfo(&freeMem, &totalMem);
            #endif
            #ifdef USE_HIP
            hipMemGetInfo(&freeMem, &totalMem);
            #endif
            if (totalMem == 0)
              std::cout << "FactAndSolve : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
            else
              std::cout << "FactAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
            RAMInfo ram = getRAMInfo();
            std::cout << std::fixed << std::setprecision(2);
            std::cout << "RAM usage : " << ram.usedGB  << " GB"
            << " / "          << ram.totalGB << " GB"
            << " ("           << ram.percent << "%)\n";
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

      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      timer.tock();
      std::cout << "factAndSolve executed in " << timer.time() << " s" << std::endl;
      if (!_batchPreprocessing) {
        std::cout << "Peak GPU memory usage : " << (2 * (size_t)_ASize * (size_t)_BSize + (size_t)_BSize * (size_t)_BSize) * (size_t)_numMatrices * (size_t)sizeof(T_Scalar) / (1024.0 * 1024.0) << " MiB" << std::endl;
      } else {
        std::cout << "Peak GPU memory usage : " << (2 * (size_t)_ASize * (size_t)_BSize + (size_t)_BSize * (size_t)_BSize) * (size_t)_maxBatchSize * (size_t)sizeof(T_Scalar) / (1024.0 * 1024.0) << " MiB" << std::endl;
      }
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)\n";
      if (totalMem == 0)
        std::cout << "FactAndSolve : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "FactAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      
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

      if (this->_first){
        this->_first = false;
        std::cout << "Iteration memory consumption : ";
        size_t freeMem = 0.1, totalMem = 0.1;
        #ifdef USE_CUDA
        cudaMemGetInfo(&freeMem, &totalMem);
        #endif
        #ifdef USE_HIP
        hipMemGetInfo(&freeMem, &totalMem);
        #endif
        std::cout << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      
      }
      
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
          magmablas_zgemv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, d_incx, MAGMA_Z_MAKE(0.0, 0.0), _dX_array, d_incx, _numMatrices, _queue);
        } else {
          magmablas_zgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_b, _d_nrhs, _d_b, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, d_incx, MAGMA_Z_MAKE(0.0, 0.0), _dX_array, d_incx, _numMatrices, _queue);
        }

      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        if (_numRhs == 1) {
          magmablas_cgemv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, d_incx, MAGMA_C_MAKE(0.0, 0.0), _dX_array, d_incx, _numMatrices, _queue);
        } else {
          magmablas_cgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_b, _d_nrhs, _d_b, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, d_incx, MAGMA_C_MAKE(0.0, 0.0), _dX_array, d_incx, _numMatrices, _queue);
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

      // if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu(_BSize, 1, _d_B, _BSize, _queue);
      // }
      // VecView(_d_X_Petsc, PETSC_VIEWER_STDOUT_WORLD);
      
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

      // TODO : Remove the scatter ? Since I don't have padding I should be able to directly set the Gread vector to _dX / _dB ? (Ah non pcq c'est pas in place ?)
      // Il me faudra une copie dans tous les cas je crois ? Euh hmmm

      gmshfem::common::Timer timer;
      timer.tick();

      _Gread = &Gread;
      std::cout << " - localGSize :  " << localGSize << std::endl;
      std::cout << " - BSize :  " << _BSize << std::endl;
      magma_free(_d_X);
      //magma_free(_d_B); 1303
      magma_malloc( (magma_ptr*) &_d_X, _BSize * (size_t)_numRhs * sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_B, _BSize * (size_t)_numRhs * sizeof(Magma_Scalar) );
      PetscScalar *array;
      VecGetArray(Gread, &array);
      magma_setvector(_BSize * (size_t)_numRhs, sizeof(PetscScalar), array, 1, _d_B, 1, _queue);
      VecRestoreArray(Gread, &array);
      // VecDestroy(&Gread);
      // #ifdef USE_CUDA
      // VecCreateMPICUDAWithArray(MPI_COMM_WORLD, 1, _BSize * (size_t)_numRhs, PETSC_DECIDE, (PetscScalar*)_d_B, &Gread);
      // #elif defined(USE_HIP)
      // VecCreateMPICUDAWithArray(MPI_COMM_WORLD, 1, _BSize * (size_t)_numRhs, PETSC_DECIDE, (PetscScalar*)_d_B, &Gread);
      // #else
      // // Something is very wrong should warn about it
      // gmshfem::msg::warning << "CUDA or HIP not detected but GPU backend type is set!" << gmshfem::msg::endl;
      // #endif
      gpumemset(_d_X, 0, _BSize * (size_t)_numRhs * sizeof(Magma_Scalar));

      _hX_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
      _hB_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

      size_t currPos = 0;
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        _hX_array[i] = _d_X + currPos;
        _hB_array[i] = _d_B + currPos;
        currPos += _BSizes[i] * (size_t)_numRhs;
      }

      magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hX_array, 1, _dX_array, 1, _queue);
      magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hB_array, 1, _dB_array, 1, _queue);

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
      //   magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
      //   magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, _numMatrices, _queue );
      // }

      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1,  _BSize * (size_t)_numRhs, (PetscScalar*)_d_X, &_d_X_Petsc);
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1,  (size_t)_BSize * (size_t)_numRhs, (PetscScalar*)_d_B, &_d_B_Petsc);
      #endif
      #ifdef USE_HIP
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1,  _BSize * (size_t)_numRhs, (PetscScalar*)_d_X, &_d_X_Petsc);
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1,  (size_t)_BSize * (size_t)_numRhs, (PetscScalar*)_d_B, &_d_B_Petsc);
      #endif


      std::vector< PetscInt > inputIndices;
      PetscInt rstart, rend;
      VecGetOwnershipRange(Gread, &rstart, &rend);
      PetscInt localSize = rend - rstart;
      // std::cout << " - Gread local size :  " << localSize << std::endl;
      // // for (size_t i = 0; i < this->_numMatrices; ++i) {
      // //   std::cout << " - local size (GRead) " << _ids[i] << " : " << _localGsSize[_ids[i]createOutgoingGVolumes] << std::endl;
      // // }
      IS outIS;
      ISCreateStride(MPI_COMM_WORLD, localSize, rstart, 1, &outIS);
      // TODO ADAPT TO MULTI RHS !!!!!
      size_t currBPos = 0;
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        for (size_t j = 0; j < _localGsSize[_ids[i]]; ++j) {
          inputIndices.push_back(currBPos + j);
        }
        currBPos += _BSizes[i];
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

      size_t freeMem = 0.1, totalMem = 0.1;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      if (totalMem == 0)
        std::cout << "AllocateGread : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "MagmaSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)\n";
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
      size_t currPos = 0;
      size_t currPosMult = 0;

      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, _ABElems*sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_Mult,  _ASize * _numRhs * sizeof(Magma_Scalar));
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);
        magma_int_t info;

        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          _hA_array[matrix_num] = _d_A + currPos;
          _h_Mult_array[matrix_num] = _d_Mult + currPosMult;
          currPos += _ASizes[matrix_num] * _BSizes[matrix_num];
          currPosMult += _ASizes[matrix_num] * (size_t)_numRhs;
        }
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hA_array, 1, _dA_array, 1, _queue);
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _h_Mult_array, 1, _d_Mult_array, 1, _queue);
        magma_setvector(_ABElems, sizeof(Magma_Scalar), _h_Mult, 1, _d_A, 1, _queue);
        // d_mult is probably 0 I hope ...
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          // magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          // magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          //magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_zgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _d_b, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, _d_a, _dB_array, _d_b, MAGMA_Z_MAKE(0.0, 0.0), _d_Mult_array, _d_a, _numMatrices, _queue);
          //magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          // magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          // magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          // magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_cgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _d_b, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, _d_a, _dB_array, _d_b, MAGMA_C_MAKE(0.0, 0.0), _d_Mult_array, _d_a, _numMatrices, _queue);
          //magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
          // magma_cprint_gpu(this->_ldda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }
        magma_getvector(_ASize * _numRhs, sizeof(Magma_Scalar), _d_Mult, 1, _h_A, 1, _queue);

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
          
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            Mat matrixPETSC = (*_systemMatricesPetsc)[id]; // Make sure that the order is correct

            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < nrows; ++row) {
              if (row >= _ASizes[global_matrix_num]) break;
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                PetscInt col = ja[kk];
                if (col < _ASizes[global_matrix_num]) {
                  setMagma(_h_A_inv[matrix_num * this->_lda * this->_lda + col * this->_lda + row], vals[kk]);
                }
              }
            }

            if (_ASizes[global_matrix_num] < this->_lda) {
              for (PetscInt j = _ASizes[global_matrix_num]; j < this->_lda; j++){
                setMagmaReal(_h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j], 1.0);
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);

            auto matrix_sparse = (*_rhsMatrices)[_ids[global_matrix_num]]; // Make sure that the order is correct

            MatSeqAIJGetArray(matrix_sparse, &vals);
            MatGetRowIJ(matrix_sparse, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < _ASizes[global_matrix_num]; ++row) {
              if (row >= _ASizes[global_matrix_num]) break;
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                PetscInt col = ja[kk];
                if (col < _BSizes[global_matrix_num]) {
                  setMagma(_h_Mult[matrix_num * this->_lda * _ldb + col * this->_lda + row], vals[kk]);
                }
              }
            }
            MatRestoreRowIJ(matrix_sparse, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrix_sparse, &vals);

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
          
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zset_pointer( _dB_array, _d_B + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magmablas_zlaset( MagmaFull, this->_ldda, this->_lda*currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
            magmablas_zlaset( MagmaFull, this->_ldda, this->_ldb*currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue );
            magma_zsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_zsetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            
            magma_zgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            magma_malloc( (magma_ptr*) &_d_A, this->_ldda*_numRhs*currBatchSize*sizeof(Magma_Scalar) );
            magmablas_zlaset( MagmaFull, this->_ldda, this->_numRhs*currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
            magma_malloc( (magma_ptr*) &_dA_array, currBatchSize * sizeof(Magma_Scalar*) );
            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_numRhs, currBatchSize, _queue );
            magmablas_zgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_Z_MAKE(-1.0, 0.0), _d_Mult_array, this->_ldda, _dB_array, _lddb, MAGMA_Z_MAKE(0.0, 0.0), _dA_array, this->_ldda, currBatchSize, _queue);
            magma_zgetmatrix( this->_lda, _numRhs*currBatchSize, _d_A, this->_ldda, _h_A + batch_start * this->_lda * this->_numRhs, this->_lda, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_cset_pointer( _dB_array, _d_B + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magmablas_claset( MagmaFull, this->_ldda, this->_paddedMatrixSize*currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
            magmablas_claset( MagmaFull, this->_ldda, this->_ldb*currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue );
            magma_csetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_csetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            magma_cgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            magma_malloc( (magma_ptr*) &_d_A, (size_t)this->_ldda*(size_t)_numRhs*(size_t)currBatchSize*sizeof(Magma_Scalar) );
            magmablas_claset( MagmaFull, this->_ldda, this->_numRhs*currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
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
      currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_A[currPos + j].x, _h_A[currPos + j].y);
        }
        currPos += _ASizes[i] * (size_t)_numRhs;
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
      size_t currPos = 0;
      size_t currPosMult = 0;

      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, _ABElems*sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_Mult,  _ASize * _numRhs * sizeof(Magma_Scalar));
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);
        magma_int_t info;

        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          _hA_array[matrix_num] = _d_A + currPos;
          _h_Mult_array[matrix_num] = _d_Mult + currPosMult;
          currPos += _ASizes[matrix_num] * _BSizes[matrix_num];
          currPosMult += _ASizes[matrix_num] * (size_t)_numRhs;
        }
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _hA_array, 1, _dA_array, 1, _queue);
        magma_setvector(_numMatrices, sizeof(Magma_Scalar*), _h_Mult_array, 1, _d_Mult_array, 1, _queue);
        magma_setvector(_ABElems, sizeof(Magma_Scalar), _h_Mult, 1, _d_A, 1, _queue);
        // d_mult is probably 0 I hope ...
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          // magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          // magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          //magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_zgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _d_b, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, _d_a, _dB_array, _d_b, MAGMA_Z_MAKE(0.0, 0.0), _d_Mult_array, _d_a, _numMatrices, _queue);
          //magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          // magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          // magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          // magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_cgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _d_b, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, _d_a, _dB_array, _d_b, MAGMA_C_MAKE(0.0, 0.0), _d_Mult_array, _d_a, _numMatrices, _queue);
          //magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
          // magma_cprint_gpu(this->_ldda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }
        magma_getvector(_ASize * _numRhs, sizeof(Magma_Scalar), _d_Mult, 1, _h_A, 1, _queue);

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
          
          #pragma omp parallel for
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            IS is_a;
            IS is_2ik_row;
            ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_a); // 0 -> ASize
            ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize

            Mat matrixPETSC = (*_systemMatricesPetsc)[id]; // Make sure that the order is correct
            

            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < nrows; ++row) {
              if (row >= _ASizes[global_matrix_num]) break;
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                PetscInt col = ja[kk];
                if (col < _ASizes[global_matrix_num]) {
                  setMagma(_h_A_inv[matrix_num * this->_lda * this->_lda + col * this->_lda + row], vals[kk]);
                }
              }
            }
            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);

            if (_ASizes[global_matrix_num] < this->_lda) { // We need to pad the X matrix with zeros
              for (size_t j = _ASizes[global_matrix_num]; j < this->_lda; j++){
                setMagmaReal(_h_A_inv[matrix_num*this->_lda*this->_lda + j*this->_lda + j], 1.0);
              }
            }

            auto matrix_sparse = (*_rhsMatrices)[_ids[global_matrix_num]]; // Make sure that the order is correct

            MatSeqAIJGetArray(matrix_sparse, &vals);
            MatGetRowIJ(matrix_sparse, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = _ASizes[global_matrix_num]; row < nrows; ++row) {
              if (row >= _ASizes[global_matrix_num] + _BSizes[global_matrix_num]) break;
              PetscInt local_row = row - _ASizes[global_matrix_num];
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                PetscInt col = ja[kk];
                if (col < _ASizes[global_matrix_num]) {
                  setMagma(_h_Mult[matrix_num * this->_lda * _ldb + col * this->_lda + local_row], vals[kk]);
                }
              }
            }
            MatRestoreRowIJ(matrix_sparse, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrix_sparse, &vals);

          }

          //magma_free(_dD_inv_array);
          
          free(_dA_array);
          free(_d_Mult_array);
          magma_malloc( (void**) &_dX_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dA_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_d_Mult_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (magma_ptr*) &_d_A, this->_ldda*this->_lda*currBatchSize*sizeof(Magma_Scalar) );
          magma_malloc( (magma_ptr*) &_d_Mult,  this->_ldda * this->_ldb * currBatchSize * sizeof(Magma_Scalar));
          
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zset_pointer( _dX_array, _d_X + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magmablas_zlaset( MagmaFull, this->_ldda, this->_lda*currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
            magmablas_zlaset( MagmaFull, this->_ldda, this->_ldb*currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue );

            magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            magma_zsetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_zsetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_zgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            magma_malloc( (magma_ptr*) &_d_A, this->_lddb*_numRhs*currBatchSize*sizeof(Magma_Scalar) );
            magmablas_zlaset( MagmaFull, this->_ldda, this->_numRhs*currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
            magma_malloc( (magma_ptr*) &_dA_array, currBatchSize * sizeof(Magma_Scalar*) );
            magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_numRhs, currBatchSize, _queue );
            magmablas_zgemm_batched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _ASize, _numRhs, _BSize, MAGMA_Z_MAKE(1.0, 0.0), _d_Mult_array, this->_ldda, _dX_array, _lddx, MAGMA_Z_MAKE(0.0, 0.0), _dA_array, this->_ldda, _numMatrices, _queue);
            magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A + batch_start * this->_lda * this->_numRhs, this->_lda, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_cset_pointer( _dX_array, _d_X + batch_start * this->_lddb * this->_numRhs, _lddb, 0, 0, (size_t)_lddb*(size_t)_numRhs, currBatchSize, _queue );
            magmablas_claset( MagmaFull, this->_ldda, this->_paddedMatrixSize*currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
            magmablas_claset( MagmaFull, this->_ldda, this->_ldb*currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue );
            magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, currBatchSize, _queue ); 
            magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*this->_ldb, currBatchSize, _queue );
            magma_csetmatrix( this->_lda, this->_lda*currBatchSize, _h_A_inv, this->_lda, _d_A, this->_ldda, _queue );
            magma_csetmatrix( this->_lda, this->_ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            magma_cgesv_nopiv_batched(_ASize, _BSize, _dA_array, this->_ldda, _d_Mult_array, this->_ldda, _d_info_array, currBatchSize, _queue);
            magma_free(_dA_array);
            magma_free(_d_A);
            magma_malloc( (magma_ptr*) &_d_A, this->_lddb*_numRhs*currBatchSize*sizeof(Magma_Scalar) );
            magmablas_claset( MagmaFull, this->_ldda, this->_numRhs*currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue );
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
      currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < _ASizes[i]; ++k) {
            PetscScalar value;
            MatSetValue(matrix, k, j, PetscScalar(_h_A[currPos + j*_ASizes[i] + k].x, _h_A[currPos + j*_ASizes[i] + k].y) , INSERT_VALUES);
          }
        }
        currPos += _ASizes[i] * (size_t)_numRhs;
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
      _h_u = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);

      magma_int_t info;
      // d_mult is probably 0 I hope ...
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   //
      // } else {
      //   //
      // }

      magma_getvector(_ASize * _numRhs, sizeof(Magma_Scalar), _d_gin, 1, _h_u, 1, _queue);
      size_t currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_u[currPos + j].x, _h_u[currPos + j].y);
        }
        currPos += _ASizes[i] * (size_t)_numRhs;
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
      _h_u = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);
      magma_int_t info;
      size_t currPos = 0;
      // d_mult is probably 0 I hope ...
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      //   //magma_zprint_gpu(this->_ldda, _numRhs*_numMatrices, _d_u, this->_ldda, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   //
      // } else {
      //   //
      // }

      magma_getvector(_ASize * _numRhs, sizeof(Magma_Scalar), _d_gin, 1, _h_u, 1, _queue);

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n; // m = number of rows, n = number of columns
        MatGetSize(matrix, &m, &n);
        for (PetscInt j = 0; j < n; ++j) {
          for (PetscInt k = 0; k < _ASizes[i]; ++k) {
            MatSetValue(matrix, k, j, PetscScalar(_h_u[currPos + j*_ASizes[i] + k].x, _h_u[currPos + j*_ASizes[i] + k].y) , INSERT_VALUES);
          }
        }
        currPos += _ASizes[i] * (size_t)_numRhs;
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
