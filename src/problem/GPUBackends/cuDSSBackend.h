#ifndef H_CUDSS_BACKEND
#define H_CUDSS_BACKEND


#include "gmshddmDefines.h"
#include "GPUBackend.h" // Include the GPUBackend interface

#ifdef HAVE_CUDSS
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cuda_profiler_api.h>
#include "cudss.h"
#endif

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <map>
#include <vector>
#include <memory>
#include <cstdlib>
#include <complex>
#include <petsc.h>
#include <iostream>


template<class T_Scalar>
struct CudaTypes
{
  #ifdef HAVE_CUDSS
  using Cuda_Scalar = std::conditional_t< std::is_same_v<T_Scalar, std::complex<double>>,  cuDoubleComplex , 
                std::conditional_t< std::is_same_v<T_Scalar, std::complex<float>>, cuFloatComplex , T_Scalar>>;
  #else
  // Just put anything it shouldn't matter since it won't be used
  using Cuda_Scalar = T_Scalar;
  #endif

};


namespace gmshddm
{
  namespace problem
  {
    template< class T_Scalar >
    class cuDSSBackend: public GPUBackend<T_Scalar>
    {
      public:
        using Cuda_Scalar = typename CudaTypes<T_Scalar>::Cuda_Scalar;
        cuDSSBackend(int MPI_RANK);
        ~cuDSSBackend();

        bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat > &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices) override;
        void setNumRhs(unsigned numRhs) override;
        void uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs) override;
        void factAndSolve() override; // Premier solve qui donne la factorisation LU pour les matrices
        void solve() override; // Solve une fois qu'on a la factorisation LU avec un nouvbeau RHS (partie "directe" du solveur DDM en gros)
        void updateFactRHS(Vec& Gread) override; // Met à jour le RHS (sparse)
        void uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS) override; // Met à jour le RHS de la multiplication
        void uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS) override; // Met à jour le RHS de la multiplication
        void getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt) override; // Récupère la solution
        void getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt) override; // Récupère la solution
        void scatterToInterface(Mat Y) override;
        void uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified) override;
        //void setMultRHS(std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize);
        void createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned >& _interfaceSizes, std::map<unsigned, IS>& _interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGSize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes) override;
        void allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize) override;

      private:
        unsigned _numRhs = 0;
        unsigned* _ids;
        unsigned* _vectorSize;
        int _MPI_RANK;
        int* _m;
        int* _n;
        int* _nnz;
        int* _nrhs;
        int _totalNRHS = 0; // Total number of RHS vectors
        std::vector<size_t> _rowOffsets; // Row of each subdomain in X (m_total x numRhs, col-major)
        std::vector<int> _ldX; // All equal to m_total, cuDSS wants one ld per matrix
        // Same as fromVolumeToInterfaceScatter (X column 0 -> local G), kept to build the blocked version
        std::vector<PetscInt> _interfIndices;
        std::vector<PetscInt> _shiftedIndices;
        unsigned _localGsize = 0;
        unsigned _totalNDom;
        size_t _requiredMemory = 0;
        bool profile = true; // Stupid but to test only

        // Enable cuDSS hybrid memory mode (device + host) to allow for larger problems than the device memory limit. The device memory limit can be set with _hybridDeviceLimitBytes, or if it is negative, cuDSS will use its internal heuristic to determine the limit.
        bool _hybridMemoryMode = false;
        long long _hybridDeviceLimitBytes = -1; // < 0 : let cuDSS use its internal heuristic

        void blockSolve();
        void copyRhsForRefinement();
        void setupGather();

        #ifdef HAVE_CUDSS
        cudssHandle_t _cudssHandle;
        cudaStream_t _stream;
        cudssConfig_t _solverConfig;
        cudssData_t _solverData;

        cudssMatrix_t _A, _B, _X, _SOL; // Matrices for the solve

        // Block LU of [C 0; L M] : cuDSS symmetrizes the pattern, so the full matrix stores the zero block
        bool _blockLU = false;
        bool _symmetric = false; // LDL^T of C and M (GMSHDDM_CUDSS_SYMMETRIC)
        std::vector<int> _mv, _ms; // Volume and interface sizes of each subdomain
        std::vector<std::vector<int>> _blockNnz; // nnz of each CSR batch (full, or C and M)
        cudssMatrix_t _AC = nullptr, _AM = nullptr, _XC = nullptr, _XM = nullptr;
        // Iterative refinement (GMSHDDM_CUDSS_IR_STEPS) : out-of-place solve, B = copy of X before each solve
        int _irSteps = 0;
        void * _batch_b_values_d = nullptr;
        void ** _batch_b_pointers_d = nullptr;
        void ** _batch_bm_pointers_d = nullptr;
        cudssMatrix_t _Bfull = nullptr, _BC = nullptr, _BM = nullptr;
        cudssMatrix_t _rhsFull = nullptr, _rhsC = nullptr, _rhsM = nullptr; // _X* or _B*
        cudssData_t _solverDataM = nullptr; // _solverData holds C
        std::vector<int> _ldXblock;
        Cuda_Scalar ** _batch_xm_pointers_h = nullptr;
        void ** _batch_xm_pointers_d = nullptr;
        Mat _Lmat = nullptr; // m_total x m_total, the L blocks at (interface rows, volume columns)
        // Host CSR of _Lmat, not copied by PETSc
        std::vector<PetscInt> _lI;
        std::unique_ptr<PetscInt[], void (*)(void *)> _lJ{nullptr, std::free};
        std::unique_ptr<PetscScalar[], void (*)(void *)> _lV{nullptr, std::free};
        Mat _Tmat = nullptr; // _Lmat * _Xmat
        Vec _TallVec = nullptr;
        void * _batch_t_values_d = nullptr;
        bool _lProductReady = false;

        // pointers arrays are like _dA_array in magma
        // pointer 0 is used to store the contiguous data 

        Cuda_Scalar ** _batch_x_pointers_h = nullptr; // Array of DEVICE pointers on the HOST (used to create the same array on the DEVICE)
        Cuda_Scalar ** _batch_sol_pointers_h = nullptr;
        
        void ** _batch_x_pointers_d = nullptr; // Array of DEVICE pointers on the DEVICE (this is used)
        void ** _batch_sol_pointers_d = nullptr; // Array of DEVICE pointers on the DEVICE (this is used)

        Cuda_Scalar * _batch_sol_values_h = nullptr;
        void * _batch_x_values_d = nullptr; // Array of DEVICE pointers on the DEVICE (this is used)
        void * _batch_sol_values_d = nullptr; // Array of DEVICE pointers on the DEVICE (this is used)

        Mat _sparseFullMatrix;
        Vec* _outgoingGVolumeVec;

        Mat _Xmat = nullptr; // Whole X as a m_total x numRhs dense
        Vec _XallVec = nullptr; // Whole X as a flat vector (m_total * numRhs)
        // superG (n_total x numRhs) and Gread are read in place : _Gmat / _localG only get their array placed
        Mat _Gmat = nullptr;
        bool _multiProductReady = false; // _Xmat = _sparseFullMatrix * _Gmat set up (numRhs > 1 only)
        VecScatter _blockedToInterfaceScatter = nullptr; // X (m_total * numRhs) -> local block of Y (localGsize * numRhs)
        // Same map as a device gather when the targets are the rows of Y in order : -1 not checked, 0 no, 1 yes
        int _gatherMode = -1;
        int *_dGatherIdx = nullptr;
        // Path of the last scatterToInterface (0 VecScatter, not identity; 1 gather; 2 VecScatter, unaligned), logged when it changes
        int _scatterPath = -1;
        Vec _localG = nullptr;

        VecScatter _fromPaddedToPetsc;
        VecScatter _fromPetscToPadded;

        size_t _m_total, _n_total; // Total size of the matrices (used to create the sparse matrix)

        #endif // HAVE_MAGMA
        // Ordre des opérations : dMult * dB = dX puis gesv(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND