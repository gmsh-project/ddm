// Convert MatrixCrs to dense magma matrix

#ifndef H_ROC_BACKEND
#define H_ROC_BACKEND

/* Pour gérer le fait de pas forcément avoir rocm, il faut rajouter ceci à chaque fonctions :
#ifndef HAVE_ROCM
throw gmshfem::common::Exception("ROCM is not available");
#else
*L'ensemble de la fonction*
#endif
*/
#include "gmshddmDefines.h"
#include "GPUBackend.h" // Include the GPUBackend interface

#ifdef HAVE_ROCM
#include <hip/hip_runtime_api.h>
#include <rocsolver/rocsolver.h>
#include <rocblas/rocblas.h>
#endif // HAVE_ROCM

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <map>
#include <vector>
#include <complex>
#include <petsc.h>
#include <iostream>

/* 
MAGMA can't use std::complex thus when T_Scalar is a complex type, we need to use MAGMA's own complex type instead
This struct allows us to keep using templates quite easily
*/
template<class T_Scalar>
struct RocmTypes
{
  #ifdef HAVE_ROCM
  using Rocm_Scalar = std::conditional_t< std::is_same_v<T_Scalar, std::complex<double>>,  rocblas_double_complex , 
                std::conditional_t< std::is_same_v<T_Scalar, std::complex<float>>, rocblas_float_complex , T_Scalar>>;

  using Rocm_Pointer = std::conditional_t< std::is_same_v<T_Scalar, std::complex<double>>,  rocblas_double_complex* , 
                std::conditional_t< std::is_same_v<T_Scalar, std::complex<float>>, rocblas_float_complex* , T_Scalar*>>;
  #else
  // Just put anything it shouldn't matter since it won't be used
  using Rocm_Scalar = T_Scalar;
  using Rocm_Pointer = T_Scalar*;
  #endif

};


namespace gmshddm
{
  namespace problem
  {
    template< class T_Scalar > // Magma Scalar and not Template Scalar because Magna can't handle std::complex
    class RocBlasBackend: public GPUBackend<T_Scalar>
    {
      public:
        using Rocm_Scalar = typename RocmTypes<T_Scalar>::Rocm_Scalar;
        using Rocm_Pointer = typename RocmTypes<T_Scalar>::Rocm_Pointer;
        RocBlasBackend(bool useGPUMRES, bool sprseMult, int MPI_RANK);
        ~RocBlasBackend();

        // Process unordered map of CRS matrices to be used in batched magma routines
        bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices) override;
        void uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs) override;
        void factAndSolve() override; // Premier solve qui donne la factorisation LU pour les matrices
        void solve() override; // Solve une fois qu'on a la factorisation LU avec un nouvbeau RHS (partie "directe" du solveur DDM en gros)
        void updateFactRHS(Vec& Gread) override; // Met à jour le RHS (sparse)
        void uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS) override; // Met à jour le RHS de la multiplication
        void uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS) override; // Met à jour le RHS de la multiplication
        void getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt) override; // Récupère la solution
        void getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt) override; // Récupère la solution
        void uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified) override;
        //void setMultRHS(std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize);
        void createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned >& _interfaceSizes, std::map<unsigned, IS>& _interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGSize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes) override;
        void allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize) override;
        void freeMagmaCPUArrays();

      private:
        PetscInt _paddedMatrixSize;
        
        unsigned long long _sizeA, _sizeB, _sizeX, _sizeIPIV, _sizeINFO, _sizeMult;
        unsigned _numRhs = 0;
        unsigned* _ids;
        unsigned* _vectorSize;
        unsigned* _nrhs;
        PetscInt _rhsMat_m = 0;
        PetscInt _rhsMat_n = 0;
        int _MPI_RANK;
        unsigned _totalNDom;
        bool useGPUMRES;
        bool useSparseMult;
        size_t _requiredMemory = 0;

        #ifdef HAVE_ROCM
        rocblas_handle _queue;
        // h_A -> Matrix of the systems
        // h_B -> RHS of the systems
        // h_Mult -> Compute RHS
        Rocm_Scalar *_h_A = NULL;
        Rocm_Scalar *_h_B = NULL;
        Rocm_Scalar *_h_X = NULL;
        Rocm_Scalar *_h_Mult = NULL;
        Rocm_Pointer _d_A, _d_B, _d_X, _d_Mult;
        rocblas_int _ldb = 0, _lddb = 0, _ldMult = 0, _lddMult = 0, _ldx = 0, _lddx = 0;
        rocblas_int *_ipiv, *_info;
        rocblas_int *_d_ipiv, *_d_info_array;
        Rocm_Scalar **_dA_array = NULL;
        Rocm_Scalar **_dB_array = NULL;
        Rocm_Scalar **_dX_array = NULL;

        Mat _sparseFullMatrix;
        Vec* _outgoingGVolumeVec;
        Vec _multRHS;
        VecScatter _fromPaddedToPetsc;
        VecScatter _fromPetscToPadded;

        Rocm_Scalar **_d_Mult_array = NULL;
        Rocm_Scalar **_hB_array = NULL;

        rocblas_int **_d_ipiv_array = NULL;

        #endif // HAVE_ROCM
        // Ordre des opérations : dMult * dB = dX puis gesv(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND