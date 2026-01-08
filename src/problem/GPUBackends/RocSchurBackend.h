// Convert MatrixCrs to dense magma matrix

#ifndef H_ROCSCHUR_BACKEND
#define H_ROCSCHUR_BACKEND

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
struct RocSchurTypes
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
    class RocSchurBackend: public GPUBackend<T_Scalar>
    {
      public:
        using Rocm_Scalar = typename RocSchurTypes<T_Scalar>::Rocm_Scalar;
        using Rocm_Pointer = typename RocSchurTypes<T_Scalar>::Rocm_Pointer;
        RocSchurBackend(bool useGPUMRES, bool sprseMult, int MPI_RANK);
        ~RocSchurBackend();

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
        void getFinalSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt) override; // Récupère la solution
        void getFinalSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt) override; // Récupère la solution
        void getFirstSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt) override; // Récupère la solution
        void getFirstSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt) override; // Récupère la solution
        void uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified) override;
        //void setMultRHS(std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize);
        void createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned >& _interfaceSizes, std::map<unsigned, IS>& _interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGSize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes) override;
        void allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize) override;
        void freeMagmaCPUArrays();

      private:
        PetscInt _paddedMatrixSize;
        unsigned long long _numMatrices;
        unsigned long long _sizeA, _sizeB, _sizeX, _sizeIPIV, _sizeINFO, _sizeMult;
        unsigned long long _ASize = 0, _BSize = 0; // Size of the A bloc of Matrix (je me comprends ...)
        std::vector<unsigned long long> _ASizes;
        std::vector<unsigned long long> _BSizes;
        unsigned _numRhs = 0;
        unsigned* _ids;
        unsigned* _vectorSize;
        unsigned* _nrhs;
        Mat* _Ds;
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
        Rocm_Scalar *_h_A_inv = NULL;
        Rocm_Scalar *_h_B = NULL;
        Rocm_Scalar *_h_X = NULL;
        Rocm_Scalar *_h_M12 = NULL;
        Rocm_Scalar *_h_Mult = NULL;
        Rocm_Scalar *_h_D = NULL;
        Rocm_Scalar *_h_u = NULL;
        Rocm_Scalar *_h_gin = NULL;
        Rocm_Scalar *_h_E = NULL;
        Rocm_Pointer _d_A, _d_X, _d_B, _d_Mult, _d_D, _d_A_inv, _d_gin, _d_u, _d_D_inv, _d_M12, _d_M21, _d_E;
        rocblas_int _ldb = 0, _lddb = 0, _ldMult = 0, _lddMult = 0, _ldx = 0, _lddx = 0;
        rocblas_int *_ipiv, *_info;
        rocblas_int *_d_ipiv_A, *_d_ipiv, *_d_info_array;
        Rocm_Scalar **_dA_array = NULL;
        Rocm_Scalar **_dA_inv_array = NULL;
        Rocm_Scalar **_dB_array = NULL;
        Rocm_Scalar **_dX_array = NULL;
        Rocm_Scalar **_dD_array = NULL;
        Rocm_Scalar **_dgin_array = NULL;
        Rocm_Scalar **_du_array = NULL;
        Rocm_Scalar **_dD_inv_array = NULL;
        Rocm_Scalar **_dM12_array = NULL;
        Rocm_Scalar **_dM21_array = NULL;
        Rocm_Scalar **_dE_array = NULL;
        Mat test;
        Vec vtest;
        Vec vtest2;

        Mat _sparseFullMatrix;
        Vec* _outgoingGVolumeVec;
        Vec _multRHS;
        VecScatter _fromPaddedToPetsc;
        VecScatter _fromPetscToPadded;
        Vec* _Gread;

        Mat A_test;
        Mat ik_test;
        Mat M21_test;
        Mat E_test;
        Mat identity;

        Mat A_fois_M21;
        Mat ik_A_fois_M21;
        Mat temp2;
        
        // Used for the scatters
        Vec _d_X_Petsc;
        Vec _d_B_Petsc;

        Rocm_Scalar **_d_Mult_array = NULL;
        Rocm_Scalar **_hB_array = NULL;
        Rocm_Scalar **_hX_array = NULL;
        rocblas_int **_d_ipiv_array = NULL;

        IS _paddedToPetscIN;
        IS _paddedToPetscOUT;

        void* zeroedM12;

        #endif // HAVE_MAGMA
        // Ordre des opérations : dMult * dB = dX puis gesv(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND