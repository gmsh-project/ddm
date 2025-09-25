// Convert MatrixCrs to dense magma matrix

#ifndef H_MAGMA_BACKEND
#define H_MAGMA_BACKEND

/* Pour gérer le fait de pas forcément avoir magma, il faut rajouter ceci à chaque fonctions :
#ifndef HAVE_MAGMA
throw gmshfem::common::Exception("MAGMA is not available");
#else
*L'ensemble de la fonction*
#endif
*/
#include "gmshddmDefines.h"
#include "GPUBackend.h" // Include the GPUBackend interface

#ifdef HAVE_MAGMA
#include <magma_v2.h>
#endif // HAVE_MAGMA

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
struct MagmaTypes
{
  #ifdef HAVE_MAGMA
  using Magma_Scalar = std::conditional_t< std::is_same_v<T_Scalar, std::complex<double>>,  magmaDoubleComplex , 
                std::conditional_t< std::is_same_v<T_Scalar, std::complex<float>>, magmaFloatComplex , T_Scalar>>;

  using Magma_Pointer = std::conditional_t< std::is_same_v<T_Scalar, std::complex<double>>,  magmaDoubleComplex_ptr , 
                std::conditional_t< std::is_same_v<T_Scalar, std::complex<float>>, magmaFloatComplex_ptr , T_Scalar*>>;
  #else
  // Just put anything it shouldn't matter since it won't be used
  using Magma_Scalar = T_Scalar;
  using Magma_Pointer = T_Scalar*;
  #endif

};


namespace gmshddm
{
  namespace problem
  {
    template< class T_Scalar > // Magma Scalar and not Template Scalar because Magna can't handle std::complex
    class MagmaSchurBackend: public GPUBackend<T_Scalar>
    {
      public:
        using Magma_Scalar = typename MagmaTypes<T_Scalar>::Magma_Scalar;
        using Magma_Pointer = typename MagmaTypes<T_Scalar>::Magma_Pointer;
        MagmaSchurBackend(bool useGPUMRES, bool sprseMult, int MPI_RANK);
        ~MagmaSchurBackend();

        // Process unordered map of CRS matrices to be used in batched magma routines
        bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::vector< PetscInt> & indices) override;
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
        PetscInt _rhsMat_m = 0;
        PetscInt _rhsMat_n = 0;
        int _MPI_RANK;
        unsigned _totalNDom;
        bool useGPUMRES;
        bool useSparseMult;
        size_t _requiredMemory = 0;

        #ifdef HAVE_MAGMA
        magma_queue_t _queue;
        // h_A -> Matrix of the systems
        // h_B -> RHS of the systems
        // h_Mult -> Compute RHS
        Magma_Scalar *_h_A = NULL;
        Magma_Scalar *_h_B = NULL;
        Magma_Scalar *_h_X = NULL;
        Magma_Scalar *_h_Mult = NULL;
        Magma_Pointer _d_A, _d_X, _d_B, _d_Mult;
        magma_int_t _lda = 0, _ldda = 0, _ldb = 0, _lddb = 0, _ldMult = 0, _lddMult = 0, _ldx = 0, _lddx = 0;
        magma_int_t *_ipiv, *_info;
        magma_int_t *_d_ipiv, *_d_info_array;
        Magma_Scalar **_dA_array = NULL;
        Magma_Scalar **_dB_array = NULL;
        Magma_Scalar **_dX_array = NULL;

        Mat _sparseFullMatrix;
        Vec* _outgoingGVolumeVec;
        Vec _multRHS;
        VecScatter _fromPaddedToPetsc;
        VecScatter _fromPetscToPadded;

        Magma_Scalar **_d_Mult_array = NULL;
        Magma_Scalar **_hB_array = NULL;

        magma_int_t **_d_ipiv_array = NULL;

        #endif // HAVE_MAGMA
        // Ordre des opérations : dMult * dB = dX puis gesv(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND