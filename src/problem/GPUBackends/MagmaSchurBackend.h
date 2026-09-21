// Convert MatrixCrs to dense magma matrix

#ifndef H_MAGMASCHUR_BACKEND
#define H_MAGMASCHUR_BACKEND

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
struct MagmaSchurTypes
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

#ifdef HAVE_MAGMA
magma_int_t magma_zgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaDoubleComplex **dA_array, magma_int_t* ldda, magmaDoubleComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue);
magma_int_t magma_cgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaFloatComplex **dA_array, magma_int_t* ldda, magmaFloatComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue);
void gpumemset(void* ptr, int value, size_t numBytes);
#endif // HAVE_MAGMA


namespace gmshddm
{
  namespace problem
  {
    template< class T_Scalar > // Magma Scalar and not Template Scalar because Magna can't handle std::complex
    class MagmaSchurBackend: public GPUBackend<T_Scalar>
    {
      public:
        MagmaSchurBackend(const MagmaSchurBackend&) = delete;
        MagmaSchurBackend& operator=(const MagmaSchurBackend&) = delete;

        using Magma_Scalar = typename MagmaSchurTypes<T_Scalar>::Magma_Scalar;
        using Magma_Pointer = typename MagmaSchurTypes<T_Scalar>::Magma_Pointer;
        MagmaSchurBackend(int MPI_RANK, bool batchPreprocessing);
        ~MagmaSchurBackend();
        
        void setMagma(Magma_Scalar& dst, const PetscScalar& v);
        void setMagmaReal(Magma_Scalar& dst, double v);
        // Process unordered map of CRS matrices to be used i_systemMatricesFactoryn batched magma routines
        bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices) override;
        bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices) override;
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
        unsigned long long _sizeB, _sizeX, _sizeIPIV, _sizeINFO, _sizeMult;
        unsigned long long _ASize = 0, _BSize = 0, _ABSize = 0; // Size of the A bloc of Matrix (je me comprends ...)
        std::vector<unsigned long long> _ASizes;
        magma_int_t* _h_a, *_h_b, *_h_nrhs;
        magma_int_t* _h_lda, *_h_ldb; // max(1, size) : MAGMA's getrf/trsm checkers reject ldd = 0 (empty partition)
        std::vector<unsigned long long> _BSizes;
        
        std::vector<unsigned long long> _ASizesBP;
        std::vector<unsigned long long> _BSizesBP;
        std::vector<unsigned long long> _ABElemsBP;
        std::vector<unsigned long long> _AsqrdElemsBP;
        std::vector<unsigned long long> _BsqrdElemsBP;

        unsigned _numRhs = 0;
        unsigned* _ids;
        unsigned* _vectorSize;
        unsigned* _nrhs;

        Mat* _Ds;
        std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>>* _systemMatrices;
        std::unordered_map< unsigned long long, Mat>* _systemMatricesPetsc;
        std::unordered_map< unsigned, Mat>* _rhsMatrices;

        size_t mem1, mem2, peakMem;
        size_t _peakGPUMemBytes = 0;

        PetscInt _rhsMat_m = 0;
        PetscInt _rhsMat_n = 0;
        int _MPI_RANK;
        unsigned _totalNDom;
        size_t _requiredMemory = 0;
        // Host RAM (in Magma_Scalar elements) this rank may spend on transient dense staging,
        // set from GMSHDDM_SCHUR_HOST_FRACTION in uploadRHSMatrix and reused by getFinalSolution.
        size_t _hostStageBudgetElems = 0;

        #ifdef HAVE_MAGMA
        magma_queue_t _queue;
        Magma_Scalar *_h_A = NULL;
        Magma_Scalar *_h_A_inv = NULL;
        Magma_Scalar *_h_Schur = NULL;
        Magma_Scalar *_h_stage = NULL; // streaming mode: single reused host staging buffer
        Magma_Scalar *_h_D_inv = NULL;
        Magma_Scalar *_h_B = NULL;
        Magma_Scalar *_h_X = NULL;
        Magma_Scalar *_h_M12 = NULL;
        Magma_Scalar *_h_Mult = NULL;
        Magma_Scalar *_h_D = NULL;
        Magma_Scalar *_h_u = NULL;
        Magma_Scalar *_h_gin = NULL;
        Magma_Scalar *_h_E = NULL;
        Magma_Pointer _d_A, _d_X, _d_B, _d_Mult, _d_D, _d_A_inv, _d_gin, _d_u, _d_D_inv, _d_M12, _d_M21, _d_E;
        Magma_Pointer _d_Schur = NULL; // streaming mode: complement stays resident here, becomes _d_A
        magma_int_t _ldb = 0, _lddb = 0, _ldMult = 0, _lddMult = 0, _ldx = 0, _lddx = 0;
        magma_int_t *_ipiv, *_info;
        magma_int_t *_d_ipiv, *_d_info_array;
        magma_int_t *_d_a, *_d_b, *_d_nrhs;
        magma_int_t *_d_lda, *_d_ldb;
        Magma_Scalar **_dA_array = NULL;
        Magma_Scalar **_hA_array = NULL;
        Magma_Scalar **_dA_inv_array = NULL;
        Magma_Scalar **_hA_inv_array = NULL;
        Magma_Scalar **_dB_array = NULL;
        Magma_Scalar **_hB_array = NULL;
        Magma_Scalar **_dX_array = NULL;
        Magma_Scalar **_hX_array = NULL;
        Magma_Scalar **_dD_array = NULL;
        Magma_Scalar **_hD_array = NULL;
        Magma_Scalar **_dgin_array = NULL;
        Magma_Scalar **_hgin_array = NULL;
        Magma_Scalar **_du_array = NULL;
        Magma_Scalar **_hu_array = NULL;
        Magma_Scalar **_dD_inv_array = NULL;
        Magma_Scalar **_hD_inv_array = NULL;
        Magma_Scalar **_dM12_array = NULL;
        Magma_Scalar **_hM12_array = NULL;
        Magma_Scalar **_dM21_array = NULL;
        Magma_Scalar **_hM21_array = NULL;
        Magma_Scalar **_dE_array = NULL;
        Magma_Scalar **_hE_array = NULL;
        magma_int_t *h_incx, *d_incx;
        magma_int_t *h_incy, *d_incy;

        Mat test;
        Vec vtest;
        Vec vtest2;

        size_t _numberOfPreproBatches;
        std::vector<size_t> _preproBatchSizes;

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
        bool first = true;
        Vec _d_X_Petsc = nullptr;
        Vec _d_B_Petsc = nullptr;

        bool _batchPreprocessing;
        bool _streamComplement = false;
        size_t _maxBatchSize = 0;

        Magma_Scalar **_d_Mult_array = NULL;
        Magma_Scalar **_h_Mult_array = NULL;
        magma_int_t **_d_ipiv_array = NULL;

        IS _paddedToPetscIN;
        IS _paddedToPetscOUT;

        size_t _AsqrdElems = 0;
        size_t _BsqrdElems = 0;
        size_t _ABElems = 0;
        
        std::vector<size_t> _AsqrdElemsStartPos;
        std::vector<size_t> _BsqrdElemsStartPos;
        std::vector<size_t> _ABElemsStartPos;

        void* zeroedM12;

        #endif // HAVE_MAGMA
        // Ordre des opérations : dMult * dB = dX puis gesv(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND