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
    class MagmaBackend: public GPUBackend<T_Scalar>
    {
      public:
        using Magma_Scalar = typename MagmaTypes<T_Scalar>::Magma_Scalar;
        using Magma_Pointer = typename MagmaTypes<T_Scalar>::Magma_Pointer;
        MagmaBackend(int MPI_RANK);
        ~MagmaBackend();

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
        void setNumRhs(unsigned numRhs) override;
        void scatterToInterface(Mat Y) override;
        void freeMagmaCPUArrays();

      private:
        // vbatched layout : matrix i is n_i x n_i (ld = max(1, n_i)), stored back to back without padding
        size_t _nTotal = 0; // sum of n_i
        size_t _AElems = 0; // sum of n_i^2
        // X is one dense _nTotal x _numRhs (ld = _nTotal) : column c of matrix i starts at c * _nTotal + _nStartPos[i],
        // so column 0 is the single RHS layout and the SpMM of the multi RHS path writes straight into X
        std::vector<size_t> _nStartPos;
        std::vector<size_t> _AStartPos;
        std::vector<PetscInt> _interfIndices; // interface rows of column 0 of X
        std::vector<PetscInt> _shiftedIndices; // their rows in the local interface block
        size_t _localGsize = 0;

        unsigned long long _sizeB, _sizeX;
        unsigned _numRhs = 0;
        unsigned* _ids;
        unsigned* _vectorSize;
        PetscInt _rhsMat_n = 0;
        int _MPI_RANK;
        size_t _requiredMemory = 0;

        void solveLocal();

        #ifdef HAVE_MAGMA
        magma_queue_t _queue;
        // h_A -> Matrix of the systems
        // h_B -> RHS of the systems
        Magma_Scalar *_h_A = NULL;
        Magma_Scalar *_h_B = NULL;
        Magma_Scalar *_h_X = NULL;
        Magma_Pointer _d_A, _d_B, _d_X;
        magma_int_t _ldb = 0, _lddb = 0;
        magma_int_t *_d_info_array;
        magma_int_t *_h_n = NULL, *_h_ldn = NULL;
        magma_int_t *_d_n = NULL, *_d_ldn = NULL, *_d_nrhs = NULL, *_d_lddx = NULL;
        // Block LU : the local matrix is [C 0; L M] (volume rows first), so C and M are factorized apart
        bool _blockLU = false;
        magma_int_t *_h_a = NULL; // volume size of each matrix
        magma_int_t *_d_a = NULL, *_d_b = NULL, *_d_ones = NULL; // _d_ones : unit increments of the gemv
        magma_int_t *_d_lda = NULL, *_d_ldb = NULL; // leading dimensions of C (a) and of L, M (b)
        Magma_Scalar **_dD_array = NULL, **_dL_array = NULL, **_dXb_array = NULL;
        Magma_Scalar **_dA_array = NULL;
        Magma_Scalar **_dX_array = NULL;
        // GMSHDDM_MAGMA_SYMMETRIC=1 : C and M as A = L L^T (complex symmetric, no conjugate, no pivoting : LDL^T with sqrt(D) in L),
        // only the lower block columns are stored. Each matrix is cut in _symP block columns (GMSHDDM_MAGMA_SYMMETRIC_P).
        struct SymFactor
        {
          int p = 0;
          size_t start = 0, elems = 0; // position and size in _d_A
          std::vector<magma_int_t> n;
          std::vector<std::vector<magma_int_t>> h_o; // h_o[k][i] : first row of block column k (k = p : n)
          std::vector<std::vector<size_t>> pos; // pos[k][i] : block column k of matrix i, from start (ld = max(1, n - h_o[k]))
          std::vector<magma_int_t> maxW, maxRem;
          std::vector<magma_int_t *> d_w, d_rem, d_ld;
          std::vector<Magma_Scalar **> d_diag, d_panel, d_X, d_Xrest;
          size_t ld(int k, size_t i) const { return std::max<magma_int_t>(1, n[i] - h_o[k][i]); }
          size_t w(int k, size_t i) const { return h_o[k + 1][i] - h_o[k][i]; }
          int blockOf(size_t i, size_t col) const { int k = 0; while (col >= (size_t)h_o[k + 1][i]) k++; return k; }
          void layout(const std::vector<magma_int_t> &sizes, int nBlocks, size_t first);
          void free();
        };
        bool _symmetric = false;
        int _symP = 8;
        SymFactor _symC, _symM;
        void uploadSym(SymFactor &f); // pointers into _d_A
        void setSymX(SymFactor &f, const std::vector<size_t> &firstRow);
        void factSym(SymFactor &f);
        void solveSym(SymFactor &f);
        double asymmetry(gmshfem::algebra::MatrixCRS<T_Scalar> &matrix, size_t a);

        // Sparse coupling : all the L blocks in one _nTotal x _nTotal matrix (interface rows, volume columns), T = L X
        bool _sparseL = false;
        size_t _nnzL = 0;
        Mat _Lmat = nullptr;
        std::vector<PetscInt> _lI, _lJ; // host CSR of _Lmat, not copied by PETSc
        std::vector<PetscScalar> _lV;
        Magma_Pointer _d_T = NULL; // same layout as X
        Mat _Tmat = nullptr;
        Vec _TallVec = nullptr;
        bool _lProductReady = false;

        Mat _sparseFullMatrix;
        Vec* _outgoingGVolumeVec;
        Mat* _outgoingGVolumeMat;
        Vec _multRHS;
        Mat _multRHSMat;
        VecScatter _fromPaddedToPetsc;
        VecScatter _fromPetscToPadded;
        // Multi RHS
        Mat _Xmat = nullptr; // PETSc view of X (_nTotal x _numRhs), output of the SpMM
        Vec _XallVec = nullptr; // same array as a flat vector
        bool _multiProductReady = false;
        Vec _gColWrap = nullptr, _bColWrap = nullptr; // one column of superG / of the padded _d_B
        VecScatter _colToPadded = nullptr; // superG column -> padded _d_B column
        VecScatter _blockedToInterfaceScatter = nullptr; // X (_nTotal * _numRhs) -> local block of Y

        #endif // HAVE_MAGMA
        // Ordre des opérations : sparseFullMatrix * dB = dX puis getrs(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND