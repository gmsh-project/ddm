#ifndef H_superLU_BACKEND
#define H_superLU_BACKEND


#include "gmshddmDefines.h"
#include "GPUBackend.h" // Include the GPUBackend interface

#ifdef HAVE_SUPERLUDIST

#endif

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <map>
#include <vector>
#include <complex>
#include <petsc.h>
#include <iostream>


template<class T_Scalar>
struct CudaTypes
{
  #ifdef HAVE_SUPERLUDIST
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
    class superLUBackend: public GPUBackend<T_Scalar>
    {
      public:
        using Cuda_Scalar = typename CudaTypes<T_Scalar>::Cuda_Scalar;
        superLUBackend(int MPI_RANK);
        ~superLUBackend();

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

      private:
        unsigned long long _numMatrices;
        unsigned _numRhs = 0;
        unsigned* _ids;
        unsigned* _vectorSize;
        int _MPI_RANK;
        int* _m;
        int* _n;
        int* _nnz;
        int* _nrhs;
        int _totalNRHS = 0; // Total number of RHS vectors
        unsigned _totalNDom;
        size_t _requiredMemory = 0;

        #ifdef HAVE_SUPERLUDIST
        

        #endif // HAVE_MAGMA
        // Ordre des opérations : dMult * dB = dX puis gesv(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND