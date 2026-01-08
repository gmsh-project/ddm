#ifndef H_superLU_BACKEND
#define H_superLU_BACKEND


#include "gmshddmDefines.h"
#include "GPUBackend.h" // Include the GPUBackend interface

#ifdef HAVE_GINKGO
#include <ginkgo/ginkgo.hpp>
#endif

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <map>
#include <vector>
#include <complex>
#include <petsc.h>
#include <iostream>


namespace gmshddm
{
  namespace problem
  {
    template< class T_Scalar >
    class GinkgoBackend: public GPUBackend<T_Scalar>
    {
      public:
        GinkgoBackend(int MPI_RANK);
        ~GinkgoBackend();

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

        #ifdef HAVE_GINKGO
        std::shared_ptr<gko::Executor> _executorGPU;
        std::shared_ptr<gko::Executor> _executorCPU;
        // No batch so loop over vector :(
        std::vector<gko::matrix::Csr<T_Scalar, size_t>> _ginkgoMatrices;
        std::vector<gko::matrix::Dense<T_Scalar>> _ginkgoRHS;
        std::vector<gko::matrix::Dense<T_Scalar>> _ginkgoSolutions;
        
        std::vector<gko::solver>


        T_Scalar** _batch_x_pointers_h = nullptr; // Host pointers to the batch of RHS vectors

        T_Scalar* _batch_x_values_h = nullptr; // Host pointer to the batch of RHS vectors
        T_Scalar* _batch_x_values_d = nullptr; // Device pointer to the batch of RHS vectors
        
        T_Scalar** _batch_b_pointers_h = nullptr; // Host pointers to the batch of RHS vectors

        T_Scalar* _batch_b_values_h = nullptr; // Host pointer to the batch of RHS vectors
        T_Scalar* _batch_b_values_d = nullptr; // Device pointer to the batch of RHS vector

        #endif // HAVE_MAGMA
        // Ordre des opérations : dMult * dB = dX puis gesv(dA, dX) = dX
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_BACKEND