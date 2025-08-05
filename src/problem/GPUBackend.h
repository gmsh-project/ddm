// Convert MatrixCrs to dense magma matrix

#ifndef H_MAGMA_HELPER
#define H_MAGMA_HELPER

/* Pour gérer le fait de pas forcément avoir magma, il faut rajouter ceci à chaque fonctions :
#ifndef HAVE_MAGMA
throw gmshfem::common::Exception("MAGMA is not available");
#else
*L'ensemble de la fonction*
#endif
*/
#include "gmshddmDefines.h"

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


namespace gmshddm
{
  namespace problem
  {
    template< class T_Scalar > // Magma Scalar and not Template Scalar because Magna can't handle std::complex
    class GPUBackend
    {
      public:
        GPUBackend() {};
        virtual ~GPUBackend() {};

        // Process unordered map of CRS matrices to be used in batched routines
        virtual bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms);
        virtual void uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs);
        virtual void factAndSolve(); // Premier solve qui donne la factorisation LU pour les matrices
        virtual void solve(); // Solve une fois qu'on a la factorisation LU avec un nouvbeau RHS (partie "directe" du solveur DDM en gros)
        virtual void updateFactRHS(Vec& Gread); // Met à jour le RHS (sparse)
        virtual void uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS); // Met à jour le RHS de la multiplication
        virtual void uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS); // Met à jour le RHS de la multiplication
        virtual void getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt); // Récupère la solution
        virtual void getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt); // Récupère la solution
        virtual void uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified);
        //void setMultRHS(std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize);
        virtual void createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned >& _interfaceSizes, std::map<unsigned, IS>& _interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGSize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes);
        virtual void allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize);

      private:
        
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_HELPER