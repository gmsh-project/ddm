// Convert MatrixCrs to dense magma matrix

#ifndef H_GPU_BACKEND
#define H_GPU_BACKEND

#include "gmshddmDefines.h"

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

    enum class GPUBackendType
    {
      MAGMA,
      CUDSS,
      GINKGO,
      SUPERLU,
      MAGMASCHUR,
      NONE
    };

    const std::unordered_map<std::string, GPUBackendType> backendMap = {
      {"magma", GPUBackendType::MAGMA},
      {"cudss", GPUBackendType::CUDSS},
      {"ginkgo", GPUBackendType::GINKGO},
      {"superlu", GPUBackendType::SUPERLU},
      {"magmaschur", GPUBackendType::MAGMASCHUR},
      {"none", GPUBackendType::NONE}
    };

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