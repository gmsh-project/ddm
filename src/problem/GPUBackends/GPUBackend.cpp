#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "GPUBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>

namespace gmshddm 
{
  namespace problem 
  {

    template< class T_Scalar >
    bool GPUBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
      return false;
    }

    template< class T_Scalar >
    bool GPUBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat > &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
      return false;
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::factAndSolve()
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::solve()
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      this->getSolution(_whereToPutIt);
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, 
                                                      std::unordered_map< unsigned, unsigned >& _interfaceSizes,
                                                      std::map<unsigned, IS>& _interfaceIndices,
                                                      std::map<unsigned, IS> &_shiftedIdentity,
                                                      unsigned localGSize,
                                                      Vec &outgoingGVolumeVec,
                                                      std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, 
                                             std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, 
                                             std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      throw gmshfem::common::Exception("Default GPUBackend class called, this should not happen.");
    }

    template< class T_Scalar >
    void GPUBackend<T_Scalar>::computeFlops()
    {
      if (itCount > 0)
        avg = avg / double(itCount);
      gmshfem::msg::info << "GPU Backend timings over " << itCount << " iterations : min = " << min << " sec, max = " << max << " sec, avg = " << avg << " sec." << gmshfem::msg::endl;
      // In FLOP/S
      double flopPerByte = this->gflops / (data / 1e9);
      gmshfem::msg::info << "GPU Backend performance : AVG : " << this->gflops / avg << " GFLOP/s, MIN : " << this->gflops / max << " GFLOP/s, MAX : " << this->gflops / min << " GFLOP/s, FLOP/Byte : " << flopPerByte << " GFLOP/Byte." << gmshfem::msg::endl;

    }

    template class GPUBackend<std::complex<double>>;
    template class GPUBackend<std::complex<float>>;
    
  } // namespace problem
} // namespace gmshddm
