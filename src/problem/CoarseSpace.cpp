// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "CoarseSpace.h"
#include "Formulation.h"

namespace gmshddm
{
  namespace problem
  {

    template< class T_Scalar >
    bool SubdomainCoarseSpace::isConsistent(const Formulation< T_Scalar > &formulation) const
    {
        if (domain >= formulation.size())
            return false;
        auto expectedSize = formulation.getNumInterfaceDofsOnDomain(domain);
        for (const auto &mode : gji)
        {
            if (mode.size() != expectedSize)
                return false;
        }
        for (const auto &mode : gij)
        {
            if (mode.size() != expectedSize)
                return false;
        }
        return true;
    }

    template< class T_Scalar >
    void SubdomainCoarseSpace::setGijFromComputation(Formulation< T_Scalar > &formulation)
    {
      PetscFunctionBeginUser;
      if (domain >= formulation.size())
        throw gmshfem::common::Exception("SubdomainCoarseSpace::setGijFromComputation: domain index out of range");
      auto expectedSize = formulation.getNumInterfaceDofsOnDomain(domain);
      for (const auto &mode : gji)
      {
        if (mode.size() != expectedSize)
          throw gmshfem::common::Exception("SubdomainCoarseSpace::setGijFromComputation: mode size in input does not match number of interface dofs on domain. Got " + std::to_string(mode.size()) + ", expected " + std::to_string(expectedSize));
      }
      size_t numModes = gji.size();
      size_t numRows = formulation.getNumVolumeDofsOnDomain(domain);
      Mat GJI;
      size_t numRowsGJI = formulation.getNumInterfaceDofsOnDomain(domain);
      
      PetscCallVoid(MatCreateSeqDense(PETSC_COMM_SELF, numRowsGJI, numModes, nullptr, &GJI));
      for (size_t modeIdx = 0; modeIdx < numModes; ++modeIdx)
      {
        auto &mode = gji.at(modeIdx);
        gmshfem::msg::info << "Resizing mode " << modeIdx << " to " << numRowsGJI << gmshfem::msg::endl;
        mode.resize(numRowsGJI);
        PetscScalar *array;
        PetscCallVoid(MatDenseGetColumn(GJI, modeIdx, &array));
        for (size_t i = 0; i < numRowsGJI; ++i)
        {
          array[i] = mode.at(i);
        }
        PetscCallVoid(MatDenseRestoreColumn(GJI, &array));
      }
      Mat RHS;
      PetscCallVoid(MatCreateSeqDense(PETSC_COMM_SELF, numRows, numModes, nullptr, &RHS));
      PetscCallVoid(formulation.rhsMatrixProduct(domain, GJI, RHS));
      Mat VOL;
      PetscCallVoid(MatDuplicate(RHS, MAT_DO_NOT_COPY_VALUES, &VOL));
      PetscCallVoid(formulation.localSubdomainMatSolve(domain, RHS, VOL));

      gij.resize(numModes);
      for (size_t modeIdx = 0; modeIdx < numModes; ++modeIdx)
      {
        auto &mode = gij.at(modeIdx);
        mode.resize(numRowsGJI);
        PetscScalar *array;
        PetscCallVoid(MatDenseGetColumn(VOL, modeIdx, &array));
        for (size_t i = 0; i < numRowsGJI; ++i)
        {
          mode[i] = array[i];
        }
        PetscCallVoid(MatDenseRestoreColumn(VOL, &array));
      }

      PetscCallVoid(MatDestroy(&GJI));
      PetscCallVoid(MatDestroy(&RHS));
      PetscCallVoid(MatDestroy(&VOL));

      PetscFunctionReturnVoid();
    }

    // Explicit instantiations
    template bool SubdomainCoarseSpace::isConsistent< std::complex< float > >(const Formulation< std::complex< float > > &formulation) const;
    template bool SubdomainCoarseSpace::isConsistent< std::complex< double > >(const Formulation< std::complex< double > > &formulation) const;

    template void SubdomainCoarseSpace::setGijFromComputation< std::complex< float > >(Formulation< std::complex< float > > &formulation);
    template void SubdomainCoarseSpace::setGijFromComputation< std::complex< double > >(Formulation< std::complex< double > > &formulation);

  } // namespace problem
} // namespace gmshddm
