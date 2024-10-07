// GmshDDM - Copyright (C) 2024, B.Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Formulation.h"
#include "GmshDdm.h"
#include "MPIInterface.h"
#include "Options.h"
#include "Solvers.h"
#include "gmshddmDefines.h"
#include "resources.h"

#include <CSVio.h>
#include <gmshfem/CSVio.h>
#include <gmshfem/Dof.h>
#include <gmshfem/Message.h>
#include <gmshfem/Vector.h>
#include <gmshfem/VectorFactory.h>
#include <regex>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef HAVE_PETSC
#include "SparseMatrixHelpers.h"

#include <petsc.h>
#endif

namespace gmshddm
{
  namespace problem
  {

    template< class T_Scalar >
    gmshfem::algebra::MatrixCRS< T_Scalar > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::set< unsigned long long > &interfaceDofs)
    {
      size_t size = mat.ai().size() - 1;

      std::vector< unsigned long long > ai(size + 1), aj;
      std::vector< T_Scalar > av;

      size_t counter = 0;
      for(size_t i = 0; i < size; i++) {
        ai[i] = counter;
        for(size_t jj = mat.ai()[i]; jj < mat.ai()[i + 1]; jj++) {
          size_t j = mat.aj()[jj];
          if(interfaceDofs.find(j) != interfaceDofs.end()) {
            aj.push_back(j);
            av.push_back(mat.a()[jj]);
            counter++;
          }
        }
      }
      // Add a dummy value to ensure correct number of columns
      if(aj.back() != size - 1) {
        aj.push_back(size - 1);
        av.push_back(0);
        counter++;
      }
      ai[size] = counter;
      return gmshfem::algebra::MatrixCRS< T_Scalar >(std::move(ai), std::move(aj), std::move(av));
    }

    template gmshfem::algebra::MatrixCRS< std::complex< float > > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< std::complex< float > > &mat, const std::set< unsigned long long > &interfaceDofs);
    template gmshfem::algebra::MatrixCRS< std::complex< double > > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< std::complex< double > > &mat, const std::set< unsigned long long > &interfaceDofs);


    template< class T_Scalar >
    Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::vector< unsigned long long > &interfaceDofs)
    {

      gmshfem::msg::debug << "Received interfaceDofs of size " << interfaceDofs.size() << gmshfem::msg::endl;
      Mat P;
      PetscInt volSize = mat.ai().size() - 1;
      PetscInt interfaceSize = interfaceDofs.size();

      using Position = std::pair< PetscInt, PetscInt >;
      std::vector< Position > positions;
      for(size_t k = 0; k < interfaceDofs.size(); ++k) {
        PetscInt i = interfaceDofs[k];
        positions.push_back(std::make_pair(i, k));
      }

      std::sort(positions.begin(), positions.end(), [](const Position &a, const Position &b) { return a.first < b.first; });
      gmshfem::msg::debug << "Positions.size() is " << positions.size() << gmshfem::msg::endl;
      std::vector< PetscInt > rows{0}, cols;
      std::vector< PetscScalar > vals;
      PetscInt row = 0;
      for(Position pos : positions) {
        while(row != pos.first) {
          rows.push_back(rows.back());
          row++;
        }
        rows.push_back(rows.back() + 1);
        cols.push_back(pos.second);
        vals.push_back(1);
        row++;
      }
      // Complete rows
        while(row != volSize) {
            rows.push_back(rows.back());
            //cols.push_back(0);
            //vals.push_back(0);
            row++;
        }


      auto err = MatCreateSeqAIJWithArrays(PETSC_COMM_SELF, volSize, interfaceSize, rows.data(), cols.data(), vals.data(), &P);
      Mat femPetsc = mat.getPetsc();
      Mat AP;
      err = MatMatMult(femPetsc, P, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &AP);
      MatDestroy(&P);
      mat.removePetsc();
      return AP;
    }

    template Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< std::complex< float > > &mat, const std::vector< unsigned long long > &interfaceDofs);
    template Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< std::complex< double > > &mat, const std::vector< unsigned long long > &interfaceDofs);
    
    #define USE_FULL_LU_ON_FIELDSPLIT
    PetscErrorCode getSubdomainSolver(Mat volumeProblem, const std::vector< PetscInt > &volumeIndices, KSP* out)
    {
      PetscFunctionBeginUser;


      std::string mode = "cholesky_split";
      if(gmshddm::common::GmshDdm::currentInstance())
        gmshddm::common::GmshDdm::currentInstance()->userDefinedParameter(mode, "ddm_sub_solver_config");

      KSP ksp;

      PetscCall(KSPCreate(PETSC_COMM_SELF, &ksp));
      PetscCall(KSPSetOperators(ksp, volumeProblem, volumeProblem));
      PetscCall(KSPSetType(ksp, KSPPREONLY));

      PetscCall(KSPAppendOptionsPrefix(ksp, "ddm_sub_"));
      PetscCall(KSPSetReusePreconditioner(ksp, PETSC_TRUE));
      if (gmshddm::mpi::getMPIRank() == 0)
        PetscCall(KSPSetFromOptions(ksp));
      PC pc;
      PetscCall(KSPGetPC(ksp, &pc));
      if(mode == "lu") {
        PetscCall(PCSetType(pc, PCLU));
        PetscCall(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
      }
      else if(mode == "cholesky_split" || mode == "lu_split") {
        PetscCall(PCSetType(pc, PCFIELDSPLIT));
        PetscCall(PCFieldSplitSetType(pc, PC_COMPOSITE_MULTIPLICATIVE));
        //PetscViewerAndFormat *vf;
        //PetscViewerAndFormatCreate(PETSC_VIEWER_STDOUT_(PETSC_COMM_SELF), PETSC_VIEWER_DEFAULT, &vf);
        //KSPMonitorSet(ksp, (PetscErrorCode(*)(KSP, PetscInt, PetscReal, void *))KSPMonitorResidual, vf, (PetscErrorCode(*)(void **))PetscViewerAndFormatDestroy);
        //PetscViewerAndFormatDestroy(&vf);

        IS is;
        PetscCall(ISCreateGeneral(PETSC_COMM_SELF, volumeIndices.size(), volumeIndices.data(), PETSC_COPY_VALUES, &is));
        PetscCall(PCFieldSplitSetIS(pc, "volume_data", is));
        PetscCall(KSPSetUp(ksp));

        KSP *subksp;
        PetscInt nsubksp;
        PetscCall(PCFieldSplitGetSubKSP(pc, &nsubksp, &subksp));
        for(PetscInt i = 0; i < nsubksp; i++) {
          PetscCall(KSPSetType(subksp[i], KSPPREONLY));
          PetscCall(KSPSetReusePreconditioner(subksp[i], PETSC_TRUE));
          PC subpc;
          PetscCall(KSPGetPC(subksp[i], &subpc));
          PetscCall(PCSetType(subpc, mode == "lu_split" ? PCLU : PCCHOLESKY));
          PetscCall(PCFactorSetMatSolverType(subpc, MATSOLVERMUMPS));
          PetscCall(KSPSetTolerances(subksp[i], 1e-6, PETSC_DEFAULT, PETSC_DEFAULT, PETSC_DEFAULT));
          PetscCall(KSPSetFromOptions(subksp[i]));
        }
      }
      else {
        throw std::runtime_error("Unknown subdomain solver type: " + mode);
      }


      PetscCall(KSPSetUp(ksp));

      *out = ksp;
      PetscFunctionReturn(0);
    }
    PetscErrorCode getSubdomainMemoryEstimate(Mat volumeProblem, const std::vector< PetscInt > &volumeIndices, bool useCholesky, gmshfem::common::Memory &mem)
    {
      PetscFunctionBeginUser;
      Mat volume;
      IS is;
      PetscCall(ISCreateGeneral(PETSC_COMM_SELF, volumeIndices.size(), volumeIndices.data(), PETSC_COPY_VALUES, &is));
      PetscCall(MatCreateSubMatrix(volumeProblem, is, is, MAT_INITIAL_MATRIX, &volume));

      Mat matFac;
      MatGetFactor(volume, MATSOLVERMUMPS, useCholesky ? MAT_FACTOR_CHOLESKY : MAT_FACTOR_LU, &matFac);
      if(useCholesky) {
        MatCholeskyFactorSymbolic(matFac, volume, NULL, NULL);
      }
      else {
        MatLUFactorSymbolic(matFac, volume, NULL, NULL, NULL);
      }
      PetscInt ival = 0;
      MatMumpsGetInfog(matFac, 16, &ival);
      PetscCall(MatDestroy(&matFac));


      // Add the complement, i.e. the surface part:
      Mat surfaceProblem;
      IS isComplement;
      PetscInt m, n;
      MatGetSize(volumeProblem, &m, &n);
      PetscCall(ISComplement(is, 0, m, &isComplement));
      PetscCall(MatCreateSubMatrix(volumeProblem, isComplement, isComplement, MAT_INITIAL_MATRIX, &surfaceProblem));

      MatGetFactor(surfaceProblem, MATSOLVERMUMPS, useCholesky ? MAT_FACTOR_CHOLESKY : MAT_FACTOR_LU, &matFac);
      if(useCholesky) {
        MatCholeskyFactorSymbolic(matFac, surfaceProblem, NULL, NULL);
      }
      else {
        MatLUFactorSymbolic(matFac, surfaceProblem, NULL, NULL, NULL);
      }
      PetscInt ivalSurf = 0;
      MatMumpsGetInfog(matFac, 16, &ivalSurf);
      PetscCall(MatDestroy(&matFac));

      PetscCall(MatDestroy(&surfaceProblem));
      PetscCall(ISDestroy(&isComplement));
      PetscCall(ISDestroy(&is));
      PetscCall(MatDestroy(&volume));

      gmshfem::msg::info << "Volume and surface : " << ival << " " << ivalSurf << gmshfem::msg::endl;
      mem = gmshfem::common::Memory((ival + ivalSurf) * 1e6);

      PetscFunctionReturn(0);
    }
  } // namespace problem
} // namespace gmshddm