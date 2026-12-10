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

    namespace
    {
      // PetscCtxDestroyFn takes a void ** in PETSc 3.22, a PetscCtxRt (void *) later : deduced from the target type
      template< class CtxRt >
      PetscErrorCode destroyRectangularCsr(CtxRt ctx)
      {
        delete *(RectangularCsr **)ctx;
        return PETSC_SUCCESS;
      }
    } // namespace

    template< class T_Scalar >
    RectangularCsr *buildRectangularCsrForRhs(const gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::vector< unsigned long long > &interfaceDofs)
    {
      // A * P with P selecting the interface columns, extracted directly : a MatMatMult per subdomain cost
      // ~2.3 s per rank at 3250 subdomains. Same pattern (structural zeros kept), same values (products by 1).
      const auto &ai = mat.ai();
      const auto &aj = mat.aj();
      const auto &av = mat.a();
      const PetscInt volSize = ai.size() - 1;
      const PetscInt interfaceSize = interfaceDofs.size();

      // Column of A -> interface positions k (in increasing k)
      std::vector< PetscInt > start(volSize + 1, 0), ks(interfaceSize);
      for(PetscInt k = 0; k < interfaceSize; ++k) start[interfaceDofs[k] + 1]++;
      for(PetscInt c = 0; c < volSize; ++c) start[c + 1] += start[c];
      {
        std::vector< PetscInt > fill(start.begin(), start.end() - 1);
        for(PetscInt k = 0; k < interfaceSize; ++k) ks[fill[interfaceDofs[k]]++] = k;
      }

      auto *csr = new RectangularCsr;
      csr->numRows = volSize;
      csr->numCols = interfaceSize;
      auto &rows = csr->rows;
      auto &cols = csr->cols;
      auto &vals = csr->vals;
      rows.assign(volSize + 1, 0);
      std::vector< std::pair< PetscInt, PetscScalar > > row;
      for(PetscInt r = 0; r < volSize; ++r) {
        row.clear();
        for(auto p = ai[r]; p < ai[r + 1]; ++p) {
          const PetscInt c = aj[p];
          for(PetscInt q = start[c]; q < start[c + 1]; ++q) row.emplace_back(ks[q], PetscScalar(av[p]));
        }
        std::sort(row.begin(), row.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
        for(const auto &[k, v] : row) {
          cols.push_back(k);
          vals.push_back(v);
      }
        rows[r + 1] = cols.size();
        }

      // Not empty, so that data() is a valid pointer even without any interface column
      if(cols.empty()) {
        cols.reserve(1);
        vals.reserve(1);
      }
      return csr;
    }

    Mat wrapRectangularCsr(RectangularCsr *csr)
    {
      Mat AP;
      MatCreateSeqAIJWithArrays(PETSC_COMM_SELF, csr->numRows, csr->numCols, csr->rows.data(), csr->cols.data(), csr->vals.data(), &AP);
      PetscObjectContainerCompose((PetscObject)AP, "gmshddm_csr_storage", csr, destroyRectangularCsr);
      return AP;
    }

    template< class T_Scalar >
    Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::vector< unsigned long long > &interfaceDofs)
    {
      return wrapRectangularCsr(buildRectangularCsrForRhs(mat, interfaceDofs));
    }

    template Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< std::complex< float > > &mat, const std::vector< unsigned long long > &interfaceDofs);
    template Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< std::complex< double > > &mat, const std::vector< unsigned long long > &interfaceDofs);
    template RectangularCsr *buildRectangularCsrForRhs(const gmshfem::algebra::MatrixCRS< std::complex< float > > &mat, const std::vector< unsigned long long > &interfaceDofs);
    template RectangularCsr *buildRectangularCsrForRhs(const gmshfem::algebra::MatrixCRS< std::complex< double > > &mat, const std::vector< unsigned long long > &interfaceDofs);
    
    #define USE_FULL_LU_ON_FIELDSPLIT

    namespace {
      PetscErrorCode exportMatrixMarket(Mat mat, const char *label)
      {
        PetscFunctionBeginUser;
        char filename[128];
        snprintf(filename, sizeof(filename), "failed_factorization_%s.mtx", label);
        for(char *p = filename; *p; ++p)
          if(*p == ' ') *p = '_';
        PetscViewer viewer;
        PetscCall(PetscViewerASCIIOpen(PETSC_COMM_SELF, filename, &viewer));
        PetscCall(PetscViewerPushFormat(viewer, PETSC_VIEWER_ASCII_MATRIXMARKET));
        PetscCall(MatView(mat, viewer));
        PetscCall(PetscViewerPopFormat(viewer));
        PetscCall(PetscViewerDestroy(&viewer));
        PetscFunctionReturn(0);
      }

      PetscErrorCode checkMumpsFactorization(Mat F, Mat origMat, const char *label)
      {
        PetscFunctionBeginUser;

        MatFactorError ferr;
        PetscCall(MatFactorGetError(F, &ferr));
        if(ferr != MAT_FACTOR_NOERROR) {
          PetscCall(exportMatrixMarket(origMat, label));
          SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB,
                  "MUMPS factorization failed (%s): MatFactorError = %d (matrix exported to .mtx)",
                  label, (int)ferr);
        }

        PetscInt infog1 = 0;
        PetscCall(MatMumpsGetInfog(F, 1, &infog1));
        if(infog1 < 0) {
          PetscInt infog2 = 0;
          PetscCall(MatMumpsGetInfog(F, 2, &infog2));
          PetscCall(exportMatrixMarket(origMat, label));
          SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB,
                  "MUMPS factorization failed (%s): INFOG(1) = %d, INFOG(2) = %d (matrix exported to .mtx)",
                  label, (int)infog1, (int)infog2);
        }

        PetscFunctionReturn(0);
      }
    } // anonymous namespace

    PetscErrorCode getSubdomainSolver(Mat volumeProblem, const std::vector< PetscInt > &volumeIndices, KSP* out, size_t& outMegaByte, size_t idom)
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
      PetscCall(KSPSetFromOptions(ksp));
      PC pc;
      PetscCall(KSPGetPC(ksp, &pc));
      {
        PetscReal norm;
        PetscCall(MatNorm(volumeProblem, NORM_FROBENIUS, &norm));
        if(PetscIsNanReal(norm) || PetscIsInfReal(norm)) {
          char nanLabel[64];
          snprintf(nanLabel, sizeof(nanLabel), "nan_dom%zu", idom);
          PetscCall(exportMatrixMarket(volumeProblem, nanLabel));
          SETERRQ(PETSC_COMM_SELF, PETSC_ERR_FP,
                  "Subdomain matrix %zu contains NaN/Inf (norm = %g, exported to .mtx)", idom, (double)norm);
        }
      }
      if(mode == "lu") {
        PetscCall(PCSetType(pc, PCLU));
        PetscCall(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
        PetscCall(KSPSetUp(ksp));
        PetscCall(PCSetUp(pc));
        Mat F;
        PetscCall(PCFactorGetMatrix(pc, &F));
        char luLabel[64];
        snprintf(luLabel, sizeof(luLabel), "lu_dom%zu", idom);
        PetscCall(checkMumpsFactorization(F, volumeProblem, luLabel));
        PetscInt ival = 0;
        PetscCall(MatMumpsGetInfo(F, 16, &ival));
        outMegaByte = ival;
      }
      else if(mode == "cholesky_split" || mode == "lu_split") {
        PetscCall(PCSetType(pc, PCFIELDSPLIT));
        PetscCall(PCFieldSplitSetType(pc, PC_COMPOSITE_MULTIPLICATIVE));

        IS is;
        PetscCall(ISCreateGeneral(PETSC_COMM_SELF, volumeIndices.size(), volumeIndices.data(), PETSC_COPY_VALUES, &is));
        PetscCall(PCFieldSplitSetIS(pc, "volume_data", is));
        PetscCall(KSPSetUp(ksp));
        PetscCall(ISDestroy(&is));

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
          PetscCall(KSPSetUp(subksp[i]));
          PetscCall(PCSetUp(subpc));
          {
            Mat Fi;
            PetscCall(PCFactorGetMatrix(subpc, &Fi));
            char label[64];
            snprintf(label, sizeof(label), "split_block_%d_dom%zu", (int)i, idom);
            Mat subMat;
            PetscCall(KSPGetOperators(subksp[i], &subMat, NULL));
            PetscCall(checkMumpsFactorization(Fi, subMat, label));
          }
        }
        PC pc0;
        PetscCall(KSPGetPC(subksp[0], &pc0));
        Mat F;
        PetscCall(PCFactorGetMatrix(pc0, &F));
        PetscInt ival = 0;
        PetscCall(MatMumpsGetInfo(F, 16, &ival));
        outMegaByte = ival;
      }
      else {
        throw std::runtime_error("Unknown subdomain solver type: " + mode);
      }


      //PetscCall(KSPSetUp(ksp));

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
    std::pair< PetscInt, PetscInt > getLocalIndexAndRank(PetscInt globalDof, const std::vector< PetscInt > &rstarts)
    {
      PetscInt localDof = -1;
      PetscInt rank = -1;
      for(PetscInt i = 0; i < rstarts.size() - 1; i++) {
        if(globalDof >= rstarts[i] && globalDof < rstarts[i + 1]) {
          localDof = globalDof - rstarts[i];
          rank = i;
          break;
        }
      }
      if (localDof == -1) {
        throw std::runtime_error("Could not find local index for global dof " + std::to_string(globalDof));
      }
      if (rank == -1) {
        throw std::runtime_error("Could not find rank for global dof " + std::to_string(globalDof));
      }
      return std::make_pair(localDof, rank);
    }

    PetscErrorCode getActualMemory(KSP localSolver, size_t &cumulativeNNZ, size_t &cumulativeIntegers)
    {
      PetscFunctionBeginUser;
      PC pc;
      auto append = [&cumulativeNNZ, &cumulativeIntegers](PC pc) {
        PetscInt nnz, integers;
        Mat F;
        PCType type;
        PCGetType(pc, &type);
        if(strcmp(type, "lu") && strcmp(type, "cholesky")) {
          throw gmshfem::common::Exception("getNumNNZandIntegers()::append called on a bad PC type: " + std::string(type));
        }
        PCFactorGetMatrix(pc, &F);
        MatMumpsGetInfo(F, 9, &nnz);
        MatMumpsGetInfo(F, 10, &integers);
        cumulativeNNZ += nnz > 0 ? nnz : -1000000 * nnz;
        cumulativeIntegers += integers > 0 ? integers : -1000000 * integers;
      };

      KSPGetPC(localSolver, &pc);
      PCType type;

      PCGetType(pc, &type);
      if(strcmp(type, "fieldsplit") == 0) {
        KSP *subksp;
        PetscInt nsubksp;
        PCFieldSplitGetSubKSP(pc, &nsubksp, &subksp);
        for(PetscInt i = 0; i < nsubksp; i++) {
          KSPGetPC(subksp[i], &pc);
          append(pc);
        }
      }
      else if(strcmp(type, "lu") == 0 || strcmp(type, "cholesky") == 0) {
        append(pc);
      }
      else {
        throw gmshfem::common::Exception("getNumNNZandIntegers() called on a bad PC type: " + std::string(type));
      }

      PetscFunctionReturn(0);
    }
  } // namespace problem
} // namespace gmshddm