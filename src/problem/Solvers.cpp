// GmshDDM - Copyright (C) 2019-2021, A. Royer, C. Geuzaine, B. Martin, Université de Liège
// GmshDDM - Copyright (C) 2022, A. Royer, C. Geuzaine, B. Martin, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Solvers.h"

#include "Formulation.h"
#include "MPIInterface.h"
#include "TwoLevelPreconditioner.h"
#include "resources.h"

#include <algorithm>
#include <gmshfem/Message.h>

#include <regex>


#ifdef HAVE_PETSC
#include <petsc.h>
#endif


namespace gmshddm
{


  namespace problem
  {

    template< class T_Scalar >
    void AbstractIterativeSolver< T_Scalar >::_runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm)
    {
      _absoluteResidual.push_back(rnorm);
      _relativeResidual.push_back(rnorm / _absoluteResidual[0]);

      const unsigned int MPI_Rank = mpi::getMPIRank();
      if(MPI_Rank == 0 && iteration % 100 == 0) {
        gmshfem::msg::info << " - Iteration " << iteration << ": absolute residual = " << _absoluteResidual.back() << ", relative residual = " << _relativeResidual.back() << gmshfem::msg::endl;
      }
      gmshddm::common::s_printResources("DDM Iteration");
    }

    template< class T_Scalar >
    void JacobiIterativeSolver< T_Scalar >::solve(Mat A, Vec X, Vec Y, Vec RHS, double relTol, int maxIter, gmshfem::system::AbstractMonitor* monitor)
    {


      PetscReal r0;
      VecNorm(RHS, NORM_2, &r0);
      const double stopCriterion = relTol * r0;

#ifndef HAVE_PETSC
      gmshfem::msg::error << "PETSc is required for the Jacobi iterative solver." << gmshfem::msg::endl;
#endif

      Vec W; // residual
      VecDuplicate(RHS, &W);

      VecSet(X, 0.);
      PetscReal norm = 1;
      int i = 0;
      do { // jacobi
        MatVectProductA< T_Scalar >(A, X, Y);
        VecAYPX(Y, 1., RHS);
        VecWAXPY(W, -1., X, Y);
        VecCopy(Y, X);

        VecNorm(W, NORM_2, &norm);
        this->_runIterationOperations(i, norm);
        i++;

      } while(norm > stopCriterion && i < maxIter);
      VecDestroy(&W);
    }

    template< class T_Scalar >
    std::string JacobiIterativeSolver< T_Scalar >::solverName() const
    {
      return "jacobi";
    }

    template< class T_Scalar >
    ProductType JacobiIterativeSolver< T_Scalar >::productType() const
    {
      return ProductType::A;
    }


    template< class T_Scalar >
    void KSPIterativeSolver< T_Scalar >::solve(Mat A, Vec X, Vec Y, Vec RHS, double relTol, int maxIter, gmshfem::system::AbstractMonitor* monitor)
    {


#ifndef HAVE_PETSC
      gmshfem::msg::error << "PETSc is required for KSP iterative solvers." << gmshfem::msg::endl;
#endif
      gmshfem::common::Timer time;
      time.tick();
      std::string solverBase = _solverName;
      std::set< std::string > solverMod;
      {
        const std::regex sep("\\+");
        std::list< std::string > split;
        std::copy(std::sregex_token_iterator(_solverName.begin(), _solverName.end(), sep, -1),
                  std::sregex_token_iterator(),
                  std::back_inserter(split));

        if(!split.empty()) {
          std::list< std::string >::iterator it = split.begin();
          solverBase = *(it++);
          for(; it != split.end(); it++)
            solverMod.insert(*it);
        }
      }
      KSP ksp;
      PC pc;
      KSPCreate(MPI_COMM_WORLD, &ksp);
      KSPSetFromOptions(ksp);
      KSPSetOperators(ksp, A, A);
      KSPSetType(ksp, solverBase.c_str());
      KSPMonitorSet(ksp, (PetscErrorCode(*)(KSP, PetscInt, PetscReal, void *))PetscInterface< T_Scalar, PetscScalar, PetscInt >::kspPrint, this, NULL);
      if (monitor) {
        KSPMonitorSet(ksp, [](KSP ksp, PetscInt it, PetscReal rn, void * ctx) -> PetscErrorCode
        {gmshfem::system::AbstractMonitor* monitor= static_cast<gmshfem::system::AbstractMonitor*> (ctx);
        return monitor->Monitor(ksp, it, rn);},  monitor, nullptr);
      }
      KSPSetTolerances(ksp, relTol, PETSC_DEFAULT, PETSC_DEFAULT, maxIter);
      KSPGetPC(ksp, &pc);
      if(_coarseSpace) {
        gmshfem::msg::info << "Using two-level "
                           << twoLevelCorrectionName(_coarseCorrection)
                           << gmshfem::msg::endl;
        buildTwoLevelPC(pc, A, _coarseSpace, _coarseCorrection);
      }
      else {
        PCSetType(pc, PCNONE);
      }
      if(solverBase == "gmres") {
        // KSPSetFromOptions already ran above: an unconditional restart would override the command line
        PetscBool hasRestart = PETSC_FALSE;
        PetscOptionsHasName(nullptr, nullptr, "-ksp_gmres_restart", &hasRestart);
        // Capped: the Hessenberg is allocated upfront in restart^2, and some tutorials pass maxIter = 1e6
        if(!hasRestart) KSPGMRESSetRestart(ksp, std::min(maxIter, 1000));
        if(solverMod.count("mgs")) {
          KSPGMRESSetOrthogonalization(ksp, KSPGMRESModifiedGramSchmidtOrthogonalization);
          gmshfem::msg::info << "Using modified Gram-Schmidt in GMRES" << gmshfem::msg::endl;
        }
      }
      else if(solverBase == "bcgsl")
        KSPBCGSLSetEll(ksp, 6);
      time.tock();
      gmshfem::msg::info << "KSP solver setup done in " << time << " s" << gmshfem::msg::endl;
      gmshfem::common::Timer solveTime;
      solveTime.tick();
      KSPSolve(ksp, RHS, Y);
      solveTime.tock();

      // A "converged in N iterations" report is meaningless if PETSc actually exited on a
      // divergence (e.g. KSP_DIVERGED_NANORINF from a NaN/Inf in the operator or RHS) rather
      // than on the requested tolerance -- print the real reason so a suspiciously fast solve
      // can be told apart from a genuine one.
      KSPConvergedReason reason;
      KSPGetConvergedReason(ksp, &reason);
      if(reason < 0) {
        gmshfem::msg::warning << "KSP did NOT converge: reason = " << KSPConvergedReasons[reason]
                              << " -- the reported iteration count/residual below reflects an "
                              << "aborted solve, not a converged one." << gmshfem::msg::endl;
      } else {
        gmshfem::msg::info << "KSP converged: reason = " << KSPConvergedReasons[reason] << gmshfem::msg::endl;
      }

      gmshfem::msg::info << "KSP solver converged in " << solveTime << " s" << gmshfem::msg::endl;
      PetscInt counter;
      KSPGetTotalIterations(ksp, &counter);
      // Operator products : one per GMRES iteration plus one per restart, two per BiCGStab iteration
      PetscInt realCounter = counter;
      PetscBool isGmres, isBcgs;
      PetscObjectTypeCompareAny((PetscObject)ksp, &isGmres, KSPGMRES, KSPFGMRES, KSPLGMRES, ""); // the others have no restart to query
      PetscObjectTypeCompareAny((PetscObject)ksp, &isBcgs, KSPBCGS, KSPBCGSL, "");
      if(isGmres) {
        PetscInt restart;
        KSPGMRESGetRestart(ksp, &restart);
        realCounter += counter / restart;
      }
      else if(isBcgs)
        realCounter *= 2;
      if(this->_absoluteResidual.empty()) {
        // Don't crash if monitor never called for some reason
        gmshfem::msg::warning << "KSP solver converged in " << counter << " (but in reality " << realCounter
                              << " ) iterations, but the monitor never recorded a residual -- treat this solution as suspect."
                              << gmshfem::msg::endl;
      } else {
        gmshfem::msg::info << "KSP solver converged in " << counter << " (but in reality " << realCounter << " ) iterations with absolute residual = " << this->_absoluteResidual.back() << ", relative residual = " << this->_relativeResidual.back() << gmshfem::msg::endl;
      }
      gmshfem::msg::info << "Average iteration time : " << solveTime.time() / static_cast<double>(realCounter) << " s" << gmshfem::msg::endl;
      KSPDestroy(&ksp);
    }

    template< class T_Scalar >
    std::string KSPIterativeSolver< T_Scalar >::solverName() const
    {
      return this->_solverName;
    }

    template< class T_Scalar >
    ProductType KSPIterativeSolver< T_Scalar >::productType() const
    {
      return ProductType::I_A;
    }

    // Instantiate the required templates
    template class AbstractIterativeSolver< std::complex< double > >;
    template class AbstractIterativeSolver< std::complex< float > >;
    template class JacobiIterativeSolver< std::complex< double > >;
    template class JacobiIterativeSolver< std::complex< float > >;
    template class KSPIterativeSolver< std::complex< double > >;
    template class KSPIterativeSolver< std::complex< float > >;

  } // namespace problem


} // namespace gmshddm
