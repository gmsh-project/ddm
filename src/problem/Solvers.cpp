// GmshDDM - Copyright (C) 2019-2021, A. Royer, C. Geuzaine, B. Martin, Université de Liège
// GmshDDM - Copyright (C) 2022, A. Royer, C. Geuzaine, B. Martin, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Solvers.h"

#include "Formulation.h"
#include "MPIInterface.h"
#include "resources.h"

#include <gmshfem/Message.h>

#include <regex>


#ifdef HAVE_PETSC
#include <petsc.h>
#endif


namespace gmshddm
{


  namespace problem
  {


    // Instantiate the required templates
    template class AbstractIterativeSolver< std::complex< double > >;
    template class AbstractIterativeSolver< std::complex< float > >;
    template class JacobiIterativeSolver< std::complex< double > >;
    template class JacobiIterativeSolver< std::complex< float > >;
    template class GCRIterativeSolver< std::complex< double > >;
    template class GCRIterativeSolver< std::complex< float > >;
    template class KSPIterativeSolver< std::complex< double > >;
    template class KSPIterativeSolver< std::complex< float > >;


    // -----------------------
    // AbstractIterativeSolver
    // -----------------------
    template< class T_Scalar >
    void AbstractIterativeSolver< T_Scalar >::_runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm)
    {
      _absoluteResidual.push_back(rnorm);
      _relativeResidual.push_back(rnorm / _absoluteResidual[0]);

      const unsigned int MPI_Rank = mpi::getMPIRank();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << " - Iteration " << iteration << ": absolute residual = " << _absoluteResidual.back() << ", relative residual = " << _relativeResidual.back() << gmshfem::msg::endl;
      }
      gmshddm::common::s_printResources("DDM Iteration");
    }

    template< class T_Scalar >
    void AbstractIterativeSolver< T_Scalar >::_clearIterationOperations()
    {
      _absoluteResidual.clear();
      _relativeResidual.clear();
    }

    // -----------------------
    //         Jacobi
    // -----------------------
    template< class T_Scalar >
    void JacobiIterativeSolver< T_Scalar >::solve(Mat A, Vec X, Vec Y, Vec RHS, double relTol, int maxIter)
    {
      double r0;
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


    // -----------------------
    //           GCR
    // -----------------------
    template< class T_Scalar >
    GCRIterativeSolver< T_Scalar >::GCRIterativeSolver(const unsigned restart, const unsigned reuse, const unsigned reuseSelect, const bool orthodir, const bool reuseSol): 
    _orthodir(orthodir), _reuseSol(reuseSol), _recomputeAV(), _restart(restart), _reuse(reuse), _reuseSelect(reuseSelect), _iReuse(), _xReuse(), _VReuse(), _AVReuse(), _coeffReuse()
    {
      if (_orthodir)
        _solverName = "orthodir with reuse";
      else
        _solverName = "gcr with reuse";
    }

    template< class T_Scalar >
    GCRIterativeSolver< T_Scalar >::~GCRIterativeSolver()
    {
      if (_xReuse) VecDestroy(&_xReuse);
      if (_VReuse) VecDestroyVecs(_reuse, &_VReuse);
      if (_AVReuse) VecDestroyVecs(_reuse, &_AVReuse);
      if (_coeffReuse) PetscFree(_coeffReuse);
    }
    
    template< class T_Scalar >
    void GCRIterativeSolver< T_Scalar >::solve(Mat A, Vec X, Vec Y, Vec RHS, double relTol, int maxIter)
    {
      PetscScalar Av_dot_r, *val;
      PetscReal   norm_r, norm_Av, *coeff = 0ULL;
      PetscInt    it = 0;
      unsigned    nReuse = std::min(_iReuse, _reuse);
      Vec         v, *V, Av, *AV, r;

      PetscMalloc1(std::max(_restart, _reuse), &val);
      if (_reuse && (_reuseSelect == 2 ||_reuseSelect == 3))
        PetscMalloc1(_restart, &coeff);
      VecDuplicate(RHS, &r);
      VecDuplicateVecs(RHS, _restart, &V);
      VecDuplicateVecs(RHS, _restart, &AV);

      this->_clearIterationOperations();

      // Initial residual
      MatVectProductI_A< T_Scalar >(A, X, r);
      VecAYPX(r, -1.0, RHS);
      VecNorm(r, NORM_2, &norm_r);
      this->_runIterationOperations(it, norm_r);


      /*
       *  Reuse solution
       */ 
      if (_reuseSol) {
        if (_xReuse) {
          VecCopy(_xReuse, Y);
          VecCopy(Y, X);

          // Residual
          MatVectProductI_A< T_Scalar >(A, X, r);
          VecAYPX(r, -1.0, RHS);
          VecNorm(r, NORM_2, &norm_r);
          this->_runIterationOperations(it, norm_r);
        } 
        else
          VecDuplicate(X, &_xReuse);
      }


      /* 
       *  Reuse directions
       */
      if(_reuse) {
        if (nReuse) {

          if (_recomputeAV) {
            for (unsigned i = 0; i < nReuse; ++i) {
              MatVectProductI_A< T_Scalar >(A, _VReuse[i], _AVReuse[i]);

              // Reorthogonalization
              VecMDot(_AVReuse[i], i, _AVReuse, val);
              for (unsigned j = 0; j < i; ++j) val[j] = -val[j];
              VecMAXPY(_VReuse[i], i, val, _VReuse);
              VecMAXPY(_AVReuse[i], i, val, _AVReuse);

              VecNorm(_AVReuse[i], NORM_2, &norm_Av);
              VecScale(_VReuse[i], 1.0 / norm_Av);
              VecScale(_AVReuse[i], 1.0 / norm_Av);
            }
            _recomputeAV = false;
          }


          // Update solution and residual
          VecMDot(r, nReuse, _AVReuse, val);
          VecMAXPY(Y, nReuse, val, _VReuse);
          VecCopy(Y, X);
          for (unsigned i = 0; i < nReuse; ++i) val[i] = - val[i];
          VecMAXPY(r, nReuse, val, _AVReuse);


          // coeff for reuseSelect
          if (_reuse && (_reuseSelect == 2 ||_reuseSelect == 3))
            for (unsigned i = 0; i < nReuse; ++i) _coeffReuse[i] = abs(val[i]);


          VecNorm(r, NORM_2, &norm_r);
          this->_runIterationOperations(it, norm_r);

        }
        else {
          if (_reuse && (_reuseSelect == 2 ||_reuseSelect == 3))
            PetscCalloc1(_reuse, &_coeffReuse);
          VecDuplicateVecs(RHS, _reuse, &_VReuse);
          VecDuplicateVecs(RHS, _reuse, &_AVReuse);
        }
      }


      /*
       *  Solve
       */
      while(this->_relativeResidual.back() > relTol && it < maxIter) {
        Av = r;

        unsigned n;
        for(n = 0; n < _restart; ) {

          // Find new direction
          v = V[n];
          if (_orthodir)
            VecCopy(Av, v);
          else
            VecCopy(r, v);
          Av = AV[n];
          MatVectProductI_A< T_Scalar >(A, v, Av);


          // A-orthogonalize w.r.t. other directions
          VecMDot(Av, n, AV, val);
          for (unsigned j = 0; j < n; ++j) val[j] = - val[j];
          VecMAXPY(v, n, val, V);
          VecMAXPY(Av, n, val, AV);


          // A-orthogonalize w.r.t. reuse directions
          if (nReuse) {
            VecMDot(Av, nReuse, _AVReuse, val);
            for (unsigned j = 0; j < nReuse; ++j) val[j] = -val[j];
            VecMAXPY(v, nReuse, val, _VReuse);
            VecMAXPY(Av, nReuse, val, _AVReuse);
          }


          // Update solution and residual
          VecDotNorm2(r, Av, &Av_dot_r, &norm_Av);
          if (norm_Av == 0) return;
          norm_Av = PetscSqrtReal(norm_Av);
          Av_dot_r /= norm_Av;
          VecScale(v, 1.0 / norm_Av);
          VecScale(Av, 1.0 / norm_Av);

          VecAXPY(Y, Av_dot_r, v);
          VecCopy(Y, X);
          VecAXPY(r, -Av_dot_r, Av);
          VecNorm(r, NORM_2, &norm_r);


          // coeff for reuseSelect
          if (_reuse && (_reuseSelect == 2 ||_reuseSelect == 3))
            coeff[n] = abs(Av_dot_r);


          // Convergence criterion
          ++it; ++n;
          this->_runIterationOperations(it, norm_r);
          if (this->_relativeResidual.back() <= relTol || it >= maxIter)
            break;

        }


        // Store directions
        if (_reuse) {

          // Largest coeff (2) or Smallest coeff (3)
          if (_reuseSelect == 2 || _reuseSelect == 3) {

            for (unsigned i = 0; i < n; ++i) {

              unsigned jExtreme = _reuse - 1;
              for (unsigned j = jExtreme; j-- > 0; ) {
                if ( (_reuseSelect == 2 && _coeffReuse[j] < _coeffReuse[jExtreme]) ||
                     (_reuseSelect == 3 && _coeffReuse[j] > _coeffReuse[jExtreme]) ||
                     _coeffReuse[j] == 0 ) {
                  jExtreme = j;
                }
              }

              while (i < n) {
                if ( (_reuseSelect == 2 && coeff[i] > _coeffReuse[jExtreme]) ||
                     (_reuseSelect == 3 && coeff[i] < _coeffReuse[jExtreme]) ||
                     _coeffReuse[jExtreme] == 0 ) {
                  VecCopy(V[i], _VReuse[jExtreme]);
                  VecCopy(AV[i], _AVReuse[jExtreme]);
                  _coeffReuse[jExtreme] = coeff[i];
                  break;
                }
                ++i;
              }

            }
          }


          // Earliest
          else if (_reuseSelect == 1) {
            for (unsigned i = 0; i < n; ++i) {
              if (i >= _reuse - nReuse)
                break;

              VecCopy(V[i], _VReuse[nReuse + i]);
              VecCopy(AV[i], _AVReuse[nReuse + i]);
            }
          }


          // Latest
          else {
            for(unsigned i = 0; i < n; ++i) {
              VecCopy(V[i], _VReuse[(_iReuse + i) % _reuse]);
              VecCopy(AV[i], _AVReuse[(_iReuse + i) % _reuse]);
              }
          }

          _iReuse += n;
          nReuse = std::min(_iReuse, _reuse);
        }


      }

      if (_reuseSol)
        VecCopy(X, _xReuse);


      PetscFree(val);
      if (coeff) PetscFree(coeff);
      VecDestroy(&r);
      VecDestroyVecs(_restart, &V);
      VecDestroyVecs(_restart, &AV);
    }

    template< class T_Scalar >
    std::string GCRIterativeSolver< T_Scalar >::solverName() const
    {
      return _solverName;
    }

    template< class T_Scalar >
    ProductType GCRIterativeSolver< T_Scalar >::productType() const
    {
      return ProductType::I_A;
    }

    template< class T_Scalar >
    void GCRIterativeSolver< T_Scalar >::recomputeAV()
    {
      _recomputeAV = true;
    }


    // -----------------------
    //           KSP
    // -----------------------
    template< class T_Scalar >
    void KSPIterativeSolver< T_Scalar >::solve(Mat A, Vec X, Vec Y, Vec RHS, double relTol, int maxIter)
    {
#ifndef HAVE_PETSC
      gmshfem::msg::error << "PETSc is required for KSP iterative solvers." << gmshfem::msg::endl;
#endif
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
      KSPCreate(PETSC_COMM_WORLD, &ksp);
      KSPSetFromOptions(ksp);
      KSPSetOperators(ksp, A, A);
      KSPSetType(ksp, solverBase.c_str());
      KSPMonitorSet(ksp, PetscInterface< T_Scalar, PetscScalar, PetscInt >::kspPrint, this, PETSC_NULL);
      KSPSetTolerances(ksp, relTol, PETSC_DEFAULT, PETSC_DEFAULT, maxIter);
      KSPGetPC(ksp, &pc);
      PCSetType(pc, PCNONE);
      if(solverBase == "gmres") {
        KSPGMRESSetRestart(ksp, maxIter);
        if(solverMod.count("mgs")) {
          KSPGMRESSetOrthogonalization(ksp, KSPGMRESModifiedGramSchmidtOrthogonalization);
          gmshfem::msg::info << "Using modified Gram-Schmidt in GMRES" << gmshfem::msg::endl;
        }
      }
      else if(solverBase == "bcgsl")
        KSPBCGSLSetEll(ksp, 6);
      KSPSolve(ksp, RHS, Y);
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


  } // namespace problem


} // namespace gmshddm
