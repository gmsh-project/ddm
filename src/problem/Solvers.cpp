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
    _orthodir(orthodir), _reuseSol(reuseSol), _recomputeAV(), _restart(restart), _reuse(reuse), _reuseSelect(reuseSelect), _iReuse(), _x(), _V(), _AV(), _coeff()
    {
      if (_orthodir)
        _solverName = "orthodir with reuse";
      else
        _solverName = "gcr with reuse";
    }

    template< class T_Scalar >
    GCRIterativeSolver< T_Scalar >::~GCRIterativeSolver()
    {
      if (_x) VecDestroy(&_x);
      if (_V) VecDestroyVecs(_reuse + _restart, &_V);
      if (_AV) VecDestroyVecs(_reuse + _restart, &_AV);
      if (_coeff) PetscFree(_coeff);
    }
    
    template< class T_Scalar >
    void GCRIterativeSolver< T_Scalar >::solve(Mat A, Vec X, Vec Y, Vec RHS, double relTol, int maxIter)
    {
      PetscScalar Av_dot_r, *val;
      PetscReal   norm_r, norm_Av;
      PetscInt    it = 0;
      unsigned    n, nTot, nReuse = std::min(_iReuse, _reuse);
      Vec         v, Av, r;

      PetscMalloc1(_reuse + _restart, &val);
      VecDuplicate(RHS, &r);
      if (_V == 0ULL) VecDuplicateVecs(RHS, _reuse + _restart, &_V);
      if (_AV == 0ULL) VecDuplicateVecs(RHS, _reuse + _restart, &_AV);
      if (_coeff == 0ULL  && _reuse && 2 <= _reuseSelect && _reuseSelect <= 9)
        PetscMalloc1(_reuse + _restart, &_coeff);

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
        if (_x) {
          VecCopy(_x, Y);
          VecCopy(Y, X);

          // Residual
          MatVectProductI_A< T_Scalar >(A, X, r);
          VecAYPX(r, -1.0, RHS);
          VecNorm(r, NORM_2, &norm_r);
          if(mpi::getMPIRank() == 0) {
            gmshfem::msg::info << " - Reuse sol  " << ": absolute residual = " << norm_r << ", relative residual = " << norm_r / AbstractIterativeSolver<T_Scalar>::_absoluteResidual[0] << gmshfem::msg::endl;
          }
        }
        else
          VecDuplicate(X, &_x);
      }


      /* 
       *  Reuse directions
       */
      if (nReuse) {

        if (_recomputeAV) {
          for (unsigned i = 0; i < nReuse; ++i) {
            MatVectProductI_A< T_Scalar >(A, _V[i], _AV[i]);

            // A-orthogonalization w.r.t. other directions
            VecMDot(_AV[i], i, _AV, val);
            for (unsigned j = 0; j < i; ++j) val[j] = -val[j];
            VecMAXPY(_V[i], i, val, _V);
            VecMAXPY(_AV[i], i, val, _AV);

            VecNorm(_AV[i], NORM_2, &norm_Av);
            VecScale(_V[i], 1.0 / norm_Av);
            VecScale(_AV[i], 1.0 / norm_Av);
          }
          _recomputeAV = false;
        }


        // Update solution and residual
        VecMDot(r, nReuse, _AV, val);
        VecMAXPY(Y, nReuse, val, _V);
        VecCopy(Y, X);
        for (unsigned i = 0; i < nReuse; ++i) val[i] = - val[i];
        VecMAXPY(r, nReuse, val, _AV);

        // coeff for reuseSelect
        if (_reuse && 2 <= _reuseSelect && _reuseSelect <= 5) {
          for (unsigned i = 0; i < nReuse; ++i) {
            _coeff[i] = PetscRealPart(PetscConj(val[i]) * val[i]) / (norm_r*norm_r);
          }

          if (2 <= _reuseSelect && _reuseSelect <= 3) {
            for (unsigned i = 0; i < nReuse; ++i) {
              _coeff[i] = norm_r * ( 1 - PetscSqrtReal(1 - _coeff[i]) );
            }
          }
        }

        VecNorm(r, NORM_2, &norm_r);
        if(mpi::getMPIRank() == 0) {
          gmshfem::msg::info << " - Reuse dir  : absolute residual = " << norm_r << ", relative residual = " << norm_r / AbstractIterativeSolver<T_Scalar>::_absoluteResidual[0] << gmshfem::msg::endl;
        }
      }


      /*
       *  Solve
       */
      do {
        // Residual
        if (it) {
          MatVectProductI_A< T_Scalar >(A, X, r);
          VecAYPX(r, -1.0, RHS);
          VecNorm(r, NORM_2, &norm_r);
        }
        Av = r;


        for(n = 0, nTot = nReuse ; n < _restart; ++n, ++nTot) {

          // Convergence criterion
          if (norm_r/this->_absoluteResidual[0] <= relTol || it >= maxIter)
            break;


          // Find new direction
          v = _V[nTot];
          if (_orthodir)
            VecCopy(Av, v);
          else
            VecCopy(r, v);
          Av = _AV[nTot];
          MatVectProductI_A< T_Scalar >(A, v, Av);

          // A-orthogonalize w.r.t. other directions
          VecMDot(Av, nTot, _AV, val);
          for (unsigned j = 0; j < nTot; ++j) val[j] = -val[j];
          VecMAXPY(v, nTot, val, _V);
          VecMAXPY(Av, nTot, val, _AV);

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

          // coeff for reuseSelect
          if (_reuse && 2 <= _reuseSelect && _reuseSelect <= 5) {
            _coeff[nTot] = norm_r;
          }

          VecNorm(r, NORM_2, &norm_r);

          if (_reuse) {
            if (2 <= _reuseSelect && _reuseSelect <= 3) {
              _coeff[nTot] -= norm_r;
            }
            else if (4 <= _reuseSelect && _reuseSelect <= 5) {
              _coeff[nTot] = (_coeff[nTot] - norm_r ) / _coeff[nTot];
              _coeff[nTot] *= _coeff[nTot];
            }
          }


          ++it;
          this->_runIterationOperations(it, norm_r);
        }


        // coeff for reuseSelect
        if (_reuse && 6 <= _reuseSelect && _reuseSelect <= 9) {
          for (unsigned i = 0; i < nTot; ++i) {
            _coeff[i] = PetscRealPart(PetscConj(val[i]) * val[i]) / (norm_Av*norm_Av);
          }

          if (6 <= _reuseSelect && _reuseSelect <= 7) {
            for (unsigned i = 0; i < nTot; ++i) {
              _coeff[i] = norm_Av * ( 1 - PetscSqrtReal(1 - _coeff[i]) );
            }
          }
          if (nTot > _reuse) --nTot;
        }


        // Store directions
        if (_reuse) {

          // Largest or smallest residual decrease (2) or (3)
          // Largest or smallest relative residual decrease (4) or (5)
          // Largest or smallest orthogonalization contribution (6) or (7)
          // Largest or smallest relative orthogonalization contribution (8) or (9)
          if (2 <= _reuseSelect && _reuseSelect <= 9) {

            for (unsigned i = _reuse; i < nTot; ++i) {
              unsigned jExtreme = 0;
              for (unsigned j = 1; j < _reuse; ++j) {
                if ( ((_reuseSelect % 2) == 0 && _coeff[j] < _coeff[jExtreme]) ||
                     ((_reuseSelect % 2) == 1 && _coeff[j] > _coeff[jExtreme]) ) {
                  jExtreme = j;
                }
              }

              while (i < nTot) {
                if ( ((_reuseSelect % 2) == 0 && _coeff[i] > _coeff[jExtreme]) ||
                     ((_reuseSelect % 2) == 1 && _coeff[i] < _coeff[jExtreme]) ) {
                  VecCopy(_V[i], _V[jExtreme]);
                  VecCopy(_AV[i], _AV[jExtreme]);
                  _coeff[jExtreme] = _coeff[i];
                  break;
                }
                ++i;
              }

            }
          }

          // Last directions
          else if (_reuseSelect == 1) {
            for(unsigned i = _reuse; i < nTot; ++i) {
              VecCopy(_V[i], _V[(_iReuse + i - nReuse) % _reuse]);
              VecCopy(_AV[i], _AV[(_iReuse + i - nReuse) % _reuse]);
              }
          }

          // First directions
          // Nothing to do

          _iReuse += n;
          nReuse = std::min(_iReuse, _reuse);
        }


      } while(norm_r/this->_absoluteResidual[0] > relTol && it < maxIter);


      if (_reuseSol)
        VecCopy(X, _x);

      PetscFree(val);
      VecDestroy(&r);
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
