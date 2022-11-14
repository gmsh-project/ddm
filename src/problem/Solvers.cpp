// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, B. Martin, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Solvers.h"

#include "Formulation.h"
#include "MPIInterface.h"

#include <gmshfem/Message.h>

#ifdef HAVE_PETSC
#include <petsc.h>
#endif


namespace gmshddm
{
  namespace problem
  {
    template< class T_Scalar >
    void JacobiIterativeSolver< T_Scalar >::solve(Mat A, Vec X, Vec Y, Vec RHS)
    {

      double tolerance = 1e-6;
      const int iterMax = 100;

#ifndef HAVE_PETSC
      gmshfem::msg::error << "PETSc is required for the Jacobi iterative solver." << gmshfem::msg::endl;
#endif

      // TODO : What is _IA ?
      //_IA = false;
      Vec W; // residual
      VecDuplicate(RHS, &W);

      VecSet(X, 0.);
      PetscReal norm = 1;
      int i = 0;
      do { // jacobi
        MatVectProduct< T_Scalar >(A, X, Y);
        VecAYPX(Y, 1., RHS);
        VecWAXPY(W, -1., X, Y);
        VecCopy(Y, X);

        VecNorm(W, NORM_2, &norm);
        //_runIterationOperations(i, norm);
        i++;
        const unsigned int MPI_Rank = mpi::getMPIRank();

        if(MPI_Rank == 0) {
          gmshfem::msg::info << " - Iteration " << i << ": absolute residual = " << norm << gmshfem::msg::endl;
        }
        //} while(_relativeResidual.back() > tolerance && i < iterMax);
      } while(norm > tolerance && i < iterMax);
      VecDestroy(&W);
    }


    template class JacobiIterativeSolver< std::complex< double > >;
    template class JacobiIterativeSolver< std::complex< float > >;
  } // namespace problem
} // namespace gmshddm