// GmshDDM - Copyright (C) 2024, B.Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Formulation.h"
#include "Solvers.h"

#include <gmshfem/MatrixCRS.h>
#include <gmshfem/Memory.h>
#include <set>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef HAVE_PETSC
#include <petsc.h>
#endif

typedef struct _p_Mat *Mat;
typedef struct _p_KSP *KSP;



namespace gmshddm
{
  namespace problem
  {

    /**
     * @brief Get a rectangular matrix for the right-hand side
     * If A is the RHS generating matrix (square of full size, volume+interface), 
     * then we return AP with P the projection matrix from the interface dofs to the full dofs.
     * P is made by the set of indices received, which are all the g dofs in correct order
    */
    template< class T_Scalar >
    Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::vector<unsigned long long>& interfaceDofs);


    // Get the KSP object for the input matrix and build the preconditioner.
    PetscErrorCode getSubdomainSolver(Mat volumeProblem, const std::vector<PetscInt>& volumeIndices, KSP* out, size_t& mb, size_t idom);

    // Get estimated memory usage for a subdomain facto
    PetscErrorCode getSubdomainMemoryEstimate(Mat volumeProblem, const std::vector<PetscInt>& volumeIndices, bool useCholesky, gmshfem::common::Memory& mem);

    std::pair<PetscInt, PetscInt> getLocalIndexAndRank(PetscInt globalDof, const std::vector<PetscInt>& rstarts);

    // Get memory stored after the setup
    PetscErrorCode getActualMemory(KSP subSolver, size_t& nnz, size_t& nintegers);

  }
} // namespace gmshddm