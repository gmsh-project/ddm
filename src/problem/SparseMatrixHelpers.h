// GmshDDM - Copyright (C) 2024, B.Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Formulation.h"
#include "Solvers.h"

#include <gmshfem/MatrixCRS.h>
#include <set>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef HAVE_PETSC
#include <petsc.h>
#endif

typedef struct _p_Mat *Mat;


namespace gmshddm
{
  namespace problem
  {

    template< class T_Scalar >
    gmshfem::algebra::MatrixCRS< T_Scalar > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::set<unsigned long long>& interfaceDofs);

  }
} // namespace gmshddm