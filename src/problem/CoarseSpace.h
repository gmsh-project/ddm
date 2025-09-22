// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_COARSESPACE
#define H_GMSHDDM_COARSESPACE

#include "InterfaceCompoundField.h"
#include "InterfaceField.h"
#include "SubdomainCompoundField.h"
#include "SubdomainField.h"

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <map>
#include <vector>

#include <petsc.h>

namespace gmshddm
{
  namespace problem
  {

    template< class T_Scalar >
    class Formulation;

    struct SubdomainCoarseSpace {
      unsigned long long domain;
      std::vector< std::vector< PetscScalar > > gji, gij; // Each mode is a vector of size number of interface dofs on this subdomain
      template< class T_Scalar1 >
      bool isConsistent(const Formulation< T_Scalar1 > &formulation) const;
      template< class T_Scalar >
      void setGijFromComputation(Formulation< T_Scalar > &formulation);
    };
  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_CONTEXTDTN