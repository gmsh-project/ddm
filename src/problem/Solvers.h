// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, B. Martin, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_SOLVERS
#define H_GMSHDDM_SOLVERS

#include "InterfaceCompoundField.h"
#include "InterfaceField.h"
#include "SubdomainCompoundField.h"
#include "SubdomainField.h"

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <vector>

typedef struct _p_Mat *Mat;
typedef struct _p_Vec *Vec;
typedef struct _p_KSP *KSP;

namespace gmshddm
{


  namespace problem
  {
    template< class T_Scalar >
    class AbstractIterativeSolver
    {

     public:
      virtual ~AbstractIterativeSolver() = default;
      virtual void solve(Mat A, Vec X, Vec Y, Vec RHS) = 0;
    };

    template< class T_Scalar >
    class JacobiIterativeSolver : public AbstractIterativeSolver< T_Scalar >
    {
     public:
      virtual void solve(Mat A, Vec X, Vec Y, Vec RHS) override;
    };

  } // namespace problem

} // namespace gmshddm


#endif // H_GMSHDDM_SOLVERS
