// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_CONTEXTDTNCRS
#define H_GMSHDDM_CONTEXTDTNCRS

#include "Formulation.h"
#include "InterfaceField.h"
#include "MPIInterface.h"
#include "SubdomainField.h"
#include <gmshfem/MatrixCRS.h>
#include <petsc.h>
#include <vector>

namespace gmshddm
{
  namespace problem
  {

    // Builds a DtN coarse space from user-provided Neumann and mass matrices.
    // No references to external objects are held — all data is copied or owned.
    template< class T_Scalar >
    class ContextDtNCRS
    {
      unsigned _ndom;

      // Per-subdomain Neumann operator and interface mass matrix in CRS format (full u+g system)
      std::vector< gmshfem::algebra::MatrixCRS< T_Scalar > > _neumannMatrices;
      std::vector< gmshfem::algebra::MatrixCRS< T_Scalar > > _massMatrices;

      // Index sets: inner DOFs vs boundary DOFs per subdomain
      std::vector< IS > _isVolume, _isInterface;

      // Restricted CRS matrices (u-DOFs only, renumbered 0..N_u-1)
      std::vector< gmshfem::algebra::MatrixCRS< T_Scalar > > _neumannRestricted;
      std::vector< gmshfem::algebra::MatrixCRS< T_Scalar > > _massRestricted;

      // Full-system DOF index -> restricted u-space index (-1 if not a u DOF)
      std::vector< std::vector< long long > > _fullToRestricted;

      // Trace mapping: parallel arrays per subdomain
      // _traceFromIdx[idom][k] = restricted eigenvector index (source)
      // _traceToGIdx[idom][k]  = local g-vector position (destination)
      // Same source index may appear multiple times (cross-points)
      std::vector< std::vector< unsigned long long > > _traceFromIdx;
      std::vector< std::vector< unsigned long long > > _traceToGIdx;

      // Eigenvalue solve results
      int _nev = 0;
      std::vector< std::vector< std::vector< T_Scalar > > > _gTraces;

      // Coarse space matrix (MPI-distributed dense, globalGsize x ndom*nev)
      Mat _Z = nullptr;

      // Internal build steps (called by build())
      PetscErrorCode buildIndexSets(
          const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
          const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g);
      PetscErrorCode extractUSubmatrices();
      PetscErrorCode buildTraceMap(
          const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
          const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g);
      PetscErrorCode computeEigenvalues(
          const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g,
          int nev);
      PetscErrorCode buildCoarseSpace(
          const gmshddm::problem::Formulation< T_Scalar > &formulation,
          const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g);
      std::vector< T_Scalar > traceToG(
          unsigned idom, const T_Scalar *eigvec,
          const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g) const;

     public:
      ContextDtNCRS(unsigned ndom);
      ~ContextDtNCRS();

      /// Attach Neumann matrix for subdomain idom (moved in).
      void setNeumannMatrix(unsigned idom, gmshfem::algebra::MatrixCRS< T_Scalar > &&mat);
      /// Attach mass matrix for subdomain idom (moved in).
      void setMassMatrix(unsigned idom, gmshfem::algebra::MatrixCRS< T_Scalar > &&mat);

      /// Build coarse space: index sets, CRS extraction, trace map, GEVP, Z = S * traces.
      /// Must be called after all Neumann and mass matrices have been set.
      /// Formulation is only used for getSwapOperator() and getLocalGSize() (const).
      PetscErrorCode build(
          const gmshddm::problem::Formulation< T_Scalar > &formulation,
          const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
          const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g,
          int nev = 4);

      /// Access the coarse space matrix (MPI-distributed dense Mat). Valid after build().
      Mat coarseSpace() const { return _Z; }

      /// Transfer ownership of the coarse space Mat to the caller.
      /// After this call, coarseSpace() returns nullptr and the destructor will not destroy it.
      Mat releaseCoarseSpace() { Mat Z = _Z; _Z = nullptr; return Z; }

      // Inspection accessors
      /// Full system Neumann matrix (u+g). Valid after setNeumannMatrix().
      const gmshfem::algebra::MatrixCRS< T_Scalar > &neumannMatrix(unsigned idom) const { return _neumannMatrices[idom]; }
      /// Full system mass matrix (u+g). Valid after setMassMatrix().
      const gmshfem::algebra::MatrixCRS< T_Scalar > &massMatrix(unsigned idom) const { return _massMatrices[idom]; }
      /// Index set of inner (volume) DOFs. Valid after build().
      IS volumeIS(unsigned idom) const { return _isVolume[idom]; }
      /// Index set of boundary (interface) DOFs. Valid after build().
      IS interfaceIS(unsigned idom) const { return _isInterface[idom]; }
      /// Restricted Neumann matrix (u-DOFs only). Valid after build().
      const gmshfem::algebra::MatrixCRS< T_Scalar > &neumannRestricted(unsigned idom) const { return _neumannRestricted[idom]; }
      /// Restricted mass matrix (u-DOFs only). Valid after build().
      const gmshfem::algebra::MatrixCRS< T_Scalar > &massRestricted(unsigned idom) const { return _massRestricted[idom]; }
      /// Number of restricted u-DOFs. Valid after build().
      unsigned long long numberOfUDofs(unsigned idom) const { return _neumannRestricted[idom].ai().size() - 1; }
    };

  } // namespace problem
} // namespace gmshddm

#endif // H_GMSHDDM_CONTEXTDTNCRS
