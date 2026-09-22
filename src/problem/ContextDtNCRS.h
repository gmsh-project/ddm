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

    enum class DtNEigenvalueSelection
    {
      /// Finite Steklov eigenvalues closest to zero in the complex plane.
      SmallestMagnitude,
      /// Algebraically smallest real parts of the finite Steklov spectrum.
      SmallestReal
    };

    // Builds a DtN coarse space from user-provided Neumann and mass matrices.
    // No references to external objects are held — all data is copied or owned.
    template< class T_Scalar >
    class ContextDtNCRS
    {
      using SubdomainScalarField =
          gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 >;
      using InterfaceScalarField =
          gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 >;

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

      // Interface traces of the selected local eigenvectors.
      std::vector< std::vector< std::vector< T_Scalar > > > _gTraces;

      // Coarse space matrix (MPI-distributed dense, globalGsize x total modes).
      Mat _Z = nullptr;

      // Internal build steps (called by build())
      void clearDerivedData();
      PetscErrorCode validateInputs(
          const SubdomainScalarField &u, const InterfaceScalarField &g) const;
      PetscErrorCode buildIndexSets(
          const SubdomainScalarField &u, const InterfaceScalarField &g);
      PetscErrorCode extractUSubmatrices();
      PetscErrorCode buildTraceMap(
          const SubdomainScalarField &u, const InterfaceScalarField &g);
      PetscErrorCode restrictedIndices(
          unsigned idom, IS fullIndexSet, std::vector< PetscInt > &indices) const;
      PetscErrorCode computeSmallestMagnitudeTraces(
          unsigned idom, const InterfaceScalarField &g, int nev);
      PetscErrorCode computeSmallestRealTraces(
          unsigned idom, const InterfaceScalarField &g, int nev);
      PetscErrorCode computeLocalTraces(
          const InterfaceScalarField &g, int nev,
          DtNEigenvalueSelection selection);
      PetscErrorCode buildCoarseSpace(
          const gmshddm::problem::Formulation< T_Scalar > &formulation,
          const InterfaceScalarField &g);
      unsigned long long interfaceSize(
          unsigned idom, const InterfaceScalarField &g) const;
      std::vector< T_Scalar > traceToG(
          unsigned idom, const T_Scalar *eigvec,
          const InterfaceScalarField &g) const;

     public:
      ContextDtNCRS(unsigned ndom);
      ~ContextDtNCRS();
      ContextDtNCRS(const ContextDtNCRS &) = delete;
      ContextDtNCRS &operator=(const ContextDtNCRS &) = delete;

      /// Attach Neumann matrix for subdomain idom (moved in).
      void setNeumannMatrix(unsigned idom, gmshfem::algebra::MatrixCRS< T_Scalar > &&mat);
      /// Attach mass matrix for subdomain idom (moved in).
      void setMassMatrix(unsigned idom, gmshfem::algebra::MatrixCRS< T_Scalar > &&mat);

      /// Build coarse space: index sets, CRS extraction, trace map, GEVP, Z = native traces.
      /// Must be called after all Neumann and mass matrices have been set.
      /// Formulation supplies the distributed interface-vector layout.
      PetscErrorCode build(
          const gmshddm::problem::Formulation< T_Scalar > &formulation,
          const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
          const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g,
          int nev = 4,
          DtNEigenvalueSelection selection = DtNEigenvalueSelection::SmallestMagnitude);

      /// Access the coarse space matrix (MPI-distributed dense Mat). Valid after build().
      Mat coarseSpace() const { return _Z; }

      /// Transfer ownership of the coarse space Mat to the caller.
      /// After this call, coarseSpace() returns nullptr and the destructor will not destroy it.
      Mat releaseCoarseSpace()
      {
        Mat coarseSpace = _Z;
        _Z = nullptr;
        return coarseSpace;
      }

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
