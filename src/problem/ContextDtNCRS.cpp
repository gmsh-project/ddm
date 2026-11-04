// GmshDDM - Copyright (C) 2024-2025, B. Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "ContextDtNCRS.h"
#include "gmshddmDefines.h"

#ifdef HAVE_SLEPC
#include <slepc.h>
#endif

#include <algorithm>
#include <map>
#include <set>

using namespace gmshddm::mpi;

namespace {

  /// Extract a square CRS submatrix keeping only rows/columns in keepIndices.
  /// keepIndices must be sorted. oldToNew maps full-system index -> restricted index
  /// (entries not in keepIndices must be -1).
  template< class T_Scalar >
  gmshfem::algebra::MatrixCRS< T_Scalar > extractCRSSubmatrix(
      const gmshfem::algebra::MatrixCRS< T_Scalar > &full,
      const std::vector< unsigned long long > &keepIndices,
      const std::vector< long long > &oldToNew)
  {
    const auto &ai = full.ai();
    const auto &aj = full.aj();
    const auto &a = full.a();

    unsigned long long n = keepIndices.size();
    std::vector< GmshfemPetscInt > newAi(n + 1);
    std::vector< GmshfemPetscInt > newAj;
    std::vector< T_Scalar > newA;

    newAi[0] = 0;
    for(unsigned long long i = 0; i < n; ++i) {
      unsigned long long oldRow = keepIndices[i];
      // Columns are copied in increasing order (source rows are sorted and oldToNew is
      // monotonic over the sorted kept indices). Ensure an explicit diagonal entry (i,i)
      // exists in every row, inserting a zero if absent: a missing diagonal makes the LU
      // factorization in the shift-invert eigensolve fail ("missing diagonal entries").
      bool diagSeen = false;
      for(unsigned long long k = ai[oldRow]; k < static_cast< unsigned long long >(ai[oldRow + 1]); ++k) {
        long long newCol = oldToNew[aj[k]];
        if(newCol < 0) continue;
        if(!diagSeen && static_cast< unsigned long long >(newCol) > i) {
          newAj.push_back(static_cast< GmshfemPetscInt >(i));
          newA.push_back(T_Scalar(0));
          diagSeen = true;
        }
        if(static_cast< unsigned long long >(newCol) == i) diagSeen = true;
        newAj.push_back(static_cast< GmshfemPetscInt >(newCol));
        newA.push_back(a[k]);
      }
      if(!diagSeen) {
        newAj.push_back(static_cast< GmshfemPetscInt >(i));
        newA.push_back(T_Scalar(0));
      }
      newAi[i + 1] = static_cast< GmshfemPetscInt >(newAj.size());
    }

    return gmshfem::algebra::MatrixCRS< T_Scalar >(
        std::move(newAi), std::move(newAj), std::move(newA), n);
  }

} // anonymous namespace

template< class T_Scalar >
gmshddm::problem::ContextDtNCRS< T_Scalar >::ContextDtNCRS(unsigned ndom)
  : _ndom(ndom)
{
  _neumannMatrices.resize(ndom);
  _massMatrices.resize(ndom);
  _isVolume.resize(ndom, nullptr);
  _isInterface.resize(ndom, nullptr);
}

template< class T_Scalar >
gmshddm::problem::ContextDtNCRS< T_Scalar >::~ContextDtNCRS()
{
  clearDerivedData();
}

template< class T_Scalar >
void gmshddm::problem::ContextDtNCRS< T_Scalar >::clearDerivedData()
{
  if(_Z) MatDestroy(&_Z);
  for(auto &is : _isVolume) {
    if(is) ISDestroy(&is);
  }
  for(auto &is : _isInterface) {
    if(is) ISDestroy(&is);
  }
  _neumannRestricted.clear();
  _massRestricted.clear();
  _fullToRestricted.clear();
  _traceFromIdx.clear();
  _traceToGIdx.clear();
  _gTraces.clear();
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::buildIndexSets(
    const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g)
{
  PetscFunctionBeginUser;

  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;

    std::set< std::pair< unsigned long long, unsigned long long > > bndKeys;
    std::vector< PetscInt > dofsInner, dofsOuter;

    for(unsigned j : g.neighbors(idom)) {
      for(const auto &[dof, _] : g(idom, j)) {
        if(dof->type() != gmshfem::dofs::Type::Unknown) continue;
        bndKeys.insert({dof->numType() % GMSHFEM_DOF_FIELD_OFFSET, dof->entity()});
      }
    }

    for(const auto &[dof, _] : u(idom)) {
      // The subdomain matrices are numbered over unknown DOFs only.  Fixed u DOFs
      // (e.g. zero-valued border nodes) have field-local numDof() values, which can
      // alias inactive g rows when interface terms are temporarily deactivated.
      if(dof->type() != gmshfem::dofs::Type::Unknown) continue;
      auto key = std::make_pair(dof->numType() % GMSHFEM_DOF_FIELD_OFFSET, dof->entity());
      if(bndKeys.find(key) != bndKeys.end()) {
        dofsOuter.push_back(dof->numDof() - 1);
      }
      else {
        dofsInner.push_back(dof->numDof() - 1);
      }
    }

    std::sort(dofsInner.begin(), dofsInner.end());
    std::sort(dofsOuter.begin(), dofsOuter.end());
    PetscCall(ISCreateGeneral(PETSC_COMM_SELF, dofsInner.size(), dofsInner.data(), PETSC_COPY_VALUES, &_isVolume[idom]));
    PetscCall(ISCreateGeneral(PETSC_COMM_SELF, dofsOuter.size(), dofsOuter.data(), PETSC_COPY_VALUES, &_isInterface[idom]));
    gmshfem::msg::info << "ContextDtNCRS: domain " << idom << " has " << dofsInner.size() << " inner dofs and " << dofsOuter.size() << " outer dofs" << gmshfem::msg::endl;
  }

  PetscFunctionReturn(0);
}

template< class T_Scalar >
void gmshddm::problem::ContextDtNCRS< T_Scalar >::setNeumannMatrix(
    unsigned idom, gmshfem::algebra::MatrixCRS< T_Scalar > &&mat)
{
  _neumannMatrices.at(idom) = std::move(mat);
}

template< class T_Scalar >
void gmshddm::problem::ContextDtNCRS< T_Scalar >::setMassMatrix(
    unsigned idom, gmshfem::algebra::MatrixCRS< T_Scalar > &&mat)
{
  _massMatrices.at(idom) = std::move(mat);
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::extractUSubmatrices()
{
  PetscFunctionBeginUser;
  _neumannRestricted.resize(_ndom);
  _massRestricted.resize(_ndom);
  _fullToRestricted.resize(_ndom);

  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;

    // Merge _isVolume and _isInterface into sorted keepIndices
    PetscInt nVol, nIface;
    const PetscInt *volIdx, *ifaceIdx;
    PetscCall(ISGetSize(_isVolume[idom], &nVol));
    PetscCall(ISGetSize(_isInterface[idom], &nIface));
    PetscCall(ISGetIndices(_isVolume[idom], &volIdx));
    PetscCall(ISGetIndices(_isInterface[idom], &ifaceIdx));

    std::vector< unsigned long long > keepIndices;
    keepIndices.reserve(nVol + nIface);
    std::merge(volIdx, volIdx + nVol, ifaceIdx, ifaceIdx + nIface,
               std::back_inserter(keepIndices));

    PetscCall(ISRestoreIndices(_isVolume[idom], &volIdx));
    PetscCall(ISRestoreIndices(_isInterface[idom], &ifaceIdx));

    // Build dense oldToNew mapping
    unsigned long long maxIdx = keepIndices.empty() ? 0 : keepIndices.back() + 1;
    _fullToRestricted[idom].assign(maxIdx, -1);
    for(unsigned long long i = 0; i < keepIndices.size(); ++i) {
      _fullToRestricted[idom][keepIndices[i]] = static_cast< long long >(i);
    }

    // Extract restricted CRS submatrices
    _neumannRestricted[idom] = extractCRSSubmatrix(_neumannMatrices[idom], keepIndices, _fullToRestricted[idom]);
    _massRestricted[idom] = extractCRSSubmatrix(_massMatrices[idom], keepIndices, _fullToRestricted[idom]);

    gmshfem::msg::info << "ContextDtNCRS: domain " << idom
                       << " restricted to " << keepIndices.size() << " u-DOFs"
                       << " (Neumann nnz=" << _neumannRestricted[idom].numberOfNonZero()
                       << ", mass nnz=" << _massRestricted[idom].numberOfNonZero() << ")"
                       << gmshfem::msg::endl;
  }

  PetscFunctionReturn(0);
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::buildTraceMap(
    const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g)
{
  PetscFunctionBeginUser;
  _traceFromIdx.resize(_ndom);
  _traceToGIdx.resize(_ndom);

  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;

    // Step A: Build bndKeys and keyToRestrictedIdx for boundary u DOFs
    using Key = std::pair< unsigned long long, unsigned long long >;
    std::set< Key > bndKeys;
    for(unsigned j : g.neighbors(idom)) {
      for(const auto &[dof, _] : g(idom, j)) {
        if(dof->type() != gmshfem::dofs::Type::Unknown) continue;
        bndKeys.insert({dof->numType() % GMSHFEM_DOF_FIELD_OFFSET, dof->entity()});
      }
    }

    const auto &f2r = _fullToRestricted[idom];
    std::map< Key, unsigned long long > keyToRestrictedIdx;
    for(const auto &[dof, _] : u(idom)) {
      if(dof->type() != gmshfem::dofs::Type::Unknown) continue;
      unsigned long long fullIdx = dof->numDof() - 1;
      if(fullIdx < f2r.size() && f2r[fullIdx] >= 0) {
        Key key = {dof->numType() % GMSHFEM_DOF_FIELD_OFFSET, dof->entity()};
        if(bndKeys.count(key)) {
          keyToRestrictedIdx[key] = static_cast< unsigned long long >(f2r[fullIdx]);
        }
      }
    }

    // Step B: Walk g DOFs in canonical order (sorted neighbors, matching scatter construction)
    auto neighbors = g.neighbors(idom);
    std::sort(neighbors.begin(), neighbors.end());

    unsigned long long gPos = 0;
    for(unsigned j : neighbors) {
      for(const auto &[dof, _] : g(idom, j)) {
        if(dof->type() == gmshfem::dofs::Type::Unknown) {
          Key key = {dof->numType() % GMSHFEM_DOF_FIELD_OFFSET, dof->entity()};
          auto it = keyToRestrictedIdx.find(key);
          if(it != keyToRestrictedIdx.end()) {
            _traceFromIdx[idom].push_back(it->second);
            _traceToGIdx[idom].push_back(gPos);
          }
          gPos++;
        }
      }
    }

    gmshfem::msg::info << "ContextDtNCRS: domain " << idom
                       << " trace map has " << _traceFromIdx[idom].size()
                       << " entries (from " << keyToRestrictedIdx.size()
                       << " boundary u-DOFs to " << gPos << " g-DOFs)"
                       << gmshfem::msg::endl;
  }

  PetscFunctionReturn(0);
}

template< class T_Scalar >
std::vector< T_Scalar > gmshddm::problem::ContextDtNCRS< T_Scalar >::traceToG(
    unsigned idom, const T_Scalar *eigvec,
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g) const
{
  // Compute local g size
  auto neighbors = g.neighbors(idom);
  unsigned long long gSize = 0;
  for(unsigned j : neighbors) {
    gSize += g(idom, j).numberOfUnknownDofs();
  }

  std::vector< T_Scalar > gvec(gSize, T_Scalar(0));
  const auto &fromIdx = _traceFromIdx[idom];
  const auto &toIdx = _traceToGIdx[idom];
  for(size_t k = 0; k < fromIdx.size(); ++k) {
    gvec[toIdx[k]] = eigvec[fromIdx[k]];
  }
  return gvec;
}

template< class T_Scalar >
unsigned long long gmshddm::problem::ContextDtNCRS< T_Scalar >::interfaceSize(
    unsigned idom, const InterfaceScalarField &g) const
{
  unsigned long long size = 0;
  for(unsigned j : g.neighbors(idom)) size += g(idom, j).numberOfUnknownDofs();
  return size;
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::restrictedIndices(
    unsigned idom, IS fullIndexSet, std::vector< PetscInt > &restricted) const
{
  PetscFunctionBeginUser;
  PetscInt n;
  const PetscInt *indices;
  PetscCall(ISGetSize(fullIndexSet, &n));
  PetscCall(ISGetIndices(fullIndexSet, &indices));

  restricted.clear();
  restricted.reserve(n);
  const auto &fullToRestricted = _fullToRestricted[idom];
  for(PetscInt k = 0; k < n; ++k) {
    if(indices[k] < 0 || static_cast< size_t >(indices[k]) >= fullToRestricted.size())
      continue;
    const long long restrictedIndex = fullToRestricted[indices[k]];
    if(restrictedIndex >= 0) restricted.push_back(static_cast< PetscInt >(restrictedIndex));
  }
  PetscCall(ISRestoreIndices(fullIndexSet, &indices));
  std::sort(restricted.begin(), restricted.end());
  PetscFunctionReturn(0);
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::computeSmallestRealTraces(
    unsigned idom, const InterfaceScalarField &g, int nev)
{
#ifndef HAVE_SLEPC
  throw gmshfem::common::Exception("SLEPc is required to compute eigenvalues");
#else
  PetscFunctionBeginUser;
  // The mass matrix has support only on the interface. Eliminate the interior
  // block to expose the finite Steklov pencil
  //   (A_BB - A_BI A_II^{-1} A_IB) x_B = lambda M_BB x_B.
  Mat A = _neumannRestricted[idom].getPetsc();
  Mat M = _massRestricted[idom].getPetsc();
  std::vector< PetscInt > interior, boundary;
  PetscCall(restrictedIndices(idom, _isVolume[idom], interior));
  PetscCall(restrictedIndices(idom, _isInterface[idom], boundary));
  if(boundary.empty()) {
    throw gmshfem::common::Exception(
      "ContextDtNCRS: smallest-real selection found no interface DOFs on domain "
      + std::to_string(idom));
  }

  IS isInterior, isBoundary;
  PetscCall(ISCreateGeneral(PETSC_COMM_SELF, interior.size(), interior.data(),
                            PETSC_COPY_VALUES, &isInterior));
  PetscCall(ISCreateGeneral(PETSC_COMM_SELF, boundary.size(), boundary.data(),
                            PETSC_COPY_VALUES, &isBoundary));

  Mat Aii, Aib, Abi, Abb, Mbb;
  PetscCall(MatCreateSubMatrix(A, isInterior, isInterior, MAT_INITIAL_MATRIX, &Aii));
  PetscCall(MatCreateSubMatrix(A, isInterior, isBoundary, MAT_INITIAL_MATRIX, &Aib));
  PetscCall(MatCreateSubMatrix(A, isBoundary, isInterior, MAT_INITIAL_MATRIX, &Abi));
  PetscCall(MatCreateSubMatrix(A, isBoundary, isBoundary, MAT_INITIAL_MATRIX, &Abb));
  PetscCall(MatCreateSubMatrix(M, isBoundary, isBoundary, MAT_INITIAL_MATRIX, &Mbb));

  Mat AibDense, harmonicExtension;
  PetscCall(MatConvert(Aib, MATSEQDENSE, MAT_INITIAL_MATRIX, &AibDense));
  PetscCall(MatDuplicate(AibDense, MAT_DO_NOT_COPY_VALUES, &harmonicExtension));

  KSP interiorSolver;
  PC interiorPc;
  PetscCall(KSPCreate(PETSC_COMM_SELF, &interiorSolver));
  PetscCall(KSPSetOperators(interiorSolver, Aii, Aii));
  PetscCall(KSPSetType(interiorSolver, KSPPREONLY));
  PetscCall(KSPGetPC(interiorSolver, &interiorPc));
  PetscCall(PCSetType(interiorPc, PCLU));
  PetscCall(PCFactorSetMatSolverType(interiorPc, MATSOLVERMUMPS));
  PetscCall(KSPSetUp(interiorSolver));
  PetscCall(KSPMatSolve(interiorSolver, AibDense, harmonicExtension));

  Mat correction, schur, massBoundaryDense;
  PetscCall(MatMatMult(Abi, harmonicExtension, MAT_INITIAL_MATRIX,
                       PETSC_DEFAULT, &correction));
  PetscCall(MatConvert(Abb, MATSEQDENSE, MAT_INITIAL_MATRIX, &schur));
  PetscCall(MatAXPY(schur, -1., correction, SAME_NONZERO_PATTERN));
  PetscCall(MatConvert(Mbb, MATSEQDENSE, MAT_INITIAL_MATRIX, &massBoundaryDense));

  EPS eps;
  PetscCall(EPSCreate(PETSC_COMM_SELF, &eps));
  PetscCall(EPSSetOperators(eps, schur, massBoundaryDense));
  PetscCall(EPSSetProblemType(eps, EPS_GNHEP));
  PetscCall(EPSSetType(eps, EPSLAPACK));
  PetscCall(EPSSetWhichEigenpairs(eps, EPS_SMALLEST_REAL));
  PetscCall(EPSSetDimensions(eps,
                             std::min(static_cast< PetscInt >(nev),
                                      static_cast< PetscInt >(boundary.size())),
                             PETSC_DEFAULT, PETSC_DEFAULT));
  PetscCall(EPSSolve(eps));

  PetscInt nconv;
  PetscCall(EPSGetConverged(eps, &nconv));
  const PetscInt nExtracted = std::min(static_cast< PetscInt >(nev), nconv);
  Vec eigvec;
  PetscCall(MatCreateVecs(schur, &eigvec, NULL));

  std::vector< long long > restrictedToBoundary(_neumannRestricted[idom].size(0), -1);
  for(size_t k = 0; k < boundary.size(); ++k)
    restrictedToBoundary[boundary[k]] = static_cast< long long >(k);

  _gTraces[idom].resize(nExtracted);
  for(PetscInt k = 0; k < nExtracted; ++k) {
    PetscScalar eigenvalue;
    PetscCall(EPSGetEigenpair(eps, k, &eigenvalue, NULL, eigvec, NULL));
    const PetscScalar *array;
    PetscCall(VecGetArrayRead(eigvec, &array));
    auto &trace = _gTraces[idom][k];
    trace.assign(interfaceSize(idom, g), T_Scalar(0));
    for(size_t p = 0; p < _traceFromIdx[idom].size(); ++p) {
      const long long boundaryIndex = restrictedToBoundary[_traceFromIdx[idom][p]];
      if(boundaryIndex >= 0) trace[_traceToGIdx[idom][p]] = array[boundaryIndex];
    }
    PetscCall(VecRestoreArrayRead(eigvec, &array));
    gmshfem::msg::info << "ContextDtNCRS: domain " << idom
                       << " eigenvalue " << k << " (smallest-real) = " << eigenvalue
                       << gmshfem::msg::endl;
  }

  if(nExtracted < nev) {
    gmshfem::msg::warning << "ContextDtNCRS: domain " << idom
                          << " only " << nExtracted << " of " << nev
                          << " smallest-real eigenvalues were available"
                          << gmshfem::msg::endl;
  }

  PetscCall(VecDestroy(&eigvec));
  PetscCall(EPSDestroy(&eps));
  PetscCall(MatDestroy(&massBoundaryDense));
  PetscCall(MatDestroy(&schur));
  PetscCall(MatDestroy(&correction));
  PetscCall(KSPDestroy(&interiorSolver));
  PetscCall(MatDestroy(&harmonicExtension));
  PetscCall(MatDestroy(&AibDense));
  PetscCall(MatDestroy(&Mbb));
  PetscCall(MatDestroy(&Abb));
  PetscCall(MatDestroy(&Abi));
  PetscCall(MatDestroy(&Aib));
  PetscCall(MatDestroy(&Aii));
  PetscCall(ISDestroy(&isBoundary));
  PetscCall(ISDestroy(&isInterior));
  PetscFunctionReturn(0);
#endif
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::computeSmallestMagnitudeTraces(
    unsigned idom, const InterfaceScalarField &g, int nev)
{
#ifndef HAVE_SLEPC
  throw gmshfem::common::Exception("SLEPc is required to compute eigenvalues");
#else
  PetscFunctionBeginUser;
  Mat A = _neumannRestricted[idom].getPetsc();
  Mat M = _massRestricted[idom].getPetsc();

  EPS eps;
  PetscCall(EPSCreate(PETSC_COMM_SELF, &eps));
  PetscCall(EPSSetOptionsPrefix(eps, "dtn_"));
  PetscCall(EPSSetOperators(eps, A, M));
  PetscCall(EPSSetProblemType(eps, EPS_GNHEP));
  PetscCall(EPSSetDimensions(eps, nev, PETSC_DEFAULT, PETSC_DEFAULT));
  PetscCall(EPSSetWhichEigenpairs(eps, EPS_TARGET_MAGNITUDE));
  PetscCall(EPSSetTarget(eps, 0.0));

  ST st;
  PetscCall(EPSGetST(eps, &st));
  PetscCall(STSetType(st, STSINVERT));
  KSP stKsp;
  PC stPc;
  PetscCall(STGetKSP(st, &stKsp));
  PetscCall(KSPSetType(stKsp, KSPPREONLY));
  PetscCall(KSPGetPC(stKsp, &stPc));
  PetscCall(PCSetType(stPc, PCLU));
  PetscCall(PCFactorSetMatSolverType(stPc, MATSOLVERMUMPS));

  // Defaults for the singular/indefinite Neumann factorization. The dedicated
  // prefix keeps them from affecting unrelated PETSc factorizations.
  // User-provided values take precedence.
  for(const auto &[name, value] : {std::make_pair("-dtn_st_mat_mumps_icntl_14", "200"),
                                   std::make_pair("-dtn_st_mat_mumps_icntl_24", "1")}) {
    PetscBool isSet;
    PetscCall(PetscOptionsHasName(NULL, NULL, name, &isSet));
    if(!isSet) PetscCall(PetscOptionsSetValue(NULL, name, value));
  }
  PetscCall(EPSSetFromOptions(eps));
  PetscCall(EPSSolve(eps));

  PetscInt nconv;
  PetscCall(EPSGetConverged(eps, &nconv));
  const PetscInt nExtracted = std::min(static_cast< PetscInt >(nev), nconv);
  Vec eigvec;
  PetscCall(MatCreateVecs(A, &eigvec, NULL));

  _gTraces[idom].resize(nExtracted);
  for(PetscInt k = 0; k < nExtracted; ++k) {
    PetscScalar eigenvalue;
    PetscCall(EPSGetEigenpair(eps, k, &eigenvalue, NULL, eigvec, NULL));
    const PetscScalar *array;
    PetscCall(VecGetArrayRead(eigvec, &array));
    _gTraces[idom][k] = traceToG(idom, array, g);
    PetscCall(VecRestoreArrayRead(eigvec, &array));
    gmshfem::msg::info << "ContextDtNCRS: domain " << idom
                       << " eigenvalue " << k << " (smallest-modulus) = " << eigenvalue
                       << gmshfem::msg::endl;
  }

  if(nExtracted < nev) {
    gmshfem::msg::warning << "ContextDtNCRS: domain " << idom
                          << " only " << nExtracted << " of " << nev
                          << " eigenvalues converged" << gmshfem::msg::endl;
  }

  PetscCall(VecDestroy(&eigvec));
  PetscCall(EPSDestroy(&eps));
  PetscFunctionReturn(0);
#endif
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::computeLocalTraces(
    const InterfaceScalarField &g, int nev, DtNEigenvalueSelection selection)
{
  PetscFunctionBeginUser;
  _gTraces.clear();
  _gTraces.resize(_ndom);

  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;
    switch(selection) {
    case DtNEigenvalueSelection::SmallestMagnitude:
      PetscCall(computeSmallestMagnitudeTraces(idom, g, nev));
      break;
    case DtNEigenvalueSelection::SmallestReal:
      PetscCall(computeSmallestRealTraces(idom, g, nev));
      break;
    }
    _neumannRestricted[idom].removePetsc();
    _massRestricted[idom].removePetsc();
  }
  PetscFunctionReturn(0);
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::buildCoarseSpace(
    const gmshddm::problem::Formulation< T_Scalar > &formulation,
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g)
{
  PetscFunctionBeginUser;

  PetscInt localGsize = static_cast< PetscInt >(formulation.getLocalGSize());

  // Per-subdomain number of converged eigenvectors (traces). Each subdomain is owned by
  // exactly one rank, which filled _gTraces[idom]; entries for non-owned subdomains are
  // empty. Summing across ranks gives every rank the global count for every subdomain, so
  // all ranks agree on the compacted column layout below.
  std::vector< PetscInt > nConverged(_ndom, 0);
  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;
    nConverged[idom] = static_cast< PetscInt >(_gTraces[idom].size());
  }
  if(_ndom > 0)
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, nConverged.data(),
                               static_cast< PetscMPIInt >(_ndom), MPIU_INT, MPI_SUM,
                               MPI_COMM_WORLD));

  // Compacted column layout: subdomain idom occupies columns
  // [colOffset[idom], colOffset[idom] + nConverged[idom]). Skipping empty blocks avoids
  // all-zero columns (which would make a later Z^T A Z singular) when fewer than the
  // requested number of eigenpairs converge on a subdomain.
  std::vector< PetscInt > colOffset(_ndom, 0);
  PetscInt totalCols = 0;
  for(unsigned idom = 0; idom < _ndom; ++idom) {
    colOffset[idom] = totalCols;
    totalCols += nConverged[idom];
  }

  // Step A: compute subdomain offsets within rank-local g
  std::vector< PetscInt > subdomainOffset(_ndom, 0);
  PetscInt gOffset = 0;
  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;
    subdomainOffset[idom] = gOffset;
    auto neighbors = g.neighbors(idom);
    std::sort(neighbors.begin(), neighbors.end());
    for(unsigned j : neighbors) {
      gOffset += static_cast< PetscInt >(g(idom, j).numberOfUnknownDofs());
    }
  }

  if(gOffset != localGsize)
    throw gmshfem::common::Exception(
      "ContextDtNCRS::buildCoarseSpace(): assembled local trace size ("
      + std::to_string(gOffset) + ") does not match formulation local g size ("
      + std::to_string(localGsize) + ")");

  // Step B: build Z_local (traces at source subdomain positions, zeros elsewhere)
  Mat Z_local;
  PetscCall(MatCreateDense(MPI_COMM_WORLD, localGsize, PETSC_DECIDE,
                           PETSC_DECIDE, totalCols, NULL, &Z_local));
  PetscCall(MatZeroEntries(Z_local));

  PetscScalar *array;
  PetscInt lda;
  PetscCall(MatDenseGetArrayWrite(Z_local, &array));
  PetscCall(MatDenseGetLDA(Z_local, &lda));

  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;
    PetscInt nTraces = static_cast< PetscInt >(_gTraces[idom].size());
    for(PetscInt k = 0; k < nTraces; ++k) {
      const auto &trace = _gTraces[idom][k];
      PetscScalar *col = array + (colOffset[idom] + k) * lda;
      for(size_t i = 0; i < trace.size(); ++i) {
        col[subdomainOffset[idom] + i] = trace[i];
      }
    }
  }

  PetscCall(MatDenseRestoreArrayWrite(Z_local, &array));
  PetscCall(MatAssemblyBegin(Z_local, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Z_local, MAT_FINAL_ASSEMBLY));

  // The trace of the local eigenfunction on subdomain i is a basis vector for the
  // native interface unknown g(i,j). The DDM operator itself applies the swap when
  // it sends data to the neighbouring subdomain, so swapping here puts every coarse
  // vector on the wrong block and defeats the correction.
  _Z = Z_local;

  PetscInt Zm, Zn;
  PetscCall(MatGetSize(_Z, &Zm, &Zn));
  gmshfem::msg::info << "ContextDtNCRS: coarse space Z is " << Zm << " x " << Zn
                     << gmshfem::msg::endl;

  PetscFunctionReturn(0);
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::validateInputs(
    const SubdomainScalarField &u, const InterfaceScalarField &g) const
{
  PetscFunctionBeginUser;
  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;
    const auto &N = _neumannMatrices[idom];
    const auto &M = _massMatrices[idom];
    if(N.ai().empty())
      throw gmshfem::common::Exception(
        "ContextDtNCRS::build(): Neumann matrix not set on owned domain " + std::to_string(idom));
    if(M.ai().empty())
      throw gmshfem::common::Exception(
        "ContextDtNCRS::build(): mass matrix not set on owned domain " + std::to_string(idom));
    if(!N.isSquare())
      throw gmshfem::common::Exception(
        "ContextDtNCRS::build(): Neumann matrix is not square on domain " + std::to_string(idom)
        + " (" + std::to_string(N.size(0)) + " x " + std::to_string(N.size(1)) + ")");
    if(!M.isSquare())
      throw gmshfem::common::Exception(
        "ContextDtNCRS::build(): mass matrix is not square on domain " + std::to_string(idom)
        + " (" + std::to_string(M.size(0)) + " x " + std::to_string(M.size(1)) + ")");
    const unsigned long long expectedSize =
        u(idom).numberOfUnknownDofs() + interfaceSize(idom, g);
    if(N.size(0) != expectedSize)
      throw gmshfem::common::Exception(
        "ContextDtNCRS::build(): Neumann matrix size (" + std::to_string(N.size(0))
        + ") does not match system DOF count (" + std::to_string(expectedSize)
        + ") on domain " + std::to_string(idom));
    if(M.size(0) != expectedSize)
      throw gmshfem::common::Exception(
        "ContextDtNCRS::build(): mass matrix size (" + std::to_string(M.size(0))
        + ") does not match system DOF count (" + std::to_string(expectedSize)
        + ") on domain " + std::to_string(idom));
  }
  PetscFunctionReturn(0);
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::build(
    const gmshddm::problem::Formulation< T_Scalar > &formulation,
    const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g,
    int nev,
    DtNEigenvalueSelection selection)
{
  PetscFunctionBeginUser;
  if(nev <= 0)
    throw gmshfem::common::Exception(
      "ContextDtNCRS::build(): the requested number of modes must be positive");
  if(formulation.getLocalGSize() == 0)
    throw gmshfem::common::Exception(
      "ContextDtNCRS::build(): formulation must be pre-processed before building coarse space");

  PetscCall(validateInputs(u, g));
  clearDerivedData();
  PetscCall(buildIndexSets(u, g));
  PetscCall(extractUSubmatrices());
  PetscCall(buildTraceMap(u, g));
  PetscCall(computeLocalTraces(g, nev, selection));
  PetscCall(buildCoarseSpace(formulation, g));
  PetscFunctionReturn(0);
}

template class gmshddm::problem::ContextDtNCRS< PetscScalar >;
