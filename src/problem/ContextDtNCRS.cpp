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
      for(unsigned long long k = ai[oldRow]; k < static_cast< unsigned long long >(ai[oldRow + 1]); ++k) {
        long long newCol = oldToNew[aj[k]];
        if(newCol >= 0) {
          newAj.push_back(static_cast< GmshfemPetscInt >(newCol));
          newA.push_back(a[k]);
        }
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
  if(_Z) MatDestroy(&_Z);
  for(auto &is : _isVolume) {
    if(is) ISDestroy(&is);
  }
  for(auto &is : _isInterface) {
    if(is) ISDestroy(&is);
  }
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
      for(const auto &[dof, _] : g(idom, j))
        bndKeys.insert({dof->numType() % GMSHFEM_DOF_FIELD_OFFSET, dof->entity()});
    }

    for(const auto &[dof, _] : u(idom)) {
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
  _neumannMatrices[idom] = std::move(mat);
}

template< class T_Scalar >
void gmshddm::problem::ContextDtNCRS< T_Scalar >::setMassMatrix(
    unsigned idom, gmshfem::algebra::MatrixCRS< T_Scalar > &&mat)
{
  _massMatrices[idom] = std::move(mat);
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
      for(const auto &[dof, _] : g(idom, j))
        bndKeys.insert({dof->numType() % GMSHFEM_DOF_FIELD_OFFSET, dof->entity()});
    }

    const auto &f2r = _fullToRestricted[idom];
    std::map< Key, unsigned long long > keyToRestrictedIdx;
    for(const auto &[dof, _] : u(idom)) {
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
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::computeEigenvalues(
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g,
    int nev)
{
#ifndef HAVE_SLEPC
  throw gmshfem::common::Exception("SLEPc is required to compute eigenvalues");
#else
  PetscFunctionBeginUser;
  _nev = nev;
  _gTraces.resize(_ndom);

  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;

    Mat A = _neumannRestricted[idom].getPetsc();
    Mat M = _massRestricted[idom].getPetsc();

    EPS eps;
    PetscCall(EPSCreate(PETSC_COMM_SELF, &eps));
    PetscCall(EPSSetOperators(eps, A, M));
    PetscCall(EPSSetProblemType(eps, EPS_GNHEP));
    PetscCall(EPSSetDimensions(eps, nev, PETSC_DEFAULT, PETSC_DEFAULT));
    PetscCall(EPSSetWhichEigenpairs(eps, EPS_TARGET_MAGNITUDE));
    PetscCall(EPSSetTarget(eps, 0.0));
    // Use shift-and-invert: Neumann matrix can be singular with natural BCs
    ST st;
    PetscCall(EPSGetST(eps, &st));
    PetscCall(STSetType(st, STSINVERT));
    PetscCall(EPSSetFromOptions(eps));
    PetscCall(EPSSolve(eps));

    PetscInt nconv;
    PetscCall(EPSGetConverged(eps, &nconv));
    PetscInt nExtracted = std::min(static_cast< PetscInt >(nev), nconv);

    Vec eigvec;
    PetscCall(MatCreateVecs(A, &eigvec, NULL));

    _gTraces[idom].resize(nExtracted);
    for(PetscInt k = 0; k < nExtracted; ++k) {
      PetscScalar eigenvalue;
      PetscCall(EPSGetEigenpair(eps, k, &eigenvalue, NULL, eigvec, NULL));

      const PetscScalar *arr;
      PetscCall(VecGetArrayRead(eigvec, &arr));
      _gTraces[idom][k] = traceToG(idom, arr, g);
      PetscCall(VecRestoreArrayRead(eigvec, &arr));

      gmshfem::msg::info << "ContextDtNCRS: domain " << idom
                         << " eigenvalue " << k << " = " << eigenvalue
                         << gmshfem::msg::endl;
    }

    if(nExtracted < nev) {
      gmshfem::msg::warning << "ContextDtNCRS: domain " << idom
                            << " only " << nExtracted << " of " << nev
                            << " eigenvalues converged" << gmshfem::msg::endl;
    }

    PetscCall(VecDestroy(&eigvec));
    PetscCall(EPSDestroy(&eps));
    _neumannRestricted[idom].removePetsc();
    _massRestricted[idom].removePetsc();
  }

  PetscFunctionReturn(0);
#endif
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::buildCoarseSpace(
    const gmshddm::problem::Formulation< T_Scalar > &formulation,
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g)
{
  PetscFunctionBeginUser;

  PetscInt localGsize = static_cast< PetscInt >(formulation.getLocalGSize());
  PetscInt totalNev = static_cast< PetscInt >(_ndom) * _nev;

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

  // Verify swap operator shape matches local g size
  Mat swapOp = formulation.getSwapOperator();
  PetscInt swapLocalRows, swapLocalCols;
  PetscCall(MatGetLocalSize(swapOp, &swapLocalRows, &swapLocalCols));
  if(swapLocalCols != localGsize)
    throw gmshfem::common::Exception(
      "ContextDtNCRS::buildCoarseSpace(): swap operator local size ("
      + std::to_string(swapLocalCols) + ") does not match local g size ("
      + std::to_string(localGsize) + ")");

  // Step B: build Z_local (traces at source subdomain positions, zeros elsewhere)
  Mat Z_local;
  PetscCall(MatCreateDense(MPI_COMM_WORLD, localGsize, PETSC_DECIDE,
                           PETSC_DECIDE, totalNev, NULL, &Z_local));
  PetscCall(MatZeroEntries(Z_local));

  PetscScalar *array;
  PetscInt lda;
  PetscCall(MatDenseGetArrayWrite(Z_local, &array));
  PetscCall(MatDenseGetLDA(Z_local, &lda));

  for(unsigned idom = 0; idom < _ndom; ++idom) {
    if(!mpi::isItMySubdomain(idom)) continue;
    PetscInt colOffset = static_cast< PetscInt >(idom) * _nev;
    PetscInt nTraces = static_cast< PetscInt >(_gTraces[idom].size());
    for(PetscInt k = 0; k < nTraces; ++k) {
      const auto &trace = _gTraces[idom][k];
      PetscScalar *col = array + (colOffset + k) * lda;
      for(size_t i = 0; i < trace.size(); ++i) {
        col[subdomainOffset[idom] + i] = trace[i];
      }
    }
  }

  PetscCall(MatDenseRestoreArrayWrite(Z_local, &array));
  PetscCall(MatAssemblyBegin(Z_local, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Z_local, MAT_FINAL_ASSEMBLY));

  // Step C: apply swap — _Z = S * Z_local
  //PetscCall(MatMatMult(swapOp, Z_local, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &_Z));
  //PetscCall(MatDestroy(&Z_local));
  _Z = Z_local; // No swap!

  PetscInt Zm, Zn;
  PetscCall(MatGetSize(_Z, &Zm, &Zn));
  gmshfem::msg::info << "ContextDtNCRS: coarse space Z is " << Zm << " x " << Zn
                     << gmshfem::msg::endl;

  PetscFunctionReturn(0);
}

template< class T_Scalar >
PetscErrorCode gmshddm::problem::ContextDtNCRS< T_Scalar >::build(
    const gmshddm::problem::Formulation< T_Scalar > &formulation,
    const gmshddm::field::SubdomainField< T_Scalar, gmshfem::field::Form::Form0 > &u,
    const gmshddm::field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &g,
    int nev)
{
  PetscFunctionBeginUser;
  if(!formulation.getSwapOperator())
    throw gmshfem::common::Exception(
      "ContextDtNCRS::build(): formulation must be pre-processed before building coarse space");

  // Validate that all owned subdomains have non-empty, square, matching matrices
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
    // Expected DOF count = u-DOFs + g-DOFs
    unsigned long long expectedSize = u(idom).numberOfUnknownDofs();
    for(unsigned j : g.neighbors(idom))
      expectedSize += g(idom, j).numberOfUnknownDofs();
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

  PetscCall(buildIndexSets(u, g));
  PetscCall(extractUSubmatrices());
  PetscCall(buildTraceMap(u, g));
  PetscCall(computeEigenvalues(g, nev));
  PetscCall(buildCoarseSpace(formulation, g));
  PetscFunctionReturn(0);
}

template class gmshddm::problem::ContextDtNCRS< PetscScalar >;
