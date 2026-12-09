// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Formulation.h"
#include "Solvers.h"
#include "SparseMatrixHelpers.h"

#include "GmshDdm.h"
#include "MPIInterface.h"
#include "Options.h"
#include "gmshddmDefines.h"
#include "resources.h"

#include "MagmaBackend.h"
#include "cuDSSBackend.h"
#include "MagmaSchurBackend.h"
#include "RocBlasBackend.h"
#include "RocSchurBackend.h"
#include "cuDSSSchurBackend.h"
#include "KSPGPUGMRES.h"

#include <gmshfem/CSVio.h>
#include <gmshfem/Dof.h>
#include <gmshfem/Message.h>
#include <gmshfem/Vector.h>
#include <gmshfem/VectorFactory.h>
#include <gmshfem/Options.h>

#include <limits>
#include <regex>
#include <set>
#include <utility>
#include <gmshfem/SolverMonitor.h>
#include "FormulationAPI.h"
#include "SwapOperator.h"

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef HAVE_PETSC
#include <petsc.h>
#endif

#ifdef HAVE_OPENMP
#include <omp.h>
#endif
namespace {
  // MPI tags of the interface exchanges. A tag only has to be unique between two given ranks, so each interface (lo, hi)
  // is numbered among the interfaces joining the ranks of lo and hi, in (lo, hi) order: both ranks find the same number
  // since the topology is symmetric. The former (a*nDom + b)*nFields + f encoding is O(nDom^2) and its reduction modulo
  // MPI_TAG_UB collided as soon as a rank owned a few thousand subdomains (lucia, 12/11).
  using DdmInterfaceIndex = std::unordered_map< unsigned long long, unsigned long long >;

  DdmInterfaceIndex ddmInterfaceIndex(const std::vector< std::set< unsigned int > > &topology, const unsigned long long nDom)
  {
    std::map< std::pair< unsigned int, unsigned int >, std::vector< unsigned long long > > byRanks;
    for(unsigned int idom = 0; idom < topology.size(); ++idom) {
      if(!gmshddm::mpi::isItMySubdomain(idom)) continue;
      for(unsigned int j : topology[idom]) {
        const unsigned int lo = std::min(idom, j), hi = std::max(idom, j);
        const unsigned int rlo = gmshddm::mpi::rankOfSubdomain(lo), rhi = gmshddm::mpi::rankOfSubdomain(hi);
        byRanks[{std::min(rlo, rhi), std::max(rlo, rhi)}].push_back(lo * nDom + hi);
      }
    }
    DdmInterfaceIndex index;
    for(auto &[ranks, keys] : byRanks) {
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
      for(unsigned long long k = 0; k < keys.size(); ++k) index[keys[k]] = k;
    }
    return index;
  }

  // Tag of the message from subdomain a to subdomain b for field f
  int ddmInterfaceTag(const DdmInterfaceIndex &index, unsigned long long a, unsigned long long b,
                      unsigned long long nDom, unsigned long long nFields, unsigned long long f)
  {
    static const unsigned long long tagUB = [] {
      unsigned long long ub = 32767ULL;
#ifdef HAVE_MPI
      int *attr = nullptr, flag = 0;
      MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &attr, &flag);
      if(flag && attr) ub = static_cast< unsigned long long >(*attr);
#endif
      return ub;
    }();
    const auto it = index.find(std::min(a, b) * nDom + std::max(a, b));
    if(it == index.end()) throw gmshfem::common::Exception("DDM interface tag: interface (" + std::to_string(a) + ", " + std::to_string(b) + ") is not in the topology");
    const unsigned long long tag = (2 * it->second + (a < b ? 0 : 1)) * nFields + f;
    if(tag > tagUB) throw gmshfem::common::Exception("DDM interface tag " + std::to_string(tag) + " exceeds MPI_TAG_UB (" + std::to_string(tagUB) + "): too many interfaces between two ranks");
    return static_cast< int >(tag);
  }

  // GPU backends run one thread per subdomain: inside, gmshfem must stay serial (its nested teams would only spin).
  // Restored on exit, so that user calls to gmshfem keep their threads.
  class FemSerialScope
  {
   public:
    explicit FemSerialScope(const bool serial) :
      _saved(gmshfem::common::Options::instance()->maxThreads)
    {
      if(serial) gmshfem::common::Options::instance()->maxThreads = 1;
    }
    ~FemSerialScope() { gmshfem::common::Options::instance()->maxThreads = _saved; }
    FemSerialScope(const FemSerialScope &) = delete;
    FemSerialScope &operator=(const FemSerialScope &) = delete;

   private:
    const unsigned int _saved;
  };

  // Every interface (i, j) of an owned subdomain i must be declared back as (j, i) by the owner of j,
  // otherwise the interface Irecv/Send of pre() have no match and the ranks deadlock (e.g. when the
  // mesh loaded on a rank does not contain the subdomains that mpi::isItMySubdomain gives it).
  // Collective on MPI_COMM_WORLD: either all ranks throw or none does.
  void checkTopologyConsistency(const std::vector< std::set< unsigned int > > &topology)
  {
    const unsigned int rank = gmshddm::mpi::getMPIRank();
    const unsigned int nDom = topology.size();

    unsigned int minDom = nDom, maxDom = nDom;
    MPI_Allreduce(MPI_IN_PLACE, &minDom, 1, MPI_UNSIGNED, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maxDom, 1, MPI_UNSIGNED, MPI_MAX, MPI_COMM_WORLD);
    if(minDom != maxDom) {
      throw gmshfem::common::Exception("Inconsistent topology: the number of subdomains differs between ranks (min " + std::to_string(minDom) + ", max " + std::to_string(maxDom) + ", rank " + std::to_string(rank) + " has " + std::to_string(nDom) + ")");
    }

    std::vector< std::string > errors;
    std::vector< unsigned int > myPairs; // (i, j) flattened
    for(unsigned int i = 0; i < nDom; ++i) {
      if(!gmshddm::mpi::isItMySubdomain(i)) continue;
      for(unsigned int j : topology[i]) {
        if(j >= nDom || j == i) {
          errors.push_back("rank " + std::to_string(rank) + ": subdomain " + std::to_string(i) + " has an invalid neighbour " + std::to_string(j));
          continue;
        }
        myPairs.push_back(i);
        myPairs.push_back(j);
      }
    }

    // Gather the interfaces declared by the owners of all subdomains
    int mpiSize = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &mpiSize);
    int myCount = myPairs.size();
    std::vector< int > counts(mpiSize), displs(mpiSize, 0);
    MPI_Allgather(&myCount, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int r = 1; r < mpiSize; ++r) {
      displs[r] = displs[r - 1] + counts[r - 1];
    }
    std::vector< unsigned int > allPairs(displs.back() + counts.back());
    MPI_Allgatherv(myPairs.data(), myCount, MPI_UNSIGNED, allPairs.data(), counts.data(), displs.data(), MPI_UNSIGNED, MPI_COMM_WORLD);
    std::set< std::pair< unsigned int, unsigned int > > declared;
    for(size_t k = 0; k < allPairs.size(); k += 2) {
      declared.insert({allPairs[k], allPairs[k + 1]});
    }

    for(size_t k = 0; k < myPairs.size(); k += 2) {
      const unsigned int i = myPairs[k], j = myPairs[k + 1];
      if(!declared.count({j, i})) {
        errors.push_back("rank " + std::to_string(rank) + ": subdomain " + std::to_string(i) + " has an interface with subdomain " + std::to_string(j) + ", but subdomain " + std::to_string(j) + " (owned by rank " + std::to_string(gmshddm::mpi::rankOfSubdomain(j)) + ") does not declare it back");
      }
    }

    for(const auto &e : errors) {
      gmshfem::msg::error << e << gmshfem::msg::endl;
    }
    int localError = !errors.empty(), anyError = 0;
    MPI_Allreduce(&localError, &anyError, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(anyError) {
      throw gmshfem::common::Exception("Inconsistent topology between ranks (see errors above): the subdomain ownership (processAffinity) probably does not match the mesh loaded on each rank");
    }
  }

  struct DDMLogEvents {
    PetscLogEvent commSetup = 0;
    PetscLogEvent assembly = 0;
    PetscLogEvent physSolve = 0;
    PetscLogEvent subSetup = 0;
    PetscLogEvent mvpAssembly = 0;
    PetscLogEvent mvpSolve = 0;
    PetscLogEvent mvpCopying = 0;
    PetscLogEvent mvpFillG = 0;
    PetscLogEvent mvpVolRHS = 0;
    PetscLogEvent mmpSolve = 0;
    PetscLogEvent mmpCopying = 0;
    PetscLogEvent mmpVolRHS = 0;
    PetscLogEvent algScatter = 0;
    PetscLogEvent algMatmul = 0;
    PetscLogEvent algMatmult = 0;
    PetscLogEvent algAssembly = 0;
    PetscLogEvent algDupl = 0;
    PetscLogEvent algCheckRhsCap = 0;
    PetscLogEvent volRhsLoop = 0;
    PetscLogEvent volSolve = 0;
    bool initialized = false;
  };
  static DDMLogEvents g_logEvents;

  void initDDMLogEvents() {
    if (g_logEvents.initialized) return;
    PetscLogEventRegister("DDMCommSetup", 0, &g_logEvents.commSetup);
    PetscLogEventRegister("DDMAssemble", 0, &g_logEvents.assembly);
    PetscLogEventRegister("DDMPhysSolve", 0, &g_logEvents.physSolve);
    PetscLogEventRegister("DDMSubSetup", 0, &g_logEvents.subSetup);
    PetscLogEventRegister("DDM MVP: RHS Assembly", 0, &g_logEvents.mvpAssembly);
    PetscLogEventRegister("DDM MVP: Local Solve", 0, &g_logEvents.mvpSolve);
    PetscLogEventRegister("DDM MVP: Copying", 0, &g_logEvents.mvpCopying);
    PetscLogEventRegister("DDM MVP: Fill G", 0, &g_logEvents.mvpFillG);
    PetscLogEventRegister("DDM MVP: Alg. Vol. RHS", 0, &g_logEvents.mvpVolRHS);
    PetscLogEventRegister("DDM MMP: solve", 0, &g_logEvents.mmpSolve);
    PetscLogEventRegister("DDM MMP: Copying", 0, &g_logEvents.mmpCopying);
    PetscLogEventRegister("DDM MMP: Alg. Vol. RHS", 0, &g_logEvents.mmpVolRHS);
    PetscLogEventRegister("Alg: scatter", 0, &g_logEvents.algScatter);
    PetscLogEventRegister("Alg: matmul", 0, &g_logEvents.algMatmul);
    PetscLogEventRegister("Alg: matmult", 0, &g_logEvents.algMatmult);
    PetscLogEventRegister("Alg: assembly", 0, &g_logEvents.algAssembly);
    PetscLogEventRegister("Alg: dupl", 0, &g_logEvents.algDupl);
    PetscLogEventRegister("Alg: checkrhscap", 0, &g_logEvents.algCheckRhsCap);
    PetscLogEventRegister("physRhsLoop", 0, &g_logEvents.volRhsLoop);
    PetscLogEventRegister("physSolve", 0, &g_logEvents.volSolve);
    g_logEvents.initialized = true;
  }
}

// Compile-time flags for scatter optimizations.
// Set to false to revert to legacy column-by-column VecScatter paths.
static constexpr bool k_useSwapOperatorSingleRHS = false;  // _fromPetscToAlgebraicRHS: use MatShell swap instead of raw VecScatter
static constexpr bool k_useSwapOperatorMultiRHS  = true;   // _fromPetscToAlgebraicMultiRHS: use MatMatMult with swap operator
static constexpr bool k_useOptimizedMultiRHS     = true;   // _fromPetscToAlgebraicMultiRHS: use blockedGlobalInterfaceScatter (only when swap=false)
static constexpr bool k_useStridedVolToIface     = true;   // vol-to-iface extraction: use PetscSFCreateStridedSF instead of column loop

namespace gmshddm
{


  namespace problem
  {

    using gmshddm::common::s_printResources;
    using gmshddm::common::s_printPeakRAM;

    namespace
    {
      // Pre-processing milestone: max over ranks is the critical path, min shows the imbalance. Collective.
      void s_prePhase(const char *name, double &t0)
      {
        double local = MPI_Wtime() - t0, tmax, tmin;
        MPI_Allreduce(&local, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&local, &tmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        if(mpi::getMPIRank() == 0)
          gmshfem::msg::info << "[pre] " << name << ": " << tmax << " s (min " << tmin << " s)" << gmshfem::msg::endl;
        t0 = MPI_Wtime();
      }
    } // namespace

    template< class T_Scalar >
    Formulation< T_Scalar >::Formulation(const std::string &name, const std::vector< std::vector< unsigned int > > &topology) :
      _name(name), _volume(), _interfaceFields(), _interfaceMapping(), _numberOfIterations(0), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
    {
      _topology.resize(topology.size());
      for(auto i = 0ULL; i < topology.size(); ++i) {
        gmshfem::msg::debug << "Create volume formulation (" << i << ")." << gmshfem::msg::endl;
        _volume.push_back(new gmshfem::problem::Formulation< T_Scalar >("volume_" + std::to_string(i)));
      
      // Save topology with ordering
      //_topology.push_back({});
      for (unsigned int j: topology[i]) {
        _topology[i].insert(j);
      }
      
      }
    }

    template< class T_Scalar >
    Formulation< T_Scalar >::Formulation(const std::string &name, const std::vector< std::vector< unsigned int > > &topology, GPUBackendType backend) :
      _name(name), _volume(), _interfaceFields(), _interfaceMapping(), _numberOfIterations(0), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
    {
#if defined(USE_CUDA) || defined(USE_HIP)

      _gpuBackendType = backend;
      switch (backend) 
      {
      case GPUBackendType::NONE:
        break;

      case GPUBackendType::MAGMA:
      #ifdef HAVE_MAGMA
        _gpuBackend = new MagmaBackend<T_Scalar>(gmshddm::mpi::getMPIRank());
        break;
      #else
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with MAGMA but MAGMA GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        break;
      #endif

      case GPUBackendType::CUDSS:
      #if defined(HAVE_CUDSS) && defined(USE_CUDA) // USE_CUDSS shouldn't be definded if CUDA is not available (I HOPE)
        _gpuBackend = new cuDSSBackend<T_Scalar>(gmshddm::mpi::getMPIRank());
        _gpuBackend->usesPetscMats = true;
        break;
      #else
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with cuDSS but cuDSS GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        break;
      #endif
      
        case GPUBackendType::MAGMASCHUR:
      #ifdef HAVE_MAGMA
        _gpuBackend = new MagmaSchurBackend<T_Scalar>(gmshddm::mpi::getMPIRank(), false);
        _gpuBackend->usesSchur = true;
        _gpuBackend->usesPetscMats = true;
        break;
      #else
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with MAGMA but MAGMASCHUR GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        break;
      #endif

      case GPUBackendType::MAGMASCHURBATCH:
      #ifdef HAVE_MAGMA
        _gpuBackend = new MagmaSchurBackend<T_Scalar>(gmshddm::mpi::getMPIRank(), true);
        _gpuBackend->usesSchur = true;
        _gpuBackend->usesPetscMats = true;
          break;
      #else
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with MAGMA but MAGMASCHUR GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        break;
      #endif

      case GPUBackendType::CUDSSSCHUR:
      #if defined(HAVE_CUDSS) && defined(USE_CUDA) // USE_CUDSS shouldn't be definded if CUDA is not available (I HOPE)
        _gpuBackend = new cuDSSSchurBackend<T_Scalar>(gmshddm::mpi::getMPIRank());
        _gpuBackend->usesSchur = true;
        _gpuBackend->usesPetscMats = true;
        break;
      #else
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with cuDSS but cuDSSSchur GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        break;
      #endif

        case GPUBackendType::ROCM:
      #if defined(HAVE_ROCM) && defined(USE_HIP)
        _gpuBackend = new RocBlasBackend<T_Scalar>(gmshddm::mpi::getMPIRank());
          break;
      #else
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with ROCm but ROCm GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        break;
      #endif

        case GPUBackendType::ROCMSCHUR:
      #if defined(HAVE_ROCM) && defined(USE_HIP)
        _gpuBackend = new RocSchurBackend<T_Scalar>(gmshddm::mpi::getMPIRank());
        _gpuBackend->usesSchur = true;
        _gpuBackend->usesPetscMats = true;
          break;
      #else
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with ROCm but ROCmSchur GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        break;
      #endif
      default:
        _gpuBackendType = GPUBackendType::NONE;
        gmshfem::msg::warning << "Selected GPU backend is not recognized. GPU support won't be used." << gmshfem::msg::endl;
        break;
      }
#else
      if (backend != GPUBackendType::NONE) {
        gmshfem::msg::warning << "GMSHDDM hasn't been compiled with CUDA nor HIP but a GPU backend was selected. GPU support won't be used." << gmshfem::msg::endl;
        _gpuBackendType = GPUBackendType::NONE;
    }
#endif
      _topology.resize(topology.size());
      std::cout << "Topology size: " << topology.size() << std::endl;
      for(auto i = 0ULL; i < topology.size(); ++i) {
        gmshfem::msg::debug << "Create volume formulation (" << i << ")." << gmshfem::msg::endl;
        _volume.push_back(new gmshfem::problem::Formulation< T_Scalar >("volume_" + std::to_string(i)));
      
        // Save topology with ordering
        //_topology.push_back({});
        for (unsigned int j: topology[i]) {
          _topology[i].insert(j);
        }
      
      }
      std::cout << "End of Forumaltion constructor" << std::endl;
    }

    template< class T_Scalar >
    Formulation< T_Scalar >::Formulation(const std::string &name, const std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, const std::vector< std::map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface) :
      _name(name), _volume(volume), _interfaceFields(), _interfaceMapping(), _numberOfIterations(0), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
    {
      // TODO: Confirm whether this ownership-transferring constructor is still needed.
    }

    template< class T_Scalar >
    Formulation< T_Scalar >::Formulation(const std::string &name, const std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, const std::vector< std::map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface, GPUBackendType useMagma) :
      _name(name), _volume(volume), _interfaceFields(), _interfaceMapping(), _numberOfIterations(0), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
    {
      #warning "Still usable ?"
    }

    template< class T_Scalar >
    Formulation< T_Scalar >::~Formulation()
    {
      for(auto i = 0ULL; i < size(); ++i) {
        delete _volume[i];
      }

      #define USE_ASSEMBLY
#ifdef USE_ASSEMBLY
// Destroy the VecScatters
      for(auto scat : this->algebraicHelpers.fromVolumeToInterfaceScatters) {
        VecScatterDestroy(&(scat.second));
      }
      for(auto &scat : this->algebraicHelpers.stridedVolToIfaceScatters) {
        VecScatterDestroy(&(scat.second));
      }

      // Destroy the helpers vectors
      for(auto invecpair : algebraicHelpers.incomingGVolume) {
        VecDestroy(&(invecpair.second));
      }
      for(auto invecpair : algebraicHelpers.outgoingGVolume) {
        VecDestroy(&(invecpair.second));
      }
      for(auto matpair : algebraicHelpers.incomingGVolumeMat) {
        MatDestroy(&(matpair.second));
      }
      for(auto matpair : algebraicHelpers.outgoingGVolumeMat) {
        MatDestroy(&(matpair.second));
      }

      if(algebraicHelpers.Gread) {
        VecDestroy(&(algebraicHelpers.Gread));
      }

      if(_B) {
        MatDestroy(&_B);
      }
      for (auto [idom, mat]: _volumeSols) {
        MatDestroy(&mat);
      }
      for (auto [idom, mat]: _volumePhysicalSols) {
        MatDestroy(&mat);
      }

      for (auto [idom, mat]: algebraicHelpers.rhsMatricesSparsified) {
        MatDestroy(&mat);
      }

#endif
      if(algebraicHelpers.globalInterfaceScatter) {
        VecScatterDestroy(&algebraicHelpers.globalInterfaceScatter);
      }
      _clearSubdomainKSP();
      if(algebraicHelpers.GMatBuffer) {
        MatDestroy(&algebraicHelpers.GMatBuffer);
      }
      if(algebraicHelpers.blockedGlobalInterfaceScatter) {
        VecScatterDestroy(&algebraicHelpers.blockedGlobalInterfaceScatter);
      }
      if(algebraicHelpers.superG) {
        VecDestroy(&algebraicHelpers.superG);
      }
      if(_gpuBackendType != GPUBackendType::NONE) {
        delete _gpuBackend;
      }
      if(algebraicHelpers.iterationOperator) {
        MatDestroy(&algebraicHelpers.iterationOperator);
      }
      if(algebraicHelpers.scatterOperator) {
        MatDestroy(&algebraicHelpers.scatterOperator);
      }
      if(algebraicHelpers.swapOperator) {
        MatDestroy(&algebraicHelpers.swapOperator);
      }
    }


    template< class T_Scalar >
    gmshfem::algebra::Vector< T_Scalar > Formulation< T_Scalar >::_sortDofValues(const gmshfem::algebra::Vector< T_Scalar > &vector, const unsigned int fieldTag)
    {
      auto it = _interfaceMapping.find(fieldTag);
      if(it == _interfaceMapping.end()) {
        gmshfem::msg::debug << "There is no mapping for the field tagged '" << fieldTag << "'" << gmshfem::msg::endl;
        return vector;
      }
      gmshfem::algebra::Vector< T_Scalar > newVector(vector.size());
#ifdef HAVE_OPENMP     
#pragma omp parallel for
#endif
      for(auto i = 0ULL; i < vector.size(); ++i) {
        newVector[i] = vector[it->second[i]];
      }
      return newVector;
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_fillG(const T_Scalar *array)
    {
      gmshfem::msg::warning << "Deprecated function _fillG" << gmshfem::msg::endl;
      const unsigned int MPI_Rank = mpi::getMPIRank();
      const unsigned int MPI_Size = mpi::getMPISize();
      if(MPI_Size == 1) {
        unsigned int pos = 0;
        for(auto idom = 0ULL; idom < size(); ++idom) {
          for(auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
            for(unsigned int j : itField->first->neighbors(idom)) {
              if(!(*itField->first).isDefined(idom, j)) {
                throw gmshfem::common::Exception("Field not defined.");
              }
              auto &field = (*itField->first)(idom, j);
              const unsigned long long size = field.numberOfUnknownDofs();
              gmshfem::algebra::Vector< T_Scalar > g_ij(std::vector< T_Scalar >(&array[pos], &array[pos + size]));
              field.setUnknownVector(g_ij, gmshfem::dofs::RawOrder::Hash);
              pos += size;
            }
          }
        }
      }
      else {
        std::vector< std::vector< std::vector< gmshfem::algebra::Vector< T_Scalar > * > > > g_ji; // [subdomain][interface][field] mais de quoi ?
        std::vector< MPI_Request > requests;
        std::vector< MPI_Status > status;

        // Send and recv g_ij
        for(auto recv : {true, false}) {
          unsigned int pos = 0;
          unsigned int currentSubdomain = 0;
          unsigned int currentInterface = 0;
          unsigned int currentField = 0;
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
              if(recv) {
                g_ji.push_back(std::vector< std::vector< gmshfem::algebra::Vector< T_Scalar > * > >());
              }
              for (unsigned j: _topology[idom]) {
                if(mpi::isItMySubdomain(j)) {
                  for(auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
                    if((*itField->first).isDefined(idom, j)) {
                      const unsigned long long size = (*itField->first)(idom, j).numberOfUnknownDofs();
                      if(!recv) {
                        gmshfem::algebra::Vector< T_Scalar > g_ij(std::vector< T_Scalar >(&array[pos], &array[pos + size]));
                        (*itField->first)(idom, j).setUnknownVector(g_ij, gmshfem::dofs::RawOrder::Hash);
                      }
                      pos += size;
                    }
                  }
                }
                else {
                  if(recv) {
                    g_ji[currentSubdomain].push_back(std::vector< gmshfem::algebra::Vector< T_Scalar > * >());
                  }
                  for(auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
                    if(!(*itField->first).isDefined(idom, j)) continue;
                    const unsigned int tagIJ = (*itField->first)(idom, j).tag();
                    const unsigned int tagJI = (*itField->second)(j, idom).tag();
                    const unsigned long long size = (*itField->first)(idom, j).numberOfUnknownDofs();

                    if(recv) {
                      g_ji[currentSubdomain][currentInterface].push_back(new gmshfem::algebra::Vector< T_Scalar >(size));
                      if(size) {
                        gmshfem::msg::debug << "MPI_Irecv g rank=" << MPI_Rank << " source=" << mpi::rankOfSubdomain(j) << " tag=" << tagJI << " size=" << size << gmshfem::msg::endl;
                        MPI_Request req;
                        MPI_Irecv(&((*g_ji[currentSubdomain][currentInterface][currentField])[0]), size, MPIU_COMPLEX, mpi::rankOfSubdomain(j), tagJI, MPI_COMM_WORLD, &req);
                        requests.push_back(req);
                      }
                    }
                    else {
                      gmshfem::algebra::Vector< T_Scalar > g_ij(std::vector< T_Scalar >(&array[pos], &array[pos + size]));
                      (*itField->first)(idom, j).setUnknownVector(g_ij, gmshfem::dofs::RawOrder::Hash);
                      if(size) {
                        gmshfem::msg::debug << "MPI_Send g rank=" << MPI_Rank << " dest=" << mpi::rankOfSubdomain(j) << " tag=" << tagIJ << " size=" << size << gmshfem::msg::endl;
                        MPI_Send(&g_ij[0], size, MPIU_COMPLEX, mpi::rankOfSubdomain(j), tagIJ, MPI_COMM_WORLD);
                      }
                    }

                    pos += size;
                    currentField += 1;
                  }
                  currentField = 0;
                  currentInterface += 1;
                }
              }
              currentInterface = 0;
              currentSubdomain += 1;
            }
          }
        // wait until we receive the data
        gmshfem::msg::debug << "MPI_Wait g starting on rank=" << MPI_Rank << gmshfem::msg::endl;
        status.resize(requests.size());
        if(!requests.empty()) {
          MPI_Waitall(requests.size(), requests.data(), status.data());
        }
        for(auto s : status)
          if(s.MPI_ERROR != MPI_SUCCESS)
            gmshfem::msg::warning << "MPI_WaitAll g status " << s.MPI_ERROR  << gmshfem::msg::endl;
        gmshfem::msg::debug << "MPI_Wait g done on rank=" << MPI_Rank << gmshfem::msg::endl;

        MPI_Barrier(MPI_COMM_WORLD);

        {
          // assign g_ji
          unsigned int currentSubdomain = 0;
          unsigned int currentInterface = 0;
          unsigned int currentField = 0;
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
              for (unsigned j: _topology[idom]) {
                if (mpi::isItMySubdomain(j)) continue;
                for (auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
                  if (!(*itField->first).isDefined(idom, j)) continue;
                  const unsigned int tagIJ = (*itField->first)(idom, j).tag();

                  (*itField->second)(j, idom).setUnknownVector(_sortDofValues(*g_ji[currentSubdomain][currentInterface][currentField], tagIJ), gmshfem::dofs::RawOrder::Hash);
                  delete g_ji[currentSubdomain][currentInterface][currentField];

                  currentField += 1;
                }
                currentField = 0;
                currentInterface += 1;

              }
              currentInterface = 0;
              currentSubdomain += 1; // Not idom because of arbitrary MPI distribution
            }
          }

        MPI_Barrier(MPI_COMM_WORLD);
      }
    }

    template< class T_Scalar >
    unsigned int Formulation< T_Scalar >::size() const
    {
      return _volume.size();
    }

    template< class T_Scalar >
    unsigned int Formulation< T_Scalar >::size(unsigned int i) const
    {
      return _topology.at(i).size();
    }

    template< class T_Scalar >
    std::tuple< size_t, size_t, size_t > Formulation< T_Scalar >::getNumNNZandIntegers(unsigned int idom) const
    {
      if(!mpi::isItMySubdomain(idom)) {
        throw gmshfem::common::Exception("getNumNNZandIntegers() called on a non-local subdomain");
      }

      KSP localSolver = algebraicHelpers.subdomainSolvers.at(idom);
      size_t nnz{0}, integers{0};
      getActualMemory(localSolver, nnz, integers);
      return std::make_tuple(nnz, integers, 0);
    }

    template< class T_Scalar >
    const gmshfem::function::ScalarFunction< T_Scalar > Formulation< T_Scalar >::physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f)
    {
      return commutator(f, &_physicalCommutator);
    }

    template< class T_Scalar >
    const gmshfem::function::VectorFunction< T_Scalar > Formulation< T_Scalar >::physicalSource(const gmshfem::function::VectorFunction< T_Scalar > &f)
    {
      return commutator(f, &_physicalCommutator);
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::physicalSourceTerm(const unsigned int termTag)
    {
      _physicalSourceTerms.insert(termTag);
    }


    template< class T_Scalar >
    bool Formulation< T_Scalar >::checkSameMVPonOnes(int mode)
    {
      // local size per proc and global size
      PetscInt locSize = algebraicHelpers.localGsize;
      PetscInt globSize;
      Vec x;

      // Create Petsc distributed vector - let Petsc compute the global vector size
      VecCreateMPI(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &x);

      if (mode == 0) {
        VecSet(x, 1.0);
      }
      else if (mode == 1) {
        VecSet(x, 0.0);
        PetscInt low, high;
        VecGetOwnershipRange(x, &low, &high);
        for (PetscInt i = low; i < high; i++) {
          VecSetValue(x, i, PetscScalar(i), INSERT_VALUES);
        }
        VecAssemblyBegin(x);
        VecAssemblyEnd(x);
      }
      else if (mode == 2) {
        VecSet(x, 0.0);
        VecSetValue(x, 0, 1, INSERT_VALUES);
        VecAssemblyBegin(x);
        VecAssemblyEnd(x);
      }
      else {
        throw gmshfem::common::Exception("checkSameMVPonOnes(): mode not recognized");
      }

      Vec Yref, Ytest;
      VecDuplicate(x, &Yref);
      VecDuplicate(x, &Ytest);
      VecGetSize(x, &globSize);
      Mat A;

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      // SETUP
      _physicalCommutator = false;
      _artificialCommutator = true;
      togglePhysicalAndArtificialSourceTerms();
      this->_toggleAlgebraicSourceTerms(false);


      // Assemble the volumic systems for each subdomain
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
          _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          if(false) {
            gmshfem::msg::print << "Reusing system" << gmshfem::msg::endl;
            _deactivateBilinear(idom);
            _volume[idom]->setRHSToZero();
            _volume[idom]->assemble();
          }
          else {
            gmshfem::msg::print << "Recreating system" << gmshfem::msg::endl;
            _volume[idom]->removeSystem();
            _volume[idom]->initSystem();
            _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
            _volume[idom]->assemble();
            gmshfem::algebra::MatrixCRS< T_Scalar > A;
            _volume[idom]->getLHS(A);
            A.save("A_recreated_" + std::to_string(idom));
            _deactivateBilinear(idom);
          }
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
        }

      // END SETUP


      MatCreateShell(MPI_COMM_WORLD, locSize, locSize, globSize, globSize, this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductI_A< T_Scalar >);

      MatVectProductImpl<T_Scalar>(A, x, Yref, true);
      MatVectProductImplAlgebraic<T_Scalar>(A, x, Ytest, true);
      MatDestroy(&A);

      



      // Ytest now holds the difference between the two products
      VecAXPY(Ytest, -1.0, Yref);
      PetscReal norm;
      VecNorm(Ytest, NORM_2, &norm);

      if(norm > 1e-8) {
        VecView(Yref, PETSC_VIEWER_STDOUT_WORLD);
        VecView(Ytest, PETSC_VIEWER_STDOUT_WORLD);
      }

      VecDestroy(&x);
      VecDestroy(&Yref);
      VecDestroy(&Ytest);
      gmshfem::msg::print << "Norm of the difference: " << norm << gmshfem::msg::endl;


      return norm < 1e-8;
    }

    template< class T_Scalar >
    bool Formulation< T_Scalar >::checkCorrectMMP(int mode)
    {
      // local size per proc and global size
      PetscInt locSize = algebraicHelpers.localGsize;
      PetscInt globSize;
      Vec x, x2;
      Mat X, AX;

      // Create Petsc distributed vector - let Petsc compute the global vector size
      VecCreateMPI(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &x);
      VecCreateMPI(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &x2);
      MatCreateDense(MPI_COMM_WORLD, locSize, 2, PETSC_DETERMINE, 2, nullptr, &X);
      MatCreateDense(MPI_COMM_WORLD, locSize, 2, PETSC_DETERMINE, 2, nullptr, &AX);
      
      VecSet(x, 0.0);
      VecSet(x2, 0.0);
      PetscInt low, high;
      VecGetOwnershipRange(x, &low, &high);
      if(mode == 0) {
        for(PetscInt i = low; i < high; i++) {
          VecSetValue(x, i, PetscScalar(1), INSERT_VALUES);
          VecSetValue(x2, i, PetscScalar(2), INSERT_VALUES);
          MatSetValue(X, i, 0, PetscScalar(1), INSERT_VALUES);
          MatSetValue(X, i, 1, PetscScalar(2), INSERT_VALUES);
        }
      }
      else if(mode == 1) {
        for(PetscInt i = low; i < high; i++) {
          VecSetValue(x, i, PetscScalar(i), INSERT_VALUES);
          VecSetValue(x2, i, PetscScalar(2*i), INSERT_VALUES);
          MatSetValue(X, i, 0, PetscScalar(i), INSERT_VALUES);
          MatSetValue(X, i, 1, PetscScalar(2*i), INSERT_VALUES);
        }
      }

      VecAssemblyBegin(x);
      VecAssemblyEnd(x);
      VecAssemblyBegin(x2);
      VecAssemblyEnd(x2);
      MatAssemblyBegin(X, MAT_FINAL_ASSEMBLY);
      MatAssemblyEnd(X, MAT_FINAL_ASSEMBLY);


      Vec Yref, Y2;
      VecDuplicate(x, &Yref);
      VecDuplicate(x2, &Y2);
      VecGetSize(x, &globSize);
      Mat A;

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      // SETUP
      _physicalCommutator = false;
      _artificialCommutator = true;
      togglePhysicalAndArtificialSourceTerms();
      this->_toggleAlgebraicSourceTerms(false);


      // Assemble the volumic systems for each subdomain
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
          _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          if(false) {
            _deactivateBilinear(idom);
            _volume[idom]->setRHSToZero();
            _volume[idom]->assemble();
          }
          else {
            _volume[idom]->removeSystem();
            _volume[idom]->initSystem();
            _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
            _volume[idom]->assemble();
            _deactivateBilinear(idom);
          }
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
        }

      // END SETUP


      MatCreateShell(MPI_COMM_WORLD, locSize, locSize, globSize, globSize, this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductI_A< T_Scalar >);

      MatVectProductImpl<T_Scalar>(A, x, Yref, true);
      MatVectProductImpl<T_Scalar>(A, x2, Y2, true);
      MatMatProductImpl<T_Scalar>(A, X, AX, true);
      VecView(x, PETSC_VIEWER_STDOUT_WORLD);
      MatView(X, PETSC_VIEWER_STDOUT_WORLD);
      MatView(AX, PETSC_VIEWER_STDOUT_WORLD);

      MatDestroy(&A);


      Vec col;
      MatDenseGetColumnVec(AX, 0, &col);
      VecAXPY(Yref, -1.0, col);
      MatDenseRestoreColumnVec(AX, 0, &col);
      MatDenseGetColumnVec(AX, 1, &col);
      VecAXPY(Y2, -1.0, col);
      MatDenseRestoreColumnVec(AX, 1, &col);

      PetscReal norm1, norm2;
      VecNorm(Yref, NORM_2, &norm1);
      VecNorm(Y2, NORM_2, &norm2);
      if (mpi::getMPIRank() == 0)
        gmshfem::msg::print << "Norm of the difference: " << norm1 << " and " << norm2 << gmshfem::msg::endl;


      VecDestroy(&x);
      VecDestroy(&x2);
      VecDestroy(&Yref);
      VecDestroy(&Y2);

      MatDestroy(&X);
      MatDestroy(&AX);


      return norm1 < 1e-8 && norm2 < 1e-8;
    }

    template< class T_Scalar >
    const gmshfem::function::ScalarFunction< T_Scalar > Formulation< T_Scalar >::artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f)
    {
      return commutator(f, &_artificialCommutator);
    }

    template< class T_Scalar >
    const gmshfem::function::VectorFunction< T_Scalar > Formulation< T_Scalar >::artificialSource(const gmshfem::function::VectorFunction< T_Scalar > &f)
    {
      return commutator(f, &_artificialCommutator);
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::artificialSourceTerm(const unsigned int termTag)
    {
      _artificialSourceTerms.insert(termTag);
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::algebraicArtificialSourceTerm(const unsigned int termTag)
    {
#ifdef HAVE_OPENMP
#pragma omp critical
  {
      _algebraicArtificialSourceTerms.insert(termTag);
  }
#else
    _algebraicArtificialSourceTerms.insert(termTag);
#endif
// If breaking don't
      // for (auto* vol: _volume) {
      //   for (auto it: *vol) {
      //     auto tag = it->tag();
      //     if (tag == termTag)
      //       {
      //         (it)->deactivate();
      //       }
      //   }
      // }
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::togglePhysicalAndArtificialSourceTerms()
    {
#ifdef HAVE_OPENMP
#pragma omp parallel for if(_gpuBackendType != GPUBackendType::NONE)
#endif
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          for(auto it = _volume[idom]->begin(); it != _volume[idom]->end(); ++it) {
            unsigned termTag = (*it)->tag();
            if(_physicalSourceTerms.count(termTag) > 0) {
              if(_physicalCommutator) {
                (*it)->activate();
              }
              else {
                // Disable if all physical terms are disabled OR if it's a disabled shot
                (*it)->deactivate();
              }
            }
            else if(_artificialSourceTerms.count(termTag)) {
              if(_artificialCommutator) {
                (*it)->activate();
              }
              else {
                (*it)->deactivate();
              }
            }
          }
        }
      }

   

    template< class T_Scalar >
    void Formulation< T_Scalar >::addInterfaceField(field::InterfaceFieldInterface< T_Scalar > &interfaceField)
    {
      _interfaceFields.insert(std::make_pair(&interfaceField, nullptr));
      gmshfem::msg::debug << "New InterfaceField named " << interfaceField.name() << " is added to the formulation '" << _name << "'." << gmshfem::msg::endl;
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::addInterfaceField(field::InterfaceFieldInterface< T_Scalar > &interfaceField, field::InterfaceFieldInterface< T_Scalar > &interfaceFieldMapping)
    {
      _interfaceFields.insert(std::make_pair(&interfaceField, &interfaceFieldMapping));
      gmshfem::msg::debug << "New InterfaceField named " << interfaceField.name() << " is added to the formulation '" << _name << "'." << gmshfem::msg::endl;
    }

    template< class T_Scalar >
    field::InterfaceFieldInterface< T_Scalar > *Formulation< T_Scalar >::getInterfaceField(const std::string &name) const
    {
      for(auto it = _interfaceFields.begin(); it != _interfaceFields.end(); ++it) {
        if(it->first->name() == name) {
          return it->first;
        }
      }
      return nullptr;
    }

    template< class T_Scalar >
    gmshfem::problem::Formulation< T_Scalar > &Formulation< T_Scalar >::operator()(unsigned int i)
    {
      return *_volume[i];
    }

    template< class T_Scalar >
    gmshfem::problem::Formulation< T_Scalar > &Formulation< T_Scalar >::operator()(unsigned int i, unsigned int j)
    {
      throw gmshfem::common::Exception("Not implemented");
    }

    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::pre(bool mustAssemble)
    {
      initDDMLogEvents();

      const unsigned int MPI_Rank = mpi::getMPIRank();
      const unsigned int MPI_Size = mpi::getMPISize();

      gmshddm::common::Options::instance()->nDom = size(); // Cursed
        gmshddm::common::Options::instance()->processAffinity = problem::ProcessAffinity::GROUPED;
        algebraicHelpers.myDoms.clear();
        for (unsigned int i = 0; i < size(); ++i) {
          if (mpi::isItMySubdomain(i)) {
            algebraicHelpers.myDoms.push_back(i);
          }
        }

      MPI_Barrier(MPI_COMM_WORLD);

      // CPU path: the subdomains are treated one by one, gmshfem threads inside each of them
      if(_gpuBackendType == gmshddm::problem::GPUBackendType::NONE) {
#ifdef HAVE_OPENMP
        gmshfem::common::Options::instance()->maxThreads = omp_get_max_threads();
        std::cout << "Using " << gmshfem::common::Options::instance()->maxThreads << " threads for DDM pre-processing." << std::endl;
#else
        gmshfem::common::Options::instance()->maxThreads = 1;
#endif
      }
      const FemSerialScope femSerial(_gpuBackendType != gmshddm::problem::GPUBackendType::NONE);

      gmshfem::common::Timer time;
      time.tick();
      double t0 = MPI_Wtime();

      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Pre-processing " << _name << "..." << gmshfem::msg::endl;
      }
      if(_interfaceFields.size() == 0) {
        gmshfem::msg::warning << "There is no interface field defined. Perhaps you have forgotten to declare them with 'addInterfaceField' function." << gmshfem::msg::endl;
      }
      s_printResources("DDM pre-processing begin", true);

      if(MPI_Size != 1) {
        checkTopologyConsistency(_topology);
      }

      PetscLogEvent prepro, prepro_MPI_Part, prepro_MPI_Interface, prepro_fem, comm_setup, prepro_alge, assemble2, greadGPUsetup;
      PetscLogEventRegister("DDM PreProcessing", 0, &prepro);
      PetscLogEventRegister("DDM PreProcessing but the MPI part", 0, &prepro_MPI_Part);
      PetscLogEventRegister("DDM PreProcessing MPI Interface", 0, &prepro_MPI_Interface);
      PetscLogEventRegister("DDM PreProcessing FEM", 0, &prepro_fem);
      PetscLogEventRegister("DDM PreProcessing CommSetup", 0, &comm_setup);
      PetscLogEventRegister("DDM PreProcessing Algebraic", 0, &prepro_alge);
      PetscLogEventRegister("DDM PreProcessing Assemble2", 0, &assemble2);
      PetscLogEventRegister("DDM PreProcessing GreadGPUSetup", 0, &greadGPUsetup);

      PetscLogEventBegin(prepro, 0, 0, 0, 0);
      PetscLogEventBegin(prepro_MPI_Interface, 0, 0, 0, 0);
      // Build interface field mapping
      if(MPI_Size != 1) {
        const unsigned int nDom = size();
        for(auto it = _interfaceFields.begin(); it != _interfaceFields.end(); ++it) {
          if(it->second == nullptr) {
            for(auto i = 0U; i < nDom; ++i) {
              for(auto j = 0U; j < nDom; ++j) {
                if(!it->first->isDefined(i, j)) continue;

                for(auto it2 = _interfaceFields.begin(); it2 != _interfaceFields.end(); ++it2) {
                  if(!it2->first->isDefined(j, i)) continue;

                  if((*it2->first)(j, i).domain() == (*it->first)(i, j).domain()) {
                    it->second = it2->first;
                    gmshfem::msg::debug << "Interface field '" << it->first->name() << "' is mapped with interface field '" << it2->first->name() << "'" << gmshfem::msg::endl;
                    break;
                  }
                }
                if(it->second != nullptr) break;
              }
              if(it->second != nullptr) break;
            }

            if(it->second == nullptr) {
              throw gmshfem::common::Exception("Unable to match the interface field '" + it->first->name() + "' with another interface field; provide it manually");
            }
          }
        }
      }
      PetscLogEventEnd(prepro_MPI_Interface, 0, 0, 0, 0);
      s_prePhase("interface field matching", t0);

      // ******************************************************
      // Initialize Krylov solver (compute b of (I-A) g^n = b)
      // ******************************************************
      _physicalCommutator = true;
      _artificialCommutator = false;
      togglePhysicalAndArtificialSourceTerms();

      // Pre-process the problem for all subdomains to get the dofs from the neighbours
      PetscLogEventBegin(prepro_fem, 0, 0, 0, 0);
      _preProVolume();
      PetscLogEventEnd(prepro_fem, 0, 0, 0, 0);
      s_prePhase("volume pre (_preProVolume)", t0);

      PetscLogEventBegin(prepro_MPI_Part, 0, 0, 0, 0);

      if(MPI_Size == 1) {
        /*Nothing to do*/
      }
      else {
        // Boris said I could skip this ...
        // Create MPI structure
        MPI_Aint struct_data[2] = {offsetof(gmshfem::dofs::RawDofKey, numType),
                                   offsetof(gmshfem::dofs::RawDofKey, entity)};
        int block_lengths[2] = {1, 1};
        MPI_Datatype types[2] = {MPI_UNSIGNED_LONG_LONG, MPI_UNSIGNED_LONG_LONG};

        // Commit the new datatype
        MPI_Datatype MPI_DOF;
        MPI_Type_create_struct(2, block_lengths, struct_data, types, &MPI_DOF);
        MPI_Type_commit(&MPI_DOF);

        // Send the RawDofKey vector

        // If
        //
        // 1) the mesh on the interface is identical on both subdomains (same
        //    entities, same elements and same nodes, with the same tags, and
        //    stored in the same order)
        //
        // 2) for Dofs associated with entities other than nodes (edges and
        //    faces), the edges and face tags correspond on both subdomains
        //    (e.g. they have been prealably generated globally in Gmsh)
        //
        // then exchanging the RawDofKey vector is actually enough, provided
        // that the Dofs are correctly sorted afterwards (see _interfaceMapping
        // below)
        //
        // Since generating the edge and face tags beforehand is cumbersome
        // (e.g. if the mesh was not generated with Gmsh), the code below also
        // exchanges the edge and face tags, based only on the assumption that
        // the meshes match (same entities, same elements and same nodes, with
        // the same tags, and stored in the same order).

        // Build deterministic field ordering (sorted by name, consistent across MPI ranks)
        std::vector<field::InterfaceFieldInterface<T_Scalar>*> sortedFields;
        for(auto &[ptr, _] : _interfaceFields) sortedFields.push_back(ptr);
        std::sort(sortedFields.begin(), sortedFields.end(),
                  [](const auto *a, const auto *b) { return a->name() < b->name(); });

        std::vector< MPI_Request > requests;
        std::vector< MPI_Status > status;
        std::vector< std::vector< std::vector< std::vector< gmshfem::dofs::RawDofKey > * > > > dofKeys;

        // Tags numbered per pair of ranks (ddmInterfaceTag); seenRecvTags only guards the scheme
        const DdmInterfaceIndex tagIndex = ddmInterfaceIndex(_topology, size());
        std::set< std::pair< int, int > > seenRecvTags; // (sourceRank, recvTag) uniqueness guard

        for(auto recv : {true, false}) {
          unsigned int currentSubdomain = 0;
          unsigned int currentInterface = 0;
          unsigned int currentField = 0;
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
              if(recv) {
                dofKeys.push_back(std::vector< std::vector< std::vector< gmshfem::dofs::RawDofKey > * > >());
              }
              for(unsigned j : _topology[idom]) {
                if(mpi::isItMySubdomain(j)) continue;
                if(recv) {
                  dofKeys[currentSubdomain].push_back(std::vector< std::vector< gmshfem::dofs::RawDofKey > * >());
                }
                for(unsigned fieldIdx = 0; fieldIdx < sortedFields.size(); ++fieldIdx) {
                  auto *fieldPtr = sortedFields[fieldIdx];
                  auto *reverseFieldPtr = _reverseField(fieldPtr);
                  if(!fieldPtr->isDefined(idom, j)) continue;
                  if(recv) {
                    dofKeys[currentSubdomain][currentInterface].push_back(new std::vector< gmshfem::dofs::RawDofKey >());
                  }
                  const unsigned int tagIJ = (*fieldPtr)(idom, j).tag();
                  const unsigned int tagJI = (*reverseFieldPtr)(j, idom).tag();
                  std::vector< gmshfem::dofs::RawDof > dofs;
                  // get dofs
                  (*fieldPtr)(idom, j).getUnknownDofVector(dofs);
                  // MPI tags encode (idom, j, fieldIdx); bounded to MPI_TAG_UB (see above).
                  int sendTag = ddmInterfaceTag(tagIndex, idom, j, size(), sortedFields.size(), fieldIdx);
                  int recvTag = ddmInterfaceTag(tagIndex, j, idom, size(), sortedFields.size(), fieldIdx);
                  if(recv) {
                    dofKeys[currentSubdomain][currentInterface][currentField]->resize(dofs.size());
                    if(dofs.size()) {
                      if(!seenRecvTags.insert({static_cast< int >(mpi::rankOfSubdomain(j)), recvTag}).second) {
                        throw gmshfem::common::Exception("DDM DOF-exchange MPI tag collision: two interfaces got the same tag (bug in ddmInterfaceTag)");
                      }
                      gmshfem::msg::debug << "MPI_Irecv dofs rank=" << MPI_Rank << " source=" << mpi::rankOfSubdomain(j) << " tag=" << recvTag << " size=" << dofs.size() << gmshfem::msg::endl;
                      MPI_Request req;
                      MPI_Irecv(&(*dofKeys[currentSubdomain][currentInterface][currentField])[0], dofs.size(), MPI_DOF, mpi::rankOfSubdomain(j), recvTag, MPI_COMM_WORLD, &req);
                      requests.push_back(req);
                    }
                  }
                  else {
                    std::vector< gmshfem::dofs::RawDofKey > myDofKeys(dofs.size());
#ifdef HAVE_OPENMP
#pragma omp parallel for
#endif
                    for(auto i = 0ULL; i < dofs.size(); ++i) {
                      myDofKeys[i].numType = dofs[i].numType;
                      myDofKeys[i].entity = dofs[i].entity;
                      dofs[i].numType -= GMSHFEM_DOF_FIELD_OFFSET * tagIJ;
                      dofs[i].numType += GMSHFEM_DOF_FIELD_OFFSET * tagJI;
                    }
                    // set dofs to the associated field
                    (*reverseFieldPtr)(j, idom).setUnknownDofVector(dofs);
                    if(dofs.size()) {
                      gmshfem::msg::debug << "MPI_Send dofs rank=" << MPI_Rank << " dest=" << mpi::rankOfSubdomain(j) << " tag=" << sendTag << " size=" << dofs.size() << gmshfem::msg::endl;
                      MPI_Send(&myDofKeys[0], dofs.size(), MPI_DOF, mpi::rankOfSubdomain(j), sendTag, MPI_COMM_WORLD);
                    }
                  }

                  currentField += 1;
                }
                currentField = 0;
                currentInterface += 1;
              }
              currentInterface = 0;
              currentSubdomain += 1;
            }
          }
        // wait until we receive the data
        gmshfem::msg::info << "MPI_Wait dofs starting on rank=" << MPI_Rank << gmshfem::msg::endl;
        status.resize(requests.size());
        if(!requests.empty()) {
          MPI_Waitall(requests.size(), requests.data(), status.data());
        }
        for(auto s : status)
          if(s.MPI_ERROR != MPI_SUCCESS)
            gmshfem::msg::warning << "MPI_WaitAll dofs status " << s.MPI_ERROR  << gmshfem::msg::endl;
        requests.clear();
        status.clear();
        gmshfem::msg::info << "MPI_Wait dofs done on rank=" << MPI_Rank << gmshfem::msg::endl;
        MPI_Barrier(MPI_COMM_WORLD);
        s_prePhase("dof exchange", t0);

        // Generate the EdgeTags and FaceTags vectors
        constexpr bool assumeMatchingTags = true;
        std::vector< std::vector< std::vector< std::vector< unsigned long long > > > > edgeTags, edgeTagsNeighbor, faceTags, faceTagsNeighbor;
        
        // Generate the interface mapping
        {
          unsigned int currentSubdomain = 0;
          unsigned int currentInterface = 0;
          unsigned int currentField = 0;
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
              for(unsigned j : _topology[idom]) {
                if(mpi::isItMySubdomain(j)) continue;
                for(unsigned fieldIdx = 0; fieldIdx < sortedFields.size(); ++fieldIdx) {
                  auto *fieldPtr = sortedFields[fieldIdx];
                  auto *reverseFieldPtr = _reverseField(fieldPtr);
                  if(!fieldPtr->isDefined(idom, j)) continue;
                  const unsigned int tagIJ = (*fieldPtr)(idom, j).tag();
                  const unsigned int tagJI = (*reverseFieldPtr)(j, idom).tag();

                  // build maps
                  const auto& edgeToEdge = this->EdgeAndFaceTagsMap.edgeMap[std::make_tuple(idom, j, fieldPtr)];
                  const auto& faceToFace = this->EdgeAndFaceTagsMap.faceMap[std::make_tuple(idom, j, fieldPtr)];

                  std::vector< gmshfem::dofs::RawDof > myDofs;
                  (*reverseFieldPtr)(j, idom).getUnknownDofVector(myDofs);

                  _interfaceMapping.insert(std::make_pair(tagIJ, std::vector< unsigned long long >(myDofs.size())));

                  const unsigned int numberOfNodeKey = (*fieldPtr)(idom, j).getFunctionSpace()->getNumberOfKeysByNode();
                  const unsigned int numberOfEdgeKey = (*fieldPtr)(idom, j).getFunctionSpace()->getNumberOfKeysByEdge();
                  const unsigned int numberOfFaceKey = (*fieldPtr)(idom, j).getFunctionSpace()->getNumberOfKeysByTriangularFace() + (*fieldPtr)(idom, j).getFunctionSpace()->getNumberOfKeysByQuadrangularFace();
#ifdef HAVE_OPENMP
#pragma omp parallel for
#endif
                  for(auto i = 0ULL; i < myDofs.size(); ++i) {
                    if (myDofs[i].numType < GMSHFEM_DOF_FIELD_OFFSET * tagJI) {
                      gmshfem::msg::error << "An unknown key is found (numType = " << myDofs[i].numType << "). Something is very wrong with the offset removal. GMSHFEM_DOF_FIELD_OFFSET is " << GMSHFEM_DOF_FIELD_OFFSET << "." << gmshfem::msg::endl;
                    }
                    unsigned int firstKey = myDofs[i].numType - GMSHFEM_DOF_FIELD_OFFSET * tagJI;
                    if((*fieldPtr)(idom, j).multiplicity() > 1) { // To deal with compound fields
                      unsigned int multiplicity = 1;
                      while(firstKey >= GMSHFEM_DOF_FIELD_OFFSET || multiplicity < (*fieldPtr)(idom, j).multiplicity()) {
                        firstKey -= GMSHFEM_DOF_FIELD_OFFSET;
                        ++multiplicity;
                      }
                    }
                    if(numberOfNodeKey == 0) { // 1-Form as the firstKey for edges always starts with value '1', even if there is no node keys.
                      firstKey--;
                    }

                    if constexpr(!assumeMatchingTags) {
                      if(firstKey < numberOfNodeKey) { // if the dof is assocated to a node
                        // nothing to do (note that we might want to handle meshes with different node tags on both sides)
                      }
                      else if(firstKey >= numberOfNodeKey && firstKey < numberOfNodeKey + numberOfEdgeKey) { // if the dof is assocated to a edge
                        myDofs[i].entity = edgeToEdge.at(myDofs[i].entity);
                      }
                      else if(firstKey >= numberOfNodeKey + numberOfEdgeKey && firstKey < numberOfNodeKey + numberOfEdgeKey + numberOfFaceKey) { // if the dof is assocated to a face
                        myDofs[i].entity = faceToFace.at(myDofs[i].entity);
                      }
                      else {
                        gmshfem::msg::error << "An unknown key is found (firstKey = " << firstKey << ")" << gmshfem::msg::endl;
                      }
                    }

                    auto itFind = std::find_if(dofKeys[currentSubdomain][currentInterface][currentField]->begin(), dofKeys[currentSubdomain][currentInterface][currentField]->end(), [&](const gmshfem::dofs::RawDofKey &other) { return myDofs[i].numType == other.numType && myDofs[i].entity == other.entity; });
                    // TODO: Investigate this failure with reduced BREP in Gmsh.
                    if(itFind == dofKeys[currentSubdomain][currentInterface][currentField]->end()) {
                      //gmshfem::msg::error << "Unable to find the corresponding interface" << gmshfem::msg::endl;
                    }
                    _interfaceMapping[tagIJ][i] = std::distance(dofKeys[currentSubdomain][currentInterface][currentField]->begin(), itFind);
                  }
                  delete dofKeys[currentSubdomain][currentInterface][currentField];

                  currentField += 1;
                }
                currentField = 0;
                currentInterface += 1;
              }
              currentInterface = 0;
              currentSubdomain += 1;
            }
          }

        // Free the MPI_DOF datatype
        MPI_Type_free(&MPI_DOF);
      }

      MPI_Barrier(MPI_COMM_WORLD);

      PetscLogEventEnd(prepro_MPI_Part, 0, 0, 0, 0);
      s_prePhase("interface dof mapping", t0);

      if (_gpuBackendType == GPUBackendType::NONE)
        _infoNumberOfDofs();

      // Setup communication before assembly
#define USE_ASSEMBLY
#ifdef USE_ASSEMBLY
      MPI_Barrier(MPI_COMM_WORLD);
      PetscLogEventBegin(prepro_alge, 0, 0, 0, 0);
      t0 = MPI_Wtime(); // _preproAlgebraic prints its own milestones
      _preproAlgebraic(); 
      PetscLogEventEnd(prepro_alge, 0, 0, 0, 0);
      t0 = MPI_Wtime();
      PetscLogEventBegin(g_logEvents.commSetup, 0, 0, 0, 0);
      _setupGlobalInterfaceScatter(); // Even in one-rank, we scatter to ourselves
      _buildSwapOperator();
      _buildScatterOperator();
      _buildIterationOperator();
      PetscLogEventEnd(g_logEvents.commSetup, 0, 0, 0, 0);
      MPI_Barrier(MPI_COMM_WORLD);
      s_prePhase("global interface scatter", t0);
#endif


      if(mustAssemble) {
        PetscLogEventBegin(assemble2, 0, 0, 0, 0);
        std::cout <<" Assembling..." << std::endl;
        assemble();
        std::cout <<" Assembling done." << std::endl;
        PetscLogEventEnd(assemble2, 0, 0, 0, 0);
        if (_gpuBackendType != GPUBackendType::NONE){
          PetscLogEventBegin(greadGPUsetup, 0, 0, 0, 0);
          _gpuBackend->createOutgoingGVolumes(algebraicHelpers.fromVolumeToInterfaceScatter, algebraicHelpers.interfaceSizes, algebraicHelpers.interfaceIndices, algebraicHelpers.shiftedIdentity, algebraicHelpers.localGsize, algebraicHelpers.superOutgoingGVolume, algebraicHelpers.outgoingGVolume);
          PetscLogEventEnd(greadGPUsetup, 0, 0, 0, 0);
          //_gpuBackend->freeMagmaCPUArrays();
        }
        //VecView(algebraicHelpers.superOutgoingGVolume, PETSC_VIEWER_STDOUT_WORLD); 
        PetscLogEventEnd(prepro, 0, 0, 0, 0);
        time.tock();
        if(MPI_Rank == 0) {
          gmshfem::msg::info << "Done pre-processing and assembling in " << time << "s" << gmshfem::msg::endl;
        }

        return time;
      }
      else {
        PetscLogEventEnd(prepro, 0, 0, 0, 0);
        time.tock();
        if(MPI_Rank == 0) {
          gmshfem::msg::info << "Done pre-processing (no assembly) in " << time << "s" << gmshfem::msg::endl;
        }
        return time;
      }
    }

    // Takes some time
    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::assemble()
    {
      const FemSerialScope femSerial(_gpuBackendType != gmshddm::problem::GPUBackendType::NONE);
      gmshfem::common::Timer time;
      time.tick();

      const unsigned int MPI_Rank = mpi::getMPIRank();
      PetscLogEvent offsetCompute, uploadLocalSystemMatrices, uploadRHSMatrix;
      PetscLogEventRegister("GPUUploadLocalSystemMatrices", 0, &uploadLocalSystemMatrices);
      PetscLogEventRegister("GPUUploadRHSMatrix", 0, &uploadRHSMatrix);
      PetscLogEventRegister("DDMOffsetCompute", 0, &offsetCompute);


      _physicalCommutator = true;
      _artificialCommutator = false;
      togglePhysicalAndArtificialSourceTerms();
      this->_toggleAlgebraicSourceTerms(false);

      // Clear volume
#ifdef HAVE_OPENMP
#pragma omp parallel for if(_gpuBackendType != GPUBackendType::NONE)
#endif
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          _volume[idom]->setSystemToZero();
        }
      std::cout <<" Volume cleared..." << std::endl;

      // Assemble locally on each processor
      s_printResources("DDM pre-processing before volume assembly");
      MPI_Barrier(MPI_COMM_WORLD);
      PetscLogEventBegin(g_logEvents.assembly, 0, 0, 0, 0);
      _assembleAllVolume();
      PetscLogEventEnd(g_logEvents.assembly, 0, 0, 0, 0);
      MPI_Barrier(MPI_COMM_WORLD);

      time.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Done FEM assembling in " << time << "s" << gmshfem::msg::endl;
      }

      // Print RAM usage before any GPU code
      s_printPeakRAM("end of FEM assembly, before any backend code");
      double tDdm = MPI_Wtime();

      // The GPU backends size their RHS buffers at upload time, so numRhs must be known before
      unsigned numRhs = 0;
      for (unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        numRhs = std::max(numRhs, _volume[idom]->numRHS());
      }
      MPI_Allreduce(MPI_IN_PLACE, &numRhs, 1, MPI_UNSIGNED, MPI_MAX, MPI_COMM_WORLD);
      algebraicHelpers.numRhs = numRhs;
      gmshfem::msg::info << " - NUMRHS :  " << numRhs << gmshfem::msg::endl;

      MPI_Barrier(MPI_COMM_WORLD);
      PetscLogEventBegin(g_logEvents.subSetup, 0, 0, 0, 0);
      // TODO in the future: optimize for sequence of problems ?
      std::unordered_map<unsigned long long, PetscInt> _indices;
      if (_gpuBackendType != GPUBackendType::NONE){
        PetscLogEventBegin(uploadLocalSystemMatrices, 0, 0, 0, 0);
        _gpuBackend->setNumRhs(algebraicHelpers.numRhs);
        // Fill _mats
        for (unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre){
          unsigned long idom = algebraicHelpers.myDoms[incre];
          if (_gpuBackend->usesPetscMats) {
            _matsPetsc[idom] = _volume[idom]->getPETScLHS();
          } else {
            _volume[idom]->getLHS(_mats[idom]);
          }
          //_volume[idom]->removeSystem();
          _volume[idom]->removeTerms();
          if (_gpuBackend->usesSchur || _gpuBackend->needsVolumeSizes){
            std::unordered_set< PetscInt > interfacesIndices;
            for(auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
              for(unsigned j : _topology[idom]) {
                if(!(*itField->first).isDefined(idom, j)) {
                  continue;
          }
                for(auto [dofPtr, val] : (*itField->first)(idom, j)) {
                  if(dofPtr->type() == gmshfem::dofs::Type::Unknown) {
                    interfacesIndices.insert(dofPtr->numDof() - 1);
                  }
                }
              }
            }

            // Easier to build the complement but PETSc seems to want to know the part that is solved first.

            _indices.insert({idom, _volume[idom]->getNumberOfUnknownDof() - interfacesIndices.size()});
          }
        }

        bool mem = false;

        if (_gpuBackend->usesPetscMats) {
          mem = _gpuBackend->uploadLocalSystemMatrices(_matsPetsc, algebraicHelpers.myDoms, _indices);
        } else {
          mem = _gpuBackend->uploadLocalSystemMatrices(_mats, algebraicHelpers.myDoms, _indices);
        }
        PetscLogEventEnd(uploadLocalSystemMatrices, 0, 0, 0, 0);
        PetscLogEventBegin(uploadRHSMatrix, 0, 0, 0, 0);
        if (mem) {
          _gpuBackend->uploadRHSMatrix(algebraicHelpers.rhsMatricesSparsified);
        } else {
          // Should probably throw instead of silently switching to CPU ...
          _gpuBackendType = GPUBackendType::NONE;
          gmshfem::msg::warning << "Not enough VRAM available to use Magma. Switching to CPU PETSc for direct solving." << gmshfem::msg::endl;
        }
        PetscLogEventEnd(uploadRHSMatrix, 0, 0, 0, 0);
      } else {
        gmshfem::common::Timer timeSubsetup;
        timeSubsetup.tick();
        _clearSubdomainKSP();
        _setupSubdomainKSP(); // Construct Direct solvers
        timeSubsetup.tock();
        if (MPI_Rank == 0) {
          gmshfem::msg::info << "  Subdomain KSP setup done in " << timeSubsetup << "s" << gmshfem::msg::endl;
        }
      }
      PetscLogEventEnd(g_logEvents.subSetup, 0, 0, 0, 0);
      MPI_Barrier(MPI_COMM_WORLD);
      s_prePhase("backend setup (LHS, Schur indices, matrix upload)", tDdm);

      s_printResources("DDM pre-processing before volume solve");

      MPI_Barrier(MPI_COMM_WORLD);
      PetscLogEventBegin(g_logEvents.physSolve, 0, 0, 0, 0);
      PetscCallAbort(MPI_COMM_WORLD, _solveAllVolumeAndExtractRhs());
      PetscLogEventEnd(g_logEvents.physSolve, 0, 0, 0, 0);
      tDdm = MPI_Wtime();

      PetscLogEventBegin(offsetCompute, 0, 0, 0, 0);
      _offsetOfDomain();
      PetscLogEventEnd(offsetCompute, 0, 0, 0, 0);
      s_prePhase("_offsetOfDomain", tDdm);

      MPI_Barrier(MPI_COMM_WORLD);
      s_printResources("DDM pre-processing end");

      time.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Done DDM assembling in " << time << "s" << gmshfem::msg::endl;
      }

      return time;
    }

    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::solve(const std::string& solver, const double tolerance, const int iterMax, const bool sameMatrixWithArtificialAndPhysicalSources, const bool skipFinalSolutionComputation)
    {
      std::unique_ptr < AbstractIterativeSolver< T_Scalar >> solverObject; // TODO Comprendre le délire de solver là
      // For backwards compatibility.
      if(solver == "jacobi") {
        solverObject = std::make_unique< JacobiIterativeSolver< T_Scalar > >();
      }
      else {
        auto kspSolver = std::make_unique< KSPIterativeSolver< T_Scalar > >(solver);
        kspSolver->setCoarseSpace(_coarseSpace, _coarseCorrection);
        solverObject = std::move(kspSolver);
      }

      return solve(*solverObject, tolerance, iterMax, sameMatrixWithArtificialAndPhysicalSources, skipFinalSolutionComputation);
    }

    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::solve(AbstractIterativeSolver<T_Scalar>& solver, const double tolerance, const int iterMax, const bool sameMatrixWithArtificialAndPhysicalSources, const bool skipFinalSolutionComputation)
    {
      const FemSerialScope femSerial(_gpuBackendType != gmshddm::problem::GPUBackendType::NONE);
      // sameMatrixWithArtificialAndPhysicalSources could be automatically set
      // to true if bilinear terms of volume formulations do not use the
      // physical/artificial commutator and if there are no non-homogeneous
      // Dirichlet BCs

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      const unsigned int MPI_Rank = mpi::getMPIRank();

      MPI_Barrier(MPI_COMM_WORLD);

      gmshfem::common::Timer time;
      time.tick();

      gmshfem::common::Timer preSolve;
      preSolve.tick();

      gmshfem::common::Timer solveOnly;

      gmshfem::common::Timer postSolve;

      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Solving " << _name << " using " << solver.solverName() << "..." << gmshfem::msg::endl;
      }
      s_printResources("DDM iterative solver begin");

      // ******************************************************
      // Iterative solver
      // ******************************************************

      // PETSc
      Mat A;
      Vec X, Y, RHS;

      // local size per proc and global size
      PetscInt locSize = algebraicHelpers.localGsize;
      PetscInt globSize;

      // Create Petsc distributed vector - let Petsc compute the global vector size
      if(_gpuBackendType != GPUBackendType::NONE) {
      #ifdef USE_CUDA
        VecCreateMPICUDA(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &RHS);
      #elif defined(USE_HIP)
        VecCreateMPIHIP(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &RHS);
      #else
      VecCreateMPI(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &RHS);
      #endif
      } else {
        VecCreateMPI(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &RHS);
      }
      
      Vec tmp;
      MatDenseGetColumnVecRead(_B, 0, &tmp);
      VecCopy(tmp, RHS);
      MatDenseRestoreColumnVecRead(_B, 0, &tmp);
      VecGetSize(RHS, &globSize);

      VecDuplicate(RHS, &X); // current iterate
      VecDuplicate(RHS, &Y); // new iterate

      MatCreateShell(MPI_COMM_WORLD, locSize, locSize, globSize, globSize, this, &A);
      switch(solver.productType()) {
      case ProductType::A:
        if(_isAlgebraic()) {
          MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductAAlgebraic< T_Scalar >);
        }
        else {
          MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductA< T_Scalar >);
        }
        break;
      case ProductType::I_A:
        if(_isAlgebraic()) {
          MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductI_AAlgebraic< T_Scalar >);
        }
        else {
          MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductI_A< T_Scalar >);
        }
        break;
      default:
        throw gmshfem::common::Exception("Unknown product type.");
      }

      _physicalCommutator = false;
      _artificialCommutator = true;
      togglePhysicalAndArtificialSourceTerms();
      this->_toggleAlgebraicSourceTerms(false);


      // Assemble the volumic systems for each subdomain
      // Can't OMP ?

      PetscLogEvent assemble3;
      PetscLogEventRegister("DDM Assemble before solve", 0, &assemble3);
      PetscLogEventBegin(assemble3, 0, 0, 0, 0);
      if(_gpuBackendType != GPUBackendType::NONE){
        gmshfem::common::Options::instance()->verbose = innerVerbosity;
#ifdef HAVE_OPENMP
#pragma omp parallel for
#endif
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
            _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
            
            // Reassemble but on a system basis ?
// gmshfem collectif (barrier, single) : une equipe de 1 isole ce sous-domaine de la boucle externe
#ifdef HAVE_OPENMP
#pragma omp parallel num_threads(1)
#endif
            if(sameMatrixWithArtificialAndPhysicalSources) {
              _deactivateBilinear(idom); // Hope this doens't break anything when //sed
            //_volume[idom]->removeSystem();
            _volume[idom]->removeTerms();
            }
            else {
              _volume[idom]->removeSystem();
              _volume[idom]->initSystem();
            _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic, _entitiesHolder);
              _volume[idom]->assemble();
              _deactivateBilinear(idom);
            }
            //gmshfem::common::Options::instance()->verbose = outerVerbosity;
          }
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
      } else {
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
          _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          // Reassemble but on a system basis ?
          if(sameMatrixWithArtificialAndPhysicalSources) {
            _deactivateBilinear(idom);
            _volume[idom]->setRHSToZero();
            _volume[idom]->assemble();
          }
          else {
            _volume[idom]->removeSystem();
            _volume[idom]->initSystem();
            _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
            _volume[idom]->assemble();
            _deactivateBilinear(idom);
          }
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }
      }
      PetscLogEventEnd(assemble3, 0, 0, 0, 0);

      if (_gpuBackendType != GPUBackendType::NONE){

        for (unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            auto [shift, endIdx] = _offsets[idom];
            _localGsSize[idom] = endIdx - shift;
            _localGsCudaPtr[idom] = shift;
          }
        //VecView(algebraicHelpers.Gread, PETSC_VIEWER_STDOUT_WORLD);
        _gpuBackend->allocateGread(algebraicHelpers.Gread, algebraicHelpers.localGsize, _localGsCudaPtr, _localGsSize);
        //_gpuBackend->setMultRHS(_localGsCudaPtr, _localGsSize);
      }

      // Call the AbstractIterativeSolver object
      preSolve.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Pre-solve done in " << preSolve << "s" << gmshfem::msg::endl;
      }
      gmshfem::msg::print << "Has a monitor ? " << (_monitor.get() != nullptr) << gmshfem::msg::endl;
      solveOnly.tick();
      solver.solve(A, X, Y, RHS, tolerance, iterMax, _monitor.get()); // Don't think I need to touch this ?
      solveOnly.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Iterative process done in " << solveOnly << "s" << gmshfem::msg::endl;
      }
      postSolve.tick();
      _numberOfIterations = solver.absoluteResidual().size();


      // ******************************************************
      // Final solution
      // ******************************************************

      // Before the early return below, so the backend timings are printed even without the final solution
      if (_gpuBackendType != GPUBackendType::NONE)
        _gpuBackend->computeFlops();

      if(skipFinalSolutionComputation) {
        time.tock();
        MatDestroy(&A);
        VecDestroy(&X);
        VecDestroy(&Y);
        VecDestroy(&RHS);
        return time;
      }

      _physicalCommutator = true;
      _artificialCommutator = !_isAlgebraic();
      togglePhysicalAndArtificialSourceTerms();

      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
          _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          if(sameMatrixWithArtificialAndPhysicalSources) {
            _volume[idom]->setRHSToZero();
          }
          else {
            _volume[idom]->removeSystem();
            _volume[idom]->initSystem();
          _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic, _entitiesHolder);
          }
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
        }

       // SolveVolumePDE:
      if (mpi::getMPIRank() == 0) {
        gmshfem::msg::info << "Computing final solution with isAlgebraic = " << _isAlgebraic() << gmshfem::msg::endl;
      }

      _fromPetscToInterfaceFields(Y);
      if (_isAlgebraic()) {
        _fromPetscToAlgebraicRHS(Y);
      }
      else {
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            _deactivateBilinear(idom);
            _volume[idom]->assemble();
            _volume[idom]->solve();
        }
      }

     

      if(_isAlgebraic()) {
        if(sameMatrixWithArtificialAndPhysicalSources) {
          // TODO : Make the AYPX on Magma since it WILL be faster (RN not urgent but =when there will be like 50000 doms bon)
        if (_gpuBackendType != GPUBackendType::NONE){
          _gpuBackend->solve();
          if(_gpuBackend->usesSchur){
            // With the Schur backends Gread IS the backend's interface RHS buffer, and the
            // solve above has just overwritten it with its own output. getFinalSolution
            // rebuilds the interior unknowns from that RHS, so the converged interface
            // values have to be put back first : replay the exchange that fed this solve.
            if (_isAlgebraic()) {
              VecScatterBegin(algebraicHelpers.globalInterfaceScatter, Y, algebraicHelpers.Gread, INSERT_VALUES, SCATTER_FORWARD);
              VecScatterEnd(algebraicHelpers.globalInterfaceScatter, Y, algebraicHelpers.Gread, INSERT_VALUES, SCATTER_FORWARD);
            }
            _gpuBackend->getFinalSolution(algebraicHelpers.outgoingGVolume);
            }
          // Should probably be reworked with GPUMRES (but it is fast enough for now imo)
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
              Vec X;
              X = algebraicHelpers.outgoingGVolume[idom];
              Mat localPhysicalSols;
              try {
                localPhysicalSols = _volumePhysicalSols.at(idom);
              }
              catch(std::out_of_range &e) {
                gmshfem::msg::error << "Physical solution not found for subdomain " << idom << gmshfem::msg::endl;
                throw;
              }
              Vec localPhysicalSol;
              MatDenseGetColumnVecRead(localPhysicalSols, 0, &localPhysicalSol);
              //VecScale(X, -1.);
              VecAYPX(X, 1.0, localPhysicalSol);
              _volume[idom]->loadPETScSolution(X);
              MatDenseRestoreColumnVecRead(localPhysicalSols, 0, &localPhysicalSol);
            }
          } else {
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
            Vec X;
            Mat localPhysicalSols;
            try {
              localPhysicalSols = _volumePhysicalSols.at(idom);
            }
            catch(std::out_of_range &e) {
              gmshfem::msg::error << "Physical solution not found for subdomain " << idom << gmshfem::msg::endl;
              throw;
            }
            Vec localPhysicalSol;
            MatDenseGetColumnVecRead(localPhysicalSols, 0, &localPhysicalSol);
            VecDuplicate(localPhysicalSol, &X);
            KSPSolve(algebraicHelpers.subdomainSolvers.at(idom), algebraicHelpers.outgoingGVolume.at(idom), X);
            VecScale(X, -1.);


            VecAYPX(X, 1.0, localPhysicalSol);
            _volume[idom]->loadPETScSolution(X);
            MatDenseRestoreColumnVecRead(localPhysicalSols, 0, &localPhysicalSol);
            VecDestroy(&X);
            /*_volumeSols[idom] = X;
          Vec rhs0;
          MatDenseGetColumnVecRead(localPhysicalSol, 0, &rhs0);
          _volume[idom]->loadPETScSolution(rhs0);
          MatDenseRestoreColumnVecRead(localPhysicalSol, 0, &rhs0);*/
          }
        }
        }

        // To optimize
        // Not done
        if(!sameMatrixWithArtificialAndPhysicalSources) {
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
              gmshfem::common::Options::instance()->verbose = innerVerbosity;
              _activateBilinear(idom);
              _toggleAlgebraicSourceTerms(false);
              togglePhysicalAndArtificialSourceTerms();
              _volume[idom]->setRHSToZero();
              _volume[idom]->assemble();
              Vec rhs = _volume[idom]->getRHSFactory(0).getPetsc();
              VecAYPX(rhs, 1.0, algebraicHelpers.outgoingGVolume.at(idom));
              VecDestroy(&rhs);
              _volume[idom]->solve(true);
              gmshfem::common::Options::instance()->verbose = outerVerbosity;
          }
        }
      }

      MatDestroy(&A);
      VecDestroy(&X);
      VecDestroy(&Y);
      VecDestroy(&RHS);

      MPI_Barrier(MPI_COMM_WORLD);
      s_printResources("DDM iterative solver end");
      s_printPeakRAM("end of run");

      //PetscFinalize();
      postSolve.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Post-solve done in " << postSolve << "s" << gmshfem::msg::endl;
      }

      time.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Full solving in " << time << "s" << gmshfem::msg::endl;
      }

      return time;
    }

    // MultiRHS solve
    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::solveAllAlgebraically(const double tolerance, const int iterMax, const bool sameMatrixWithArtificialAndPhysicalSources, const bool skipFinalSolutionComputation)
    {
      // sameMatrixWithArtificialAndPhysicalSources could be automatically set
      // to true if bilinear terms of volume formulations do not use the
      // physical/artificial commutator and if there are no non-homogeneous
      // Dirichlet BCs
      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      const unsigned int MPI_Rank = mpi::getMPIRank();
      if (!_isAlgebraic()) {
        throw gmshfem::common::Exception("Multiple RHS are only supported with algebraic formulations (where the assembly of incoming fluxes are replaced by SPMV).");
      }

      MPI_Barrier(MPI_COMM_WORLD);

      gmshfem::common::Timer time;
      time.tick();
      PetscInt m, nRHS;
      MatGetSize(_B, &m, &nRHS);

      if (nRHS == 1) {
        gmshfem::msg::warning << "You are trying to solve a single RHS with solveAllAlgebraically. Consider using solve() instead." << gmshfem::msg::endl;
      }

      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Solving " << _name << " with " << nRHS << " right hand sides. Substructured problem size is " << m << "." << gmshfem::msg::endl;
      }
      s_printResources("DDM iterative solver begin");

      // ******************************************************
      // Iterative solver
      // ******************************************************

      // PETSc
      Mat A;
      Mat SOL;
      // local size per proc and global size
      PetscInt locSize = algebraicHelpers.localGsize;

      MatDuplicate(_B, MAT_DO_NOT_COPY_VALUES, &SOL);

      MatCreateShell(MPI_COMM_WORLD, locSize, locSize, PETSC_DETERMINE, PETSC_DETERMINE, this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductI_AAlgebraic< T_Scalar >);
      MatShellSetMatProductOperation(A, MATPRODUCT_AB, nullptr, [](Mat a, Mat b, Mat c, void* ctx){return MatMatProductI_A<T_Scalar>(a, b, c);}, nullptr, MATDENSE, MATDENSE);
      // Device blocks (KSPHPDDM CUDA GMRES) : the composed name holds the exact type, MATDENSE does not match them
      MatShellSetMatProductOperation(A, MATPRODUCT_AB, nullptr, [](Mat a, Mat b, Mat c, void* ctx){return MatMatProductI_A<T_Scalar>(a, b, c);}, nullptr, MATDENSECUDA, MATDENSECUDA);
      MatShellSetMatProductOperation(A, MATPRODUCT_AB, nullptr, [](Mat a, Mat b, Mat c, void* ctx){return MatMatProductI_A<T_Scalar>(a, b, c);}, nullptr, MATDENSEHIP, MATDENSEHIP);

      _physicalCommutator = false;
      _artificialCommutator = true;
      togglePhysicalAndArtificialSourceTerms();
      this->_toggleAlgebraicSourceTerms(false);

      // [solve] milestones : same format as [pre], collective
      double tSolve0 = MPI_Wtime();
      auto solvePhase = [&](const char *name) {
        double local = MPI_Wtime() - tSolve0, tmax, tmin;
        MPI_Allreduce(&local, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&local, &tmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        if(MPI_Rank == 0)
          gmshfem::msg::info << "[solve] " << name << ": " << tmax << " s (min " << tmin << " s)" << gmshfem::msg::endl;
        tSolve0 = MPI_Wtime();
      };
      solvePhase("setup before _checkRhsCapacity");

      // Before allocateGread, which checks superG against the backend's numRhs
      PetscCallAbort(MPI_COMM_WORLD, _checkRhsCapacity(nRHS));
      solvePhase("_checkRhsCapacity");

      if (_gpuBackendType != GPUBackendType::NONE){

        for (unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
          auto [shift, endIdx] = _offsets[idom];
          _localGsSize[idom] = endIdx - shift;
          _localGsCudaPtr[idom] = shift;
        }
        //VecView(algebraicHelpers.Gread, PETSC_VIEWER_STDOUT_WORLD);
        _gpuBackend->allocateGread(algebraicHelpers.superG, algebraicHelpers.localGsize, _localGsCudaPtr, _localGsSize);
        //_gpuBackend->setMultRHS(_localGsCudaPtr, _localGsSize);
      }
      solvePhase("allocateGread");

      // Petsc solver
      KSP ksp;
      KSPCreate(MPI_COMM_WORLD, &ksp);
      KSPSetOperators(ksp, A, A);
      KSPAppendOptionsPrefix(ksp, "ddm_");
      KSPSetTolerances(ksp, tolerance, PETSC_DEFAULT, PETSC_DEFAULT, iterMax);

      PetscCallAbort(MPI_COMM_WORLD, KSPGPUGMRESRegister());
#ifdef GMSHDDM_HAVE_GPUGMRES
      if (_gpuBackendType != GPUBackendType::NONE) {
        // Keeps the Krylov basis on the GPU, where HPDDM would bring it back to the host
        // every iteration. -ddm_ksp_type hpddm restores the previous behaviour.
        KSPSetType(ksp, "gpugmres");
      }
      else
#endif
      {
#ifdef PETSC_HAVE_HPDDM
      std::cout << "Using HPDDM for multi-RHS solve." << std::endl;
      KSPSetType(ksp, KSPHPDDM);
      KSPHPDDMSetType(ksp, KSP_HPDDM_TYPE_GMRES);
#else
      KSPSetType(ksp, KSPGMRES);
#endif
      }

      KSPSetFromOptions(ksp);
      PetscCallAbort(MPI_COMM_WORLD, KSPGPUGMRESSetBlockOperator(ksp, MatMatProductI_A< T_Scalar >));

      // Same reporting as the single RHS path (see Solvers.cpp). PETSc's own per-iteration
      // output is still available with -ddm_ksp_monitor.
      _blockResidual.clear();
      KSPMonitorSet(ksp, [](KSP ksp, PetscInt it, PetscReal rnorm, void *ctx) -> PetscErrorCode {
        static_cast< Formulation< T_Scalar > * >(ctx)->_runIterationOperations(it, rnorm);
        return 0;
      }, this, nullptr);
      // TODO : Adapt the monitor to multi RHS or make a new one.
      if(_monitor) {
        KSPMonitorSet(ksp, [](KSP ksp, PetscInt it, PetscReal rnorm, void *ctx) -> PetscErrorCode {
          return static_cast< gmshfem::system::AbstractMonitor * >(ctx)->Monitor(ksp, it, rnorm);
        }, _monitor.get(), nullptr);
      }

      solvePhase("KSP setup + RHS norms");
      // KSPHPDDM only takes its device GMRES path when B and X are device matrices
      PetscBool isHpddm = PETSC_FALSE;
      PetscObjectTypeCompare((PetscObject)ksp, KSPHPDDM, &isHpddm);
      const bool deviceSolve = isHpddm && _gpuBackendType != GPUBackendType::NONE;
      auto matSolve = [&]() {
        if(!deviceSolve) {
          KSPMatSolve(ksp, _B, SOL);
          return;
        }
        Mat Bd, SOLd;
        PetscCallAbort(MPI_COMM_WORLD, deviceDenseLike(_B, &Bd));
        PetscCallAbort(MPI_COMM_WORLD, deviceDenseLike(SOL, &SOLd));
        PetscCallAbort(MPI_COMM_WORLD, copyDense(_B, Bd));
        MatZeroEntries(SOLd);
        KSPMatSolve(ksp, Bd, SOLd);
        PetscCallAbort(MPI_COMM_WORLD, copyDense(SOLd, SOL));
        MatDestroy(&SOLd);
        MatDestroy(&Bd);
      };
      gmshfem::common::Timer solveTime;
      solveTime.tick();
      matSolve();
      solveTime.tock();
      KSPConvergedReason reason;
      KSPGetConvergedReason(ksp, &reason);
      if(reason == KSP_DIVERGED_BREAKDOWN) {
        gmshfem::msg::warning << "The iterative solver diverged. Trying with a scaled RHS" << gmshfem::msg::endl;
        MatScale(_B, 1024);
        solveTime.tick();
        matSolve();
        solveTime.tock();
        MatScale(_B, 1. / 1024);
        KSPGetConvergedReason(ksp, &reason);
        if (reason == KSP_DIVERGED_BREAKDOWN) {
          throw gmshfem::common::Exception("The iterative solver diverged twice.");
        }
      }

      // Same report as the single RHS path (see Solvers.cpp) : a "converged in N iterations"
      // message is meaningless if PETSc actually exited on a divergence.
      if(reason < 0) {
        gmshfem::msg::warning << "KSP did NOT converge: reason = " << KSPConvergedReasons[reason]
                              << " -- the reported iteration count/residual below reflects an "
                              << "aborted solve, not a converged one." << gmshfem::msg::endl;
      } else {
        gmshfem::msg::info << "KSP converged: reason = " << KSPConvergedReasons[reason] << gmshfem::msg::endl;
      }
      gmshfem::msg::info << "KSP solver converged in " << solveTime << " s" << gmshfem::msg::endl;

      PetscInt counter, restart = 0;
      KSPGetTotalIterations(ksp, &counter); // Stays at 0 with HPDDM
      if(counter == 0) {
        KSPGetIterationNumber(ksp, &counter);
      }
      if(counter == 0 && !_blockResidual.empty()) {
        counter = _blockResidual.size() - 1;
      }
      PetscBool isGmres;
      PetscObjectTypeCompare((PetscObject)ksp, KSPGMRES, &isGmres);
      if(isGmres) { // HPDDM has no restart to query
        KSPGMRESGetRestart(ksp, &restart);
      }
      const PetscInt realCounter = (restart > 0 ? counter + counter / restart : counter);
      _numberOfIterations = counter;
      if(_blockResidual.empty()) {
        // Don't crash if monitor never called for some reason
        gmshfem::msg::warning << "KSP solver converged in " << counter << " (but in reality " << realCounter
                              << " ) iterations, but the monitor never recorded a residual -- treat this solution as suspect."
                              << gmshfem::msg::endl;
      } else {
        gmshfem::msg::info << "KSP solver converged in " << counter << " (but in reality " << realCounter
                           << " ) iterations with absolute block residual = " << _blockResidual.back()
                           << ", relative block residual = " << _blockResidual.back() / _blockResidual.front() << gmshfem::msg::endl;
      }
      if(realCounter > 0) {
        gmshfem::msg::info << "Average iteration time : " << solveTime.time() / static_cast< double >(realCounter) << " s" << gmshfem::msg::endl;
      }
      KSPDestroy(&ksp);
      MatDestroy(&A);
     
      // Before the early return below, as in solve()
      if (_gpuBackendType != GPUBackendType::NONE)
        _gpuBackend->computeFlops();
     
      // ******************************************************
      // Final solution
      // ******************************************************
      gmshfem::common::Timer timeFinal;
      timeFinal.tick();
      if(skipFinalSolutionComputation) {
        MatDestroy(&SOL); // TMP

        time.tock();
        return time;
      }

      _physicalCommutator = true;
      _artificialCommutator = false;
      togglePhysicalAndArtificialSourceTerms();

      solvePhase("KSP + monitor teardown");
      _fromPetscToAlgebraicMultiRHS(SOL);
      solvePhase("final: _fromPetscToAlgebraicMultiRHS");
      if (sameMatrixWithArtificialAndPhysicalSources) {
        if (_gpuBackendType != GPUBackendType::NONE){
          _gpuBackend->solve();
          solvePhase("final: backend solve");
          if(_gpuBackend->usesSchur){
            // Same reason as in the single RHS path : the solve has overwritten superG,
            // which is the backend's interface RHS buffer, with its own output. Replay the
            // exchange so getFinalSolution rebuilds the interior from the converged values.
            // NOTE : only the scatter is replayed, not the whole _fromPetscToAlgebraicMultiRHS,
            // whose multiplication would write over outgoingGVolumeMat.
            if (algebraicHelpers.blockedGlobalInterfaceScatter == nullptr) {
              // Transposed mode : no blocked SF exists, send a device copy of SOL the same way as the iterations
              PetscInt nCols;
              MatGetSize(SOL, NULL, &nCols);
              Mat solDev = SOL;
              if (!isDeviceDense(SOL)) {
                PetscCallAbort(MPI_COMM_WORLD, deviceDenseLike(SOL, &solDev));
                PetscCallAbort(MPI_COMM_WORLD, copyDense(SOL, solDev));
              }
              const PetscScalar *petscArray;
              PetscMemType memType;
              PetscCallAbort(MPI_COMM_WORLD, MatDenseGetArrayReadAndMemType(solDev, &petscArray, &memType));
              PetscCallAbort(MPI_COMM_WORLD, sfBcastColumnsTransposed(algebraicHelpers.globalInterfaceScatter, algebraicHelpers.localGsize, nCols, petscArray, algebraicHelpers.superG));
              PetscCallAbort(MPI_COMM_WORLD, MatDenseRestoreArrayReadAndMemType(solDev, &petscArray));
              if (solDev != SOL) MatDestroy(&solDev);
            }
            else {
              PetscInt nCols;
              MatGetSize(SOL, NULL, &nCols);
              Vec gAsAVector;
              const PetscScalar *petscArray;
              MatDenseGetArrayRead(SOL, &petscArray);
              VecCreateMPIWithArray(PETSC_COMM_WORLD, 1, nCols * algebraicHelpers.localGsize, PETSC_DECIDE, petscArray, &gAsAVector);
              sfBcastVec(algebraicHelpers.blockedGlobalInterfaceScatter, gAsAVector, algebraicHelpers.superG);
              VecDestroy(&gAsAVector);
              MatDenseRestoreArrayRead(SOL, &petscArray);
            }
            solvePhase("final: replay interface scatter");
            _gpuBackend->getFinalSolution(algebraicHelpers.outgoingGVolumeMat);
          }
          else {
            _gpuBackend->getSolution(algebraicHelpers.outgoingGVolumeMat);
          }
          solvePhase("final: backend getFinalSolution / getSolution");
          // Should probably be reworked with GPUMRES (but it is fast enough for now imo)
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];
            Mat X;
            // Copy : outgoingGVolumeMat is owned (and destroyed) by algebraicHelpers
            MatDuplicate(algebraicHelpers.outgoingGVolumeMat.at(idom), MAT_COPY_VALUES, &X);
            Mat localPhysicalSols;
            try {
              localPhysicalSols = _volumePhysicalSols.at(idom);
            }
            catch(std::out_of_range &e) {
              gmshfem::msg::error << "Physical solution not found for subdomain " << idom << gmshfem::msg::endl;
              throw;
            }
            MatAYPX(X, 1.0, localPhysicalSols, DIFFERENT_NONZERO_PATTERN);
            if (_volumeSols[idom]) {
              MatDestroy(&_volumeSols[idom]);
            }
            _volumeSols[idom] = X;
          }
          solvePhase("final: volume solutions (MatDuplicate + MatAYPX)");
        } else {
          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            unsigned long idom = algebraicHelpers.myDoms[incre];

          Mat X;
          MatDuplicate(_volumePhysicalSols.at(idom), MAT_DO_NOT_COPY_VALUES, &X);
          KSPMatSolve(algebraicHelpers.subdomainSolvers.at(idom), algebraicHelpers.outgoingGVolumeMat.at(idom), X);
          MatScale(X, -1.);

          MatAYPX(X, 1.0, _volumePhysicalSols.at(idom), DIFFERENT_NONZERO_PATTERN);
          if (_volumeSols[idom]) {
            MatDestroy(&_volumeSols[idom]);
          }
          _volumeSols[idom] = X;
        }
      }
      }

      if(!sameMatrixWithArtificialAndPhysicalSources) {
        gmshfem::msg::warning << "The option sameMatrixWithArtificialAndPhysicalSources is not optimal for multi RHS." << gmshfem::msg::endl;
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
            _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
            gmshfem::common::Options::instance()->verbose = innerVerbosity;
            _volume[idom]->removeSystem();
            _volume[idom]->initSystem();
            _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
            gmshfem::common::Options::instance()->verbose = outerVerbosity;
          }

        // SolveVolumePDE:
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            gmshfem::common::Options::instance()->verbose = innerVerbosity;
            _activateBilinear(idom);
            _toggleAlgebraicSourceTerms(false);
            togglePhysicalAndArtificialSourceTerms();
            _volume[idom]->setRHSToZero();
            _volume[idom]->assemble();
            Mat RHS = algebraicHelpers.outgoingGVolumeMat.at(idom);
            for(unsigned c = 0; c < _volume[idom]->numRHS(); ++c) {
              Vec colVec;
              MatDenseGetColumnVecWrite(RHS, c, &colVec);
              Vec physicalSource = _volume[idom]->getRHSFactory(c).getPetsc();
              VecAYPX(colVec, 1.0, physicalSource);
              VecDestroy(&physicalSource);
              MatDenseRestoreColumnVecWrite(RHS, c, &colVec);
            }
            if(_volumeSols[idom]) {
              MatDestroy(&_volumeSols[idom]);
            }
            MatDuplicate(RHS, MAT_DO_NOT_COPY_VALUES, &_volumeSols[idom]);

            KSPMatSolve(algebraicHelpers.subdomainSolvers.at(idom), RHS, _volumeSols[idom]);
            MatScale(_volumeSols[idom], -1.);
            gmshfem::common::Options::instance()->verbose = outerVerbosity;
          }
        }

      MPI_Barrier(MPI_COMM_WORLD);
      s_printResources("DDM iterative solver end");
      s_printPeakRAM("end of run");

      time.tock();
      timeFinal.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Done solving all RHS (" + std::to_string(nRHS) + ") in " << time << "s. Time for final solution: " << timeFinal << "s." << gmshfem::msg::endl;
      }

      MatDestroy(&SOL);

      return time;
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::loadSolution(size_t idx)
    {
      if(!_isAlgebraic()) {
        throw gmshfem::common::Exception("This method is only available for algebraic formulations.");
      }

      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
        auto it = _volumeSols.find(idom);
        if(it == _volumeSols.end()) {
          throw gmshfem::common::Exception("loadSolution: no volume solution stored for subdomain " + std::to_string(idom) + ". Was the final solution computed in solveAllAlgebraically?");
        }
        PetscInt nCols;
        MatGetSize(it->second, nullptr, &nCols);
        if(static_cast<size_t>(nCols) <= idx) {
          throw gmshfem::common::Exception("loadSolution: requested column " + std::to_string(idx) + " but volume solution for subdomain " + std::to_string(idom) + " only has " + std::to_string(nCols) + " columns.");
        }
          Vec sol;
          MatDenseGetColumnVec(it->second, idx, &sol);
          _volume[idom]->loadPETScSolution(sol);
          MatDenseRestoreColumnVec(it->second, idx, &sol);
        }
      }

    template< class T_Scalar >
    gmshfem::algebra::MatrixCCS< T_Scalar > Formulation< T_Scalar >::computeMatrix()
    {
      gmshfem::common::Timer time;
      time.tick();

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      Mat A;
      Vec X, Y, Y_seq;
      VecScatter     ctx;

      // Create a distributed vector that acts as a RHS
      PetscInt locSize = algebraicHelpers.localGsize;
      VecCreateMPI(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &Y);
      VecDuplicate(Y, &X);
      
      // Create a sequential full vector and a scatter object to synchronize the global vector of outputs,
      // Needed to build the matrix
      PetscInt globSize;
      VecGetSize(Y, &globSize);
      VecCreateSeq(MPI_COMM_SELF, globSize, &Y_seq);
      VecScatterCreateToAll(Y, &ctx, &Y_seq);

      if (mpi::getMPIRank() == 0)
        gmshfem::msg::info << "Local size:" << locSize << " and global size:" << globSize << "." << gmshfem::msg::endl;


      // Setup the A matrix
      MatCreateShell(MPI_COMM_WORLD, locSize, locSize, globSize, globSize, this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductI_A< T_Scalar >);

      _physicalCommutator = false;
      _artificialCommutator = true;
      togglePhysicalAndArtificialSourceTerms();

  
      // Compute sub matrices then disable bilinear terms (to assemble only RHS)
      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) continue;
        _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
        _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
        gmshfem::common::Options::instance()->verbose = innerVerbosity;
        _volume[idom]->removeSystem();
        _volume[idom]->initSystem();
        _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
        _volume[idom]->assemble();
        _deactivateBilinear(idom);
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }


      std::vector< PetscInt > aiVector(globSize);
      for(size_t i = 0ULL; i < static_cast<size_t>(globSize); ++i) {
        aiVector[i] = i;
      }
      std::vector< PetscScalar > aVector(globSize);

      // ai/aj feed MatrixCCS, whose pattern arrays are GmshfemPetscInt (PetscInt width)
      // so that PETSc can alias them instead of copying into a narrower array
      std::vector< GmshfemPetscInt > aj(globSize + 1, 0);
      std::vector< GmshfemPetscInt > ai;
      ai.reserve(globSize);
      std::vector< T_Scalar > a;
      a.reserve(globSize);

      // Init RHS vector
      VecSet(X, 0.0);
      VecSetValue(X, 0, 1.0, INSERT_VALUES);
      VecAssemblyBegin(X);
      VecAssemblyEnd(X);

      for(size_t i = 0ULL; i < static_cast< size_t >(globSize); ++i) {

        VecSet(X, 0.0);
        VecSetValue(X, i, 1.0, INSERT_VALUES);
        VecAssemblyBegin(X);
        VecAssemblyEnd(X);

        if(mpi::getMPIRank() == 0) {
          gmshfem::msg::info << "Column number " << i << " over " << globSize << "." << gmshfem::msg::endl;
        }
        MatMult(A, X, Y);

        // Scatter to rank 0
        VecScatterBegin(ctx, Y, Y_seq, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(ctx, Y, Y_seq, INSERT_VALUES, SCATTER_FORWARD);

        VecGetValues(Y_seq, globSize, &aiVector[0], &aVector[0]);

        aj[i + 1] = aj[i];
        for(auto j = 0ULL; j < aVector.size(); ++j) {
          if(aVector[j] != 0) {
            aj[i + 1]++;
            ai.push_back(j);
            a.push_back(T_Scalar(aVector[j]));
          }
          
        }

        ai.reserve(aj.size() + globSize);
        a.reserve(a.size() + globSize);

        // Update RHS
        VecSetValue(X, i, 0.0, INSERT_VALUES);
        if(i + 1 < static_cast< PetscReal >(globSize))
          VecSetValue(X, i + 1, 1.0, INSERT_VALUES);
        VecAssemblyBegin(X);
        VecAssemblyEnd(X);
      }

      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) continue;
        _activateBilinear(idom);
      }

      VecScatterDestroy(&ctx);
      MatDestroy(&A);
      VecDestroy(&X);
      VecDestroy(&Y);
      VecDestroy(&Y_seq);


      gmshfem::algebra::MatrixCCS< T_Scalar > mat(std::move(ai), std::move(aj), std::move(a));

      time.tock();
      if(mpi::getMPIRank() == 0) {
        gmshfem::msg::info << "Computed the matrix in " << time.time() << "s." << gmshfem::msg::endl;
      }
      return mat;
    }

    template< class T_Scalar >
    gmshfem::algebra::MatrixCCS< T_Scalar > Formulation< T_Scalar >::computeMatrixBlock()
    {
      gmshfem::common::Timer time;
      time.tick();

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      Mat A;
      Vec Y, Y_seq;
      VecScatter     ctx;

      // Create a distributed vector that acts as a RHS
      PetscInt locSize = algebraicHelpers.localGsize;
      VecCreateMPI(MPI_COMM_WORLD, locSize, PETSC_DETERMINE, &Y);
      VecSetUp(Y);
      
      // Create a sequential full vector and a scatter object to synchronize the global vector of outputs,
      // Needed to build the matrix
      PetscInt globSize;
      VecGetSize(Y, &globSize);

      // Create the identity matrix
      Mat ID;
      {
        MatCreate(PETSC_COMM_WORLD, &ID);
        MatSetSizes(ID, locSize, PETSC_DECIDE, globSize, globSize);
        MatSetType(ID, MATMPIDENSE);
        MatSetUp(ID);
        MatZeroEntries(ID);

        PetscInt start, end;
        MatGetOwnershipRange(ID, &start, &end);

        for(PetscInt i = start; i < end; ++i) {
          PetscScalar val = 1.0;
          MatSetValues(ID, 1, &i, 1, &i, &val, INSERT_VALUES);
        }

        MatAssemblyBegin(ID, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(ID, MAT_FINAL_ASSEMBLY);
      }

      VecCreateSeq(MPI_COMM_SELF, globSize, &Y_seq);
      VecScatterCreateToAll(Y, &ctx, &Y_seq);

      if (mpi::getMPIRank() == 0)
        gmshfem::msg::info << "Local size:" << locSize << " and global size:" << globSize << "." << gmshfem::msg::endl;


      // Setup the A matrix
      MatCreateShell(MPI_COMM_WORLD, locSize, locSize, globSize, globSize, this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProductI_A< T_Scalar >);

      _physicalCommutator = false;
      _artificialCommutator = true;
      togglePhysicalAndArtificialSourceTerms();

  
      // Compute sub matrices then disable bilinear terms (to assemble only RHS)
      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) continue;
        _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
        _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
        gmshfem::common::Options::instance()->verbose = innerVerbosity;
        _volume[idom]->removeSystem();
        _volume[idom]->initSystem();
        _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
        _volume[idom]->assemble();
        _deactivateBilinear(idom);
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }


      Mat Yblock;
      MatDuplicate(ID, MAT_DO_NOT_COPY_VALUES, &Yblock);
      MatMatProductI_A< T_Scalar >(A, ID, Yblock);

      std::vector< PetscInt > aiVector(globSize);
      std::vector< PetscScalar > aVector(globSize);

      // ai/aj feed MatrixCCS, whose pattern arrays are GmshfemPetscInt (PetscInt width)
      // so that PETSc can alias them instead of copying into a narrower array
      std::vector< GmshfemPetscInt > aj(globSize + 1, 0);
      std::vector< GmshfemPetscInt > ai;
      ai.reserve(globSize);
      std::vector< T_Scalar > a;
      a.reserve(globSize);

      for(auto i = 0ULL; i < static_cast<size_t>(globSize); ++i) {
        aiVector[i] = i;
      }

      for(auto i = 0ULL; i < static_cast<size_t>(globSize); ++i) {
        if(mpi::getMPIRank() == 0) {

          gmshfem::msg::info << "Column number " << i << " over " << globSize << "." << gmshfem::msg::endl;
        }

        // Scatter to rank 0
        MatGetColumnVector(Yblock, Y, i);
        VecScatterBegin(ctx, Y, Y_seq, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(ctx, Y, Y_seq, INSERT_VALUES, SCATTER_FORWARD);
        VecGetValues(Y_seq, globSize, &aiVector[0], &aVector[0]);

       
        aj[i + 1] = aj[i];
        for(auto j = 0ULL; j < aVector.size(); ++j) {
          if(aVector[j] != 0) {
            aj[i + 1]++;
            ai.push_back(j);
            a.push_back(T_Scalar(aVector[j]));
          }
        }

        ai.reserve(aj.size() + globSize);
        a.reserve(a.size() + globSize);

      }
      

      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) continue;
        _activateBilinear(idom);
      }

      VecScatterDestroy(&ctx);
      MatDestroy(&Yblock);
      MatDestroy(&ID);
      MatDestroy(&A);
      VecDestroy(&Y);
      VecDestroy(&Y_seq);
      gmshfem::algebra::MatrixCCS< T_Scalar > mat(std::move(ai), std::move(aj), std::move(a));

      time.tock();
      if(mpi::getMPIRank() == 0) {
        gmshfem::msg::info << "Computed the matrix in " << time.time() << "s." << gmshfem::msg::endl;
      }
      return mat;

    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::setSolutionIntoInterfaceFields(const std::vector< T_Scalar > &solution)
    {
      _fillG(solution.data());
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::createBatchedInterfaceMatrix(size_t numRHS, Mat *out)
    {
      PetscFunctionBeginUser;
      PetscInt locSize = algebraicHelpers.localGsize;

      if (locSize <= 0)
        PetscFunctionReturn(PETSC_ERR_ARG_SIZ);

      PetscCall(MatCreateDense(PETSC_COMM_WORLD, locSize, PETSC_DECIDE, PETSC_DECIDE, numRHS, nullptr, out));
      MatZeroEntries(*out);

      PetscFunctionReturn(PETSC_SUCCESS);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::solveAllVolumeAndExtractRhsAPI(const FormulationMultiFieldPetsc< T_Scalar > &customRHS, Mat outputInterfaceRHS)
    {
      PetscFunctionBeginUser;

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      gmshfem::common::Timer time, timeFact;
      time.tick();

      std::map<unsigned, Mat> toDeleteAtEnd;


      unsigned numRhs = customRHS.numRHS();
      Mat B = outputInterfaceRHS;

      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) {
          continue;
        }
        gmshfem::msg::info << " - Solving " << _volume[idom]->name() << gmshfem::msg::endl;
        if(gmshddm::common::Options::instance()->memory) {
          gmshfem::msg::info << " - Subdomain " << idom << ": estimated factorization memory : " << _volume[idom]->getEstimatedFactorizationMemoryUsage() << gmshfem::msg::endl;
        }
        gmshfem::common::Options::instance()->verbose = innerVerbosity;

        Mat x, b;
        b = customRHS.getData(idom);
        PetscCall(MatDuplicate(b, MAT_DO_NOT_COPY_VALUES, &x));
        timeFact.tick();
        KSP localSolver = nullptr;
        try {
          localSolver = algebraicHelpers.subdomainSolvers.at(idom);
        }
        catch(std::out_of_range &e) {
          gmshfem::msg::error << "Subdomain solver not found for subdomain " << idom << gmshfem::msg::endl;
          throw;
        }
        PetscCall(KSPMatSolve(localSolver, b, x));
        timeFact.tock();
        PetscCall(MatScale(x, -1.0));
        toDeleteAtEnd[idom] = x;

        gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }

      // Extract interface DOFs from volume solutions into B
      if constexpr(k_useStridedVolToIface) {
        std::unordered_map< unsigned int, Mat > volSols(toDeleteAtEnd.begin(), toDeleteAtEnd.end());
        PetscCall(_stridedVolToIfaceExtract(numRhs, volSols, B));
      }
      else {
        for(unsigned col = 0; col < numRhs; ++col) {
          Vec in, out;
          PetscCall(MatDenseGetColumnVecWrite(B, col, &out));
          for(unsigned idom = 0; idom < size(); ++idom) {
            if(!mpi::isItMySubdomain(idom)) continue;
            PetscCall(MatDenseGetColumnVecRead(toDeleteAtEnd[idom], col, &in));
            PetscCall(VecScatterBegin(algebraicHelpers.fromVolumeToInterfaceScatters.at(idom), in, out, INSERT_VALUES, SCATTER_FORWARD));
            PetscCall(VecScatterEnd(algebraicHelpers.fromVolumeToInterfaceScatters.at(idom), in, out, INSERT_VALUES, SCATTER_FORWARD));
            PetscCall(MatDenseRestoreColumnVecRead(toDeleteAtEnd[idom], col, &in));
          }
          MatDenseRestoreColumnVecWrite(B, col, &out);
        }
      }

      for (auto [idom, mat] : toDeleteAtEnd) {
        PetscCall(MatDestroy(&mat));
      }

      time.tock();


      PetscFunctionReturn(PETSC_SUCCESS);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::computeBatchFinalSolutionAPI(const FormulationMultiFieldPetsc< T_Scalar > &customRHS, FormulationMultiFieldPetsc< T_Scalar > &outputVolumeSol, Mat gSolved)
    {
      PetscFunctionBeginUser;

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      _physicalCommutator = false; // Use the CUSTOM source
      _artificialCommutator = !_isAlgebraic();
      togglePhysicalAndArtificialSourceTerms();

      if (!_isAlgebraic()) {
        throw gmshfem::common::Exception("This method is only available for algebraic formulations.");
      }
      if (_isAlgebraic()) {
        PetscCall(_fromPetscToAlgebraicMultiRHS(gSolved));
        // Store RHS in formulation->algebraicHelpers.outgoingGVolumeMat.at(idom);
      }
      
      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(mpi::isItMySubdomain(idom)) {
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          /*if(!sameMatrixWithArtificialAndPhysicalSources) {
            throw gmshfem::common::Exception("The option sameMatrixWithArtificialAndPhysicalSources must be true for batch final solution computation. I forgot how it works");
          }*/

          Mat fullB;
          PetscCall(MatDuplicate(customRHS.getData(idom), MAT_COPY_VALUES, &fullB));
          //PetscCall(MatScale(fullB, -1.0));
          PetscCall(MatAXPY(fullB, 1.0, algebraicHelpers.outgoingGVolumeMat.at(idom), SAME_NONZERO_PATTERN));
          Mat X = outputVolumeSol.getData(idom);
          PetscCall(KSPMatSolve(algebraicHelpers.subdomainSolvers.at(idom), fullB, X));
          PetscCall(MatDestroy(&fullB));
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
        }
      }


      PetscFunctionReturn(PETSC_SUCCESS);
    }


    template< class T_Scalar >
    void Formulation< T_Scalar >::forceUpdateMatricesInSubdomainSolvers(double* assemblyTime, double* kspSetupTime)
    {
      _physicalCommutator = true;
      _artificialCommutator = false;
      togglePhysicalAndArtificialSourceTerms();
      this->_toggleAlgebraicSourceTerms(false);

      // Clear volume
      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(mpi::isItMySubdomain(idom)) {
          // Clear formulation
          _volume[idom]->setSystemToZero();
        }
      }

      // Assemble locally on each processor
      s_printResources("DDM pre-processing before volume assembly");
      gmshfem::common::Timer timeAssembly;
      timeAssembly.tick();
      MPI_Barrier(MPI_COMM_WORLD);
      _assembleAllVolume();
      MPI_Barrier(MPI_COMM_WORLD);
      timeAssembly.tock();
      if (assemblyTime)
        *assemblyTime = timeAssembly.time();

      gmshfem::common::Timer timeSubsetup;
      timeSubsetup.tick();
      _clearSubdomainKSP();
      _setupSubdomainKSP();
      timeSubsetup.tock();
      if (kspSetupTime)
        *kspSetupTime = timeSubsetup.time();
    }

    // Only used by the multi RHS path : the single RHS one reports through the solver object
    template< class T_Scalar >
    void Formulation< T_Scalar >::_runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm)
    {
      _blockResidual.push_back(rnorm);
      if(mpi::getMPIRank() == 0 && iteration % 100 == 0) {
        // HPDDM only gives one norm for the whole block, not one per RHS
        gmshfem::msg::info << " - Iteration " << iteration << ": absolute block residual = " << rnorm
                           << ", relative block residual = " << rnorm / _blockResidual.front() << gmshfem::msg::endl;
      }
      gmshddm::common::s_printResources("DDM Iteration");
    }

    template< class T_Scalar >
    unsigned int Formulation< T_Scalar >::numberOfIterations() const
    {
      return _numberOfIterations;
    }

    template< class T_Scalar >
    int MatVectProductA(Mat A, Vec X, Vec Y)
    {
        return MatVectProductImpl<T_Scalar>(A, X, Y, false);
    }

    template< class T_Scalar >
    int MatVectProductI_A(Mat A, Vec X, Vec Y)
    {
        return MatVectProductImpl<T_Scalar>(A, X, Y, true);
    }

     template< class T_Scalar >
    int MatVectProductAAlgebraic(Mat A, Vec X, Vec Y)
    {
        return MatVectProductImplAlgebraic<T_Scalar>(A, X, Y, false);
    }

    template< class T_Scalar >
    int MatVectProductI_AAlgebraic(Mat A, Vec X, Vec Y)
    {
        return MatVectProductImplAlgebraic<T_Scalar>(A, X, Y, true);
    }

    template< class T_Scalar >
    int MatMatProductI_A(Mat A, Mat X, Mat Y)
    {
      return MatMatProductImpl<T_Scalar>(A, X, Y, true);
    }

    template< class T_Scalar >
    int MatMatProductA(Mat A, Mat X, Mat Y)
    {
      return MatMatProductImpl<T_Scalar>(A, X, Y, false);
    }

    template< class T_Scalar >
    int ScatterMatVecProduct(Mat S, Vec x, Vec y)
    {
      PetscFunctionBegin;
      Formulation< T_Scalar > *formulation = nullptr;
      PetscCall(MatShellGetContext(S, (void **)&formulation));
      PetscCall(formulation->_scatterSingleRHS(x, y));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    int ScatterMatMatProduct(Mat S, Mat X, Mat Y)
    {
      PetscFunctionBegin;
      Formulation< T_Scalar > *formulation = nullptr;
      PetscCall(MatShellGetContext(S, (void **)&formulation));
      PetscCall(formulation->_scatterMultiRHS(X, Y));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    void Formulation<T_Scalar>::_fromPetscToInterfaceFields(Vec G)
    {
      const PetscScalar *petscArray;
      PetscInt petscArraySize;
      VecGetArrayRead(G, &petscArray);
      VecGetLocalSize(G, &petscArraySize);
      const T_Scalar *array = PetscInterface< T_Scalar, PetscScalar, PetscInt >::arrayInterface(petscArray, petscArraySize);
      _fillG(array);
      PetscInterface< T_Scalar, PetscScalar, PetscInt >::freeArray(array);
      VecRestoreArrayRead(G, &petscArray);
    }

    template< class T_Scalar >
    field::InterfaceFieldInterface< T_Scalar > *
    Formulation< T_Scalar >::_reverseField(field::InterfaceFieldInterface< T_Scalar > *fwd) const
    {
      auto it = _interfaceFields.find(fwd);
      if(it == _interfaceFields.end()) {
        throw gmshfem::common::Exception(
          "DDM: missing reverse field mapping for field '" + fwd->name() + "'");
      }
      if(it->second == nullptr) {
        throw gmshfem::common::Exception(
          "DDM: null reverse field mapping for field '" + fwd->name() + "'");
      }
      return it->second;
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_buildEdgeAndFaceTagsMap()
    {
      auto MPI_Rank = mpi::getMPIRank();
      const DdmInterfaceIndex tagIndex = ddmInterfaceIndex(_topology, this->size());
      std::vector< MPI_Request > requests;
      std::vector< MPI_Status > status;
      std::vector< std::vector< std::vector< std::vector< unsigned long long > > > > edgeTags, edgeTagsNeighbor, faceTags, faceTagsNeighbor;

      // Build deterministic field ordering (sorted by name, consistent across MPI ranks)
      std::vector<field::InterfaceFieldInterface<T_Scalar>*> sortedFields;
      for(auto &[ptr, _] : _interfaceFields) sortedFields.push_back(ptr);
      std::sort(sortedFields.begin(), sortedFields.end(),
                [](const auto *a, const auto *b) { return a->name() < b->name(); });

      {
        // This is only useful for Dofs associated to edges, in case a global
        // numbering of edges is not available. We might want to detect when
        // this communication step is actually necessary.

        unsigned int currentSubdomain = 0;
        unsigned int currentInterface = 0;
        unsigned int currentField = 0;
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            edgeTags.push_back(std::vector< std::vector< std::vector< unsigned long long > > >());
            edgeTagsNeighbor.push_back(std::vector< std::vector< std::vector< unsigned long long > > >());
            faceTags.push_back(std::vector< std::vector< std::vector< unsigned long long > > >());
            faceTagsNeighbor.push_back(std::vector< std::vector< std::vector< unsigned long long > > >());

            for(unsigned j : _topology[idom]) {
              if(mpi::isItMySubdomain(j)) continue;
              edgeTags[currentSubdomain].push_back(std::vector< std::vector< unsigned long long > >());
              edgeTagsNeighbor[currentSubdomain].push_back(std::vector< std::vector< unsigned long long > >());
              faceTags[currentSubdomain].push_back(std::vector< std::vector< unsigned long long > >());
              faceTagsNeighbor[currentSubdomain].push_back(std::vector< std::vector< unsigned long long > >());
              for(auto *fieldPtr : sortedFields) {
                if(!fieldPtr->isDefined(idom, j)) continue;
                edgeTags[currentSubdomain][currentInterface].push_back(std::vector< unsigned long long >());
                edgeTagsNeighbor[currentSubdomain][currentInterface].push_back(std::vector< unsigned long long >());
                faceTags[currentSubdomain][currentInterface].push_back(std::vector< unsigned long long >());
                faceTagsNeighbor[currentSubdomain][currentInterface].push_back(std::vector< unsigned long long >());

                // build the interface map
                const gmshfem::domain::Domain domain = (*fieldPtr)(idom, j).domain();
                for(auto itEntity = domain.cbegin(); itEntity != domain.cend(); ++itEntity) {
                  // edge case
                  if((*fieldPtr)(idom, j).getFunctionSpace()->getNumberOfKeysByEdge()) {
                    std::vector< int > elementTypes, orientations;
                    std::vector< std::size_t > edgeNodes, localEdgeTags;
                    gmsh::model::mesh::getElementTypes(elementTypes, itEntity->first, itEntity->second);
                    for(auto iElementType = 0ULL; iElementType < elementTypes.size(); ++iElementType) {
                      gmsh::model::mesh::getElementEdgeNodes(elementTypes[iElementType], edgeNodes, itEntity->second, true);
                      gmsh::model::mesh::getEdges(edgeNodes, localEdgeTags, orientations);
                      edgeTags[currentSubdomain][currentInterface][currentField].reserve(edgeTags[currentSubdomain][currentInterface][currentField].size() + localEdgeTags.size());
                      for(auto i = 0ULL; i < localEdgeTags.size(); ++i) {
                        edgeTags[currentSubdomain][currentInterface][currentField].push_back(localEdgeTags[i]);
                      }
                    }
                  }
                  // face (triangle) case
                  if((*fieldPtr)(idom, j).getFunctionSpace()->getNumberOfKeysByTriangularFace()) {
                    std::vector< int > elementTypes, orientations;
                    std::vector< std::size_t > faceNodes, localFaceTags;
                    gmsh::model::mesh::getElementTypes(elementTypes, itEntity->first, itEntity->second);
                    for(auto iElementType = 0ULL; iElementType < elementTypes.size(); ++iElementType) {
#if GMSH_API_VERSION_MAJOR >= 5
                      // Gmsh >= 5 (polytopal faces): fixed-size face queries moved to the *ByType variants
                      gmsh::model::mesh::getElementFaceNodesByType(elementTypes[iElementType], 3, faceNodes, itEntity->second, true);
                      gmsh::model::mesh::getFacesByType(3, faceNodes, localFaceTags, orientations);
#else
                      gmsh::model::mesh::getElementFaceNodes(elementTypes[iElementType], 3, faceNodes, itEntity->second, true);
                      gmsh::model::mesh::getFaces(3, faceNodes, localFaceTags, orientations);
#endif
                      faceTags[currentSubdomain][currentInterface][currentField].reserve(faceTags[currentSubdomain][currentInterface][currentField].size() + localFaceTags.size());
                      for(auto i = 0ULL; i < localFaceTags.size(); ++i) {
                        faceTags[currentSubdomain][currentInterface][currentField].push_back(localFaceTags[i]);
                      }
                    }
                  }
                  // face (quadrangle) case
                  if((*fieldPtr)(idom, j).getFunctionSpace()->getNumberOfKeysByQuadrangularFace()) {
                    std::vector< int > elementTypes, orientations;
                    std::vector< std::size_t > faceNodes, localFaceTags;
                    gmsh::model::mesh::getElementTypes(elementTypes, itEntity->first, itEntity->second);
                    for(auto iElementType = 0ULL; iElementType < elementTypes.size(); ++iElementType) {
#if GMSH_API_VERSION_MAJOR >= 5
                      gmsh::model::mesh::getElementFaceNodesByType(elementTypes[iElementType], 4, faceNodes, itEntity->second, true);
                      gmsh::model::mesh::getFacesByType(4, faceNodes, localFaceTags, orientations);
#else
                      gmsh::model::mesh::getElementFaceNodes(elementTypes[iElementType], 4, faceNodes, itEntity->second, true);
                      gmsh::model::mesh::getFaces(4, faceNodes, localFaceTags, orientations);
#endif
                      faceTags[currentSubdomain][currentInterface][currentField].reserve(faceTags[currentSubdomain][currentInterface][currentField].size() + localFaceTags.size());
                      for(auto i = 0ULL; i < localFaceTags.size(); ++i) {
                        faceTags[currentSubdomain][currentInterface][currentField].push_back(localFaceTags[i]);
                      }
                    }
                  }
                }
                edgeTagsNeighbor[currentSubdomain][currentInterface][currentField].resize(edgeTags[currentSubdomain][currentInterface][currentField].size());
                faceTagsNeighbor[currentSubdomain][currentInterface][currentField].resize(faceTags[currentSubdomain][currentInterface][currentField].size());

                currentField += 1;
              }
              currentField = 0;
              currentInterface += 1;
            }

            currentInterface = 0;
            currentSubdomain += 1;
        }
      }

      // Edge tags
      for(auto recv : {true, false}) {
        unsigned int currentSubdomain = 0;
        unsigned int currentInterface = 0;
        unsigned int currentField = 0;
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            for(unsigned j : _topology[idom]) {
              if(mpi::isItMySubdomain(j)) continue;
              for(unsigned fieldIdx = 0; fieldIdx < sortedFields.size(); ++fieldIdx) {
                auto *fieldPtr = sortedFields[fieldIdx];
                if(!fieldPtr->isDefined(idom, j)) continue;

                auto size = edgeTags[currentSubdomain][currentInterface][currentField].size();
                if(size) {
                  // MPI tags encode (idom, j, fieldIdx) to avoid collisions when a rank owns multiple subdomains
                  int sendTag = ddmInterfaceTag(tagIndex, idom, j, this->size(), sortedFields.size(), fieldIdx);
                  int recvTag = ddmInterfaceTag(tagIndex, j, idom, this->size(), sortedFields.size(), fieldIdx);
                  if(recv) {
                    gmshfem::msg::debug << "MPI_Irecv edges rank=" << MPI_Rank << " source=" << mpi::rankOfSubdomain(j) << " tag=" << recvTag << " size=" << size << gmshfem::msg::endl;
                    MPI_Request req;
                    MPI_Irecv(&edgeTagsNeighbor[currentSubdomain][currentInterface][currentField][0], size, MPI_UNSIGNED_LONG_LONG, mpi::rankOfSubdomain(j), recvTag, MPI_COMM_WORLD, &req);
                    requests.push_back(req);
                  }
                  else {
                    gmshfem::msg::debug << "MPI_Send edges rank=" << MPI_Rank << " dest=" << mpi::rankOfSubdomain(j) << " tag=" << sendTag << " size=" << size << gmshfem::msg::endl;
                    MPI_Send(&edgeTags[currentSubdomain][currentInterface][currentField][0], size, MPI_UNSIGNED_LONG_LONG, mpi::rankOfSubdomain(j), sendTag, MPI_COMM_WORLD);
                  }
                }

                currentField += 1;
              }
              currentField = 0;
              currentInterface += 1;
            }
            currentInterface = 0;
            currentSubdomain += 1;
        }
      }
      // wait until we receive the data
      gmshfem::msg::debug << "MPI_Wait edges starting on rank=" << MPI_Rank << gmshfem::msg::endl;
      status.resize(requests.size());
      if(!requests.empty()) {
        MPI_Waitall(requests.size(), requests.data(), status.data());
      }
      for(auto s : status)
        if(s.MPI_ERROR != MPI_SUCCESS)
          gmshfem::msg::warning << "MPI_WaitAll edges status " << s.MPI_ERROR << gmshfem::msg::endl;
      requests.clear();
      status.clear();
      gmshfem::msg::debug << "MPI_Wait edges done on rank=" << MPI_Rank << gmshfem::msg::endl;
      MPI_Barrier(MPI_COMM_WORLD);

      // Face tags
      for(auto recv : {true, false}) {
        unsigned int currentSubdomain = 0;
        unsigned int currentInterface = 0;
        unsigned int currentField = 0;
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = algebraicHelpers.myDoms[incre];
            for(unsigned j : _topology[idom]) {
              if(mpi::isItMySubdomain(j)) continue;
              for(unsigned fieldIdx = 0; fieldIdx < sortedFields.size(); ++fieldIdx) {
                auto *fieldPtr = sortedFields[fieldIdx];
                if(!fieldPtr->isDefined(idom, j)) continue;

                auto size = faceTags[currentSubdomain][currentInterface][currentField].size();
                if(size) {
                  // MPI tags encode (idom, j, fieldIdx) to avoid collisions when a rank owns multiple subdomains
                  int sendTag = ddmInterfaceTag(tagIndex, idom, j, this->size(), sortedFields.size(), fieldIdx);
                  int recvTag = ddmInterfaceTag(tagIndex, j, idom, this->size(), sortedFields.size(), fieldIdx);
                  if(recv) {
                    gmshfem::msg::debug << "MPI_Irecv faces rank=" << MPI_Rank << " source=" << mpi::rankOfSubdomain(j) << " tag=" << recvTag << " size=" << size << gmshfem::msg::endl;
                    MPI_Request req;
                    MPI_Irecv(&faceTagsNeighbor[currentSubdomain][currentInterface][currentField][0], size, MPI_UNSIGNED_LONG_LONG, mpi::rankOfSubdomain(j), recvTag, MPI_COMM_WORLD, &req);
                    requests.push_back(req);
                  }
                  else {
                    gmshfem::msg::debug << "MPI_Send faces rank=" << MPI_Rank << " dest=" << mpi::rankOfSubdomain(j) << " tag=" << sendTag << " size=" << size << gmshfem::msg::endl;
                    MPI_Send(&faceTags[currentSubdomain][currentInterface][currentField][0], size, MPI_UNSIGNED_LONG_LONG, mpi::rankOfSubdomain(j), sendTag, MPI_COMM_WORLD);
                  }
                }

                currentField += 1;
              }
              currentField = 0;
              currentInterface += 1;
            }
            currentInterface = 0;
            currentSubdomain += 1;
        }
      }
      // wait until we receive the data
      gmshfem::msg::debug << "MPI_Wait faces starting on rank=" << MPI_Rank << gmshfem::msg::endl;
      status.resize(requests.size());
      if(!requests.empty()) {
        MPI_Waitall(requests.size(), requests.data(), status.data());
      }
      for(auto s : status)
        if(s.MPI_ERROR != MPI_SUCCESS)
          gmshfem::msg::warning << "MPI_WaitAll faces status " << s.MPI_ERROR << gmshfem::msg::endl;
      requests.clear();
      status.clear();
      gmshfem::msg::debug << "MPI_Wait faces done on rank=" << MPI_Rank << gmshfem::msg::endl;
      MPI_Barrier(MPI_COMM_WORLD);


      // Build the dicts
      {
        unsigned int currentSubdomain = 0;
        unsigned int currentInterface = 0;
        unsigned int currentField = 0;
        for(auto idom = 0ULL; idom < size(); ++idom) {
          if(mpi::isItMySubdomain(idom)) {
            for(unsigned j : _topology[idom]) {
              if(mpi::isItMySubdomain(j)) continue;
              for(auto *fieldPtr : sortedFields) {
                if(!fieldPtr->isDefined(idom, j)) continue;
                auto &edgeDict = this->EdgeAndFaceTagsMap.edgeMap[std::make_tuple(idom, j, fieldPtr)];
                auto &faceDict = this->EdgeAndFaceTagsMap.faceMap[std::make_tuple(idom, j, fieldPtr)];

                const unsigned long long numberOfEdges = edgeTags[currentSubdomain][currentInterface][currentField].size();
                const unsigned long long numberOfFaces = faceTags[currentSubdomain][currentInterface][currentField].size();

                for(auto i = 0U; i < numberOfEdges; ++i) {
                  edgeDict.insert(std::make_pair(edgeTags[currentSubdomain][currentInterface][currentField][i], edgeTagsNeighbor[currentSubdomain][currentInterface][currentField][i]));
                }
                for(auto i = 0U; i < numberOfFaces; ++i) {
                  faceDict.insert(std::make_pair(faceTags[currentSubdomain][currentInterface][currentField][i], faceTagsNeighbor[currentSubdomain][currentInterface][currentField][i]));
                }

                currentField += 1;
              }
              currentField = 0;
              currentInterface += 1;
            }
            currentInterface = 0;
            currentSubdomain += 1;
          }
        }
      }
      // Generate the interface mapping
      /*{
        unsigned int currentSubdomain = 0;
        unsigned int currentInterface = 0;
        unsigned int currentField = 0;
        for(auto idom = 0ULL; idom < size(); ++idom) {
          if(mpi::isItMySubdomain(idom)) {
            for(unsigned j : _topology[idom]) {
              if(mpi::isItMySubdomain(j)) continue;
              for(auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
                if(!(*itField->first).isDefined(idom, j)) continue;
                const unsigned int tagIJ = (*itField->first)(idom, j).tag();
                const unsigned int tagJI = (*itField->second)(j, idom).tag();

                // build maps
                std::unordered_map< unsigned long long, unsigned long long > edgeToEdge;
                std::unordered_map< unsigned long long, unsigned long long > faceToFace;

                if(!assumeMatchingTags) {
                  const unsigned long long numberOfEdges = edgeTags[currentSubdomain][currentInterface][currentField].size();
                  const unsigned long long numberOfFaces = faceTags[currentSubdomain][currentInterface][currentField].size();

                  for(auto i = 0U; i < numberOfEdges; ++i) {
                    edgeToEdge.insert(std::make_pair(edgeTags[currentSubdomain][currentInterface][currentField][i], edgeTagsNeighbor[currentSubdomain][currentInterface][currentField][i]));
                  }
                  for(auto i = 0U; i < numberOfFaces; ++i) {
                    faceToFace.insert(std::make_pair(faceTags[currentSubdomain][currentInterface][currentField][i], faceTagsNeighbor[currentSubdomain][currentInterface][currentField][i]));
                  }
                }
                std::vector< gmshfem::dofs::RawDof > myDofs;
                (*itField->second)(j, idom).getUnknownDofVector(myDofs);

                _interfaceMapping.insert(std::make_pair(tagIJ, std::vector< unsigned long long >(myDofs.size())));

                const unsigned int numberOfNodeKey = (*itField->first)(idom, j).getFunctionSpace()->getNumberOfKeysByNode();
                const unsigned int numberOfEdgeKey = (*itField->first)(idom, j).getFunctionSpace()->getNumberOfKeysByEdge();
                const unsigned int numberOfFaceKey = (*itField->first)(idom, j).getFunctionSpace()->getNumberOfKeysByTriangularFace() + (*itField->first)(idom, j).getFunctionSpace()->getNumberOfKeysByQuadrangularFace();
#pragma omp parallel for
                for(auto i = 0ULL; i < myDofs.size(); ++i) {
                  if(myDofs[i].numType < GMSHFEM_DOF_FIELD_OFFSET * tagJI) {
                    gmshfem::msg::error << "An unknown key is found (numType = " << myDofs[i].numType << "). Something is very wrong with the offset removal. GMSHFEM_DOF_FIELD_OFFSET is " << GMSHFEM_DOF_FIELD_OFFSET << "." << gmshfem::msg::endl;
                  }
                  unsigned int firstKey = myDofs[i].numType - GMSHFEM_DOF_FIELD_OFFSET * tagJI;
                  if((*itField->first)(idom, j).multiplicity() > 1) { // To deal with compound fields
                    unsigned int multiplicity = 1;
                    while(firstKey >= GMSHFEM_DOF_FIELD_OFFSET || multiplicity < (*itField->first)(idom, j).multiplicity()) {
                      firstKey -= GMSHFEM_DOF_FIELD_OFFSET;
                      ++multiplicity;
                    }
                  }
                  if(numberOfNodeKey == 0) { // 1-Form as the firstKey for edges always starts with value '1', even if there is no node keys.
                    firstKey--;
                  }

                  if(firstKey < numberOfNodeKey) { // if the dof is assocated to a node
                    // nothing to do (note that we might want to handle meshes with different node tags on both sides)
                  }
                  else if(firstKey >= numberOfNodeKey && firstKey < numberOfNodeKey + numberOfEdgeKey) { // if the dof is assocated to a edge
                    //myDofs[i].entity = edgeToEdge[myDofs[i].entity];
                  }
                  else if(firstKey >= numberOfNodeKey + numberOfEdgeKey && firstKey < numberOfNodeKey + numberOfEdgeKey + numberOfFaceKey) { // if the dof is assocated to a face
                    //myDofs[i].entity = faceToFace[myDofs[i].entity];
                  }
                  else {
                    gmshfem::msg::error << "An unknown key is found (firstKey = " << firstKey << ")" << gmshfem::msg::endl;
                  }

                  auto itFind = std::find_if(dofKeys[currentSubdomain][currentInterface][currentField]->begin(), dofKeys[currentSubdomain][currentInterface][currentField]->end(), [&](const gmshfem::dofs::RawDofKey &other) { return myDofs[i].numType == other.numType && myDofs[i].entity == other.entity; });
                  // TODO: Investigate this failure with reduced BREP in Gmsh.
                  if(itFind == dofKeys[currentSubdomain][currentInterface][currentField]->end()) {
                    //gmshfem::msg::error << "Unable to find the corresponding interface" << gmshfem::msg::endl;
                  }
                  _interfaceMapping[tagIJ][i] = std::distance(dofKeys[currentSubdomain][currentInterface][currentField]->begin(), itFind);
                }
                delete dofKeys[currentSubdomain][currentInterface][currentField];

                currentField += 1;
              }
              currentField = 0;
              currentInterface += 1;
            }
            currentInterface = 0;
            currentSubdomain += 1;
          }
        }
      }*/
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::fromPetscToFullSolution(Vec g, bool sameMatrixWithArtificialAndPhysicalSources)
    {
      PetscFunctionBeginUser;
      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      _physicalCommutator = true;
      _artificialCommutator = !_isAlgebraic();
      togglePhysicalAndArtificialSourceTerms();

      if (!_isAlgebraic()) {
        throw gmshfem::common::Exception("This method is only available for algebraic formulations.");
      }
      PetscCallVoid(_fromPetscToAlgebraicRHS(g));
      
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          if(!sameMatrixWithArtificialAndPhysicalSources) {
            _volume[idom]->setSystemToZero(); 
            _activateBilinear(idom);
            _toggleAlgebraicSourceTerms(false);
            togglePhysicalAndArtificialSourceTerms();
          }
          _volume[idom]->setRHSToZero();
          _volume[idom]->assemble();
          Vec rhs = _volume[idom]->getRHSFactory(0).getPetsc();
          VecAYPX(rhs, 1.0, algebraicHelpers.outgoingGVolume.at(idom));
          VecDestroy(&rhs);
          _volume[idom]->solve(true);
          if(sameMatrixWithArtificialAndPhysicalSources) {
            _activateBilinear(idom);
            _toggleAlgebraicSourceTerms(false);
            togglePhysicalAndArtificialSourceTerms();
          }
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
        }

      PetscFunctionReturnVoid();
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_fromPetscToAlgebraicRHS(Vec G)
    {
      PetscFunctionBeginUser;

      // Todo : keep buffers of Gmapped, localg. Low overhead for local g ?
      PetscLogEvent scatter, matmult, magmaMRHS, offsetStuff, offsetDomain;
      PetscLogEventRegister("Alg: scatter", 0, &scatter);
      PetscLogEventRegister("Alg: matmul", 0, &matmult);
      PetscLogEventRegister("Magma: uploadMultRHS", 0, &magmaMRHS);
      PetscLogEventRegister("Alg: offsetStuff", 0, &offsetStuff);
      PetscLogEventRegister("Alg: offsetDomain", 0, &offsetDomain);

      PetscLogEventBegin(scatter, 0, 0, 0, 0);
      if constexpr(k_useSwapOperatorSingleRHS) {
        PetscCall(MatMult(algebraicHelpers.swapOperator, G, algebraicHelpers.Gread));
      }
      else {
        PetscCall(VecScatterBegin(algebraicHelpers.globalInterfaceScatter, G, algebraicHelpers.Gread, INSERT_VALUES, SCATTER_FORWARD));
        PetscCall(VecScatterEnd(algebraicHelpers.globalInterfaceScatter, G, algebraicHelpers.Gread, INSERT_VALUES, SCATTER_FORWARD));
      }
      PetscLogEventEnd(scatter, 0, 0, 0, 0);

      if (_gpuBackendType != GPUBackendType::NONE){
        PetscLogEventBegin(matmult, 0, 0, 0, 0);
        _gpuBackend->updateFactRHS(algebraicHelpers.Gread);
        PetscLogEventEnd(matmult, 0, 0, 0, 0);
        PetscFunctionReturn(0);
      }

      const PetscScalar* petscArray;
      PetscCall(VecGetArrayRead(algebraicHelpers.Gread, &petscArray));
      

      if (_gpuBackendType != GPUBackendType::NONE){
        PetscLogEventBegin(offsetStuff, 0, 0, 0, 0);
        for(unsigned iter = 0; iter < algebraicHelpers.myDoms.size(); ++iter) {
          unsigned idom = algebraicHelpers.myDoms[iter];
          PetscLogEventBegin(offsetDomain, 0, 0, 0, 0);
          auto [shift, endIdx] = _offsets[idom];
          PetscLogEventEnd(offsetDomain, 0, 0, 0, 0);
          Vec localg;
          PetscCall(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, endIdx - shift, petscArray + shift, &localg));
          this->_localGs[idom] = localg;
        }
        PetscLogEventEnd(offsetStuff, 0, 0, 0, 0);
        PetscLogEventBegin(magmaMRHS, 0, 0, 0, 0);
        _gpuBackend->uploadMultiplicationRHS(_localGs);
        PetscLogEventEnd(magmaMRHS, 0, 0, 0, 0);
        PetscLogEventBegin(matmult, 0, 0, 0, 0);
        _gpuBackend->updateFactRHS(algebraicHelpers.Gread);
        PetscLogEventEnd(matmult, 0, 0, 0, 0);
      } else {
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          PetscLogEventBegin(offsetDomain, 0, 0, 0, 0);
          auto [shift, endIdx] = _offsets[idom];
          PetscLogEventEnd(offsetDomain, 0, 0, 0, 0);

        PetscLogEventBegin(g_logEvents.algMatmul, 0, 0, 0, 0);
        Vec localg;
        PetscCall(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, endIdx - shift, petscArray + shift, &localg));
        PetscCall(MatMult(algebraicHelpers.rhsMatricesSparsified.at(idom), localg, algebraicHelpers.outgoingGVolume.at(idom)));
        PetscCall(VecDestroy(&localg));
        PetscLogEventEnd(g_logEvents.algMatmul, 0, 0, 0, 0);
        shift = endIdx;
      }
      }

      VecRestoreArrayRead(algebraicHelpers.Gread, &petscArray);

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_fromPetscToAlgebraicMultiRHS(Mat g)
    {
      PetscFunctionBeginUser;
      PetscInt m, n;
      PetscCall(MatGetSize(g, &m, &n));

      if (_gpuBackendType != GPUBackendType::NONE) {
        // The GPU backends size their buffers for numRhs columns : superG cannot be resized here
        if (static_cast< unsigned >(n) != algebraicHelpers.rhsCapacity) {
          SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "GPU multi RHS: got %" PetscInt_FMT " columns but capacity is %u (use -ddm_ksp_matsolve_batch_size 0)", n, algebraicHelpers.rhsCapacity);
        }
        gmshfem::msg::debug << "m = " << m << ", n = " << n << gmshfem::msg::endl;

        PetscLogEventBegin(g_logEvents.algScatter, 0, 0, 0, 0);
        // Host g (HPDDM, final solution) : temporary GPU copy for the scatter
        Mat gDev = g;
        if (!isDeviceDense(g)) {
          PetscCall(deviceDenseLike(g, &gDev));
          PetscCall(copyDense(g, gDev));
        }
        const PetscScalar *petscArray;
        PetscMemType memType;
        PetscCall(MatDenseGetArrayReadAndMemType(gDev, &petscArray, &memType));
        if (algebraicHelpers.blockedGlobalInterfaceScatter == nullptr) {
          PetscCall(sfBcastColumnsTransposed(algebraicHelpers.globalInterfaceScatter, algebraicHelpers.localGsize, n, petscArray, algebraicHelpers.superG));
        }
        else {
          Vec gAsAVector;
        #ifdef USE_CUDA
        PetscCall(VecCreateMPICUDAWithArray(PETSC_COMM_WORLD, 1, n * algebraicHelpers.localGsize, PETSC_DECIDE, petscArray, &gAsAVector));
        #elif defined(USE_HIP)
        PetscCall(VecCreateMPIHIPWithArray(PETSC_COMM_WORLD, 1, n * algebraicHelpers.localGsize, PETSC_DECIDE, petscArray, &gAsAVector));
        #endif
          PetscCall(sfBcastVec(algebraicHelpers.blockedGlobalInterfaceScatter, gAsAVector, algebraicHelpers.superG));
          PetscCall(VecDestroy(&gAsAVector));
        }
        PetscCall(MatDenseRestoreArrayReadAndMemType(gDev, &petscArray));
        if (gDev != g) PetscCall(MatDestroy(&gDev));
        PetscLogEventEnd(g_logEvents.algScatter, 0, 0, 0, 0);

        _gpuBackend->updateFactRHS(algebraicHelpers.superG);
        PetscFunctionReturn(0);
      }

      PetscCall(_invalidateGMatBuffer(n));

      // Swap g_ij -> g_ji
      PetscLogEventBegin(g_logEvents.algScatter, 0, 0, 0, 0);
      PetscCall(MatMatMult(algebraicHelpers.swapOperator, g,
                           algebraicHelpers.GMatBuffer ? MAT_REUSE_MATRIX : MAT_INITIAL_MATRIX,
                           PETSC_DEFAULT, &algebraicHelpers.GMatBuffer));
      PetscLogEventEnd(g_logEvents.algScatter, 0, 0, 0, 0);

      // RHS assembly
      PetscCall(_checkRhsCapacity(n));
      PetscCall(_applyRhsMatrices(algebraicHelpers.GMatBuffer));

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_applyRhsMatrices(Mat swappedG)
    {
      PetscFunctionBeginUser;
      PetscInt m, n;
      PetscCall(MatGetSize(swappedG, &m, &n));

      const PetscScalar *petscArray;
      PetscCall(MatDenseGetArrayRead(swappedG, &petscArray));

      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
        auto [shift, endIdx] = _offsets[idom];
        PetscInt domGSize = endIdx - shift;
        PetscLogEventBegin(g_logEvents.algMatmult, 0, 0, 0, 0);
        Mat gDom;
        PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, domGSize, n,
                                    const_cast<PetscScalar *>(petscArray + shift), &gDom));
        PetscCall(MatDenseSetLDA(gDom, algebraicHelpers.localGsize));
        PetscCall(MatMatMult(algebraicHelpers.rhsMatricesSparsified.at(idom), gDom,
                             MAT_REUSE_MATRIX, PETSC_DEFAULT,
                             &algebraicHelpers.outgoingGVolumeMat.at(idom)));
        PetscCall(MatDestroy(&gDom));
        PetscLogEventEnd(g_logEvents.algMatmult, 0, 0, 0, 0);
      }

      PetscCall(MatDenseRestoreArrayRead(swappedG, &petscArray));

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_scatterMultiRHS(Mat swappedG, Mat Y)
    {
      PetscFunctionBeginUser;
      PetscInt m, n;
      PetscCall(MatGetSize(swappedG, &m, &n));

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      // 1) Build RHS from swapped G
      PetscCall(_checkRhsCapacity(n));
      PetscCall(_applyRhsMatrices(swappedG));

      // 2) Solve the local problems
      std::map< unsigned, Mat > sols;
      PetscLogEventBegin(g_logEvents.mmpSolve, 0, 0, 0, 0);
      for(auto idom = 0ULL; idom < size(); ++idom) {
        if(mpi::isItMySubdomain(idom)) {
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          Mat volumeRHS = algebraicHelpers.outgoingGVolumeMat.at(idom);
          Mat sol = algebraicHelpers.incomingGVolumeMat.at(idom);
          PetscCall(KSPMatSolve(algebraicHelpers.subdomainSolvers[idom], volumeRHS, sol));
          PetscCall(MatScale(sol, -1.));
          sols[idom] = sol;
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
        }
      }
      PetscLogEventEnd(g_logEvents.mmpSolve, 0, 0, 0, 0);

      // 3) Vol-to-iface extract and copy to Y
      PetscLogEventBegin(g_logEvents.mmpCopying, 0, 0, 0, 0);
      Mat local;
      MatCreateSeqDense(MPI_COMM_SELF, algebraicHelpers.localGsize, n, nullptr, &local);
      if constexpr(k_useStridedVolToIface) {
        std::unordered_map< unsigned int, Mat > volSols(sols.begin(), sols.end());
        PetscCall(_stridedVolToIfaceExtract(n, volSols, local));
      }
      else {
        for(auto idom = 0ULL; idom < size(); ++idom) {
          if(mpi::isItMySubdomain(idom)) {
            for(unsigned c = 0; c < static_cast<size_t>(n); ++c) {
              Vec in, out;
              PetscCall(MatDenseGetColumnVecRead(sols[idom], c, &in));
              PetscCall(MatDenseGetColumnVecWrite(local, c, &out));
              PetscCall(VecScatterBegin(algebraicHelpers.fromVolumeToInterfaceScatters[idom], in, out, INSERT_VALUES, SCATTER_FORWARD));
              PetscCall(VecScatterEnd(algebraicHelpers.fromVolumeToInterfaceScatters[idom], in, out, INSERT_VALUES, SCATTER_FORWARD));
              PetscCall(MatDenseRestoreColumnVecRead(sols[idom], c, &in));
              PetscCall(MatDenseRestoreColumnVecWrite(local, c, &out));
            }
          }
        }
      }

      // MatCopy doesn't work across communicators (local is COMM_SELF, Y is COMM_WORLD)
      {
        PetscInt mloc, nloc;
        PetscCall(MatGetLocalSize(local, &mloc, &nloc));
        const PetscScalar *arrayIn;
        PetscScalar *arrayOut;
        PetscCall(MatDenseGetArrayRead(local, &arrayIn));
        PetscCall(MatDenseGetArrayWrite(Y, &arrayOut));
        PetscCall(PetscArraycpy(arrayOut, arrayIn, mloc * nloc));
        PetscCall(MatDenseRestoreArrayRead(local, &arrayIn));
        PetscCall(MatDenseRestoreArrayWrite(Y, &arrayOut));
      }
      PetscCall(MatDestroy(&local));
      PetscLogEventEnd(g_logEvents.mmpCopying, 0, 0, 0, 0);

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_scatterSingleRHS(Vec x, Vec y)
    {
      PetscFunctionBeginUser;
      PetscInt localSize;
      PetscCall(VecGetLocalSize(x, &localSize));

      // Wrap input/output Vecs as 1-column dense Mats (no copy)
      const PetscScalar *xArray;
      PetscScalar *yArray;
      PetscCall(VecGetArrayRead(x, &xArray));
      PetscCall(VecGetArray(y, &yArray));

      Mat Xmat, Ymat;
      PetscCall(MatCreateDense(PETSC_COMM_WORLD, localSize, PETSC_DECIDE, PETSC_DECIDE, 1,
                               const_cast<PetscScalar *>(xArray), &Xmat));
      PetscCall(MatCreateDense(PETSC_COMM_WORLD, localSize, PETSC_DECIDE, PETSC_DECIDE, 1,
                               yArray, &Ymat));

      PetscCall(_scatterMultiRHS(Xmat, Ymat));

      PetscCall(MatDestroy(&Xmat));
      PetscCall(MatDestroy(&Ymat));
      PetscCall(VecRestoreArrayRead(x, &xArray));
      PetscCall(VecRestoreArray(y, &yArray));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_invalidateGMatBuffer(PetscInt ncols)
    {
      PetscFunctionBeginUser;
      if(algebraicHelpers.GMatBuffer != nullptr) {
        PetscInt bm, bn;
        PetscCall(MatGetSize(algebraicHelpers.GMatBuffer, &bm, &bn));
        if(bn != ncols) {
          PetscCall(MatDestroy(&algebraicHelpers.GMatBuffer));
          algebraicHelpers.GMatBuffer = nullptr;
        }
      }
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_checkRhsCapacity(const unsigned int capacity)
    {
      PetscFunctionBeginUser;

      if (capacity == algebraicHelpers.rhsCapacity) {
        PetscFunctionReturn(0);
      }
      algebraicHelpers.rhsCapacity = capacity;

      gmshfem::msg::debug << "Resizing the algebraic RHS matrices to " << capacity << gmshfem::msg::endl;
      for (auto [idom, mat] : algebraicHelpers.incomingGVolumeMat) {
        PetscCall(MatDestroy(&mat));
      }
      for (auto [idom, mat] : algebraicHelpers.outgoingGVolumeMat) {
        PetscCall(MatDestroy(&mat));
      }

      algebraicHelpers.incomingGVolumeMat.clear();
      algebraicHelpers.outgoingGVolumeMat.clear();

      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        PetscInt numRows = _volume[idom]->getNumberOfUnknownDof();
        PetscInt numCols = capacity;
        // Only the CPU path (KSPMatSolve per subdomain) uses incomingGVolumeMat
        if (_gpuBackendType == GPUBackendType::NONE)
        PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, numRows, numCols, nullptr, &algebraicHelpers.incomingGVolumeMat[idom]));
        PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, numRows, numCols, nullptr, &algebraicHelpers.outgoingGVolumeMat[idom]));
      }

      // The CPU path stops here : GMatBuffer comes from the MatMatMult of the swap operator
      if (_gpuBackendType == GPUBackendType::NONE) PetscFunctionReturn(0);

      // For blocked scattering, create a scatter for supervectors with k columns
      if (algebraicHelpers.blockedGlobalInterfaceScatter != nullptr) {
        PetscCall(VecScatterDestroy(&algebraicHelpers.blockedGlobalInterfaceScatter));
      }
      if (algebraicHelpers.superG) {
        PetscCall(VecDestroy(&algebraicHelpers.superG));
      }
      constexpr size_t maxIntSize = std::numeric_limits<PetscInt>::max();
      const size_t capacityLarge = capacity * algebraicHelpers.localGsize;
      const size_t numRanks = mpi::getMPISize();
      if (capacityLarge * numRanks > maxIntSize) {
        gmshfem::msg::warning << "The estimted size of the global vector is too large for a PetscInt. The blocked scatter could fail. Estimation: " << capacityLarge * numRanks  << gmshfem::msg::endl;
      }
      if (_gpuBackendType != GPUBackendType::NONE){
        #ifdef USE_CUDA
        VecCreateMPICUDA(PETSC_COMM_WORLD, capacity * algebraicHelpers.localGsize, PETSC_DETERMINE, &algebraicHelpers.superG);
        #elif defined(USE_HIP)
        VecCreateMPIHIP(PETSC_COMM_WORLD, capacity * algebraicHelpers.localGsize, PETSC_DETERMINE, &algebraicHelpers.superG);
        #else
        VecCreateMPI(PETSC_COMM_WORLD, capacity * algebraicHelpers.localGsize, PETSC_DETERMINE, &algebraicHelpers.superG);
        #endif
      } else {
      PetscCall(VecCreateMPI(PETSC_COMM_WORLD, capacity * algebraicHelpers.localGsize, PETSC_DETERMINE, &algebraicHelpers.superG));
      }
      if (algebraicHelpers.globalInterfaceScatter == nullptr) {
        throw gmshfem::common::Exception("_checkRhsCapacity : the single column interface scatter is not set up");
        }
      // CUDA + GPU backend : the iterations and the final replay send units of nRHS scalars through the single
      // column SF (sfBcastColumnsTransposed), nothing to build. Otherwise a strided SF : column c is the single
      // column scatter shifted by c * localGsize on both sides. On lucia (4:13000, 32 RHS) the strided SF cost
      // 75 ms per iteration and a VecScatterCreate over all the columns 10.9 s to build, the transposed one 55 ms.
        #ifdef USE_CUDA
      const bool transposed = _gpuBackendType != GPUBackendType::NONE;
        #else
        const bool transposed = false;
        #endif
      const PetscInt localSize = algebraicHelpers.localGsize;
        if (!transposed) PetscCall(PetscSFCreateStridedSF(algebraicHelpers.globalInterfaceScatter, capacity, localSize, localSize, &algebraicHelpers.blockedGlobalInterfaceScatter));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_offsetOfDomain()
    {
      // Build deterministic field ordering (must match _setupGlobalInterfaceScatter and _preproAlgebraic)
      std::vector<field::InterfaceFieldInterface<T_Scalar>*> sortedFields;
      for(auto &[ptr, _] : _interfaceFields) sortedFields.push_back(ptr);
      std::sort(sortedFields.begin(), sortedFields.end(),
                [](const auto *a, const auto *b) { return a->name() < b->name(); });

      unsigned long long shift = 0;

      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        unsigned long long endIdx = shift;
        for(auto *fieldPtr : sortedFields) {
          for(unsigned int j : _topology[idom]) {
            if(!(*fieldPtr).isDefined(idom, j)) {
              continue;
            }
            if(!(*fieldPtr).isDefined(j, idom)) {
              continue;
            }
            auto &field = (*fieldPtr)(idom, j);
            endIdx += field.numberOfUnknownDofs();
          }
        }

        _offsets[idom] = std::make_pair(shift, endIdx);

        shift = endIdx;
      }

    }

    template< class T_Scalar >
    bool Formulation< T_Scalar >::_isAlgebraic() const
    {
      return _algebraicArtificialSourceTerms.size() > 0;
    }


    template< class T_Scalar >
    void Formulation< T_Scalar >::_preProVolume()
    {
      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      if (_gpuBackendType != GPUBackendType::NONE){
        // Assume lots of subdomains -> cache getEntities calls
        // TODO Find (add API to gmsh ?) a way to make each subdomain get only its entities -> looks annoying to do with the current gmsh API (near impossible ?)
        _entitiesHolder = std::make_shared< gmshfem::problem::EntitiesHolder >();
        _entitiesHolder->build(); // Use the entities holder function directly it's cleaner imo
        gmsh::model::getEntities(_entitiesHolder->_allEntities);
        gmshfem::common::Options::instance()->verbose = innerVerbosity;
#ifdef HAVE_OPENMP     
#pragma omp parallel for // Breaks hierarchical DDM with GPU
#endif
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
// gmshfem collectif (barrier, single) : une equipe de 1 isole ce sous-domaine de la boucle externe
#ifdef HAVE_OPENMP
#pragma omp parallel num_threads(1)
#endif
        _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic, _entitiesHolder);
        }
      gmshfem::common::Options::instance()->verbose = outerVerbosity;
    } else {
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          _volume[idom]->pre(gmshfem::problem::DofsSort::Algorithm::Lexicographic);
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }
    }
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_infoNumberOfDofs() const
    {
      std::vector<unsigned long long> interfaceSizesOnThisRank;

      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          gmshfem::msg::info << " - Subdomain " << idom << ":" << gmshfem::msg::endl;
          unsigned long long totalInterfaceSize = 0;
            std::map< unsigned int, unsigned long long > interfaceSize;

          for (auto& interfaceField: _interfaceFields) {
            for (unsigned int j : interfaceField.first->neighbors(idom)) {
              interfaceSize[j] += (*interfaceField.first)(idom, j).numberOfUnknownDofs();
            }
          }

          for (auto& pair: interfaceSize) {
            totalInterfaceSize += pair.second;
          }

          // Inner volume = size of the formulation - size of the interfaces
          gmshfem::msg::info << "  * Subdomain size: " << _volume[idom]->getNumberOfUnknownDof() - totalInterfaceSize << " dofs and " << _volume[idom]->getCurrentMatrixNNZ() << " entries." << gmshfem::msg::endl;
          gmshfem::msg::info << "  * Interface size: " << totalInterfaceSize << " dofs:" << gmshfem::msg::endl;
          interfaceSizesOnThisRank.push_back(totalInterfaceSize);
          for (auto& pair: interfaceSize) {
            gmshfem::msg::info << "   · Interface 'g(" << idom << ", " << pair.first << ")' size: " << pair.second << " dofs" << gmshfem::msg::endl;
          }
      }

      unsigned long long maxInterfaceSize = interfaceSizesOnThisRank.empty()
                                                ? 0
                                                : *std::max_element(interfaceSizesOnThisRank.begin(), interfaceSizesOnThisRank.end());
      MPI_Allreduce(MPI_IN_PLACE, &maxInterfaceSize, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
      unsigned long long minInterfaceSize = interfaceSizesOnThisRank.empty()
                                                ? std::numeric_limits< unsigned long long >::max()
                                                : *std::min_element(interfaceSizesOnThisRank.begin(), interfaceSizesOnThisRank.end());
      MPI_Allreduce(MPI_IN_PLACE, &minInterfaceSize, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
      if (mpi::getMPIRank() == 0) {
        gmshfem::msg::info << "Interface size per domain goes from " << minInterfaceSize << " to " << maxInterfaceSize << gmshfem::msg::endl;
      }


    }


    template< class T_Scalar >
    void Formulation< T_Scalar >::_assembleAllVolume()
    {

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);
      if (_gpuBackendType != GPUBackendType::NONE){
        gmshfem::common::Options::instance()->verbose = 0;
      // This is where the shared pointer breaks openmp
#ifdef HAVE_OPENMP
#pragma omp parallel for
#endif
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          auto idom = algebraicHelpers.myDoms[incre];
            _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
            _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
// gmshfem collectif (barrier, single) : une equipe de 1 isole ce sous-domaine de la boucle externe
#ifdef HAVE_OPENMP
#pragma omp parallel num_threads(1)
#endif
            _volume[idom]->assemble();
          _volume[idom]->clearWorkspace();
          }
        std::cout << "Assembled all volumes." << std::endl;
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
      } else {
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          gmshfem::msg::info << " - Assembling " << _volume[idom]->name() << gmshfem::msg::endl;
          _volume[idom]->setAttribute("ddm::physicalCommutator", _physicalCommutator);
          _volume[idom]->setAttribute("ddm::artificialCommutator", _artificialCommutator);
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          _volume[idom]->assemble();
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
          if(gmshddm::common::Options::instance()->memory) {
            gmshfem::msg::info << " - Subdomain " << idom << ": number of non zeros : " << _volume[idom]->getNumberOfNonZeros() << gmshfem::msg::endl;
          }
      }
    }
    }


    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_rebuildStridedVolToIfaceScatters(unsigned numRhs)
    {
      PetscFunctionBeginUser;
      if(numRhs == algebraicHelpers.cachedVolToIfaceNumRhs) {
        PetscFunctionReturn(0);
      }
      // Destroy existing strided scatters
      for(auto &[idom, scat] : algebraicHelpers.stridedVolToIfaceScatters) {
        PetscCall(VecScatterDestroy(&scat));
      }
      algebraicHelpers.stridedVolToIfaceScatters.clear();
      // Rebuild for each subdomain on this rank
      for(unsigned idom = 0; idom < size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) continue;
        PetscInt volSize = _volume[idom]->getNumberOfUnknownDof();
        PetscCall(PetscSFCreateStridedSF(
          algebraicHelpers.fromVolumeToInterfaceScatters.at(idom),
          numRhs, volSize, algebraicHelpers.localGsize,
          &algebraicHelpers.stridedVolToIfaceScatters[idom]));
      }
      algebraicHelpers.cachedVolToIfaceNumRhs = numRhs;
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_stridedVolToIfaceExtract(
      unsigned numRhs, const std::unordered_map< unsigned int, Mat > &volumeSols, Mat B)
    {
      PetscFunctionBeginUser;
      PetscCall(_rebuildStridedVolToIfaceScatters(numRhs));
      PetscScalar *bArray;
      PetscCall(MatDenseGetArray(B, &bArray));
      for(unsigned idom = 0; idom < size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) continue;
        const PetscScalar *solArray;
        PetscCall(MatDenseGetArrayRead(volumeSols.at(idom), &solArray));
        PetscCall(PetscSFBcastBegin(algebraicHelpers.stridedVolToIfaceScatters.at(idom), MPIU_SCALAR, solArray, bArray, MPI_REPLACE));
        PetscCall(PetscSFBcastEnd(algebraicHelpers.stridedVolToIfaceScatters.at(idom), MPIU_SCALAR, solArray, bArray, MPI_REPLACE));
        PetscCall(MatDenseRestoreArrayRead(volumeSols.at(idom), &solArray));
      }
      PetscCall(MatDenseRestoreArray(B, &bArray));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_solveAllVolumeAndExtractRhs()
    {
      PetscFunctionBeginUser;

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      gmshfem::common::Timer time, timeFact;
      time.tick();

      if(_B != nullptr) {
        MatDestroy(&_B);
      }

      const unsigned numRhs = algebraicHelpers.numRhs;
      double t0 = MPI_Wtime();
      // The loop below lowers the verbosity, which would mute the milestones
      auto milestone = [&](const char *name) {
        const int v = gmshfem::common::Options::instance()->verbose;
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
        s_prePhase(name, t0);
        gmshfem::common::Options::instance()->verbose = v;
      };
      PetscCall(MatCreateDense(PETSC_COMM_WORLD, algebraicHelpers.localGsize, PETSC_DECIDE, PETSC_DECIDE, numRhs, nullptr, &_B));
      MatZeroEntries(_B);

      // The column copies touch no PETSc object : threaded between a serial creation and a serial restore
      const size_t nMyDoms = algebraicHelpers.myDoms.size();
      std::vector< Mat > rhsMats(nMyDoms);
      std::vector< PetscScalar * > rhsArrays(nMyDoms);
      std::vector< PetscInt > rhsLda(nMyDoms);
      for(size_t incre = 0; incre < nMyDoms; ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        // Zero-initialized
        PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, _volume[idom]->getNumberOfUnknownDof(), numRhs, nullptr, &rhsMats[incre]));
        PetscCall(MatDenseGetArrayWrite(rhsMats[incre], &rhsArrays[incre]));
        PetscCall(MatDenseGetLDA(rhsMats[incre], &rhsLda[incre]));
      }
      PetscLogEventBegin(g_logEvents.volRhsLoop, 0, 0, 0, 0);
      bool sizeMismatch = false;
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(dynamic) reduction(|| : sizeMismatch)
#endif
      for(size_t incre = 0; incre < nMyDoms; ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        const size_t n = _volume[idom]->getNumberOfUnknownDof();
        for(unsigned i = 0; i < _volume[idom]->numRHS(); ++i) {
          gmshfem::algebra::Vector< T_Scalar > rhs;
          rhs.extract(&_volume[idom]->getRHSFactory(i));
          const auto &values = rhs.getStdVector();
          if(values.size() != n) {
            sizeMismatch = true;
            continue;
          }
          std::copy(values.begin(), values.end(), rhsArrays[incre] + (size_t)i * rhsLda[incre]);
        }
      }
      PetscLogEventEnd(g_logEvents.volRhsLoop, 0, 0, 0, 0);
      if(sizeMismatch) throw gmshfem::common::Exception("Right-hand side size differs from the number of unknown dofs");

      for(size_t incre = 0; incre < nMyDoms; ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        gmshfem::msg::info << " - Solving " << _volume[idom]->name() << gmshfem::msg::endl;
        if(gmshddm::common::Options::instance()->memory) {
          gmshfem::msg::info << " - Subdomain " << idom << ": estimated factorization memory : " << _volume[idom]->getEstimatedFactorizationMemoryUsage() << gmshfem::msg::endl;
        }
        gmshfem::common::Options::instance()->verbose = innerVerbosity;
        Mat b = rhsMats[incre], x = nullptr;
        PetscCall(MatDenseRestoreArrayWrite(b, &rhsArrays[incre]));
        // Allow user callbacks to override/modify RHS columns before solve
        for(auto &cb : _rhsPreSolveCallbacks) {
          cb(idom, numRhs, b);
        }
        // x only serves the CPU solves (it leaked on the GPU path)
        if (_gpuBackendType == GPUBackendType::NONE) PetscCall(MatDuplicate(b, MAT_DO_NOT_COPY_VALUES, &x));

        if (_gpuBackendType != GPUBackendType::NONE){
          this->_volumeRHSs[idom] = b;
          this->_volumePhysicalSols[idom] = b;
        } else {
        PetscLogEventBegin(g_logEvents.volSolve, 0, 0, 0, 0);
        timeFact.tick();
        PetscCall(KSPMatSolve(algebraicHelpers.subdomainSolvers.at(idom), b, x));
        timeFact.tock();
        PetscLogEventEnd(g_logEvents.volSolve, 0, 0, 0, 0);
        PetscCall(MatScale(x, -1.0));


        auto &physicalSol = this->_volumePhysicalSols[idom];
        if(physicalSol) {
          PetscCall(MatDestroy(&physicalSol));
        }
        physicalSol = x;
        PetscCall(MatDestroy(&b));
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }
      }
      // Collective milestones: the backend type is the same on every rank here.
      milestone(_gpuBackendType != GPUBackendType::NONE ? "volume RHS columns (getRHSFactory + copy)" : "volume RHS columns + CPU solves");
      if (_gpuBackendType != GPUBackendType::NONE){
        _gpuBackend->uploadLocalSystemRHS(this->_volumeRHSs, numRhs);
        milestone("uploadLocalSystemRHS");
        PetscLogEventBegin(g_logEvents.volSolve, 0, 0, 0, 0);
        timeFact.tick();
        _gpuBackend->factAndSolve(); // Works on HIP !
        timeFact.tock();
        PetscLogEventEnd(g_logEvents.volSolve, 0, 0, 0, 0);
        milestone("factAndSolve");
        _gpuBackend->getFirstSolution(this->_volumePhysicalSols);
        milestone("getFirstSolution");

        // Scale the solution
        // ToDo Not do that
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          auto idom = algebraicHelpers.myDoms[incre];
          PetscCall(MatAssemblyBegin(this->_volumePhysicalSols[idom], MAT_FINAL_ASSEMBLY));
          PetscCall(MatAssemblyEnd(this->_volumePhysicalSols[idom], MAT_FINAL_ASSEMBLY));
          PetscCall(MatScale(this->_volumePhysicalSols[idom], -1.0));
        }
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
        milestone("first solution assembly + scale");
      }

      // Extract interface DOFs from volume solutions into _B
      if(k_useStridedVolToIface && _gpuBackendType == GPUBackendType::NONE) {
        PetscCall(_stridedVolToIfaceExtract(numRhs, _volumePhysicalSols, _B));
      }
      else {
        // Column-by-column path: get write access on columns, then loop over domains (to avoid deadlocks)
        for(unsigned col = 0; col < numRhs; ++col) {
          Vec in, out;
          PetscCall(MatDenseGetColumnVecWrite(_B, col, &out));

          for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
            auto idom = algebraicHelpers.myDoms[incre];
            PetscCall(MatDenseGetColumnVecRead(this->_volumePhysicalSols[idom], col, &in));
            PetscCall(VecScatterBegin(algebraicHelpers.fromVolumeToInterfaceScatters.at(idom), in, out, INSERT_VALUES, SCATTER_FORWARD));
            PetscCall(VecScatterEnd(algebraicHelpers.fromVolumeToInterfaceScatters.at(idom), in, out, INSERT_VALUES, SCATTER_FORWARD));
            PetscCall(MatDenseRestoreColumnVecRead(this->_volumePhysicalSols[idom], col, &in));
          }

          MatDenseRestoreColumnVecWrite(_B, col, &out);
        }
      }
      milestone("volume to interface scatters into _B");

      // Mult RHS -> _B seems correct here !
      //MatView(_B, PETSC_VIEWER_STDOUT_WORLD);

      time.tock();
      gmshfem::msg::print << "_solveAllVolumeAndExtractRhs: fact done in " << timeFact << "s on rank " << mpi::getMPIRank() << "." << gmshfem::msg::endl;
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_activateBilinear(const unsigned long long idom)
    {
      for(auto term : *_volume[idom]) {
        if(term->isBilinear() && _algebraicArtificialSourceTerms.count(term->tag()) == 0) {
          term->activate();
        }
      }
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_deactivateBilinear(const unsigned long long idom)
    {
      for(auto term : *_volume[idom]) {
        if(term->isBilinear() && _algebraicArtificialSourceTerms.count(term->tag()) == 0) {
          term->deactivate();
        }
      }
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_toggleAlgebraicSourceTerms(bool enable)
    {
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = algebraicHelpers.myDoms[incre];
          for (auto termPtr : *_volume[idom]) {
            if (_algebraicArtificialSourceTerms.count(termPtr->tag())) {
              if (enable) {
                termPtr->activate();
                //gmshfem::msg::print << "Activating fake term " << termPtr->tag() << gmshfem::msg::endl;
              } else {
                termPtr->deactivate();
                //gmshfem::msg::print << "Deactivating fake term " << termPtr->tag() << gmshfem::msg::endl;

              }
            }
            else {
              if (enable) {
                termPtr->deactivate();
                //gmshfem::msg::print << "Deactivating term " << termPtr->tag() << gmshfem::msg::endl;
              } else {
                termPtr->activate();
                //gmshfem::msg::print << "Activating term " << termPtr->tag() << gmshfem::msg::endl;
              }
            }
          }
      }
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_preproAlgebraic()
    {
      s_printResources("DDM assembly of custom RHS operator");
      this->_toggleAlgebraicSourceTerms(true);
      if (mpi::getMPIRank() == 0)
        gmshfem::msg::info << "Assembling Algebraic matrices" << gmshfem::msg::endl;
      MPI_Barrier(MPI_COMM_WORLD);
      double t0 = MPI_Wtime();
      _assembleAllVolume(); // Assemble the volumic system of each "RHS generator".
      s_prePhase("algebraic assembly (_assembleAllVolume)", t0);
      // Todo later: update pattern to remove zero entries

      // Keep track of where each subdomain starts in the global G vector
      unsigned currentOffset = 0;
      std::map<unsigned, unsigned> interfaceOffsets;

      auto g_ijIndices = _setupG_ijIndices();
      if (mpi::getMPIRank() == 0)
        gmshfem::msg::info << "_setupG_ijIndices done." << gmshfem::msg::endl; // ENTRE ICI ET 
      MPI_Barrier(MPI_COMM_WORLD);
      s_prePhase("_setupG_ijIndices", t0);

      // Build deterministic field ordering (must match _setupG_ijIndices and _setupGlobalInterfaceScatter)
      std::vector<field::InterfaceFieldInterface<T_Scalar>*> sortedFields;
      for(auto &[ptr, _] : _interfaceFields) sortedFields.push_back(ptr);
      std::sort(sortedFields.begin(), sortedFields.end(),
                [](const auto *a, const auto *b) { return a->name() < b->name(); });

      // Build the interface field counter (map the pointers into unsigned)
      for (auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
        unsigned val = algebraicHelpers.fieldInterfaceIndices.size();
        algebraicHelpers.fieldInterfaceIndices[itField->first] = val;
      }

      MPI_Barrier(MPI_COMM_WORLD);

      // Per-subdomain work without any PETSc call (each subdomain owns its system, the interface fields are only read) :
      // threaded. The PETSc objects are created in the serial loop below.
      const size_t nMyDoms = algebraicHelpers.myDoms.size();
      std::vector< RectangularCsr * > rhsCsr(nMyDoms);
      std::vector< std::vector< PetscInt > > interfaceIdx(nMyDoms);
      std::vector< PetscInt > volumeSizes(nMyDoms);
#ifdef HAVE_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for(size_t incre = 0; incre < nMyDoms; ++incre) {
          auto idom = algebraicHelpers.myDoms[incre];
            gmshfem::algebra::MatrixCRS< T_Scalar > A;
            _volume[idom]->getLHS(A);

            std::vector<unsigned long long> interfaceDofVec;
            for(auto *fieldPtr : sortedFields) {
              for(unsigned j : _topology[idom]) {
                if(!(*fieldPtr).isDefined(idom, j)) continue;
                if(!(*fieldPtr).isDefined(j, idom)) continue;
                const auto& mapping = g_ijIndices[idom][{j, fieldPtr}];
                for(auto val : mapping) {
                  interfaceDofVec.push_back(val);
                }
              }
            }

        rhsCsr[incre] = buildRectangularCsrForRhs(A, interfaceDofVec);
        volumeSizes[incre] = A.size(0);
            _volume[idom]->setSystemToZero();

        auto &indices = interfaceIdx[incre];
            // Setup Scatter (field first, j second — must match g-vector layout)
            for(auto *fieldPtr : sortedFields) {
              for(auto j : _topology[idom]) {
                if(!(*fieldPtr).isDefined(idom, j)) continue;
                if(!(*fieldPtr).isDefined(j, idom)) continue;
                auto &field = (*fieldPtr)(idom, j);
                for(auto [dofPtr, val] : field) {
                  if(dofPtr->type() == gmshfem::dofs::Type::Unknown) {
                    indices.push_back(dofPtr->numDof() - 1);
                  }
                }
              }
            }
      }

      for(size_t incre = 0; incre < nMyDoms; ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        algebraicHelpers.rhsMatricesSparsified[idom] = wrapRectangularCsr(rhsCsr[incre]);

        if (_gpuBackendType == GPUBackendType::NONE || _gpuBackend->usesSchur == true) {
          VecCreateSeq(PETSC_COMM_SELF, volumeSizes[incre], &(algebraicHelpers.incomingGVolume[idom]));
          VecCreateSeq(PETSC_COMM_SELF, volumeSizes[incre], &(algebraicHelpers.outgoingGVolume[idom]));
        }

        auto &indices = interfaceIdx[incre];
            unsigned long long interfaceSize = indices.size();
            interfaceOffsets[idom] = currentOffset;
            currentOffset += interfaceSize;

            IS is;
            ISCreateGeneral(MPI_COMM_SELF, interfaceSize, indices.data(), PETSC_COPY_VALUES, &is);
            algebraicHelpers.interfaceIndices[idom] = is;

            algebraicHelpers.interfaceSizes[idom] = interfaceSize;
          }

        algebraicHelpers.localGsize = currentOffset;
        algebraicHelpers.allRStarts.resize(mpi::getMPISize());
        if (_gpuBackendType != GPUBackendType::NONE){ // USE_CUDA OR USE_HIP SHOULD be defined (I hope)
          #ifdef USE_CUDA
          VecCreateMPICUDA(MPI_COMM_WORLD, currentOffset, PETSC_DECIDE, &(algebraicHelpers.Gread));
          #elif defined(USE_HIP)
          VecCreateMPIHIP(MPI_COMM_WORLD, currentOffset, PETSC_DECIDE, &(algebraicHelpers.Gread));
          #else
          // Something is very wrong should warn about it
          gmshfem::msg::warning << "CUDA or HIP not detected but GPU backend type is set!" << gmshfem::msg::endl;
          VecCreateMPI(MPI_COMM_WORLD, currentOffset, PETSC_DECIDE, &(algebraicHelpers.Gread));
          #endif
        } else {
        VecCreateMPI(MPI_COMM_WORLD, currentOffset, PETSC_DECIDE, &(algebraicHelpers.Gread));
        }
        
        PetscInt rstart, fullsize;
        (VecGetOwnershipRange(algebraicHelpers.Gread, &rstart, nullptr)); // TODO: petsccall ?
        VecGetSize(algebraicHelpers.Gread, &fullsize);
        /* Gather all rstart values. MPIU_INT should be PETSCINT */
        MPI_Allgather(&rstart, 1, MPIU_INT,
                      algebraicHelpers.allRStarts.data(), 1, MPIU_INT,
                      MPI_COMM_WORLD);
        algebraicHelpers.allRStarts.push_back(fullsize);
        MPI_Barrier(MPI_COMM_WORLD);
        if(mpi::getMPIRank() == 0) {
          gmshfem::msg::info << "All rstart values gathered:" << gmshfem::msg::endl; // ET ICI
          for(auto val : algebraicHelpers.allRStarts) {
            gmshfem::msg::info << val << " ";
          }
          gmshfem::msg::info << gmshfem::msg::endl;

          PetscInt globalSize;
          VecGetSize(algebraicHelpers.Gread, &globalSize);
          /*for (PetscInt l = 0; l < globalSize; ++l) {
            auto pair = getLocalIndexAndRank(l, algebraicHelpers.allRStarts);
            gmshfem::msg::info << "Global index " << l << " is local index " << pair.first << " on rank " << pair.second << gmshfem::msg::endl;
          }*/
        }
        MPI_Barrier(MPI_COMM_WORLD);
        // Second loop: actually build all the scatterers, with correct shifts
        // First, remove if any, previous scatterers (if multiple assemblies)

      s_prePhase("interface indices + offsets", t0);
        if(mpi::getMPIRank() == 0) {
          gmshfem::msg::info << "Building volume to interface scatterers" << gmshfem::msg::endl;
        }


        for(auto scatpairs : algebraicHelpers.fromVolumeToInterfaceScatters) {
          VecScatterDestroy(&scatpairs.second);
        }
        algebraicHelpers.fromVolumeToInterfaceScatters.clear();

        Vec localgout;
        if (_gpuBackendType != GPUBackendType::NONE){
          #ifdef USE_CUDA
          VecCreateSeqCUDA(MPI_COMM_SELF, currentOffset, &localgout);
          #elif defined(USE_HIP)
          VecCreateSeqHIP(MPI_COMM_SELF, currentOffset, &localgout);
          #else
          // Something is wrong should warn about it
          gmshfem::msg::warning << "Neither CUDA nor HIP detected but GPU backend type is set!" << gmshfem::msg::endl;
          VecCreateSeq(MPI_COMM_SELF, currentOffset, &localgout);
          #endif
        } else {
        VecCreateSeq(MPI_COMM_SELF, currentOffset, &localgout);
        }
        for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
          auto idom = algebraicHelpers.myDoms[incre];
            ISCreateStride(MPI_COMM_SELF, algebraicHelpers.interfaceSizes[idom], interfaceOffsets[idom], 1, &algebraicHelpers.shiftedIdentity[idom]);
            Vec dummyIn;
            if (_gpuBackendType != GPUBackendType::NONE){
              #ifdef USE_CUDA
              VecCreateSeqCUDA(MPI_COMM_SELF, _volume[idom]->getNumberOfUnknownDof(), &dummyIn); // Breaks when FEM bugs out on Lumi OPENMP since there are 0 dofs for some reason
              #elif defined(USE_HIP)
              VecCreateSeqHIP(MPI_COMM_SELF, _volume[idom]->getNumberOfUnknownDof(), &dummyIn);
              #else
              // Something is wrong should warn about it
              gmshfem::msg::warning << "Neither CUDA nor HIP detected but GPU backend type is set!" << gmshfem::msg::endl;
              VecCreateSeq(MPI_COMM_SELF, _volume[idom]->getNumberOfUnknownDof(), &dummyIn);
              #endif
            } else {
            VecCreateSeq(MPI_COMM_SELF, _volume[idom]->getNumberOfUnknownDof(), &dummyIn);
            }
            VecScatterCreate(dummyIn, algebraicHelpers.interfaceIndices[idom], localgout, algebraicHelpers.shiftedIdentity[idom], &(algebraicHelpers.fromVolumeToInterfaceScatters[idom]));
            VecDestroy(&dummyIn);
            //ISDestroy(&shiftedIdentity);
            //ISDestroy(&interfaceIndices[idom]);
        }
      VecDestroy(&localgout);


      this->_toggleAlgebraicSourceTerms(false);
      if(mpi::getMPIRank() == 0) {
        gmshfem::msg::info << "Preprocessing of algebraic part is done." << gmshfem::msg::endl;
      }
      MPI_Barrier(MPI_COMM_WORLD);
      s_prePhase("volume to interface scatterers", t0);
    }

    template< class T_Scalar >
    auto Formulation< T_Scalar >::_setupG_ijIndices() -> G_ijIndicesMap
    {
      const DdmInterfaceIndex tagIndex = ddmInterfaceIndex(_topology, this->size());
      // Setup g_ijIndices:
      // g_ijIndices[i][{j, fieldPtr}] gives the the list of local dofs IDs (0-based, in formulation(i))
      // corresponding to the interface field "fieldPtr" with neighbor j.
      G_ijIndicesMap g_ijIndices;
      g_ijIndices.resize(size());

      using Key = std::pair< unsigned long long, unsigned long long >; // gmshfem dof keys are (entity,type)
      std::map< unsigned, std::vector< std::vector< unsigned long long > > > keysToSend, keysToReceive;

      // Build deterministic field ordering (sorted by name, consistent across MPI ranks)
      std::vector<field::InterfaceFieldInterface<T_Scalar>*> sortedFields;
      for(auto &[ptr, _] : _interfaceFields) sortedFields.push_back(ptr);
      std::sort(sortedFields.begin(), sortedFields.end(),
                [](const auto *a, const auto *b) { return a->name() < b->name(); });

      if(mpi::getMPISize() == 1) {
        for(unsigned idom = 0; idom < size(); ++idom) {
          for(auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
            for(unsigned j : _topology[idom]) {
              if(!(*itField->first).isDefined(idom, j)) continue;
              auto &field = (*itField->first)(idom, j);
              auto &array = g_ijIndices[idom][{j, itField->first}];
              for(auto [dofPtr, val] : field) {
                if(dofPtr->type() == gmshfem::dofs::Type::Unknown) {
                  array.push_back(dofPtr->numDof() - 1);
                }
              }
            }
          }
        }
      }
      else {
        // For each (idom, j, field) pair, exchange DOF identity keys with the rank owning j.
        // Each rank sends keys for field(idom, j) and receives keys for field(j, idom).
        std::map< unsigned, std::vector< MPI_Request > > sendReq, recvReq;

        auto cancelAllRequests = [&]() {
          for(auto &[rank, reqs] : sendReq) {
            for(auto &req : reqs) { MPI_Cancel(&req); MPI_Wait(&req, MPI_STATUS_IGNORE); }
          }
          for(auto &[rank, reqs] : recvReq) {
            for(auto &req : reqs) { MPI_Cancel(&req); MPI_Wait(&req, MPI_STATUS_IGNORE); }
          }
        };

        try {
          for(unsigned idom = 0; idom < size(); ++idom) {
            if(!mpi::isItMySubdomain(idom)) {
              continue;
            }
            unsigned fieldIdx = 0;
            for(auto *fieldPtr : sortedFields) {
              for(unsigned j : _topology[idom]) {
                if(!(*fieldPtr).isDefined(idom, j)) {
                  continue;
                }
                if(!(*fieldPtr).isDefined(j, idom)) {
                  continue;
                }
                auto jrank = mpi::rankOfSubdomain(j);
                auto &fieldij = (*fieldPtr)(idom, j);
                keysToSend[jrank].push_back(std::vector< unsigned long long >(2 * fieldij.numberOfUnknownDofs()));
                keysToReceive[jrank].push_back(std::vector< unsigned long long >(2 * fieldij.numberOfUnknownDofs()));
                auto &sendTab = keysToSend[jrank].back();
                auto &outTab = keysToReceive[jrank].back();

                unsigned long long k = 0;
                for(auto [dofPtr, _] : fieldij) {
                  if(dofPtr->type() == gmshfem::dofs::Type::Unknown) {
                    sendTab[k++] = dofPtr->entity();
                    sendTab[k++] = dofPtr->numType() % GMSHFEM_DOF_FIELD_OFFSET;
                  }
                }

                sendReq[jrank].push_back({});
                recvReq[jrank].push_back({});
                // Tags encode (idom, j, fieldIdx) so multiple fields on the same (idom, j) pair don't collide
                int sendTag = ddmInterfaceTag(tagIndex, idom, j, this->size(), _interfaceFields.size(), fieldIdx);
                int recvTag = ddmInterfaceTag(tagIndex, j, idom, this->size(), _interfaceFields.size(), fieldIdx);
                MPI_Isend(sendTab.data(), sendTab.size(), MPI_UNSIGNED_LONG_LONG, jrank, sendTag, MPI_COMM_WORLD, &sendReq[jrank].back());
                MPI_Irecv(outTab.data(), outTab.size(), MPI_UNSIGNED_LONG_LONG, jrank, recvTag, MPI_COMM_WORLD, &recvReq[jrank].back());
              }
              fieldIdx++;
            }
          }
          // Wait for all requests
          for(auto &[rank, reqs] : sendReq) {
            for(auto &req : reqs) {
              MPI_Wait(&req, MPI_STATUS_IGNORE);
            }
          }
          for(auto &[rank, reqs] : recvReq) {
            for(auto &req : reqs) {
              MPI_Wait(&req, MPI_STATUS_IGNORE);
            }
          }
        }
        catch(...) {
          cancelAllRequests();
          throw;
        }
      }


      // For MPI
      std::map< unsigned, unsigned > currentObject;

      for(auto idom = 0ULL; idom < this->size(); ++idom) {
        if(!mpi::isItMySubdomain(idom)) continue;
        for(auto *fieldPtr : sortedFields) {
          for(auto j : _topology[idom]) {
            if(!(*fieldPtr).isDefined(idom, j)) continue;
            if(!(*fieldPtr).isDefined(j, idom)) continue;
            auto &fieldij = (*fieldPtr)(idom, j);
            auto &fieldji = (*fieldPtr)(j, idom);

            std::map< Key, unsigned long long > ijKeyToDof;
            for(auto [dofPtr, _] : fieldij) {
              if(dofPtr->type() == gmshfem::dofs::Type::Unknown) {
                // Compoundfield ?
                Key key = {dofPtr->entity(), dofPtr->numType() % GMSHFEM_DOF_FIELD_OFFSET};
                ijKeyToDof.insert({key, dofPtr->numDof() - 1});
              }
            }

            // Now loop in order over gji
            size_t k = 0;
            std::pair< unsigned, field::InterfaceFieldInterface< T_Scalar > * > jgpair = {j, fieldPtr};
            auto pair = g_ijIndices[idom].insert({jgpair, std::vector< unsigned long long >(fieldij.numberOfUnknownDofs(), 0)});
            auto &array = g_ijIndices[idom][jgpair];

            // If i and j are on same rank, no need to transfer keys
            auto jrank = mpi::rankOfSubdomain(j);
            if(jrank == mpi::getMPIRank()) {
              // We only loop over the keys to fill the array
              for(auto [dofPtr, _] : fieldji) {
                if(dofPtr->type() != gmshfem::dofs::Type::Unknown) continue;
                Key key = {dofPtr->entity(), dofPtr->numType() % GMSHFEM_DOF_FIELD_OFFSET};
                auto it = ijKeyToDof.find(key);
                if(it == ijKeyToDof.end()) {
                  gmshfem::msg::error << "Field " << fieldij.name() << " has no corresponding dof in " << fieldji.name() << gmshfem::msg::endl;
                  gmshfem::msg::error << "Looking for " << key.first << " " << key.second << " on same rank." << gmshfem::msg::endl;
                  throw gmshfem::common::Exception("Field " + fieldij.name() + " has no corresponding dof in " + fieldji.name());
                }

                array[k++] = it->second;
              }
            }
            else {
              const auto objectIndex = currentObject[jrank]++;
              auto recvRankIt = keysToReceive.find(jrank);
              if(recvRankIt == keysToReceive.end()) {
                throw gmshfem::common::Exception(
                  "DDM _setupG_ijIndices: no received key buffers for remote rank " +
                  std::to_string(jrank) + " on rank " + std::to_string(mpi::getMPIRank()) +
                  ", idom=" + std::to_string(idom) + ", neighbor=" + std::to_string(j) +
                  ", field='" + fieldij.name() + "', fieldij_dofs=" +
                  std::to_string(fieldij.numberOfUnknownDofs()) + ", fieldji_dofs=" +
                  std::to_string(fieldji.numberOfUnknownDofs()) +
                  ", requested_object=" + std::to_string(objectIndex));
              }
              if(objectIndex >= recvRankIt->second.size()) {
                throw gmshfem::common::Exception(
                  "DDM _setupG_ijIndices: received key-buffer index out of range for remote rank " +
                  std::to_string(jrank) + " on rank " + std::to_string(mpi::getMPIRank()) +
                  ", idom=" + std::to_string(idom) + ", neighbor=" + std::to_string(j) +
                  ", field='" + fieldij.name() + "', fieldij_dofs=" +
                  std::to_string(fieldij.numberOfUnknownDofs()) + ", fieldji_dofs=" +
                  std::to_string(fieldji.numberOfUnknownDofs()) +
                  ", requested_object=" + std::to_string(objectIndex) +
                  ", available_objects=" + std::to_string(recvRankIt->second.size()));
              }
              const auto &keys = recvRankIt->second[objectIndex];
              if(keys.size() != 2 * fieldij.numberOfUnknownDofs()) {
                throw gmshfem::common::Exception(
                  "DDM _setupG_ijIndices: mismatch in received key size on rank " +
                  std::to_string(mpi::getMPIRank()) + ", idom=" + std::to_string(idom) +
                  ", neighbor=" + std::to_string(j) + ", remote_rank=" +
                  std::to_string(jrank) + ", field='" + fieldij.name() +
                  "', fieldij_dofs=" + std::to_string(fieldij.numberOfUnknownDofs()) +
                  ", fieldji_dofs=" + std::to_string(fieldji.numberOfUnknownDofs()) +
                  ", received_key_entries=" + std::to_string(keys.size()) +
                  ", expected_key_entries=" +
                  std::to_string(2 * fieldij.numberOfUnknownDofs()) +
                  ", object_index=" + std::to_string(objectIndex));
              }
              for(size_t delta = 0; delta < keys.size(); delta += 2) {
                Key key = {keys[delta], keys[delta + 1]};
                auto it = ijKeyToDof.find(key);
                if(it == ijKeyToDof.end()) {
                  gmshfem::msg::error << "Field " << fieldij.name() << " has no corresponding dof in " << fieldji.name() << gmshfem::msg::endl;
                  gmshfem::msg::error << "Looking for " << key.first << " " << key.second << " on rank " << jrank << "." << gmshfem::msg::endl;
                  throw gmshfem::common::Exception("Field " + fieldij.name() + " has no corresponding dof in " + fieldji.name());
                }

                array[k++] = it->second;
              }
            }
          }


        } // End of j-loop
      }

      return g_ijIndices;
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_setupGlobalInterfaceScatter()
    {
      gmshfem::msg::info << "Setting up global interface scatter." << gmshfem::msg::endl;
      PetscFunctionBeginUser;
      if (algebraicHelpers.localGsize == 0) {
        throw gmshfem::common::Exception("Local G size not set.");
      }

      using Rank = unsigned;
      auto myRank = mpi::getMPIRank();

      // Vectors with correct layout of a g vector
      Vec dummyVecIn, dummyVecOut;
      if (_gpuBackendType != GPUBackendType::NONE){
        #ifdef USE_CUDA
        PetscCall(VecCreateMPICUDA(MPI_COMM_WORLD, algebraicHelpers.localGsize, PETSC_DETERMINE, &dummyVecIn));
        #elif defined(USE_HIP)
        PetscCall(VecCreateMPIHIP(MPI_COMM_WORLD, algebraicHelpers.localGsize, PETSC_DETERMINE, &dummyVecIn));
        #else
        // Something is wrong should warn about it
        gmshfem::msg::warning << "CUDA or HIP not detected but GPU backend type is set!" << gmshfem::msg::endl;
        PetscCall(VecCreateMPI(MPI_COMM_WORLD, algebraicHelpers.localGsize, PETSC_DETERMINE, &dummyVecIn));
        #endif
      } else {
      PetscCall(VecCreateMPI(MPI_COMM_WORLD, algebraicHelpers.localGsize, PETSC_DETERMINE, &dummyVecIn));
      }
      
      PetscCall(VecDuplicate(dummyVecIn, &dummyVecOut));

      PetscInt rstart, rend;
      PetscCall(VecGetOwnershipRange(dummyVecIn, &rstart, &rend));
      PetscInt localSize = rend - rstart;
  
      if (localSize != static_cast<PetscInt>(algebraicHelpers.localGsize)) {
        throw gmshfem::common::Exception("Local G size mismatch.");
      }

      IS inputIS;
      PetscCall(ISCreateStride(MPI_COMM_WORLD, localSize, rstart, 1, &inputIS));
      IS outputIS;

      struct FieldKey {
        unsigned long long i;
        unsigned long long j;
        unsigned long long fieldIdx;
        unsigned long long start;

        FieldKey flipped() const {
          return {j, i, fieldIdx, start};
        }
      };

      // Register MPI type for FieldKey
      MPI_Datatype mpiFieldType;
      MPI_Type_contiguous(4, MPI_UNSIGNED_LONG_LONG, &mpiFieldType);
      MPI_Type_commit(&mpiFieldType);
      std::map< Rank, std::vector<FieldKey>> offsets, offsetReceived;

      // Build deterministic field ordering (sorted by name, consistent across MPI ranks)
      std::vector<field::InterfaceFieldInterface<T_Scalar>*> sortedFields;
      for(auto &[ptr, _] : _interfaceFields) sortedFields.push_back(ptr);
      std::sort(sortedFields.begin(), sortedFields.end(),
                [](const auto *a, const auto *b) { return a->name() < b->name(); });

      unsigned long long currentOffset = rstart;
      for (unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        unsigned long long fieldIdx = 0;
        for (auto *fieldPtr : sortedFields) {
          for (unsigned j : _topology[idom]) {
            if (!(*fieldPtr).isDefined(idom, j)) {
              continue;
            }
            auto &field = (*fieldPtr)(idom, j);
            auto outRank = mpi::rankOfSubdomain(j);

            FieldKey key = {idom, j, fieldIdx, currentOffset};
            offsets[outRank].push_back(key);
            currentOffset += field.numberOfUnknownDofs();
          }
          fieldIdx++;
        }
      }


      // Exchange with neighbors
      std::vector< MPI_Request > send_requests(offsets.size());
      std::vector< MPI_Request > recv_requests(offsets.size());

      unsigned counter = 0;

      // Sort offsets by rank to ensure deterministic communication order
      std::vector< std::pair< int, std::vector< FieldKey > > > sortedOffsets(offsets.begin(), offsets.end());
      std::sort(sortedOffsets.begin(), sortedOffsets.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });

      for(const auto &[rank, keys] : sortedOffsets) {
        auto &recv = offsetReceived[rank];
        recv.resize(keys.size());

        // Tags are directly tied to sender and receiver ranks
        int sendTag = myRank; // Sender rank
        int recvTag = rank; // Receiver expects sender's rank

        MPI_Isend(keys.data(), keys.size(), mpiFieldType, rank, sendTag, MPI_COMM_WORLD, &send_requests[counter]);
        MPI_Irecv(recv.data(), recv.size(), mpiFieldType, rank, recvTag, MPI_COMM_WORLD, &recv_requests[counter]);

        ++counter;
      }
      MPI_Waitall(send_requests.size(), send_requests.data(), MPI_STATUSES_IGNORE);
      MPI_Waitall(recv_requests.size(), recv_requests.data(), MPI_STATUSES_IGNORE);

      // Flip received data
      for (auto& [rank, keys] : offsetReceived) {
        for (auto& key : keys) {
          key = key.flipped();
        }
      }
      MPI_Type_free(&mpiFieldType);

      // (i, j, fieldIdx) -> start, instead of a linear search per field (quadratic in the number of interfaces)
      struct KeyHash {
        size_t operator()(const std::array< unsigned long long, 3 > &k) const
        {
          return std::hash< unsigned long long >()(k[0] * 0x9E3779B97F4A7C15ULL ^ (k[1] << 20) ^ k[2]);
        }
      };
      std::unordered_map< Rank, std::unordered_map< std::array< unsigned long long, 3 >, unsigned long long, KeyHash > > startOf;
      for(const auto &[rank, keys] : offsetReceived) {
        auto &m = startOf[rank];
        m.reserve(keys.size());
        for(const auto &key : keys) m.emplace(std::array< unsigned long long, 3 >{key.i, key.j, key.fieldIdx}, key.start);
      }

      std::vector< PetscInt > dataIS(localSize);
      size_t k = 0;
      // Loop in proper order: idom, field, j
      for(unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
        unsigned fieldIdx = 0;
        for(auto *fieldPtr : sortedFields) {
          for(unsigned j : _topology[idom]) {
            if(!(*fieldPtr).isDefined(idom, j)) continue;
            auto rank = mpi::rankOfSubdomain(j);
            auto& field = (*fieldPtr)(idom, j);
            auto &m = startOf[rank];
            auto found = m.find({idom, j, fieldIdx}); // Keys already flipped
            if (found == m.end()) {
              throw gmshfem::common::Exception("[" + std::to_string(mpi::getMPIRank()) +"] Field not found in received data. Looking for " + std::to_string(idom) + " " + std::to_string(j) + " " + std::to_string(fieldIdx) + " in out rank " + std::to_string(rank));
            }

            size_t offset = found->second;
            for(unsigned i = 0; i < field.numberOfUnknownDofs(); ++i) {
              dataIS[k++] = offset + i;
            }
          }
          fieldIdx++;
        }
      }
      PetscCall(ISCreateGeneral(MPI_COMM_WORLD, localSize, dataIS.data(), PETSC_COPY_VALUES, &outputIS));
      
      algebraicHelpers.globalInterfaceScatterIndicesOut = std::move(dataIS);
      // Cleanup
      if (algebraicHelpers.globalInterfaceScatter) {
        PetscCall(VecScatterDestroy(&algebraicHelpers.globalInterfaceScatter));
      }
      PetscCall(VecScatterCreate(dummyVecIn, inputIS, dummyVecOut, outputIS, &algebraicHelpers.globalInterfaceScatter));

      PetscCall(ISDestroy(&inputIS));
      PetscCall(ISDestroy(&outputIS));
      PetscCall(VecDestroy(&dummyVecIn));
      PetscCall(VecDestroy(&dummyVecOut));

      gmshfem::msg::info << "Global interface scatter setup complete." << gmshfem::msg::endl;

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_buildSwapOperator()
    {
      PetscFunctionBeginUser;
      if(!algebraicHelpers.globalInterfaceScatter) {
        throw gmshfem::common::Exception("Global interface scatter must be built before swap operator.");
      }
      PetscCall(buildSwapOperator(algebraicHelpers.globalInterfaceScatter,
                                  algebraicHelpers.localGsize,
                                  &algebraicHelpers.swapOperator));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_buildScatterOperator()
    {
      PetscFunctionBeginUser;
      PetscInt locSize = algebraicHelpers.localGsize;

      if(algebraicHelpers.scatterOperator) {
        PetscCall(MatDestroy(&algebraicHelpers.scatterOperator));
      }

      PetscCall(MatCreateShell(MPI_COMM_WORLD, locSize, locSize,
                               PETSC_DETERMINE, PETSC_DETERMINE, this,
                               &algebraicHelpers.scatterOperator));
      PetscCall(MatShellSetOperation(algebraicHelpers.scatterOperator, MATOP_MULT,
                                     (void (*)(void)) & ScatterMatVecProduct< T_Scalar >));
      PetscCall(MatShellSetMatProductOperation(algebraicHelpers.scatterOperator, MATPRODUCT_AB,
                                               nullptr,
                                               [](Mat a, Mat b, Mat c, void *) {
                                                 return ScatterMatMatProduct< T_Scalar >(a, b, c);
                                               },
                                               nullptr, MATDENSE, MATDENSE));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_buildIterationOperator()
    {
      PetscFunctionBeginUser;
      PetscInt locSize = algebraicHelpers.localGsize;

      if(algebraicHelpers.iterationOperator) {
        PetscCall(MatDestroy(&algebraicHelpers.iterationOperator));
      }

      PetscCall(MatCreateShell(MPI_COMM_WORLD, locSize, locSize,
                               PETSC_DETERMINE, PETSC_DETERMINE, this,
                               &algebraicHelpers.iterationOperator));
      PetscCall(MatShellSetOperation(algebraicHelpers.iterationOperator, MATOP_MULT,
                                     (void (*)(void)) & MatVectProductAAlgebraic< T_Scalar >));
      PetscCall(MatShellSetMatProductOperation(algebraicHelpers.iterationOperator, MATPRODUCT_AB,
                                               nullptr,
                                               [](Mat a, Mat b, Mat c, void *) {
                                                 return MatMatProductA< T_Scalar >(a, b, c);
                                               },
                                               nullptr, MATDENSE, MATDENSE));
      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_setupSubdomainKSP()
    {
      PetscFunctionBeginUser;

      size_t internalDofs = 0, interfaceDofs = 0;
      for (unsigned long incre = 0; incre < algebraicHelpers.myDoms.size(); ++incre) {
        auto idom = algebraicHelpers.myDoms[incre];
          gmshfem::algebra::MatrixCRS< T_Scalar > A;
          _volume[idom]->getLHS(A);
          _mats[idom] = std::move(A);

          // Check if volume indices are cached, compute if not
          if (algebraicHelpers.cachedVolumeIndices.find(idom) == algebraicHelpers.cachedVolumeIndices.end()) {
            // Generate IS of the volume
            std::unordered_set< PetscInt > interfacesIndices;
            for(auto itField = _interfaceFields.begin(); itField != _interfaceFields.end(); ++itField) {
              for(unsigned j : _topology[idom]) {
                if(!(*itField->first).isDefined(idom, j)) {
                  continue;
                }
                for(auto [dofPtr, val] : (*itField->first)(idom, j)) {
                  if(dofPtr->type() == gmshfem::dofs::Type::Unknown) {
                    interfacesIndices.insert(dofPtr->numDof() - 1);
                  }
                }
              }
            }

            // Easier to build the complement but PETSc seems to want to know the part that is solved first.
            std::vector< PetscInt > indices;
            indices.reserve(_volume[idom]->getNumberOfUnknownDof() - interfacesIndices.size());
            for(unsigned i = 0; i < _volume[idom]->getNumberOfUnknownDof(); ++i) {
              if(interfacesIndices.count(i) == 0) {
                indices.push_back(i);
              }
            }
            algebraicHelpers.cachedVolumeIndices[idom] = std::move(indices);
          }

          Mat subdomainMat = _mats[idom].getPetsc();

          KSP ksp;
          const std::vector<PetscInt>& indices = algebraicHelpers.cachedVolumeIndices[idom];
          internalDofs += indices.size();
          interfaceDofs += _volume[idom]->getNumberOfUnknownDof() - indices.size();
          size_t peakMem;
          PetscCall(getSubdomainSolver(subdomainMat, indices, &ksp, peakMem, idom));
          gmshfem::common::Memory mem(1000000*peakMem);
          gmshfem::msg::info << "Subdomain " << idom << " Volume memory measured: " << mem << gmshfem::msg::endl;
          algebraicHelpers.subdomainSolvers[idom] = ksp;
        }
      // Same line as the GPU backends (read by the paper's extractors)
      gmshfem::msg::info << "Physical DOFs : " << internalDofs - 0.5 * interfaceDofs << " Internal DOFs : " << internalDofs << " Interface DOFs : " << interfaceDofs << gmshfem::msg::endl;

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    PetscErrorCode Formulation< T_Scalar >::_clearSubdomainKSP()
    {
      PetscFunctionBeginUser;
      for (auto it = algebraicHelpers.subdomainSolvers.begin(); it != algebraicHelpers.subdomainSolvers.end(); ++it) {
        PetscCall(KSPDestroy(&it->second));
      }

      algebraicHelpers.subdomainSolvers.clear();
      // Note: cachedVolumeIndices not cleared - indices remain valid when only matrix values change
      PetscFunctionReturn(0);
    }


    template< class T_Scalar >
    int MatVectProductImpl(Mat A, Vec X, Vec Y, bool IA)
    {
      PetscFunctionBegin;

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      Formulation< T_Scalar > *formulation = nullptr;
      MatShellGetContext(A, (void **)&formulation);
      if (!formulation) {
        throw gmshfem::common::Exception("Formulation is null in MatVectProductImpl.");
      }

      PetscLogEventBegin(g_logEvents.mvpFillG, 0, 0, 0, 0);
      formulation->_fromPetscToInterfaceFields(X);
      PetscLogEventEnd(g_logEvents.mvpFillG, 0, 0, 0, 0);

      // SolveVolumePDE
      PetscLogEventBegin(g_logEvents.mvpAssembly, 0, 0, 0, 0);
      for(unsigned long incre = 0; incre < formulation->algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = formulation->algebraicHelpers.myDoms[incre];
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          formulation->_volume[idom]->setRHSToZero();
          formulation->_volume[idom]->assemble(); // RHS udated here ???
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }
      PetscLogEventEnd(g_logEvents.mvpAssembly, 0, 0, 0, 0);

      PetscLogEventBegin(g_logEvents.mvpSolve, 0, 0, 0, 0);
      for(unsigned long incre = 0; incre < formulation->algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = formulation->algebraicHelpers.myDoms[incre];
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          formulation->_volume[idom]->solve(true);
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }
      PetscLogEventEnd(g_logEvents.mvpSolve, 0, 0, 0, 0);

      MPI_Barrier(MPI_COMM_WORLD);

      PetscLogEventBegin(g_logEvents.mvpCopying, 0, 0, 0, 0);
      gmshfem::algebra::Vector< T_Scalar > g_local;
      for(unsigned long incre = 0; incre < formulation->algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = formulation->algebraicHelpers.myDoms[incre];

          for(auto itField = formulation->_interfaceFields.begin(); itField != formulation->_interfaceFields.end(); ++itField) {
            for(unsigned int j : itField->first->neighbors(idom)) {
              if(!(*itField->first).isDefined(idom, j)) {
                throw gmshfem::common::Exception("Field not defined :" + std::to_string(idom) + ", " + std::to_string(j) + " for " + itField->first->name());
              }
              auto &field = (*itField->first)(idom, j);
              gmshfem::algebra::Vector< T_Scalar > g_ij;
              field.getUnknownVector(g_ij, gmshfem::dofs::RawOrder::Hash);
              g_local.concatenate(g_ij);
            }
          }
      }
      VecCopy(g_local.getPetsc(), Y); // Y updated -> what is g_local ?

      if(IA) {
        VecAYPX(Y, -1., X);
      }
      PetscLogEventEnd(g_logEvents.mvpCopying, 0, 0, 0, 0);

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    int MatVectProductImplAlgebraic(Mat A, Vec X, Vec Y, bool IA)
    {
      PetscFunctionBegin;

      PetscLogEvent getSolution, vecScaleAfterSolution;
      PetscLogEventRegister("DDM MVP: getSolution", 0, &getSolution);
      PetscLogEventRegister("DDM MVP: VecScale after solution", 0, &vecScaleAfterSolution);

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      Formulation< T_Scalar > *formulation = nullptr;
      MatShellGetContext(A, (void **)&formulation);
      if (!formulation) {
        throw gmshfem::common::Exception("Formulation is null in MatVectProductImplAlgebraic.");
      }

      // Keep a map of all RHs for each owned subdomain
      PetscLogEventBegin(g_logEvents.mvpVolRHS, 0, 0, 0, 0);
      // It is our responsibility to destroy the vectors afterwards
      auto err = formulation->_fromPetscToAlgebraicRHS(X);
      if(err != PETSC_SUCCESS)
        throw gmshfem::common::Exception("Error in fromPetscToAlgebraicRHS");
      PetscLogEventEnd(g_logEvents.mvpVolRHS, 0, 0, 0, 0);

      static int MVPCount = 0;
      if(mpi::getMPIRank() == 0)
        gmshfem::msg::debug << "Doing MVP (algebraic) " << MVPCount++ << gmshfem::msg::endl;

      std::map<unsigned, Vec> sols;

      PetscLogEventBegin(g_logEvents.mvpSolve, 0, 0, 0, 0);
      
      if (formulation->_gpuBackendType != GPUBackendType::NONE){
        gmshfem::common::Options::instance()->verbose = innerVerbosity;
        formulation->_gpuBackend->solve();
        gmshfem::common::Options::instance()->verbose = outerVerbosity;
      } else {
      for(unsigned long incre = 0; incre < formulation->algebraicHelpers.myDoms.size(); ++incre) {
        unsigned long idom = formulation->algebraicHelpers.myDoms[incre];
          gmshfem::common::Options::instance()->verbose = innerVerbosity;
          //auto volumeRHS = localRHSs[idom];
            auto volumeRHS = formulation->algebraicHelpers.outgoingGVolume.at(idom);
          // For Vec we can put the solution into the RHS. Not true for MatSolve !
            KSPSolve(formulation->algebraicHelpers.subdomainSolvers[idom], volumeRHS, volumeRHS);
          VecScale(volumeRHS, -1.);
          sols[idom] = volumeRHS;
            
          gmshfem::common::Options::instance()->verbose = outerVerbosity;
      }
      }

      PetscLogEventEnd(g_logEvents.mvpSolve, 0, 0, 0, 0);

      MPI_Barrier(MPI_COMM_WORLD);

      PetscLogEventBegin(g_logEvents.mvpCopying, 0, 0, 0, 0);
      Vec local;
      if (formulation->_gpuBackendType == GPUBackendType::NONE){
      VecCreateSeq(MPI_COMM_SELF, formulation->algebraicHelpers.localGsize, &local);
      }

      if (formulation->_gpuBackendType == GPUBackendType::NONE || !formulation->_gpuBackend->usesSchur){ // The point of Schur is to only consider interface DOFs (so no need to scatter)
        if (formulation->_gpuBackendType != GPUBackendType::NONE){
          VecScatterBegin(formulation->algebraicHelpers.fromVolumeToInterfaceScatter, formulation->algebraicHelpers.superOutgoingGVolume, Y, INSERT_VALUES, SCATTER_FORWARD);
          VecScatterEnd(formulation->algebraicHelpers.fromVolumeToInterfaceScatter, formulation->algebraicHelpers.superOutgoingGVolume, Y, INSERT_VALUES, SCATTER_FORWARD);
        } else {
        for(unsigned long incre = 0; incre < formulation->algebraicHelpers.myDoms.size(); ++incre) {
          unsigned long idom = formulation->algebraicHelpers.myDoms[incre];
          VecScatterBegin(formulation->algebraicHelpers.fromVolumeToInterfaceScatters[idom], sols[idom], local, INSERT_VALUES, SCATTER_FORWARD);
          VecScatterEnd(formulation->algebraicHelpers.fromVolumeToInterfaceScatters[idom], sols[idom], local, INSERT_VALUES, SCATTER_FORWARD);
      }
      }
      } else { // Should just allocate Gread and Y on the same memory space imo
        VecCopy(formulation->algebraicHelpers.Gread, Y);
      }
      
      // Optim: scatter globally to distributed vec
      if (formulation->_gpuBackendType == GPUBackendType::NONE){
        VecCopy(local, Y);
        VecDestroy(&local);
      }
      if(IA) {
        VecAYPX(Y, -1., X);
      }
      PetscLogEventEnd(g_logEvents.mvpCopying, 0, 0, 0, 0);

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    int MatMatProductImpl(Mat A, Mat X, Mat Y, bool IA)
    {
      PetscFunctionBegin;
      PetscInt m, n;
      MatGetSize(X, &m, &n);

      Formulation< T_Scalar > *formulation = nullptr;
      gmshfem::msg::debug << "MMP of size " << m << " x " << n << gmshfem::msg::endl;
      MatShellGetContext(A, (void **)&formulation);
      if (!formulation) {
        throw gmshfem::common::Exception("Formulation is null in MatMatProductImpl.");
      }

      if (formulation->_gpuBackendType == GPUBackendType::NONE) {
        // SWAP: g_ij -> g_ji
        PetscCall(formulation->_invalidateGMatBuffer(n));
        PetscLogEventBegin(g_logEvents.algScatter, 0, 0, 0, 0);
        PetscCall(MatMatMult(formulation->algebraicHelpers.swapOperator, X,
                             formulation->algebraicHelpers.GMatBuffer ? MAT_REUSE_MATRIX : MAT_INITIAL_MATRIX,
                             PETSC_DEFAULT, &formulation->algebraicHelpers.GMatBuffer));
        PetscLogEventEnd(g_logEvents.algScatter, 0, 0, 0, 0);

        // SCATTER: RHS assembly -> solve -> vol-to-iface -> Y
        PetscCall(formulation->_scatterMultiRHS(formulation->algebraicHelpers.GMatBuffer, Y));

        // I - A
        if(IA) {
          PetscCall(MatAYPX(Y, -1., X, SAME_NONZERO_PATTERN));
        }
        PetscFunctionReturn(0);
      }

      const int outerVerbosity = gmshfem::common::Options::instance()->verbose;
      const int innerVerbosity = (outerVerbosity != 0 ? outerVerbosity - 1 : 0);

      // Host X (HPDDM, -ksp_view_final_residual) : temporary GPU copy, also used for Y = X - AX
      Mat xGPU = X;
      if(!isDeviceDense(X)) {
        PetscCall(deviceDenseLike(X, &xGPU));
        PetscCall(copyDense(X, xGPU));
      }

      PetscLogEventBegin(g_logEvents.mmpVolRHS, 0, 0, 0, 0);
      formulation->_fromPetscToAlgebraicMultiRHS(xGPU);
      PetscLogEventEnd(g_logEvents.mmpVolRHS, 0, 0, 0, 0);

      static int MVPCount = 0;
      if(mpi::getMPIRank() == 0)
        gmshfem::msg::debug << "Doing MMP (algebraic) " << MVPCount++ << gmshfem::msg::endl;

      PetscLogEventBegin(g_logEvents.mmpSolve, 0, 0, 0, 0);
      gmshfem::common::Options::instance()->verbose = innerVerbosity;
      formulation->_gpuBackend->solve();
      gmshfem::common::Options::instance()->verbose = outerVerbosity;
      PetscLogEventEnd(g_logEvents.mmpSolve, 0, 0, 0, 0);

      MPI_Barrier(MPI_COMM_WORLD);

      PetscLogEventBegin(g_logEvents.mmpCopying, 0, 0, 0, 0);
      // Y = X - AX on the GPU, then a single download if Y lives on the host
      Mat yGPU = Y;
      if(!isDeviceDense(Y)) PetscCall(deviceDenseLike(Y, &yGPU));
      // Schur : the interface output is superG itself, so Y = X - superG in one pass instead of a copy then MatAYPX
      PetscErrorCode fusedErr = PETSC_ERR_SUP;
      if(IA && formulation->_gpuBackend->usesSchur) {
        PetscInt mloc, ldy, ldx;
        PetscCall(MatGetLocalSize(yGPU, &mloc, nullptr));
        PetscCall(MatDenseGetLDA(yGPU, &ldy));
        PetscCall(MatDenseGetLDA(xGPU, &ldx));
        if(mloc == (PetscInt)formulation->algebraicHelpers.localGsize) {
          const PetscScalar *x, *g;
          PetscScalar *y;
          PetscMemType mx, my, mg;
          PetscCall(MatDenseGetArrayReadAndMemType(xGPU, &x, &mx));
          PetscCall(MatDenseGetArrayWriteAndMemType(yGPU, &y, &my));
          PetscCall(VecGetArrayReadAndMemType(formulation->algebraicHelpers.superG, &g, &mg));
          if(PetscMemTypeDevice(mx) && PetscMemTypeDevice(my) && PetscMemTypeDevice(mg))
            fusedErr = deviceAminusB(mloc, n, x, ldx, g, mloc, y, ldy);
          PetscCall(VecRestoreArrayReadAndMemType(formulation->algebraicHelpers.superG, &g));
          PetscCall(MatDenseRestoreArrayWriteAndMemType(yGPU, &y));
          PetscCall(MatDenseRestoreArrayReadAndMemType(xGPU, &x));
        }
      }
      if(fusedErr == PETSC_ERR_SUP) {
      formulation->_gpuBackend->scatterToInterface(yGPU);
    if(IA) {
        PetscCall(MatAYPX(yGPU, -1., xGPU, SAME_NONZERO_PATTERN));
      }
      }
      else PetscCall(fusedErr);
      if(yGPU != Y) {
        PetscCall(copyDense(yGPU, Y));
        PetscCall(MatDestroy(&yGPU));
      }
      if(xGPU != X) PetscCall(MatDestroy(&xGPU));
      PetscLogEventEnd(g_logEvents.mmpCopying, 0, 0, 0, 0);

      PetscFunctionReturn(0);
    }


    template class Formulation< std::complex< double > >;
    template class Formulation< std::complex< float > >;
    template int MatMatProductI_A< std::complex< double > >(Mat, Mat, Mat);
    template int MatMatProductI_A< std::complex< float > >(Mat, Mat, Mat);


  } // namespace problem


} // namespace gmshddm
