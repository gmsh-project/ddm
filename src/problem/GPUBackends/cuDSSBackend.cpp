#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "cuDSSBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <chrono>
#include <cstdlib>
#include <petsc.h>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <algorithm>

// Host RAM usage of this process, mirroring the accounting used in MagmaSchurBackend.
// Kept in an anonymous namespace : MagmaSchurBackend.cpp defines the same helper and both
// files end up in the same library.
namespace {

struct RAMInfo {
  double usedGB;
  double totalGB;
  double percent;
  double peakGB;
};

RAMInfo getRAMInfo() {
  // --- Get process RSS (current usage) and peak RSS (high-water mark) ---
  // VmHWM is maintained by the kernel itself as the max VmRSS ever reached by this process,
  // so it's a true measured peak, not a value sampled only at the points where we happen to print.
  long rssKB = 0;
  long peakKB = 0;
  {
      std::ifstream file("/proc/self/status");
      std::string line;
      while (std::getline(file, line)) {
          if (line.rfind("VmRSS:", 0) == 0) {
              sscanf(line.c_str(), "VmRSS: %ld kB", &rssKB);
          } else if (line.rfind("VmHWM:", 0) == 0) {
              sscanf(line.c_str(), "VmHWM: %ld kB", &peakKB);
          }
      }
  }

  // --- Get total system RAM ---
  long totalKB = 0;
  {
    std::ifstream file("/proc/meminfo");
    std::string line;
    while (std::getline(file, line)) {
      if (line.rfind("MemTotal:", 0) == 0) {
        sscanf(line.c_str(), "MemTotal: %ld kB", &totalKB);
        break;
      }
    }
  }

  RAMInfo info;
  info.usedGB  = rssKB  / (1024.0 * 1024.0);
  info.totalGB = totalKB / (1024.0 * 1024.0);
  info.percent = (totalKB > 0) ? (100.0 * rssKB / totalKB) : 0.0;
  info.peakGB  = peakKB / (1024.0 * 1024.0);
  return info;
}

// malloc'ed array that is not value-initialized (std::vector would zero it)
template <class T>
struct RawBuffer {
  std::unique_ptr<T[], void (*)(void *)> p;
  explicit RawBuffer(size_t n) : p(static_cast<T *>(std::malloc(std::max<size_t>(1, n) * sizeof(T))), std::free) {}
  T *data() const { return p.get(); }
  T &operator[](size_t i) const { return p[i]; }
};

} // anonymous namespace


namespace gmshddm 
{
  namespace problem 
  {
    // I'll go from the principle that cuDSS uses GPUMRES and sparseMult
    template< class T_Scalar >
    cuDSSBackend<T_Scalar>::cuDSSBackend(int MPI_RANK)
    {
      #ifdef HAVE_CUDSS
      _MPI_RANK = MPI_RANK;
      _totalNDom = 0;
      this->needsVolumeSizes = true;
      PetscDevice _device;
      // If we use cuDSS, we assume we use CUDA
      PetscDeviceCreate(PETSC_DEVICE_CUDA, PETSC_DECIDE, &_device);
      PetscDeviceView(_device, NULL);
      PetscInt myDeviceID;
      PetscDeviceGetDeviceId(_device, &myDeviceID); // If there is only one device, use it
      std::cout << "Rank " << _MPI_RANK << " using device " << myDeviceID << std::endl;
      // TODO How do I select the cuda device to use in cuDSS? -> Petsc calls cudaSetDevice internally, so I don't need to do it here (I think)

      cudaSetDevice(myDeviceID); // Just to be sure
      cudssStatus_t status;

      status = cudssCreate(&_cudssHandle);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to create handle with status: " + std::to_string(status));
      }

      // cuDSS only reads CUDSS_THREADING_LIB inside this call: without it the host part of the
      // analysis (reordering) stays single-threaded, whatever OMP_NUM_THREADS says.
      if (std::getenv("CUDSS_THREADING_LIB")) {
        status = cudssSetThreadingLayer(_cudssHandle, NULL);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to load the threading layer from CUDSS_THREADING_LIB with status: " + std::to_string(status));
        }
        std::cout << "cuDSSBackend : multi-threaded mode enabled (" << std::getenv("CUDSS_THREADING_LIB") << ")" << std::endl;
      }

      cudaError_t cudaStatus = cudaStreamCreate(&_stream);
      if (cudaStatus != cudaSuccess) {
        throw gmshfem::common::Exception("CUDA failed to create stream with status: " + std::to_string(cudaStatus));
      }

      status = cudssSetStream(_cudssHandle, _stream);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to set stream with status: " + std::to_string(status));
      }

      status = cudssConfigCreate(&_solverConfig);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to create config with status: " + std::to_string(status));
      }

      status = cudssDataCreate(_cudssHandle, &_solverData);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to create solver data with status: " + std::to_string(status));
      }

      // cuDSS replaces pivots below an absolute epsilon (1e-5 in float), which perturbs the small (mass-like) pivots of M.
      // GMSHDDM_CUDSS_PIVOT_EPS overrides our default (1e-12 in float, cuDSS's 1e-13 in double).
      {
        const bool isFloat = std::is_same_v<T_Scalar, float> || std::is_same_v<T_Scalar, std::complex<float>>;
        double eps = isFloat ? 1e-12 : 1e-13;
        if (const char *e = std::getenv("GMSHDDM_CUDSS_PIVOT_EPS")) eps = std::atof(e);
        const float epsF = (float)eps;
        status = isFloat ? cudssConfigSet(_solverConfig, CUDSS_CONFIG_PIVOT_EPSILON, (void *)&epsF, sizeof(epsF)) : cudssConfigSet(_solverConfig, CUDSS_CONFIG_PIVOT_EPSILON, (void *)&eps, sizeof(eps));
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to set the pivot epsilon with status: " + std::to_string(status));
        }
        std::cout << "cuDSSBackend : pivot epsilon " << eps << std::endl;
      }

      // GMSHDDM_CUDSS_REORDERING=amd|nd|colamd|default : the default reordering dominates the analysis.
      if (const char *e = std::getenv("GMSHDDM_CUDSS_REORDERING")) {
        const std::string r(e);
        cudssReorderingAlg_t alg = CUDSS_REORDERING_ALG_DEFAULT;
        if (r == "amd") alg = CUDSS_REORDERING_ALG_AMD;
        else if (r == "nd") alg = CUDSS_REORDERING_ALG_NESTED_DISSECTION;
        else if (r == "colamd") alg = CUDSS_REORDERING_ALG_COLAMD;
        else if (r != "default") throw gmshfem::common::Exception("GMSHDDM_CUDSS_REORDERING must be amd, nd, colamd or default, got " + r);
        status = cudssConfigSet(_solverConfig, CUDSS_CONFIG_REORDERING_ALG, &alg, sizeof(alg));
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to set the reordering algorithm with status: " + std::to_string(status));
        }
        std::cout << "cuDSSBackend : reordering algorithm " << r << std::endl;
      }

      // Accuracy tests (tracker #0031) : iterative refinement, pivoting strategy, matching
      {
        // Real-valued parameters : double in the docs, float tried if cuDSS refuses the size
        auto setReal = [&](cudssConfigParam_t p, double v, const char *what) {
          const float vf = (float)v;
          if (cudssConfigSet(_solverConfig, p, &v, sizeof(v)) != CUDSS_STATUS_SUCCESS &&
              cudssConfigSet(_solverConfig, p, (void *)&vf, sizeof(vf)) != CUDSS_STATUS_SUCCESS)
            throw gmshfem::common::Exception(std::string("cuDSS refused ") + what);
          std::cout << "cuDSSBackend : " << what << " " << v << std::endl;
        };
        auto setInt = [&](cudssConfigParam_t p, int v, const char *what) {
          if (cudssConfigSet(_solverConfig, p, &v, sizeof(v)) != CUDSS_STATUS_SUCCESS)
            throw gmshfem::common::Exception(std::string("cuDSS refused ") + what + " = " + std::to_string(v));
          std::cout << "cuDSSBackend : " << what << " " << v << std::endl;
        };
        if (const char *e = std::getenv("GMSHDDM_CUDSS_IR_STEPS")) {
          _irSteps = std::atoi(e);
          setInt(CUDSS_CONFIG_IR_N_STEPS, _irSteps, "iterative refinement steps");
        }
        if (const char *e = std::getenv("GMSHDDM_CUDSS_IR_TOL")) setReal(CUDSS_CONFIG_IR_TOL, std::atof(e), "iterative refinement tolerance");
        // auto|none|col|row|diagonal|block|bk (col/row : COLAMD reorderings only, diagonal/bk : symmetric, block : general)
        if (const char *e = std::getenv("GMSHDDM_CUDSS_PIVOT_TYPE")) {
          const std::string s(e);
          const std::vector<std::pair<std::string, cudssPivotType_t>> types = {{"auto", CUDSS_PIVOT_AUTO}, {"none", CUDSS_PIVOT_NONE}, {"col", CUDSS_PIVOT_GLOBAL_COL}, {"row", CUDSS_PIVOT_GLOBAL_ROW}, {"diagonal", CUDSS_PIVOT_DIAGONAL}, {"block", CUDSS_PIVOT_LOCAL_BLOCK}, {"bk", CUDSS_PIVOT_BUNCH_KAUFMAN}};
          auto it = std::find_if(types.begin(), types.end(), [&](const auto &t) { return t.first == s; });
          if (it == types.end()) throw gmshfem::common::Exception("GMSHDDM_CUDSS_PIVOT_TYPE must be auto, none, col, row, diagonal, block or bk, got " + s);
          cudssPivotType_t t = it->second;
          if (cudssConfigSet(_solverConfig, CUDSS_CONFIG_PIVOT_TYPE, &t, sizeof(t)) != CUDSS_STATUS_SUCCESS)
            throw gmshfem::common::Exception("cuDSS refused pivot type " + s);
          std::cout << "cuDSSBackend : pivot type " << s << std::endl;
        }
        if (const char *e = std::getenv("GMSHDDM_CUDSS_PIVOT_THRESHOLD")) setReal(CUDSS_CONFIG_PIVOT_THRESHOLD, std::atof(e), "pivot threshold");
        // default|scaled|static
        if (const char *e = std::getenv("GMSHDDM_CUDSS_PIVOT_EPS_ALG")) {
          const std::string s(e);
          cudssPivotEpsilonAlg_t a = CUDSS_PIVOT_EPSILON_ALG_DEFAULT;
          if (s == "scaled") a = CUDSS_PIVOT_EPSILON_ALG_SCALED;
          else if (s == "static") a = CUDSS_PIVOT_EPSILON_ALG_STATIC;
          else if (s != "default") throw gmshfem::common::Exception("GMSHDDM_CUDSS_PIVOT_EPS_ALG must be default, scaled or static, got " + s);
          if (cudssConfigSet(_solverConfig, CUDSS_CONFIG_PIVOT_EPSILON_ALG, &a, sizeof(a)) != CUDSS_STATUS_SUCCESS)
            throw gmshfem::common::Exception("cuDSS refused pivot epsilon algorithm " + s);
          std::cout << "cuDSSBackend : pivot epsilon algorithm " << s << std::endl;
        }
        // cudssMatchingAlg_t value : 0 none, 1-5 explicit algorithm, 6 auto
        if (const char *e = std::getenv("GMSHDDM_CUDSS_MATCHING")) setInt(CUDSS_CONFIG_MATCHING_ALG, std::atoi(e), "matching algorithm");
      }

      // Enable hybrid memory mode if the environment variable GMSHDDM_CUDSS_HYBRID is set to a non-zero value. This allows cuDSS to use both device and host memory, which can be useful for larger problems that exceed the device memory limit.
      if(const char *e = std::getenv("GMSHDDM_CUDSS_HYBRID")) {
        _hybridMemoryMode = (std::atoi(e) != 0);
      }

      if(_hybridMemoryMode) {
        int hybridOn = 1;
        status = cudssConfigSet(_solverConfig, CUDSS_CONFIG_HYBRID_MEMORY_MODE, &hybridOn, sizeof(hybridOn));
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to enable hybrid memory mode with status: " + std::to_string(status));
        }

        // Optional hard cap on what cuDSS may use on the device, in GB. Left unset, cuDSS
        // picks a limit from the GPU properties -- its own docs warn that heuristic can
        // underestimate driver overhead, so set it explicitly when sharing a GPU between ranks.
        if(const char *e = std::getenv("GMSHDDM_CUDSS_HYBRID_DEVICE_LIMIT_GB")) {
          const double gb = std::atof(e);
          if(gb > 0.0) {
            _hybridDeviceLimitBytes = static_cast<long long>(gb * 1024.0 * 1024.0 * 1024.0);
          }
        }

        std::cout << "Rank " << _MPI_RANK << " : cuDSS hybrid memory mode ENABLED";
        if(_hybridDeviceLimitBytes > 0) {
          std::cout << " (device memory limit : " << _hybridDeviceLimitBytes / (1024.0 * 1024.0 * 1024.0) << " GB)";
        }
        else {
          std::cout << " (device memory limit : cuDSS internal heuristic)";
        }
        std::cout << std::endl;
      }

      #endif // HAVE_CUDSS
    }

    template< class T_Scalar >
    cuDSSBackend<T_Scalar>::~cuDSSBackend()
    {
      // Free memory
      #ifdef HAVE_CUDSS
      #ifdef USE_CUDA
      if (_dGatherIdx) cudaFree(_dGatherIdx);
      #endif
      #endif // HAVE_CUDSS
    }

    template< class T_Scalar >
    bool cuDSSBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else

      // This code only works if PetscInt is 32bit -> TODO replace all ints with GmshfemPetscInt
      static_assert(std::is_same_v<GmshfemPetscInt, int>,
                    "cuDSSBackend hardcodes sizeof(int) for the CSR offsets/columns and for the "
                    "_m/_n/_nnz arrays: rebuild with 32-bit PetscInt or widen those to GmshfemPetscInt");

      gmshfem::common::Timer timer;
      timer.tick();
      // No need to pad the matrix size since cuDSS allows for non-unifrorm matrix sizes
      this->_numMatrices = _mats.size();
      _ids = new unsigned[this->_numMatrices];
      _vectorSize = new unsigned[this->_numMatrices];
      _m = new int[this->_numMatrices];
      _n = new int[this->_numMatrices];
      _nnz = new int[this->_numMatrices];
      _nrhs = new int[this->_numMatrices];

      size_t position = 0;
      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      // Raw CSR of every local matrix (PETSc calls stay serial, the loops below are threaded)
      const size_t nMat = this->_numMatrices;
      std::vector<const PetscInt*> IA(nMat), JA(nMat);
      std::vector<PetscScalar*> VA(nMat);
      double mean_fill = 0.0;
      _mv.assign(nMat, 0);
      _ms.assign(nMat, 0);
      for (size_t i = 0; i < nMat; i++){
        // Read the CSR triple straight off the PETSc Mat, which was built by gmshfem aliasing
        // the MatrixFactory arrays (see MatrixFactory::getPetsc()) -- no MatrixCRS deep copy
        // exists on this path.
        Mat matrixPETSC = _mats[_ids[i]];
        PetscInt nrows, ncols;
        PetscBool done;
        MatGetSize(matrixPETSC, &nrows, &ncols);
        MatSeqAIJGetArray(matrixPETSC, &VA[i]);
        MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &IA[i], &JA[i], &done);
        mean_fill += static_cast<double>(IA[i][nrows]) / static_cast<double>(nrows*ncols);
        _m[i] = static_cast<int>(nrows);
        _nnz[i] = static_cast<int>(IA[i][nrows]);
        _nrhs[i] = static_cast<int>(_numRhs); // Set again in uploadLocalSystemRHS
        // Volume unknowns come first
        auto it = indices.find(_ids[i]);
        _mv[i] = (int)(it == indices.end() ? 0 : std::min<PetscInt>(nrows, it->second));
        _ms[i] = _m[i] - _mv[i];
      }

      // The block LU needs the (volume, interface) block to be empty, and both blocks non-empty
      std::vector<size_t> rowOff(nMat + 1, 0);
      for (size_t i = 0; i < nMat; i++) rowOff[i + 1] = rowOff[i] + _m[i];
      std::vector<int> nnzC(nMat, 0), nnzM(nMat, 0), nnzCLow(nMat, 0), nnzMLow(nMat, 0);
      std::vector<PetscInt> lRowCount(rowOff.back(), 1); // Empty rows of L keep an explicit zero
      size_t nnzVolItf = 0;
      int emptyBlock = 0;
      #pragma omp parallel for schedule(dynamic) reduction(+:nnzVolItf) reduction(|:emptyBlock)
      for (size_t i = 0; i < nMat; i++){
        const int nv = _mv[i], n = _m[i];
        const PetscInt *ia = IA[i], *ja = JA[i];
        emptyBlock |= nv == 0 || nv == n;
        int c = 0, mm = 0, cLow = 0, mLow = 0;
        for (int r = 0; r < nv; ++r)
          for (PetscInt k = ia[r]; k < ia[r + 1]; ++k) {
            if (ja[k] < nv) { c++; cLow += ja[k] <= r; }
            else if (VA[i][k] != PetscScalar(0)) nnzVolItf++;
          }
        for (int r = nv; r < n; ++r) {
          PetscInt l = 0;
          for (PetscInt k = ia[r]; k < ia[r + 1]; ++k) {
            (ja[k] >= nv ? mm : l)++;
            mLow += ja[k] >= nv && ja[k] <= r;
          }
          lRowCount[rowOff[i] + r] = std::max<PetscInt>(1, l);
        }
        nnzC[i] = c;
        nnzM[i] = mm;
        nnzCLow[i] = cLow;
        nnzMLow[i] = mLow;
      }
      _blockLU = nnzVolItf == 0 && !emptyBlock && !(std::getenv("GMSHDDM_CUDSS_FULL_LU") && std::atoi(std::getenv("GMSHDDM_CUDSS_FULL_LU")));
      gmshfem::msg::info << "cuDSSBackend : block LU " << (_blockLU ? "on" : "off") << " (" << nnzVolItf << " nonzeros in the (volume, interface) blocks)" << gmshfem::msg::endl;
      // GMSHDDM_CUDSS_SYMMETRIC=1 : LDL^T of C and M (complex symmetric, lower triangle only), as MUMPS SYM=2 on CPU.
      // The full matrix [C 0; L M] is not symmetric : block LU only.
      const bool sym = _blockLU && std::getenv("GMSHDDM_CUDSS_SYMMETRIC") && std::atoi(std::getenv("GMSHDDM_CUDSS_SYMMETRIC"));
      _symmetric = sym;
      gmshfem::msg::info << "cuDSSBackend : " << (sym ? "symmetric LDL^T (lower triangle)" : "general LU") << " for the subdomain blocks" << gmshfem::msg::endl;

      mean_fill /= static_cast<double>(nMat);
      std::cout << "Mean fill of the matrices : " << mean_fill * 100 << " %" << std::endl;

      this->_lda = this->_lda / this->_numMatrices; // Average size of the matrices

      // One contiguous CSR per batch (full matrix, or C and M), one device allocation per array
      const int nBatches = _blockLU ? 2 : 1;
      // cuDSS keeps the address of the nnz arrays : they must outlive this call
      _blockNnz.assign(nBatches, std::vector<int>(nMat));
      std::vector<int*> batchRows(nBatches);
      std::vector<std::vector<size_t>> offPos(nBatches, std::vector<size_t>(nMat + 1, 0)), nzPos(nBatches, std::vector<size_t>(nMat + 1, 0));
      for (int b = 0; b < nBatches; ++b) {
        batchRows[b] = !_blockLU ? _m : (b == 0 ? _mv.data() : _ms.data());
        for (size_t i = 0; i < nMat; i++) {
          _blockNnz[b][i] = !_blockLU ? _nnz[i] : (b == 0 ? (sym ? nnzCLow[i] : nnzC[i]) : (sym ? nnzMLow[i] : nnzM[i]));
          offPos[b][i + 1] = offPos[b][i] + batchRows[b][i] + 1;
          nzPos[b][i + 1] = nzPos[b][i] + _blockNnz[b][i];
        }
      }
      // Uninitialized : zeroing them first cost more than filling them, and the threaded fill touches them first
      std::vector<RawBuffer<int>> hOff, hCol;
      std::vector<RawBuffer<Cuda_Scalar>> hVal;
      std::vector<size_t> nOff(nBatches), nNz(nBatches);
      for (int b = 0; b < nBatches; ++b) {
        nOff[b] = offPos[b][nMat];
        nNz[b] = std::max<size_t>(1, nzPos[b][nMat]);
        hOff.emplace_back(nOff[b]);
        hCol.emplace_back(nNz[b]);
        hVal.emplace_back(nNz[b]);
      }

      // Global L (m_total x m_total) : L blocks at (interface rows, volume columns)
      std::vector<PetscInt> lI;
      RawBuffer<PetscInt> lJ(0);
      RawBuffer<PetscScalar> lV(0);
      if (_blockLU) {
        lI.assign(rowOff.back() + 1, 0);
        for (size_t r = 0; r < rowOff.back(); ++r) lI[r + 1] = lI[r] + lRowCount[r];
        lJ = RawBuffer<PetscInt>(lI.back());
        lV = RawBuffer<PetscScalar>(lI.back());
      }

      #pragma omp parallel for schedule(dynamic)
      for (size_t i = 0; i < nMat; i++){
        const int nv = _mv[i], n = _m[i];
        const PetscInt *ia = IA[i], *ja = JA[i];
        const Cuda_Scalar *v = reinterpret_cast<const Cuda_Scalar*>(VA[i]);
        if (!_blockLU) {
          std::copy(ia, ia + n + 1, hOff[0].data() + offPos[0][i]);
          std::copy(ja, ja + ia[n], hCol[0].data() + nzPos[0][i]);
          std::copy(v, v + ia[n], hVal[0].data() + nzPos[0][i]);
          continue;
        }
        // C : volume rows and columns (explicit zeros of the empty block dropped)
        int *off = hOff[0].data() + offPos[0][i], *col = hCol[0].data() + nzPos[0][i];
        Cuda_Scalar *val = hVal[0].data() + nzPos[0][i];
        int c = 0;
        off[0] = 0;
        for (int r = 0; r < nv; ++r) {
          for (PetscInt k = ia[r]; k < ia[r + 1]; ++k)
            if (ja[k] < nv && (!sym || ja[k] <= r)) { col[c] = (int)ja[k]; val[c++] = v[k]; }
          off[r + 1] = c;
          const size_t g = rowOff[i] + r;
          lJ[lI[g]] = (PetscInt)g;
          lV[lI[g]] = 0.;
        }
        // M : interface rows and columns, shifted ; the rest of these rows goes to L
        off = hOff[1].data() + offPos[1][i]; col = hCol[1].data() + nzPos[1][i]; val = hVal[1].data() + nzPos[1][i];
        c = 0;
        off[0] = 0;
        for (int r = nv; r < n; ++r) {
          const size_t g = rowOff[i] + r;
          PetscInt l = lI[g];
          for (PetscInt k = ia[r]; k < ia[r + 1]; ++k) {
            if (ja[k] >= nv) { if (!sym || ja[k] <= r) { col[c] = (int)(ja[k] - nv); val[c++] = v[k]; } }
            else { lJ[l] = (PetscInt)(rowOff[i] + ja[k]); lV[l++] = VA[i][k]; }
          }
          if (l == lI[g]) { lJ[l] = (PetscInt)g; lV[l] = 0.; }
          off[r - nv + 1] = c;
        }
      }

      for (size_t i = 0; i < nMat; i++){
        PetscInt nrows;
        PetscBool done;
        MatRestoreRowIJ(_mats[_ids[i]], 0, PETSC_FALSE, PETSC_FALSE, &nrows, &IA[i], &JA[i], &done);
        MatSeqAIJRestoreArray(_mats[_ids[i]], &VA[i]);
      }

      cudssStatus_t status;
      cudssDataType_t indexType = (std::is_same_v<GmshfemPetscInt, int>) ? CUDSS_R_32I : CUDSS_R_64I;
      cudssDataType_t valueType = (std::is_same_v<T_Scalar, std::complex<double>>) ? CUDSS_C_64F : CUDSS_C_32F;

      auto createBatch = [&](int b, cudssMatrix_t* A) {
        int *dOff, *dCol;
        Cuda_Scalar *dVal;
        cudaMalloc(&dOff, nOff[b] * sizeof(int));
        cudaMalloc(&dCol, nNz[b] * sizeof(int));
        cudaMalloc(&dVal, nNz[b] * sizeof(Cuda_Scalar));
        cudaMemcpy(dOff, hOff[b].data(), nOff[b] * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dCol, hCol[b].data(), nNz[b] * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dVal, hVal[b].data(), nNz[b] * sizeof(Cuda_Scalar), cudaMemcpyHostToDevice);
        // Arrays of device pointers, first on the host then on the device
        std::vector<int*> pOff(nMat), pCol(nMat);
        std::vector<Cuda_Scalar*> pVal(nMat);
        for (size_t i = 0; i < nMat; i++) {
          pOff[i] = dOff + offPos[b][i];
          pCol[i] = dCol + nzPos[b][i];
          pVal[i] = dVal + nzPos[b][i];
        }
        void **batch_csr_offsets_d = NULL;
        void **batch_csr_columns_d = NULL;
        void **batch_csr_values_d = NULL;
        cudaMalloc(&batch_csr_offsets_d, nMat * sizeof(int*));
        cudaMalloc(&batch_csr_columns_d, nMat * sizeof(int*));
        cudaMalloc(&batch_csr_values_d, nMat * sizeof(Cuda_Scalar*));
        cudaMemcpy(batch_csr_offsets_d, pOff.data(), nMat * sizeof(int*), cudaMemcpyHostToDevice);
        cudaMemcpy(batch_csr_columns_d, pCol.data(), nMat * sizeof(int*), cudaMemcpyHostToDevice);
        cudaMemcpy(batch_csr_values_d, pVal.data(), nMat * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);
        status = cudssMatrixCreateBatchCsr(A, nMat, batchRows[b], batchRows[b], _blockNnz[b].data(), batch_csr_offsets_d, NULL, batch_csr_columns_d, batch_csr_values_d, indexType, indexType, valueType, sym ? CUDSS_MTYPE_SYMMETRIC : CUDSS_MTYPE_GENERAL, sym ? CUDSS_MVIEW_LOWER : CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to create batch matrix A with status: " + std::to_string(status));
        }
      };

      if (!_blockLU) {
        createBatch(0, &_A);
      }
      else {
        createBatch(0, &_AC);
        createBatch(1, &_AM);
        status = cudssDataCreate(_cudssHandle, &_solverDataM);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to create solver data with status: " + std::to_string(status));
        }
        // Explicit zeros on the empty rows : PETSc's cuSPARSE SpMM does not support compressed rows
        const PetscInt M = (PetscInt)rowOff.back();
        // PETSc keeps the host arrays (no copy) : they live as long as the backend
        _lI = std::move(lI);
        _lJ = std::move(lJ.p);
        _lV = std::move(lV.p);
        MatCreateSeqAIJWithArrays(PETSC_COMM_SELF, M, M, _lI.data(), _lJ.get(), _lV.get(), &_Lmat);
        MatConvert(_Lmat, MATSEQAIJCUSPARSE, MAT_INPLACE_MATRIX, &_Lmat);
      }
      
      timer.tock();

      // Same line as the other backends (read by the paper's extractors)
      size_t internalDofs = 0, interfaceDofs = 0;
      for (size_t i = 0; i < nMat; i++){
        internalDofs += _mv[i];
        interfaceDofs += _ms[i];
      }
      gmshfem::msg::info << "Physical DOFs : "<< internalDofs - 0.5 * interfaceDofs << " Internal DOFs : " << internalDofs << " Interface DOFs : " << interfaceDofs << gmshfem::msg::endl;

      gmshfem::msg::info << "uploadLocalSystemMatrices executed in " << timer << " s" << gmshfem::msg::endl;
      return true;

      #endif
      return false;
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _m_total, (PetscScalar*)_batch_x_values_d, &outgoingGVolumeVec);
      _outgoingGVolumeVec = &outgoingGVolumeVec;
      size_t position = 0;
      for (size_t i = 0; i < this->_numMatrices; i++){
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _m[i], (PetscScalar*)_batch_x_values_d + position, &outgoingGVolumes[_ids[i]]);
        position += _m[i]; // I don't have to multiply by sizeof(Cuda_Scalar) because I cast the pointer to (PetscScalar*)
      }
      std::cout << "cuDSSBackend::createOutgoingGVolumes : outgoingGVolumeVec created with size " << _m_total << " and position " << position << std::endl;

      IS superInterfaceIndices;
      IS superShiftedIdentity;
      Vec localGout;
      std::vector<PetscInt> interfIndices;
      std::vector<PetscInt> shiftedIndices;
      VecCreateSeqCUDA(MPI_COMM_SELF, localGsize, &localGout);

      position = 0;
      for (size_t i = 0; i < this->_numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++)
          interfIndices.push_back(indices[j] + position);
        ISRestoreIndices(currentInterface, &indices);

        IS currentShift = _shiftedIdentity[_ids[i]];
        ISGetIndices(currentShift, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++)
          shiftedIndices.push_back(indices[j]);
        ISRestoreIndices(currentShift, &indices);

        ISDestroy(&currentInterface);
        ISDestroy(&currentShift);
        position += _m[i];

      }

      ISCreateGeneral(MPI_COMM_SELF, interfIndices.size(), interfIndices.data(), PETSC_COPY_VALUES, &superInterfaceIndices);
      ISCreateGeneral(MPI_COMM_SELF, shiftedIndices.size(), shiftedIndices.data(), PETSC_COPY_VALUES, &superShiftedIdentity);
      _interfIndices = std::move(interfIndices);
      _shiftedIndices = std::move(shiftedIndices);
      _localGsize = localGsize;

      VecScatterCreate(outgoingGVolumeVec, superInterfaceIndices, localGout, superShiftedIdentity, &fromVolumeToInterfaceScatter);

      ISDestroy(&superInterfaceIndices);
      ISDestroy(&superShiftedIdentity);

      timer.tock();
      gmshfem::msg::info << "createOutgoingGVolumes executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }
    
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::setNumRhs(unsigned numRhs)
    {
      _numRhs = numRhs;
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      // The PETSc wrappers alias the cuDSS buffers, so both scalar types must match
      if constexpr(sizeof(PetscScalar) != sizeof(Cuda_Scalar)) {
        throw gmshfem::common::Exception("cuDSSBackend : PetscScalar and the formulation scalar type differ, not supported");
      }
      gmshfem::common::Timer timer;
      timer.tick();
      _numRhs = numRhs;

      // X is a single dense m_total x numRhs (ld = m_total) : column c of subdomain i starts at c*m_total + rowOff_i.
      // Column 0 is then exactly the single RHS layout, and a SpMM on _sparseFullMatrix writes straight into it.
      _rowOffsets.assign(this->_numMatrices + 1, 0);
      _ldX.assign(this->_numMatrices, static_cast<int>(_m_total));
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        _rowOffsets[i + 1] = _rowOffsets[i] + _m[i];
        _nrhs[i] = static_cast<int>(_numRhs);
      }
      if (_rowOffsets.back() != _m_total) {
        throw gmshfem::common::Exception("cuDSSBackend::uploadLocalSystemRHS : sum of the subdomain sizes (" + std::to_string(_rowOffsets.back()) + ") differs from m_total (" + std::to_string(_m_total) + ")");
      }

      _batch_x_pointers_h = new Cuda_Scalar*[this->_numMatrices];
      _batch_x_pointers_d = NULL;
      cudaMalloc(&_batch_x_pointers_d, this->_numMatrices * sizeof(Cuda_Scalar*));
      cudaMalloc(&_batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * sizeof(Cuda_Scalar));
      std::cout << "m_total = " << _m_total << ", numRhs = " << _numRhs << std::endl;

      for (size_t i = 0; i < this->_numMatrices; ++i) {
        _batch_x_pointers_h[i] = (Cuda_Scalar*) _batch_x_values_d + _rowOffsets[i];
        Mat matrix = _rhs.at(_ids[i]);
        PetscInt m, n, lda;
        MatGetSize(matrix, &m, &n);
        MatDenseGetLDA(matrix, &lda);
        if (m != _m[i] || n != static_cast<PetscInt>(_numRhs)) {
          throw gmshfem::common::Exception("cuDSSBackend::uploadLocalSystemRHS : RHS of subdomain " + std::to_string(_ids[i]) + " is " + std::to_string(m) + " x " + std::to_string(n) + ", expected " + std::to_string(_m[i]) + " x " + std::to_string(_numRhs));
        }
        const PetscScalar *array;
        MatDenseGetArrayRead(matrix, &array);
        cudaMemcpy2D(_batch_x_pointers_h[i], (size_t)_m_total * sizeof(Cuda_Scalar),
                     array, (size_t)lda * sizeof(PetscScalar),
                     (size_t)m * sizeof(Cuda_Scalar), (size_t)n, cudaMemcpyHostToDevice);
        MatDenseRestoreArrayRead(matrix, &array);
      }
      cudaMemcpy(_batch_x_pointers_d, _batch_x_pointers_h, this->_numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);

      cudssDataType_t valueType = (std::is_same_v<T_Scalar, std::complex<double>>) ? CUDSS_C_64F : CUDSS_C_32F;
      cudssStatus_t status = cudssMatrixCreateBatchDn(&_X, this->_numMatrices, _m, _nrhs, _ldX.data(), _batch_x_pointers_d, CUDSS_R_32I, valueType, CUDSS_LAYOUT_COL_MAJOR);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to create batch matrix X with status: " + std::to_string(status));
      }
      if (_blockLU) {
        // Same X : the volume rows of subdomain i for C, its interface rows for M
        if (_XC) cudssMatrixDestroy(_XC);
        if (_XM) cudssMatrixDestroy(_XM);
        status = cudssMatrixCreateBatchDn(&_XC, this->_numMatrices, _mv.data(), _nrhs, _ldX.data(), _batch_x_pointers_d, CUDSS_R_32I, valueType, CUDSS_LAYOUT_COL_MAJOR);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to create batch matrix XC with status: " + std::to_string(status));
        }
        _batch_xm_pointers_h = new Cuda_Scalar*[this->_numMatrices];
        for (size_t i = 0; i < this->_numMatrices; ++i) _batch_xm_pointers_h[i] = _batch_x_pointers_h[i] + _mv[i];
        cudaMalloc(&_batch_xm_pointers_d, this->_numMatrices * sizeof(Cuda_Scalar*));
        cudaMemcpy(_batch_xm_pointers_d, _batch_xm_pointers_h, this->_numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);
        status = cudssMatrixCreateBatchDn(&_XM, this->_numMatrices, _ms.data(), _nrhs, _ldX.data(), _batch_xm_pointers_d, CUDSS_R_32I, valueType, CUDSS_LAYOUT_COL_MAJOR);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to create batch matrix XM with status: " + std::to_string(status));
        }
      }
      _rhsFull = _X;
      _rhsC = _XC;
      _rhsM = _XM;
      if (_irSteps > 0) {
        // Same layout as X, in its own buffer
        const size_t total = (size_t)_m_total * (size_t)_numRhs;
        if (!_batch_b_values_d) cudaMalloc(&_batch_b_values_d, total * sizeof(Cuda_Scalar));
        std::vector<Cuda_Scalar*> bPtr(this->_numMatrices), bmPtr(this->_numMatrices);
        for (size_t i = 0; i < this->_numMatrices; ++i) {
          bPtr[i] = (Cuda_Scalar*)_batch_b_values_d + _rowOffsets[i];
          bmPtr[i] = bPtr[i] + (_blockLU ? _mv[i] : 0);
        }
        if (!_batch_b_pointers_d) cudaMalloc(&_batch_b_pointers_d, this->_numMatrices * sizeof(Cuda_Scalar*));
        if (!_batch_bm_pointers_d) cudaMalloc(&_batch_bm_pointers_d, this->_numMatrices * sizeof(Cuda_Scalar*));
        cudaMemcpy(_batch_b_pointers_d, bPtr.data(), this->_numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);
        cudaMemcpy(_batch_bm_pointers_d, bmPtr.data(), this->_numMatrices * sizeof(Cuda_Scalar*), cudaMemcpyHostToDevice);
        for (cudssMatrix_t *b : {&_Bfull, &_BC, &_BM}) if (*b) { cudssMatrixDestroy(*b); *b = nullptr; }
        status = cudssMatrixCreateBatchDn(&_Bfull, this->_numMatrices, _m, _nrhs, _ldX.data(), _batch_b_pointers_d, CUDSS_R_32I, valueType, CUDSS_LAYOUT_COL_MAJOR);
        if (status == CUDSS_STATUS_SUCCESS && _blockLU) status = cudssMatrixCreateBatchDn(&_BC, this->_numMatrices, _mv.data(), _nrhs, _ldX.data(), _batch_b_pointers_d, CUDSS_R_32I, valueType, CUDSS_LAYOUT_COL_MAJOR);
        if (status == CUDSS_STATUS_SUCCESS && _blockLU) status = cudssMatrixCreateBatchDn(&_BM, this->_numMatrices, _ms.data(), _nrhs, _ldX.data(), _batch_bm_pointers_d, CUDSS_R_32I, valueType, CUDSS_LAYOUT_COL_MAJOR);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to create the refinement RHS matrices with status: " + std::to_string(status));
        }
        _rhsFull = _Bfull;
        _rhsC = _BC;
        _rhsM = _BM;
        std::cout << "cuDSSBackend : out-of-place solves for iterative refinement (" << total * sizeof(Cuda_Scalar) / (1024.0 * 1024.0) << " MiB)" << std::endl;
      }

      // PETSc views on the whole of X (SpMM output, scaling, blocked scatter)
      if (_Xmat) {
        MatDestroy(&_Xmat);
      }
      if (_XallVec) {
        VecDestroy(&_XallVec);
      }
      // _XMat is the petsc mat view of the whole X "array" (m_total x numRhs, col-major), _XallVec is the petsc vec view of the same array (m_total*numRhs)
      MatCreateSeqDenseCUDA(PETSC_COMM_SELF, _m_total, _numRhs, (PetscScalar*)_batch_x_values_d, &_Xmat);
      MatAssemblyBegin(_Xmat, MAT_FINAL_ASSEMBLY);
      MatAssemblyEnd(_Xmat, MAT_FINAL_ASSEMBLY);
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, (PetscInt)(_m_total * _numRhs), (PetscScalar*)_batch_x_values_d, &_XallVec);
      if (_blockLU) {
        // T = L X, then X -= T between the two solves
        if (_Tmat) MatDestroy(&_Tmat);
        if (_TallVec) VecDestroy(&_TallVec);
        if (_batch_t_values_d) cudaFree(_batch_t_values_d);
        cudaMalloc(&_batch_t_values_d, (size_t)_m_total * (size_t)_numRhs * sizeof(Cuda_Scalar));
        MatCreateSeqDenseCUDA(PETSC_COMM_SELF, _m_total, _numRhs, (PetscScalar*)_batch_t_values_d, &_Tmat);
        MatAssemblyBegin(_Tmat, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(_Tmat, MAT_FINAL_ASSEMBLY);
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, (PetscInt)(_m_total * _numRhs), (PetscScalar*)_batch_t_values_d, &_TallVec);
        _lProductReady = false;
      }

      // The SpMM symbolic needs superG's array : done by the first updateFactRHS
      _multiProductReady = false;
      if (_Gmat) {
        MatDestroy(&_Gmat);
      }

      timer.tock();
      gmshfem::msg::info << "uploadLocalSystemRHS executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      gmshfem::msg::info << "uploadMultiplicationRHS executed in 0.0 s" << gmshfem::msg::endl;
      throw gmshfem::common::Exception("cuDSS uses sparse mult and gpumres so this function is not used");
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      gmshfem::msg::info << "uploadMultiplicationRHS executed in 0.0 s" << gmshfem::msg::endl;
      // Mult RHS -> TODO

      #endif
    }
    
    // Column 0 only : this is the single RHS path
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        Vec vector = _whereToPutIt.at(_ids[i]);
        PetscInt n;
        PetscScalar *array;
        VecGetLocalSize(vector, &n);
        VecGetArrayWrite(vector, &array);
        cudaMemcpy(array, (Cuda_Scalar*) _batch_x_values_d + _rowOffsets[i], (size_t)std::min<PetscInt>(n, _m[i]) * sizeof(Cuda_Scalar), cudaMemcpyDeviceToHost);
        VecRestoreArrayWrite(vector, &array);
      }
      timer.tock();
      gmshfem::msg::info << "getSolution executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        Mat matrix = _whereToPutIt.at(_ids[i]);
        PetscInt m, n, lda;
        MatGetSize(matrix, &m, &n);
        MatDenseGetLDA(matrix, &lda);
        m = std::min<PetscInt>(m, _m[i]);
        n = std::min<PetscInt>(n, _numRhs);
        PetscScalar *array;
        MatDenseGetArrayWrite(matrix, &array);
        cudaMemcpy2D(array, (size_t)lda * sizeof(PetscScalar),
                     (Cuda_Scalar*) _batch_x_values_d + _rowOffsets[i], (size_t)_m_total * sizeof(Cuda_Scalar),
                     (size_t)m * sizeof(Cuda_Scalar), (size_t)n, cudaMemcpyDeviceToHost);
        MatDenseRestoreArrayWrite(matrix, &array);
      }
      timer.tock();
      gmshfem::msg::info << "getSolution executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::scatterToInterface(Mat Y)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      PetscInt mloc, ncols, lda;
      MatGetLocalSize(Y, &mloc, nullptr);
      MatGetSize(Y, nullptr, &ncols);
      MatDenseGetLDA(Y, &lda);
      if (mloc != (PetscInt)_localGsize || ncols != (PetscInt)_numRhs || lda != mloc) {
        throw gmshfem::common::Exception("cuDSSBackend::scatterToInterface : Y local block is " + std::to_string(mloc) + " x " + std::to_string(ncols) + " (lda " + std::to_string(lda) + "), expected " + std::to_string(_localGsize) + " x " + std::to_string(_numRhs));
      }

      auto logPath = [this](int path, uintptr_t x, uintptr_t y) {
        if (path == _scatterPath) return;
        _scatterPath = path;
        static const char *names[] = {"VecScatter (targets not in order)", "device gather", "VecScatter (arrays not 16-byte aligned)"};
        gmshfem::msg::info << "cuDSSBackend::scatterToInterface : " << names[path] << ", X % 16 = " << (x % 16) << ", Y % 16 = " << (y % 16) << gmshfem::msg::endl;
      };
      (void)logPath;
      #ifdef USE_CUDA
      // In this case we can sometime do a gather instead of a scatter, since the destination values are a subset of the values in the source vector
      // and more importantly, follow the same order.
      // We have somthing like this : X : 1 5 8 4 3 6 8 4 4 4 and we want Y : 1 5 8 4 3 6, so we can just gather the first 6 values of X and put them in Y, instead of scattering the 6 values of X to Y
      // which is measurably slower in this case since it is designed for the general case 
      if (_gatherMode < 0) setupGather();
      if (_gatherMode == 1) {
        PetscScalar *yArray;
        PetscMemType memType;
        MatDenseGetArrayWriteAndMemType(Y, &yArray, &memType);
        const PetscScalar *xArray = nullptr;
        if (PetscMemTypeDevice(memType)) VecCUDAGetArrayRead(_XallVec, &xArray);
        // cusparseGather needs 16-byte aligned arrays: a single-column Y of the multi-RHS path (-blockSolve) is only 8-byte aligned
        const bool aligned = xArray && reinterpret_cast<uintptr_t>(yArray) % 16 == 0 && reinterpret_cast<uintptr_t>(xArray) % 16 == 0;
        logPath(aligned ? 1 : 2, reinterpret_cast<uintptr_t>(xArray), reinterpret_cast<uintptr_t>(yArray));
        if (aligned) {
          PetscErrorCode err = gpuGatherVec(xArray, (size_t)_m_total * _numRhs, _dGatherIdx, yArray, (size_t)mloc * ncols);
          VecCUDARestoreArrayRead(_XallVec, &xArray);
          MatDenseRestoreArrayWriteAndMemType(Y, &yArray);
          if (err) throw gmshfem::common::Exception("cuDSSBackend::scatterToInterface : device gather failed");
          return;
        }
        if (xArray) VecCUDARestoreArrayRead(_XallVec, &xArray);
        MatDenseRestoreArrayWriteAndMemType(Y, &yArray);
      }
      #endif

      if (!_blockedToInterfaceScatter) {
        // Column c : X rows shifted by c*m_total, Y rows shifted by c*localGsize
        const size_t nI = _interfIndices.size();
        std::vector<PetscInt> from(nI * _numRhs), to(nI * _numRhs);
        for (unsigned c = 0; c < _numRhs; ++c) {
          for (size_t j = 0; j < nI; ++j) {
            from[c * nI + j] = _interfIndices[j] + (PetscInt)(c * _m_total);
            to[c * nI + j] = _shiftedIndices[j] + (PetscInt)(c * _localGsize);
          }
        }
        IS isFrom, isTo;
        Vec yTemplate;
        ISCreateGeneral(PETSC_COMM_SELF, from.size(), from.data(), PETSC_COPY_VALUES, &isFrom);
        ISCreateGeneral(PETSC_COMM_SELF, to.size(), to.data(), PETSC_COPY_VALUES, &isTo);
        VecCreateSeqCUDA(PETSC_COMM_SELF, (PetscInt)_localGsize * _numRhs, &yTemplate);
        VecScatterCreate(_XallVec, isFrom, yTemplate, isTo, &_blockedToInterfaceScatter);
        ISDestroy(&isFrom);
        ISDestroy(&isTo);
        VecDestroy(&yTemplate);
      }

      // Y may live on the host or on the device, the scatter handles both
      PetscScalar *yArray;
      PetscMemType memType;
      Vec yLocal;
      MatDenseGetArrayAndMemType(Y, &yArray, &memType);
      if (_gatherMode != 1) logPath(0, 0, reinterpret_cast<uintptr_t>(yArray));
      if (PetscMemTypeDevice(memType)) {
        VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, mloc * ncols, yArray, &yLocal);
      }
      else {
        VecCreateSeqWithArray(PETSC_COMM_SELF, 1, mloc * ncols, yArray, &yLocal);
      }
      VecScatterBegin(_blockedToInterfaceScatter, _XallVec, yLocal, INSERT_VALUES, SCATTER_FORWARD);
      VecScatterEnd(_blockedToInterfaceScatter, _XallVec, yLocal, INSERT_VALUES, SCATTER_FORWARD);
      VecDestroy(&yLocal);
      MatDenseRestoreArrayAndMemType(Y, &yArray);
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();

      _m_total = 0;
      _n_total = 0;

      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto id = _ids[i];
        auto matrix = rhsMatricesSparsified[id];
        PetscInt m, n;
        MatGetSize(matrix, &m, &n);
        _m_total += m;
        _n_total += n;
        _n[i] = n; // Store the number of columns for each matrix
      }

      std::cout << "NUMRHS = " << _numRhs << std::endl;
      std::cout << "m_total = " << _m_total << ", n_total = " << _n_total << std::endl;

      std::cout << "Creating sparse full matrix for multiplication using MatNest..." << std::endl;

      std::vector<PetscInt> row_offsets(this->_numMatrices + 1, 0);
      std::vector<PetscInt> col_offsets(this->_numMatrices + 1, 0);
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        PetscInt m, n;
        MatGetSize(rhsMatricesSparsified[_ids[i]], &m, &n);
        row_offsets[i + 1] = row_offsets[i] + m;
        col_offsets[i + 1] = col_offsets[i] + n;
      }
      PetscInt M = row_offsets[this->_numMatrices];
      PetscInt N = col_offsets[this->_numMatrices];

      // Initialize the nested matrix array to NULL (for off-diagonal blocks)
      std::vector<PetscInt> d_nnz(M, 0);
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        Mat sub = rhsMatricesSparsified[_ids[i]];
        PetscInt m;  
        MatGetLocalSize(sub, &m, nullptr);
        const PetscInt *ia; // row pointers of sub-matrix CSR
        PetscBool done;
        MatGetRowIJ(sub, 0, PETSC_FALSE, PETSC_FALSE, &m, &ia, nullptr, &done);
        for (PetscInt r = 0; r < m; ++r)
          d_nnz[row_offsets[i] + r] = std::max<PetscInt>(1, ia[r + 1] - ia[r]); // + explicit zero on empty rows, see below
        MatRestoreRowIJ(sub, 0, PETSC_FALSE, PETSC_FALSE, &m, &ia, nullptr, &done);
      }

      MatCreateSeqAIJ(PETSC_COMM_SELF, M, N, 0, d_nnz.data(), &_sparseFullMatrix);
      MatSetUp(_sparseFullMatrix);

      for (size_t i = 0; i < this->_numMatrices; ++i) {
        Mat sub = rhsMatricesSparsified[_ids[i]];
        PetscInt m, n;  MatGetSize(sub, &m, &n);
        PetscInt row0 = row_offsets[i], col0 = col_offsets[i];

        for (PetscInt r = 0; r < m; ++r) {
          PetscInt          ncols;
          const PetscInt   *cols;
          const PetscScalar *vals;
          MatGetRow(sub, r, &ncols, &cols, &vals);

          // Shift column indices to global position
          std::vector<PetscInt> gcols(ncols);
          for (PetscInt k = 0; k < ncols; ++k) gcols[k] = col0 + cols[k];
          PetscInt grow = row0 + r;
          MatSetValues(_sparseFullMatrix, 1, &grow, ncols, gcols.data(), vals, INSERT_VALUES);
          // Most rows are empty (volume DOFs away from the interfaces) : PETSc would then switch to
          // compressed rows, which its cuSPARSE SpMM (multi RHS) does not support (CUSPARSE_STATUS_INVALID_VALUE)
          if (ncols == 0 && N > 0) {
            PetscInt zeroCol = std::min<PetscInt>(col0, N - 1);
            PetscScalar zero = 0.;
            MatSetValues(_sparseFullMatrix, 1, &grow, 1, &zeroCol, &zero, INSERT_VALUES);
          }
          MatRestoreRow(sub, r, &ncols, &cols, &vals); // Resets ncols to 0 : keep it after the test above
        }
      }
      MatAssemblyBegin(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);
      MatAssemblyEnd(_sparseFullMatrix, MAT_FINAL_ASSEMBLY);

      MatConvert(_sparseFullMatrix, MATSEQAIJCUSPARSE, MAT_INPLACE_MATRIX, &_sparseFullMatrix);

      std::cout << "Sparse full matrix created with MatNest" << std::endl;
      std::cout << "m_total = " << _m_total << ", n_total = " << _n_total << std::endl;

      timer.tock();
      gmshfem::msg::info << "uploadRHSMatrix executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      // Gread (single RHS, column 0 only) or superG (all the columns), read in place
      PetscInt readSize;
      VecGetLocalSize(Gread, &readSize);
      const PetscScalar *gArray;
      VecCUDAGetArrayRead(Gread, &gArray);
      if (_numRhs > 1 && (size_t)readSize == _n_total * (size_t)_numRhs) {
        if (!_Gmat) {
          // A NULL array would make PETSc allocate the whole buffer
          MatCreateSeqDenseCUDA(PETSC_COMM_SELF, _n_total, _numRhs, const_cast< PetscScalar* >(gArray), &_Gmat);
          MatAssemblyBegin(_Gmat, MAT_FINAL_ASSEMBLY);
          MatAssemblyEnd(_Gmat, MAT_FINAL_ASSEMBLY);
        }
        // The cuSPARSE SpMM re-reads B's pointer at every numeric
        MatDenseCUDAPlaceArray(_Gmat, gArray);
        if (!_multiProductReady) {
          // C already has the right type and size, so PETSc keeps our buffer
          MatProductCreateWithMat(_sparseFullMatrix, _Gmat, nullptr, _Xmat);
          MatProductSetType(_Xmat, MATPRODUCT_AB);
          MatProductSetFromOptions(_Xmat);
          MatProductSymbolic(_Xmat);
          _multiProductReady = true;
        }
        MatProductNumeric(_Xmat);
        MatDenseCUDAResetArray(_Gmat);
      }
      else {
        if (!_localG) {
          VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _n_total, nullptr, &_localG);
        }
        VecCUDAPlaceArray(_localG, gArray);
        MatMult(_sparseFullMatrix, _localG, *_outgoingGVolumeVec);
        VecCUDAResetArray(_localG);
      }
      VecCUDARestoreArrayRead(Gread, &gArray);
      //PetscInt localGSize;
      //VecGetLocalSize(*_outgoingGVolumeVec, &localGSize);
      //std::cout << "Size : " << localGSize << std::endl;
      //std::cout << "cuDSSBackend::updateFactRHS : MatMult done" << std::endl;
      //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      auto phaseT0 = std::chrono::steady_clock::now();
      auto phaseSec = [&]() {
        cudaStreamSynchronize(_stream);
        const auto t = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(t - phaseT0).count();
        phaseT0 = t;
        return dt;
      };
      cudssStatus_t status;
      // In block mode every phase runs on C then on M, each with its own data
      auto execute = [&](cudssPhase_t phase) {
        if (!_blockLU) return cudssExecute(_cudssHandle, phase, _solverConfig, _solverData, _A, _X, _rhsFull);
        cudssStatus_t st = cudssExecute(_cudssHandle, phase, _solverConfig, _solverData, _AC, _XC, _rhsC);
        if (st != CUDSS_STATUS_SUCCESS) return st;
        return cudssExecute(_cudssHandle, phase, _solverConfig, _solverDataM, _AM, _XM, _rhsM);
      };
      status = execute(CUDSS_PHASE_ANALYSIS);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to execute analysis phase with status: " + std::to_string(status));
      }
      const double tAnalysis = phaseSec();
      std::cout << "cuDSSBackend::factAndSolve : Analysis phase executed" << std::endl;

      // The hybrid device memory limit has to land between analysis and factorization : the
      // minimum is only known once the analysis has decided the factor structure.
      if(_hybridMemoryMode) {
        int64_t deviceMemoryMin = 0;
        size_t sizeWritten = 0;
        status = cudssDataGet(_cudssHandle, _solverData, CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN, &deviceMemoryMin, sizeof(deviceMemoryMin), &sizeWritten);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to query the hybrid minimum device memory with status: " + std::to_string(status));
        }
        std::cout << "cuDSSBackend::factAndSolve : hybrid mode needs at least " << deviceMemoryMin / (1024.0 * 1024.0) << " MiB of device memory" << std::endl;

        if(_hybridDeviceLimitBytes > 0) {
          // This covers cuDSS's whole device footprint, not just the factors, so a limit under
          // the reported minimum cannot be honoured : raise it instead of failing in the kernel.
          if(_hybridDeviceLimitBytes < deviceMemoryMin) {
            std::cout << "cuDSSBackend::factAndSolve : requested hybrid limit of " << _hybridDeviceLimitBytes / (1024.0 * 1024.0)
                      << " MiB is below the required minimum, raising it to the minimum" << std::endl;
            _hybridDeviceLimitBytes = deviceMemoryMin;
          }
          int64_t limit = _hybridDeviceLimitBytes;
          status = cudssConfigSet(_solverConfig, CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT, &limit, sizeof(limit));
          if (status != CUDSS_STATUS_SUCCESS) {
            throw gmshfem::common::Exception("cuDSS failed to set the hybrid device memory limit with status: " + std::to_string(status));
          }
        }
      }

      status = execute(CUDSS_PHASE_FACTORIZATION);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to execute analysis phase with status: " + std::to_string(status));
      }
      const double tFact = phaseSec();
      std::cout << "cuDSSBackend::factAndSolve : Factorization phase executed" << std::endl;

      // Solve flops from the factor size : one multiply-add per nonzero of L and U per RHS.
      // sizeInBytes = 0 asks for the size first, in case a batch reports one value per matrix.
      {
        int64_t total = 0;
        bool ok = true;
        for (cudssData_t data : {_solverData, _solverDataM}) {
          if (!data) continue;
          size_t sizeWritten = 0;
          status = cudssDataGet(_cudssHandle, data, CUDSS_DATA_LU_NNZ, nullptr, 0, &sizeWritten);
          std::vector<int64_t> luNnz(std::max<size_t>(1, sizeWritten / sizeof(int64_t)), 0);
          status = cudssDataGet(_cudssHandle, data, CUDSS_DATA_LU_NNZ, luNnz.data(), luNnz.size() * sizeof(int64_t), &sizeWritten);
          ok &= status == CUDSS_STATUS_SUCCESS;
          for (size_t i = 0; i < sizeWritten / sizeof(int64_t); ++i) total += luNnz[i];
        }
        if (ok) {
          int64_t lNnz = 0;
          if (_blockLU) {
            MatInfo info;
            MatGetInfo(_Lmat, MAT_LOCAL, &info);
            lNnz = (int64_t)info.nz_used;
          }
          const double flopsPerMulAdd = std::is_floating_point_v<T_Scalar> ? 2. : 8.;
          // LDL^T : LU_NNZ counts L only, but the solve goes through L then L^T (diagonal counted twice, < 1 %).
          const int64_t solveNnz = _symmetric ? 2 * total : total;
          this->gflops = flopsPerMulAdd * double(solveNnz + lNnz) * std::max(1u, _numRhs) / 1e9;
          std::cout << "cuDSSBackend::factAndSolve : LU nnz = " << total << (_symmetric ? " (L of LDL^T)" : "") << (_blockLU ? " (C and M), L nnz = " + std::to_string(lNnz) : std::string()) << std::endl;
        } else {
          std::cout << "cuDSSBackend::factAndSolve : could not query the LU nnz (status " << status << "), no FLOP count" << std::endl;
        }
      }
      // Perturbed pivots (pivot epsilon) change the local solves, hence the DDM operator.
      for (cudssData_t data : {_solverData, _solverDataM}) {
        if (!data) continue;
        size_t sizeWritten = 0;
        cudssDataGet(_cudssHandle, data, CUDSS_DATA_NPIVOTS, nullptr, 0, &sizeWritten);
        std::vector<int> nPiv(std::max<size_t>(1, sizeWritten / sizeof(int)), 0);
        if (cudssDataGet(_cudssHandle, data, CUDSS_DATA_NPIVOTS, nPiv.data(), nPiv.size() * sizeof(int), &sizeWritten) != CUDSS_STATUS_SUCCESS) continue;
        int64_t sum = 0;
        int nonZero = 0, maxPiv = 0;
        for (size_t i = 0; i < sizeWritten / sizeof(int); ++i) {
          sum += nPiv[i];
          nonZero += nPiv[i] != 0;
          maxPiv = std::max(maxPiv, nPiv[i]);
        }
        std::cout << "cuDSSBackend::factAndSolve : perturbed pivots = " << sum << " (" << nonZero << " of " << sizeWritten / sizeof(int) << " matrices, max " << maxPiv << ")" << std::endl;
      }
      if (_blockLU) {
        blockSolve();
      }
      else {
        copyRhsForRefinement();
        status = cudssExecute(_cudssHandle, CUDSS_PHASE_SOLVE, _solverConfig, _solverData, _A, _X, _rhsFull);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to execute analysis phase with status: " + std::to_string(status));
        }
      }
      const double tSolve = phaseSec();
      std::cout << "cuDSSBackend::factAndSolve : Solve phase executed" << std::endl;
      std::cout << "cuDSSBackend::factAndSolve phase times (s): analysis=" << tAnalysis << " factorization=" << tFact << " solve=" << tSolve << std::endl;

      // Debug stuff
      // GPU Memory usage
      size_t freeMem, totalMem;
      cudaMemGetInfo(&freeMem, &totalMem);
      this->data = (totalMem - freeMem);
      timer.tock();
      std::cout << "factAndSolve executed in " << timer.time() << " s" << std::endl;
      std::cout << "Peak GPU memory usage : " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB" << std::endl;
      std::cout << "cuDSSBackend::factAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)"
      << " [peak: "     << ram.peakGB << " GB]\n";

      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else

      //std::cout << "cuDSSBackend::solve : Solve phase started" << std::endl;
      //VecView(*_outgoingGVolumeVec, PETSC_VIEWER_STDOUT_WORLD);

      cudssStatus_t status;
      auto start = std::chrono::high_resolution_clock::now();
// #ifdef USE_CUDA
//       if (profile)
//         cudaProfilerStart();
//       profile = false;
// #endif
      if (_blockLU) {
        blockSolve();
      }
      else {
        copyRhsForRefinement();
        status = cudssExecute(_cudssHandle, CUDSS_PHASE_SOLVE, _solverConfig, _solverData, _A, _X, _rhsFull);
        if (status != CUDSS_STATUS_SUCCESS) {
          throw gmshfem::common::Exception("cuDSS failed to execute solve phase with status: " + std::to_string(status));
        }
      }
// #ifdef USE_CUDA
//       cudaProfilerStop();
// #endif

      // cuDSS solves all the columns of X, even on the single RHS path
      VecScale(_XallVec, PetscScalar(-1.0, 0.0));
      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> elapsed = end - start;
      auto time = elapsed.count();
      if (this->min > time) this->min = time;
      if (this->max < time) this->max = time;
      this->avg += time;
      this->itCount++;
      //std::cout << "cuDSSBackend::solve : Solve phase executed" << std::endl;
      #endif
    }

    // With refinement cuDSS solves out of place : B takes the current right-hand side held in X
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::copyRhsForRefinement()
    {
      #ifdef HAVE_CUDSS
      if (_irSteps <= 0) return;
      cudaMemcpyAsync(_batch_b_values_d, _batch_x_values_d, (size_t)_m_total * (size_t)_numRhs * sizeof(Cuda_Scalar), cudaMemcpyDeviceToDevice, _stream);
      #endif
    }

    // x_v = C^-1 b_v, then x_s = M^-1 (b_s - L x_v), in place in X
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::blockSolve()
    {
      #ifdef HAVE_CUDSS
      copyRhsForRefinement();
      cudssStatus_t status = cudssExecute(_cudssHandle, CUDSS_PHASE_SOLVE, _solverConfig, _solverData, _AC, _XC, _rhsC);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to execute the solve phase on C with status: " + std::to_string(status));
      }
      // PETSc works on its own stream
      cudaStreamSynchronize(_stream);
      if (!_lProductReady) {
        MatProductCreateWithMat(_Lmat, _Xmat, nullptr, _Tmat);
        MatProductSetType(_Tmat, MATPRODUCT_AB);
        MatProductSetFromOptions(_Tmat);
        MatProductSymbolic(_Tmat);
        _lProductReady = true;
      }
      MatProductNumeric(_Tmat);
      VecAXPY(_XallVec, PetscScalar(-1.0), _TallVec);
      PetscDeviceContext dctx;
      PetscDeviceContextGetCurrentContext(&dctx);
      PetscDeviceContextSynchronize(dctx);
      copyRhsForRefinement();
      status = cudssExecute(_cudssHandle, CUDSS_PHASE_SOLVE, _solverConfig, _solverDataM, _AM, _XM, _rhsM);
      if (status != CUDSS_STATUS_SUCCESS) {
        throw gmshfem::common::Exception("cuDSS failed to execute the solve phase on M with status: " + std::to_string(status));
      }
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::setupGather()
    {
      #if defined(HAVE_CUDSS) && defined(USE_CUDA)
      bool identity = _shiftedIndices.size() == _localGsize && (double)_m_total * _numRhs < (double)std::numeric_limits<int>::max();
      for (size_t j = 0; identity && j < _shiftedIndices.size(); ++j) identity = _shiftedIndices[j] == (PetscInt)j;
      _gatherMode = identity ? 1 : 0;
      if (identity) {
        const size_t nI = _interfIndices.size();
        std::vector<int> idx(nI * _numRhs);
        for (unsigned c = 0; c < _numRhs; ++c)
          for (size_t j = 0; j < nI; ++j) idx[c * nI + j] = (int)(_interfIndices[j] + (PetscInt)(c * _m_total));
        cudaMalloc((void **)&_dGatherIdx, idx.size() * sizeof(int));
        cudaMemcpy(_dGatherIdx, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice);
        if (gpuGatherInit()) throw gmshfem::common::Exception("cuDSSBackend::setupGather : cusparseCreate failed");
      }
      #endif
    }

    template< class T_Scalar >
    void cuDSSBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_CUDSS
      throw gmshfem::common::Exception("cuDSS is not available");
      #else
      // Nothing to allocate : updateFactRHS reads Gread (n_total) or superG (n_total x numRhs) in place
      PetscInt readSize;
      VecGetLocalSize(Gread, &readSize);
      if ((size_t)readSize != _n_total && (size_t)readSize != _n_total * (size_t)_numRhs) {
        throw gmshfem::common::Exception("cuDSSBackend::allocateGread : vector of size " + std::to_string(readSize) + " is neither n_total (" + std::to_string(_n_total) + ") nor n_total x numRhs (" + std::to_string(_n_total * (size_t)_numRhs) + ")");
      }
      // Gather indices and cuSPARSE handle before the KSP, whose timer otherwise paid them on the first iteration
      if (_gatherMode < 0) setupGather();
      #endif
    }
    
    template class cuDSSBackend<std::complex<double>>;
    template class cuDSSBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm
