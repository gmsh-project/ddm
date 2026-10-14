#include <gmshfem/Message.h>
#include "gmshddmDefines.h"
#include "MagmaSchurBackend.h"
#include "MPIInterface.h"
#include "GmshDdm.h"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <limits>
#include <unordered_set>
#include <cstdlib>
#include <cstring>
#include <petsc.h>

struct RAMInfo {
  double usedGB;
  double totalGB;
  double percent;
  double peakGB;
};

RAMInfo getRAMInfo() {
  // Get curr and peak RAM usage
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

// Unifed memory detection (in this case MI300a)
bool schurDeviceIsUnified() {
  static int cached = -1;
  if(cached >= 0) return cached != 0;

  bool unified = false;
#if defined(USE_HIP)
  int dev = 0;
  hipGetDevice(&dev);

  int integrated = 0, pageable = 0;
  hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev);
  hipDeviceGetAttribute(&pageable,   hipDeviceAttributePageableMemoryAccess, dev);

  hipDeviceProp_t prop;
  hipGetDeviceProperties(&prop, dev);
  const std::string arch = prop.gcnArchName;   // e.g. "gfx942:sramecc+:xnack+"

  // xnack+ in the target id => on. No suffix => "any" mode, in which case a
  // working pageable-memory access is the runtime confirmation that XNACK is live.
  const bool xnackOn = arch.find("xnack+") != std::string::npos
                    || (arch.find("xnack-") == std::string::npos && pageable == 1);

  unified = (integrated == 1) && xnackOn;
#endif

  if(const char *e = std::getenv("GMSHDDM_SCHUR_UNIFIED")) {
    const std::string v(e);
    unified = (v == "1" || v == "true" || v == "TRUE" || v == "yes" || v == "YES"
            || v == "on" || v == "ON");
  }

  cached = unified ? 1 : 0;
  return unified;
}

// This checks the cgroup memory.current file which is ONLY host allocated memory !)
size_t schurReadHostMemCurrent()
{
  // cgroup v2: /proc/self/cgroup carries a single "0::<path>" line.
  {
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    while(std::getline(cg, line)) {
      if(line.rfind("0::", 0) != 0) continue;
      std::ifstream f("/sys/fs/cgroup" + line.substr(3) + "/memory.current");
      size_t v = 0;
      if(f >> v) return v;
    }
  }
  // cgroup v1: the line whose controller list contains "memory".
  {
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    while(std::getline(cg, line)) {
      const size_t c1 = line.find(':');
      const size_t c2 = (c1 == std::string::npos) ? std::string::npos
                                                  : line.find(':', c1 + 1);
      if(c2 == std::string::npos) continue;
      if(line.substr(c1 + 1, c2 - c1 - 1).find("memory") == std::string::npos) continue;
      std::ifstream f("/sys/fs/cgroup/memory" + line.substr(c2 + 1) + "/memory.usage_in_bytes");
      size_t v = 0;
      if(f >> v) return v;
    }
  }
  return 0;
}

// Looks at cgroup limit to respect slurm's memory limits. Also returns the usage of the cgroup
// holding the limit and whether it is our own: SLURM puts it on the job/step, shared by all ranks.
size_t schurReadHostMemMax(size_t *currentAtLimit = nullptr, bool *limitIsOwn = nullptr)
{
  auto report = [&](const std::string &currentFile, bool own) {
    if(currentAtLimit) {
      std::ifstream f(currentFile);
      size_t v = 0;
      *currentAtLimit = (f >> v) ? v : 0;
    }
    if(limitIsOwn) *limitIsOwn = own;
  };
  auto parse = [](const std::string &p) -> size_t {
    std::ifstream f(p);
    std::string v;
    if(!(f >> v)) return 0;
    if(v == "max") return 0;
    const unsigned long long n = std::strtoull(v.c_str(), NULL, 10);
    if(n == 0 || n >= (1ULL << 60)) return 0;   // cgroup v1 spells "unlimited" as a huge number
    return (size_t)n;
  };
  // cgroup v2: "0::<path>", limit in memory.max on this cgroup or an ancestor.
  {
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    while(std::getline(cg, line)) {
      if(line.rfind("0::", 0) != 0) continue;
      const std::string own = line.substr(3);
      std::string rel = own;
      while(!rel.empty()) {
        if(const size_t v = parse("/sys/fs/cgroup" + rel + "/memory.max")) {
          report("/sys/fs/cgroup" + rel + "/memory.current", rel == own);
          return v;
        }
        const size_t slash = rel.find_last_of('/');
        if(slash == std::string::npos) break;
        rel = rel.substr(0, slash);
      }
      break;
    }
  }
  // cgroup v1
  {
    std::ifstream cg("/proc/self/cgroup");
    std::string line;
    while(std::getline(cg, line)) {
      const size_t c1 = line.find(':');
      const size_t c2 = (c1 == std::string::npos) ? std::string::npos
                                                  : line.find(':', c1 + 1);
      if(c2 == std::string::npos) continue;
      if(line.substr(c1 + 1, c2 - c1 - 1).find("memory") == std::string::npos) continue;
      const std::string own = line.substr(c2 + 1);
      std::string rel = own;
      while(!rel.empty()) {
        if(const size_t v = parse("/sys/fs/cgroup/memory" + rel + "/memory.limit_in_bytes")) {
          report("/sys/fs/cgroup/memory" + rel + "/memory.usage_in_bytes", rel == own);
          return v;
        }
        const size_t slash = rel.find_last_of('/');
        if(slash == std::string::npos) break;
        rel = rel.substr(0, slash);
      }
      break;
    }
  }
  return 0;
}

// With (AMD) Unified Memory there is no counter to get used mem
// Need to work with a special formula (which I found stupid)
// This gets the total host mem used then adds the device used mem to it
size_t schurUnifiedUsedBytes()
{
  size_t freeMem = 0, totalMem = 0;
#if defined(USE_HIP)
  hipMemGetInfo(&freeMem, &totalMem);
#elif defined(USE_CUDA)
  cudaMemGetInfo(&freeMem, &totalMem);
#endif
  const size_t deviceUsed = (totalMem > freeMem) ? (totalMem - freeMem) : 0;
  return deviceUsed + schurReadHostMemCurrent();
}

size_t getUsedGPUMemBytes() {
  if(schurDeviceIsUnified()) return schurUnifiedUsedBytes();
  size_t freeMem = 0, totalMem = 0;
  #ifdef USE_CUDA
  cudaMemGetInfo(&freeMem, &totalMem);
  #endif
  #ifdef USE_HIP
  hipMemGetInfo(&freeMem, &totalMem);
  #endif
  return (totalMem > freeMem) ? (totalMem - freeMem) : 0;
}

#ifdef HAVE_MAGMA
// Clear any previous GPU error state. This is useful before a sequence of GPU calls to ensure that any error reported afterward is from the intended operation.
static inline void magmaClearGpuError()
{
  #ifdef USE_CUDA
  cudaGetLastError();
  #elif defined(USE_HIP)
  hipGetLastError();
  #endif
}

static inline void magmaCheckGpuError(const char* what)
{
  #ifdef USE_CUDA
  cudaError_t err = cudaGetLastError();
  if(err != cudaSuccess)
    throw gmshfem::common::Exception(std::string("GPU error after ") + what + " : " + cudaGetErrorString(err));
  #elif defined(USE_HIP)
  hipError_t err = hipGetLastError();
  if(err != hipSuccess)
    throw gmshfem::common::Exception(std::string("GPU error after ") + what + " : " + hipGetErrorString(err));
  #endif
}

// Largest element count allowed through a single magma_set/getvector call (a little below
// INT_MAX to leave headroom for MAGMA's internal bookkeeping).
static inline size_t magmaMaxXferElems()
{
  return (size_t)((double)std::numeric_limits< magma_int_t >::max() * 0.95);
}

template < typename T >
static void magmaSetvectorSafe(size_t n, const T* hx_src, T* dy_dst, magma_queue_t queue)
{
  const size_t maxChunk = magmaMaxXferElems();
  magmaClearGpuError();
  size_t off = 0;
  do {
    const size_t chunk = (n - off < maxChunk) ? (n - off) : maxChunk;
    magma_setvector((magma_int_t)chunk, sizeof(T), hx_src + off, 1, dy_dst + off, 1, queue);
    off += chunk;
  } while(off < n);
  magmaCheckGpuError("magma_setvector");
}

template < typename T >
static void magmaGetvectorSafe(size_t n, const T* dx_src, T* hy_dst, magma_queue_t queue)
{
  const size_t maxChunk = magmaMaxXferElems();
  magmaClearGpuError();
  size_t off = 0;
  do {
    const size_t chunk = (n - off < maxChunk) ? (n - off) : maxChunk;
    magma_getvector((magma_int_t)chunk, sizeof(T), dx_src + off, 1, hy_dst + off, 1, queue);
    off += chunk;
  } while(off < n);
  magmaCheckGpuError("magma_getvector");
}

// d[idx[k]] = val[k] for the host pairs (idx, val), d being an n-element device buffer the caller
// has zeroed. The pairs go up in chunks so the temporary device copies stay small next to the dense
// blocks. Returns the seconds spent in host->device copies.
template < typename T >
static double scatterPairsToDevice(const int64_t *idx, const T *val, size_t nnz, T *d, size_t n, int valueType, magma_queue_t queue)
{
  if (nnz == 0) return 0.0;
  const size_t chunk = std::min<size_t>(nnz, size_t(1) << 24);
  int64_t *d_idx = nullptr; T *d_val = nullptr;
  magma_malloc((void **)&d_idx, (chunk + 1) * sizeof(int64_t));
  magma_malloc((void **)&d_val, (chunk + 1) * sizeof(T));
#ifdef USE_CUDA
  void *stream = magma_queue_get_cuda_stream(queue);
#else
  void *stream = nullptr;
#endif
  double h2d = 0.0;
  magma_queue_sync(queue);
  for (size_t b = 0; b < nnz; b += chunk) {
    const size_t c = std::min(chunk, nnz - b);
    const auto t0 = std::chrono::steady_clock::now();
    magmaSetvectorSafe(c, idx + b, d_idx, queue);
    magmaSetvectorSafe(c, val + b, d_val, queue);
    magma_queue_sync(queue);
    h2d += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    gpuScatter(d, n, d_idx, d_val, c, valueType, stream);
    magma_queue_sync(queue);
  }
  magma_free(d_idx); magma_free(d_val);
  return h2d;
}

// Ship sparse blocks as (index, value) pairs and densify them on the device. On by default where
// available; GMSHDDM_SCHUR_GPU_SCATTER=0 falls back to host densification + dense uploads.
static bool useGpuScatter()
{
  static const bool on = [] {
    const char *e = std::getenv("GMSHDDM_SCHUR_GPU_SCATTER");
    const bool v = gpuScatterAvailable() && (e == nullptr || std::atoi(e) != 0);
    std::cout << "MagmaSchurBackend : GPU scatter of the sparse blocks " << (v ? "on" : "off") << std::endl;
    return v;
  }();
  return on;
}

// Stream-ordered pool for the large per-batch buffers (A, Mult, D, M12, E) of factAndSolve. A cudaMalloc/cudaFree of
// several GB maps/unmaps device memory : 1.3-2.4 s per batch on lucia (A100), a third of the factorization. The pool
// keeps the freed memory (release threshold = max) and hands it back to the next allocation of the batch.
// GMSHDDM_SCHUR_ASYNC_ALLOC=0 goes back to magma_malloc/magma_free.
#if defined(USE_CUDA)
using gpuPoolStream_t = cudaStream_t;
using gpuMemPool_t = cudaMemPool_t;
#define GPU_POOL(x) cuda##x
#elif defined(USE_HIP)
using gpuPoolStream_t = hipStream_t;
using gpuMemPool_t = hipMemPool_t;
#define GPU_POOL(x) hip##x
#endif

static bool useBatchPool()
{
  static const bool on = [] {
#if defined(USE_CUDA) || defined(USE_HIP)
    const char *e = std::getenv("GMSHDDM_SCHUR_ASYNC_ALLOC");
    const bool v = (e == nullptr || std::atoi(e) != 0);
#else
    const bool v = false;
#endif
    std::cout << "MagmaSchurBackend : stream-ordered pool for the batch buffers " << (v ? "on" : "off") << std::endl;
    return v;
  }();
  return on;
}

#if defined(USE_CUDA) || defined(USE_HIP)
static gpuMemPool_t batchPool()
{
  static gpuMemPool_t pool = [] {
    int dev = 0;
    GPU_POOL(GetDevice)(&dev);
    GPU_POOL(MemPoolProps) props = {};
    props.allocType = GPU_POOL(MemAllocationTypePinned);
    props.location.type = GPU_POOL(MemLocationTypeDevice);
    props.location.id = dev;
    gpuMemPool_t p = nullptr;
    if (GPU_POOL(MemPoolCreate)(&p, &props) != GPU_POOL(Success)) { GPU_POOL(GetLastError)(); return (gpuMemPool_t) nullptr; }
    uint64_t keep = UINT64_MAX;
    GPU_POOL(MemPoolSetAttribute)(p, GPU_POOL(MemPoolAttrReleaseThreshold), &keep);
    return p;
  }();
  return pool;
}

static gpuPoolStream_t queueStream(magma_queue_t queue)
{
#if defined(USE_CUDA)
  return magma_queue_get_cuda_stream(queue);
#else
  return magma_queue_get_hip_stream(queue);
#endif
}
#endif

// Large buffers (>= 64 MiB) from batchPool(), the rest from magma_malloc. The queue is synced around each call, so the
// memory is usable by any stream right after. pooled remembers which pointers must go back with FreeAsync.
static magma_int_t batchMalloc(void **p, size_t bytes, magma_queue_t queue, std::unordered_set<void *> &pooled)
{
#if defined(USE_CUDA) || defined(USE_HIP)
  gpuMemPool_t pool = useBatchPool() ? batchPool() : nullptr;
  if (pool != nullptr && bytes >= (size_t(64) << 20)) {
    const gpuPoolStream_t st = queueStream(queue);
    auto e = GPU_POOL(MallocFromPoolAsync)(p, bytes, pool, st);
    if (e != GPU_POOL(Success)) { // fragmented : give everything back to the device and retry once
      GPU_POOL(GetLastError)();
      GPU_POOL(StreamSynchronize)(st);
      GPU_POOL(MemPoolTrimTo)(pool, 0);
      e = GPU_POOL(MallocFromPoolAsync)(p, bytes, pool, st);
    }
    if (e == GPU_POOL(Success)) {
      GPU_POOL(StreamSynchronize)(st);
      pooled.insert(*p);
      return MAGMA_SUCCESS;
    }
    GPU_POOL(GetLastError)();
  }
#endif
  return magma_malloc(p, bytes);
}

static void batchFree(void *p, magma_queue_t queue, std::unordered_set<void *> &pooled)
{
#if defined(USE_CUDA) || defined(USE_HIP)
  if (pooled.erase(p)) { GPU_POOL(FreeAsync)(p, queueStream(queue)); return; }
#endif
  magma_free(p);
}

// After the batches : the pool memory goes back to the device for PETSc, MAGMA and the Krylov basis
static void batchPoolRelease(magma_queue_t queue, const std::unordered_set<void *> &pooled)
{
#if defined(USE_CUDA) || defined(USE_HIP)
  if (!useBatchPool() || batchPool() == nullptr) return;
  if (!pooled.empty()) std::cout << "MagmaSchurBackend : " << pooled.size() << " pooled batch buffers still live after the batches" << std::endl;
  GPU_POOL(StreamSynchronize)(queueStream(queue));
  GPU_POOL(MemPoolTrimTo)(batchPool(), 0);
#endif
}

template < typename T_Scalar >
static int scalarTypeCodeOf()
{
  return std::is_same_v<T_Scalar, std::complex<float>> ? 0 : std::is_same_v<T_Scalar, std::complex<double>> ? 1 : std::is_same_v<T_Scalar, float> ? 2 : 3;
}

// Emits the nonzeros of the block rows [r0, r1) x cols [c0, c1) of M as (base + (col-c0)*ld + (row-r0), value),
// i.e. at their place in a column-major dense block of leading dimension ld.
template < typename Emit >
static void scanBlock(Mat M, PetscInt r0, PetscInt r1, PetscInt c0, PetscInt c1, size_t base, size_t ld, Emit &&emit)
{
  PetscScalar *vals; const PetscInt *ia, *ja; PetscInt nrows; PetscBool done;
  MatSeqAIJGetArray(M, &vals);
  MatGetRowIJ(M, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
  for (PetscInt row = r0; row < r1 && row < nrows; row++)
    for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
      const PetscInt col = ja[kk];
      if (col < c0) continue;
      if (col >= c1) break; // columns are sorted
      emit((int64_t)(base + (size_t)(col - c0) * ld + (size_t)(row - r0)), vals[kk]);
    }
  MatRestoreRowIJ(M, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
  MatSeqAIJRestoreArray(M, &vals);
}

// Densifies on the device the nonzeros that scan(m, emit) reports for each of the nMat matrices
// (d is the n-element dense target). Two passes (count, then emit) give one exact-size pair array.
template < typename S, typename Scan, typename Conv >
static void scatterSparseToDevice(size_t nMat, Scan &&scan, Conv &&conv, S *d, size_t n, int valueType, magma_queue_t queue)
{
  std::vector<size_t> off(nMat + 1, 0);
  #pragma omp parallel for
  for (size_t m = 0; m < nMat; m++) { size_t c = 0; scan(m, [&](int64_t, const PetscScalar &) { ++c; }); off[m + 1] = c; }
  for (size_t m = 0; m < nMat; m++) off[m + 1] += off[m];
  std::vector<int64_t> idx(off[nMat]);
  std::vector<S> val(off[nMat]);
  #pragma omp parallel for
  for (size_t m = 0; m < nMat; m++) { size_t k = off[m]; scan(m, [&](int64_t i, const PetscScalar &v) { idx[k] = i; conv(val[k], v); ++k; }); }
  gpumemset(d, 0, n * sizeof(S));
  scatterPairsToDevice(idx.data(), val.data(), idx.size(), d, n, valueType, queue);
}


// The safe methods make sure that we don't overflow any 323-bit integet limit when moving data around
template < typename T >
static void magmaCopyvectorSafe(size_t n, const T* dx_src, T* dy_dst, magma_queue_t queue)
{
  // Largest element count whose byte size stays a little under INT_MAX.
  const size_t maxChunk = (size_t)((double)std::numeric_limits< int >::max() * 0.95) / sizeof(T);
  magmaClearGpuError();
  size_t off = 0;
  do {
    const size_t chunk = (n - off < maxChunk) ? (n - off) : maxChunk;
    magma_copyvector((magma_int_t)chunk, sizeof(T), dx_src + off, 1, dy_dst + off, 1, queue);
    off += chunk;
  } while(off < n);
  magmaCheckGpuError("magma_copyvector");
}

static inline void magmaRealScalChunk(magma_int_t n, double da, magmaDoubleComplex* dx, magma_queue_t q) { magma_zdscal(n, da, dx, 1, q); }
static inline void magmaRealScalChunk(magma_int_t n, double da, magmaFloatComplex*  dx, magma_queue_t q) { magma_csscal(n, (float)da, dx, 1, q); }

template < typename T >
static void magmaScalRealSafe(size_t n, double da, T* dx, magma_queue_t queue)
{
  const size_t maxChunk = magmaMaxXferElems();
  magmaClearGpuError();
  size_t off = 0;
  do {
    const size_t chunk = (n - off < maxChunk) ? (n - off) : maxChunk;
    magmaRealScalChunk((magma_int_t)chunk, da, dx + off, queue);
    off += chunk;
  } while(off < n);
  magmaCheckGpuError("magma scal");
}
#endif // HAVE_MAGMA

namespace gmshddm 
{
  namespace problem 
  {

    #ifdef HAVE_MAGMA
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::setMagma(Magma_Scalar& dst, const PetscScalar& v) {
      if constexpr (std::is_same_v<T_Scalar, std::complex<double>>)
          dst = MAGMA_Z_MAKE(v.real(), v.imag());
      else if constexpr (std::is_same_v<T_Scalar, std::complex<float>>)
          dst = MAGMA_C_MAKE(v.real(), v.imag());
      else
          dst = v;
    };

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::setMagmaReal(Magma_Scalar& dst, double v) {
      if constexpr (std::is_same_v<T_Scalar, std::complex<double>>)
          dst = MAGMA_Z_MAKE(v, 0.0);
      else if constexpr (std::is_same_v<T_Scalar, std::complex<float>>)
          dst = MAGMA_C_MAKE(v, 0.0);
      else
          dst = static_cast<Magma_Scalar>(v);
    };

    #endif // HAVE_MAGMA

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::setNumRhs(unsigned numRhs) {
      _plannedNumRhs = std::max(1u, numRhs);
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadM12(Magma_Scalar *d) {
      #ifdef HAVE_MAGMA
      if (!useGpuScatter()) {
        magmaSetvectorSafe(_ABElems, _h_M12, d, _queue);
        return;
      }
      scatterSparseToDevice(_numMatrices, [&](size_t m, auto &&emit) {
        const PetscInt a = _ASizes[m], b = _BSizes[m];
        scanBlock((*_systemMatricesPetsc)[_ids[m]], a, a + b, 0, a, _ABElemsStartPos[m], b, emit);
      }, [&](Magma_Scalar &dst, const PetscScalar &v) { setMagma(dst, v); }, d, _ABElems, scalarTypeCodeOf<T_Scalar>(), _queue);
      #endif
    }


    template< class T_Scalar >
    MagmaSchurBackend<T_Scalar>::MagmaSchurBackend(int MPI_RANK, bool batchPreprocessing)
    {
      #ifdef HAVE_MAGMA
      
      _MPI_RANK = MPI_RANK;
      _totalNDom = 0;
      PetscDevice _device;
#ifdef USE_CUDA
      PetscDeviceCreate(PETSC_DEVICE_CUDA, PETSC_DECIDE, &_device);
#elif defined(USE_HIP)
      PetscDeviceCreate(PETSC_DEVICE_HIP, PETSC_DECIDE, &_device);
#endif
      PetscDeviceView(_device, NULL);
      magma_init();

      // Determine the device ID to use given the current MPI rank
      PetscInt myDeviceID;
      PetscDeviceGetDeviceId(_device, &myDeviceID); // If there is only one device, use it
      std::cout << "Rank " << _MPI_RANK << " using device " << myDeviceID << std::endl;
      magma_queue_create( myDeviceID, &_queue );
      magma_setdevice(myDeviceID); // ???
      // Sanity check
      int settedDeviceID;
      magma_getdevice(&settedDeviceID);
      //std::cout << "Rank " << _MPI_RANK << " setted device " << settedDeviceID << std::endl;
      if (settedDeviceID != myDeviceID) {
        throw gmshfem::common::Exception("MAGMA device ID mismatch");
      }

      if (batchPreprocessing) {
        std::cout << "Batch preprocessing enabled : will do the preprocessing in batches to reduce memory usage but it will increase the preprocessing time" << std::endl;
      } else {
        std::cout << "Batch preprocessing disabled : will do the preprocessing in one batch, this is faster but can lead to out of memory errors for large problems" << std::endl;
      }

      _batchPreprocessing = batchPreprocessing;

      // Instead of storing the Schur complement in CPU memory, we preallocate GPU memory for it in fill it during the batches
      _streamComplement = false;
      if (batchPreprocessing) {
        const char* v = std::getenv("GMSHDDM_SCHUR_STREAM_COMPLEMENT");
        if (v != NULL) {
          const std::string s(v);
          _streamComplement = (s == "1" || s == "true" || s == "TRUE" || s == "yes"
                            || s == "YES" || s == "on" || s == "ON");
        }
        std::cout << "Schur complement streaming " << (_streamComplement ? "ENABLED" : "disabled")
                  << " (GMSHDDM_SCHUR_STREAM_COMPLEMENT)" << std::endl;
      }
      
      #endif // HAVE_MAGMA
    }

    template< class T_Scalar >
    MagmaSchurBackend<T_Scalar>::~MagmaSchurBackend()
    {
      // Free memory
      #ifdef HAVE_MAGMA
      //magma_free( _d_A );
      magma_free( _d_B );
      magma_free( _d_X );
      magma_free( d_incx );
      magma_free( d_incy );
      if ( _d_ldBX != nullptr ) magma_free( _d_ldBX );
      if ( _d_ldBXSub != nullptr ) magma_free( _d_ldBXSub );
      //magma_free( _d_Mult );
      //magma_free_cpu( _ipiv );
      magma_free( _d_info_array );
      //magma_free( _dA_array );
      magma_free( _dB_array );
      //magma_free_cpu( _hB_array );
      magma_free( _dX_array );
      //magma_free( _d_Mult_array );
      // Streaming buffers: normally handed off (_d_Schur -> _d_A, _h_stage freed) before we get
      // here, but free them if preprocessing threw partway through.
      if ( _d_Schur != NULL ) magma_free( _d_Schur );
      if ( _h_stage != NULL ) { if ( _hStagePinned ) magma_free_pinned( _h_stage ); else free( _h_stage ); _h_stage = NULL; _hStagePinned = false; }
      magma_queue_destroy( _queue );
      magma_finalize();
      delete _ids;
      #endif // HAVE_MAGMA
    }

    template< class T_Scalar >
    bool MagmaSchurBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "This is not used with Schur backend, use the other uploadLocalSystemMatrices method" << std::endl;
      #endif
    }

    template< class T_Scalar >
    bool MagmaSchurBackend<T_Scalar>::uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Uploading local system matrices to MAGMA backend" << std::endl;
      // Since magma need batched methods to have BOTH matrices of the same size AND number of RHS, we need to do some filling (they also need to be square . . .)
      _paddedMatrixSize = 0;
      _numMatrices = _mats.size(); // ça c'est bon
      _ids = new unsigned[_numMatrices];
      // Get the max square matrix size
      size_t position = 0;

      for (auto i : myDoms){
        _ids[position] = i;
        position++;
      }

      magma_imalloc_cpu(&_h_a, _numMatrices);
      magma_imalloc_cpu(&_h_b, _numMatrices);
      // Array without 0 in the sizes since METIC can SOMETIMES do it (but the solution is still correct so)
      magma_imalloc_cpu(&_h_lda, _numMatrices);
      magma_imalloc_cpu(&_h_ldb, _numMatrices);

      for (size_t i = 0; i < _numMatrices; i++){
        _AsqrdElemsStartPos.push_back(_AsqrdElems);
        _ASizes.push_back(indices[_ids[i]]);
        _h_a[i] = _ASizes[i];
        _h_lda[i] = std::max<magma_int_t>(1, _h_a[i]);
        _ASize += indices[_ids[i]];
        _AsqrdElems += _ASizes[i] * _ASizes[i];
      }

      //std::cout << "B Sizes : ";
      // What is the size of the last matrix actually ?
      int matSize1 = 0;
      int matSize2 = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        _BsqrdElemsStartPos.push_back(_BsqrdElems);
        _ABElemsStartPos.push_back(_ABElems);
        auto matrix = _mats[_ids[i]];
        MatGetSize(matrix, &matSize1, &matSize2);
        _BSizes.push_back(matSize1 - indices[_ids[i]]);
        _BsqrdElems += _BSizes[i] * _BSizes[i];
        _ABElems += _ASizes[i] * _BSizes[i];
        _h_b[i] = _BSizes[i];
        _h_ldb[i] = std::max<magma_int_t>(1, _h_b[i]);
        _BSize += matSize1 - indices[_ids[i]];
      }

      // TODO : change for nopadding
      this->gflops = 0;
      //std::cout << std::endl;

      std::cout << "A Size : " << _ASize << " B Size : " << _BSize << std::endl;
      size_t meanASize = 0;
      size_t meanBSize = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        meanASize += _ASizes[i];
        meanBSize += _BSizes[i];
      }

      std::cout << "Mean A Size : " << meanASize / _numMatrices << " Mean B Size : " << meanBSize / _numMatrices << std::endl;

      // Get the A matrices

      //this->_lda = _ASize;
      //this->_ldda = magma_roundup(_ASize, 32);

      //_ldb = _BSize;
      //_lddb = magma_roundup(_BSize, 32);

      _paddedMatrixSize = this->_lda;

      // Allocate host memory
      _sizeINFO = _numMatrices;

      //Compute the memory requirements for the batched magma routine
  
      // I consider only 1 rhs per matrix as a initial estimation
      std::cout << "AsqrdElems : " << _AsqrdElems << " BsqrdElems : " << _BsqrdElems << " ABElems : " << _ABElems << std::endl;

      // Allocate host memory (don't use magma_zmalloc_cpu as it is not template agnostic)

      //magma_malloc_cpu( (void**) &_h_A, _sizeA*sizeof(Magma_Scalar) );
      _hA_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
      magma_malloc( (void**) &_dA_inv_array, _numMatrices * sizeof(Magma_Scalar*) );

      // Allocate device memory
      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, (size_t)_AsqrdElems*(size_t)sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_info_array, _numMatrices*sizeof(magma_int_t) );

        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        _hA_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        _hX_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

        magma_imalloc(&_d_a, _numMatrices + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
        magma_imalloc(&_d_lda, _numMatrices + 1);
        magma_imalloc(&_d_b, _numMatrices + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
        magma_imalloc(&_d_ldb, _numMatrices + 1);

        magmaSetvectorSafe(_numMatrices, _h_a, _d_a, _queue);
        magmaSetvectorSafe(_numMatrices, _h_lda, _d_lda, _queue);
        magmaSetvectorSafe(_numMatrices, _h_b, _d_b, _queue);
        magmaSetvectorSafe(_numMatrices, _h_ldb, _d_ldb, _queue);

        // _h_A receives the LU factors below, so it is needed even when A goes up as nonzeros.
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), (size_t)_AsqrdElems);
        // With the GPU scatter, M12 is shipped as nonzeros later on and never densified on the host.
        _h_M12 = useGpuScatter() ? nullptr : (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ABElems);
        size_t nnz = 0;
        size_t nnz_M21 = 0;

        // Fill the arrays
        if (!useGpuScatter()) {
        #pragma omp parallel for
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          auto id = _ids[matrix_num];
          // I need 2 matrices, A and 2ikM12T, I will create 2 submatrix and construct them because otherwise it's complicated
          Mat matrixPETSC  = _mats[id];
          PetscInt aSize   = _ASizes[matrix_num];
          PetscInt bSize   = _BSizes[matrix_num];

          // if (aSize < this->_lda) {
          //   for (PetscInt j = aSize; j < this->_lda; j++){
          //     setMagmaReal(_h_A[matrix_num*this->_lda*this->_lda + j*this->_lda + j], 1.0);
          //   }
          // }

          PetscScalar *vals;
          const PetscInt    *ia, *ja;
          PetscInt nrows;
          PetscBool    done;

          MatSeqAIJGetArray(matrixPETSC, &vals);
          MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

          for (PetscInt row = 0; row < nrows; row++) {
            for (PetscInt kk = ia[row]; kk < ia[row+1]; kk++) {
              PetscInt col = ja[kk];
              if (row < aSize && col < aSize) {
                // --- Block A: rows [0, aSize) x cols [0, aSize) ---
                setMagma(_h_A[_AsqrdElemsStartPos[matrix_num] + col * aSize + row], vals[kk]);

              } else if (row >= aSize && row < aSize + bSize && col < aSize) {
                // --- Block M12: rows [aSize, aSize+bSize) x cols [0, aSize) ---
                PetscInt local_row = row - aSize;
                setMagma(_h_M12[_ABElemsStartPos[matrix_num] + col * bSize + local_row], vals[kk]);
              }
              // Other blocks are ignored
            }
          }

          MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrixPETSC, &vals);
        }
        }

        std::cout << " Mean matrix fill of the A matrix: " << static_cast<double>(nnz) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_lda) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;

        std::cout << " Mean matrix fill of the M12 matrix: " << static_cast<double>(nnz_M21) / (static_cast<double>(this->_numMatrices) * static_cast<double>(this->_ldb) * static_cast<double>(this->_lda)) * 100 << " %" << std::endl;
        
        if (useGpuScatter()) {
          scatterSparseToDevice(_numMatrices, [&](size_t m, auto &&emit) {
            const PetscInt a = _ASizes[m];
            scanBlock(_mats[_ids[m]], 0, a, 0, a, _AsqrdElemsStartPos[m], a, emit);
          }, [&](Magma_Scalar &d, const PetscScalar &v) { setMagma(d, v); }, _d_A, _AsqrdElems, scalarTypeCodeOf<T_Scalar>(), _queue);
        } else {
          gpumemset(_d_A, 0, _AsqrdElems * sizeof(T_Scalar));
          magmaSetvectorSafe(_AsqrdElems, _h_A, _d_A, _queue);
        }
        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        for (size_t i = 0; i < _numMatrices; i++){
          _hA_array[i] = _d_A + _AsqrdElemsStartPos[i];
        }
        magmaSetvectorSafe(_numMatrices, _hA_array, _dA_array, _queue);

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          //magmablas_zlaset(MagmaFull, this->_ldda, (size_t)_paddedMatrixSize * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
          //magma_zsetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          //magma_zprint_gpu(_AsqrdElems, 1, _d_A, _AsqrdElems, _queue);

          //magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          //magma_zset_pointer( _dX_array, _d_X, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          magma_zgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, _numMatrices, _queue);
          //magma_zgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu
          //magma_zprint_gpu(this->_ldda, this->_lda*_numMatrices, _d_A, this->_ldda, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          //magmablas_claset(MagmaFull, this->_ldda, (size_t)_paddedMatrixSize * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_ldda, _queue);
          //magma_csetmatrix( this->_lda, this->_lda*_numMatrices, _h_A, this->_lda, _d_A, this->_ldda, _queue );
          //magma_cprint_gpu(_AsqrdElems, 1, _d_A, _AsqrdElems, _queue);
          //magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_cgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, _numMatrices, _queue);
          //magma_cgetmatrix(this->_lda, this->_lda*_numMatrices, _d_A, this->_ldda, _h_A, this->_lda, _queue); // h_A has Alu
          //magma_cprint_gpu(_AsqrdElems, 1, _d_A, _AsqrdElems, _queue);

          // d_A looks correct here -> _dA_array thus correct and working !

        } else if constexpr(std::is_same_v<T_Scalar, double>) {

        } else {

        }
        magmaGetvectorSafe(_AsqrdElems, _d_A, _h_A, _queue);
      }

      // I do this no matter the batch bool because I want to remove all MatSubMatrices and I need to remove the _Ds for that
      _systemMatricesPetsc = &_mats;
     
      
      // Inv is in _DA !!!

      //Async because it should be fast and we have time before needing it
      //magma_copyvector_async(this->_ldda*this->_lda*_numMatrices, sizeof(Magma_Scalar), _d_A, 1, _d_A_inv, 1, _queue);

      //magma_free(_d_X);
      //magma_free_cpu(_h_X);
      

      // Need to get M21 but how ? -> It's matrix sparsified ? I'll get it from uploadRHSMatrix

      
      //magma_malloc( (magma_ptr*) &_d_X, (size_t)this->_ldda*(size_t)_paddedMatrixSize*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) ); // Used because getri is out of place

      std::cout << "convertMatrixCrsVectorToBatchedDenseMatrix end" <<std::endl;

      // h_A will never be used again ! -> we can free it now
      //std::cout << "Freeing h_A" << std::endl;
      //magma_free_cpu(_h_A);
      size_t freeMem = 0.1, totalMem = 0.1;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      if (totalMem == 0)
        std::cout << "1 ! Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "MagmaSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)"
      << " [peak: "     << ram.peakGB << " GB]\n";
      timer.tock();

      size_t internalDofs = 0;
      size_t interfaceDofs = 0;
      for (size_t i = 0; i < _numMatrices; i++){
        internalDofs += _ASizes[i];
        interfaceDofs += _BSizes[i];
      }
      gmshfem::msg::info << "Physical DOFs : "<< internalDofs - 0.5 * interfaceDofs << " Internal DOFs : " << internalDofs << " Interface DOFs : " << interfaceDofs << gmshfem::msg::endl;
      gmshfem::msg::info << "uploadLocalSystemMatrices executed in " << timer << " s" << gmshfem::msg::endl;
      return true;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned > &_interfaceSizes, std::map<unsigned, IS> &_interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGsize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes)
    {
      // Create Gread scatters
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      // I don't need outgoingGVolumes with Schur since I only consider interface unknowns
      std::cout << "Creating outgoing G volumes for Magma Schur backend" << std::endl;
      
      _interfIndices.clear();
      _shiftedIndices.clear();
      _localGsize = localGsize;
      std::cout << " - Number of rhs : " << this->_numRhs << std::endl;
      size_t currPos = 0;

      for (size_t i = 0; i < this->_numMatrices; i++){
        IS currentInterface = _interfaceIndices[_ids[i]];
        const PetscInt* indices;
        ISGetIndices(currentInterface, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++) {
          _interfIndices.push_back(indices[j] + currPos - _ASizes[i]);
        }
        ISRestoreIndices(currentInterface, &indices);

        IS currentShift = _shiftedIdentity[_ids[i]];
        ISGetIndices(currentShift, &indices);
        for (size_t j = 0; j < _interfaceSizes[_ids[i]]; j++){
          _shiftedIndices.push_back(indices[j]);
        }
        ISRestoreIndices(currentShift, &indices);

        ISDestroy(&currentInterface);
        ISDestroy(&currentShift);
        // Column 0 only : X is _BSize x numRhs col-major, so column c reuses these indices
        // shifted by c * _BSize (see allocateGread)
        currPos += _BSizes[i]; 
      }
      timer.tock();
      gmshfem::msg::info << "createOutgoingGVolumes executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Uploading local system RHS to MAGMA backend" << std::endl;
      _numRhs = numRhs;
      // Here rather than at the matrix upload, where numRhs is not known yet : gemm over the RHS when numRhs > 1
      this->gflops = 0;
      for (size_t i = 0; i < _numMatrices; i++)
        this->gflops += FLOPS_ZGEMV( _BSizes[i], _BSizes[i] ) * _numRhs / 1e9;
      
      // Allocate host memory
      _h_B = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _numRhs);
      _h_gin = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);
      _hB_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
      _hX_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
      _hgin_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

      magma_malloc( (magma_ptr*) &_d_gin, _ASize * _numRhs * sizeof(Magma_Scalar) );
      //magma_malloc( (magma_ptr*) &_d_u, this->_ldda*_numRhs*_numMatrices*sizeof(Magma_Scalar) );

      magma_malloc( (magma_ptr*) &_d_B, _BSize * _numRhs * sizeof(Magma_Scalar) );
      magma_malloc( (magma_ptr*) &_d_X, _BSize * _numRhs * sizeof(Magma_Scalar) );
      
      // PETSc accesses serially, the copies (sum A + sum B) x nRHS threaded
      std::vector< const PetscScalar * > arrays(this->_numMatrices);
      std::vector< PetscInt > rows(this->_numMatrices), cols(this->_numMatrices), ldas(this->_numMatrices);
      std::vector< size_t > startA(this->_numMatrices), startB(this->_numMatrices);
      size_t currA = 0;
      size_t currB = 0;
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        auto matrix = _rhs[_ids[i]]; // Make sure that the order is correct
        // M is ldb, N is nrhs
        MatGetSize(matrix, &rows[i], &cols[i]);
        MatDenseGetLDA(matrix, &ldas[i]);
        // Direct array access : one MatGetValue per entry is (sum A + sum B) x nRHS calls, slow with many RHS
        MatDenseGetArrayRead(matrix, &arrays[i]);
        startA[i] = currA;
        startB[i] = currB;
        _hB_array[i] = _d_B + currB;
        _hX_array[i] = _d_X + currB;
        _hgin_array[i] = _d_gin + currA;
        currA += (size_t)_ASizes[i] * _numRhs;
        currB += _BSizes[i]; // B and X : one col-major _BSize x numRhs block, like superG
      }
      #pragma omp parallel for schedule(dynamic, 16)
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        const PetscInt m = rows[i], a = _ASizes[i];
        for (PetscInt j = 0; j < cols[i]; ++j) { // _numRhs
          const PetscScalar *col = arrays[i] + (size_t)j * ldas[i];
          for (PetscInt k = 0; k < a; ++k) {
            setMagma(_h_gin[startA[i] + (size_t)j*a + k], col[k]);
          }
          for (PetscInt k = a; k < m; ++k) {
            setMagma(_h_B[startB[i] + (size_t)j*_BSize + (k - a)], -col[k]);
          }
        }
      }
      for (size_t i = 0; i < this->_numMatrices; ++i) MatDenseRestoreArrayRead(_rhs[_ids[i]], &arrays[i]);

      _h_ldBX.assign(_numMatrices + 1, std::max<magma_int_t>(1, (magma_int_t)_BSize));
      if (_d_ldBX != nullptr) magma_free(_d_ldBX);
      if (_d_ldBXSub != nullptr) magma_free(_d_ldBXSub);
      magma_imalloc(&_d_ldBX, _numMatrices + 1);
      magma_imalloc(&_d_ldBXSub, _numMatrices + 1);
      magmaSetvectorSafe(_numMatrices + 1, _h_ldBX.data(), _d_ldBX, _queue);

      //magma_free(_dX_array);


      magma_malloc( (void**) &_dgin_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );
      magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
      // Malloc gin and gout

      magmaSetvectorSafe(_BSize * _numRhs, _h_B, _d_B, _queue);
      magmaSetvectorSafe(_ASize * _numRhs, _h_gin, _d_gin, _queue);

      free(_h_B);
      free(_h_gin);

      magmaSetvectorSafe(_numMatrices, _hB_array, _dB_array, _queue);
      _dBArrayBase = nullptr; // _dB_array points into _d_B, not into Gread
      magmaSetvectorSafe(_numMatrices, _hX_array, _dX_array, _queue);
      magmaSetvectorSafe(_numMatrices, _hgin_array, _dgin_array, _queue);

      free(_hB_array);
      free(_hX_array);
      free(_hgin_array);

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   //magma_zset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      //   magma_zsetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      //   magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );

      //   magma_zsetmatrix( this->_lda, _numRhs*_numMatrices, _h_gin, this->_lda, _d_gin, this->_ldda, _queue );
      //   magma_zset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      //   //magma_zset_pointer( _du_array, _d_u, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      //   //magma_zprint_gpu(_lddb, _numRhs*_numMatrices, _d_B, _lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cset_pointer( _dB_array, _d_B, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );
      //   magma_csetmatrix( _ldb, _numRhs*_numMatrices, _h_B, _ldb, _d_B, _lddb, _queue );
      //   magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*_numRhs, _numMatrices, _queue );

      //   magma_csetmatrix( this->_lda, _numRhs*_numMatrices, _h_gin, this->_lda, _d_gin, this->_ldda, _queue );
      //   magma_cset_pointer( _dgin_array, _d_gin, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      //   //magma_cset_pointer( _du_array, _d_u, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   //
      // } else {
      //   //
      // }

      size_t freeMem = 0.1, totalMem = 0.1;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      timer.tock();
      gmshfem::msg::info << "uploadLocalSystemRHS executed in " << timer << " s" << gmshfem::msg::endl;
      if (totalMem == 0)
        std::cout << "Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "MagmaSchurBackend::uploadLocalSystemRHS : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)"
      << " [peak: "     << ram.peakGB << " GB]\n";
      #endif
    }

    #ifdef HAVE_MAGMA
    template< class T_Scalar >
    magma_int_t* MagmaSchurBackend<T_Scalar>::_ldBXForSubBatch()
    {
      magmaSetvectorSafe(_numMatrices + 1, _h_ldBX.data(), _d_ldBXSub, _queue);
      return _d_ldBXSub;
    }

    // Device pointer on Gread's local block. Read only : the output goes back through the X -> Gread scatter
    template< class T_Scalar >
    const typename MagmaSchurBackend<T_Scalar>::Magma_Scalar* MagmaSchurBackend<T_Scalar>::_borrowGread()
    {
      const PetscScalar *gArray = nullptr;
      #ifdef USE_CUDA
      VecCUDAGetArrayRead(*_Gread, &gArray);
      #elif defined(USE_HIP)
      VecHIPGetArrayRead(*_Gread, &gArray);
      #endif
      auto base = reinterpret_cast< const Magma_Scalar* >(gArray);
      _setBArray(base);
      return base;
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::_returnGread(const Magma_Scalar* gArray)
    {
      auto petscArray = reinterpret_cast< const PetscScalar* >(gArray);
      #ifdef USE_CUDA
      VecCUDARestoreArrayRead(*_Gread, &petscArray);
      #elif defined(USE_HIP)
      VecHIPRestoreArrayRead(*_Gread, &petscArray);
      #endif
    }

    // Subdomain i starts at row sum_{k<i} b_k of the _BSize x numRhs block (ld = _BSize)
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::_setBArray(const Magma_Scalar* base)
    {
      if (base == _dBArrayBase) return;
      std::vector< Magma_Scalar* > hB(_numMatrices);
      size_t currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        hB[i] = const_cast< Magma_Scalar* >(base) + currPos;
        currPos += _BSizes[i];
      }
      magmaSetvectorSafe(_numMatrices, hB.data(), _dB_array, _queue);
      _dBArrayBase = base;
    }
    #endif

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Nothing to do here I think
      gmshfem::msg::info << "uploadMultiplicationRHS executed in 0.0 s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // Nothing to do here I think
      gmshfem::msg::info << "uploadMultiplicationRHS executed in 0.0 s" << gmshfem::msg::endl;
      #endif
    }
    
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Fetching solution from MAGMA backend" << std::endl;
      _h_X = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _numRhs);
      magmaGetvectorSafe(_BSize * _numRhs, _d_X, _h_X, _queue);
      // Fetch array from device
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cgetmatrix(_ldx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   magma_dgetmatrix(_lddx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // } else {
      //   magma_sgetmatrix(_lddx, _numRhs*_numMatrices, _d_X, _lddx, _h_X, _ldx,_queue );
      // }
      size_t currPos = 0;

      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = _ASizes[i]; j < n; ++j) {
          // Could be switched with a single copy per column
          petscArray[j] = PetscScalar(_h_X[currPos + (j - _ASizes[i])].x, _h_X[currPos + (j - _ASizes[i])].y);
        }
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
        currPos += _BSizes[i];
      }
      magma_free_cpu(_h_X);
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      if (sizeof(Magma_Scalar) != sizeof(PetscScalar)) {
        throw gmshfem::common::Exception("MagmaSchurBackend::getSolution : the MAGMA and PETSc scalars differ in precision");
      }
      // Interface rows [a_i, m) of every column, straight from _d_X (ld = _BSize) into the Mat
      size_t currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt.at(_ids[i]); // Make sure that the order is correct
        PetscInt m, n, lda;
        MatGetSize(matrix, &m, &n);
        MatDenseGetLDA(matrix, &lda);
        if ((size_t)(m - _ASizes[i]) != _BSizes[i] || (unsigned)n > _numRhs) {
          throw gmshfem::common::Exception("MagmaSchurBackend::getSolution : subdomain " + std::to_string(_ids[i]) + " matrix is " + std::to_string(m) + " x " + std::to_string(n) + ", expected " + std::to_string(_ASizes[i] + _BSizes[i]) + " rows and at most " + std::to_string(_numRhs) + " columns");
        }
        PetscScalar *array;
        PetscMemType memType;
        MatDenseGetArrayAndMemType(matrix, &array, &memType);
        gpumemcpy2D(array + _ASizes[i], (size_t)lda * sizeof(PetscScalar), _d_X + currPos, (size_t)_BSize * sizeof(Magma_Scalar), _BSizes[i] * sizeof(Magma_Scalar), n);
        MatDenseRestoreArrayAndMemType(matrix, &array);
        currPos += _BSizes[i];
      }
      #endif
    }

    // solve() has left the interface output in superG, whose local block has the same layout as Y's
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::scatterToInterface(Mat Y)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      PetscInt mloc, ncols, lda;
      MatGetLocalSize(Y, &mloc, nullptr);
      MatGetSize(Y, nullptr, &ncols);
      MatDenseGetLDA(Y, &lda);
      if (mloc != (PetscInt)_BSize || ncols != (PetscInt)_numRhs || lda != mloc) {
        throw gmshfem::common::Exception("MagmaSchurBackend::scatterToInterface : Y local block is " + std::to_string(mloc) + " x " + std::to_string(ncols) + " (lda " + std::to_string(lda) + "), expected " + std::to_string(_BSize) + " x " + std::to_string(_numRhs));
      }
      // Through PETSc (not a MAGMA copy) : superG was written by a PETSc scatter, so the copy stays ordered after it
      const PetscInt n = mloc * ncols;
      const PetscScalar *gArray;
      PetscScalar *yArray;
      PetscMemType memType;
      Vec gLocal, yLocal;
      MatDenseGetArrayWriteAndMemType(Y, &yArray, &memType);
      #ifdef USE_CUDA
      VecCUDAGetArrayRead(*_Gread, &gArray);
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, n, gArray, &gLocal);
      if (PetscMemTypeDevice(memType)) VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, n, yArray, &yLocal);
      #elif defined(USE_HIP)
      VecHIPGetArrayRead(*_Gread, &gArray);
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, n, gArray, &gLocal);
      if (PetscMemTypeDevice(memType)) VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, n, yArray, &yLocal);
      #endif
      if (!PetscMemTypeDevice(memType)) VecCreateSeqWithArray(PETSC_COMM_SELF, 1, n, yArray, &yLocal);
      VecCopy(gLocal, yLocal);
      VecDestroy(&gLocal);
      VecDestroy(&yLocal);
      #ifdef USE_CUDA
      VecCUDARestoreArrayRead(*_Gread, &gArray);
      #elif defined(USE_HIP)
      VecHIPRestoreArrayRead(*_Gread, &gArray);
      #endif
      MatDenseRestoreArrayWriteAndMemType(Y, &yArray);
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "uploadRHSMatrix" << std::endl;
      // Get the size of the matrices

      size_t freeMem = 0, totalMem = 0.1;
      
      _ldb = _BSize;
      _lddb = magma_roundup(_BSize, 32);
      _sizeMult = (unsigned long long)this->_lda * (unsigned long long)_BSize * (unsigned long long)_numMatrices; // Ici on a une matrice rectangulaire !!!
      std::cout << " - ldb :  " << _ldb << std::endl;
      std::cout << " - lddb :  " << _lddb << std::endl;
      std::cout << " - ldMult :  " << this->_lda << std::endl;
      std::cout << " - lddMult :  " << this->_ldda << std::endl;
      std::cout << " - sizeMult :  " << _sizeMult << std::endl;

      size_t requiredMemory = _sizeMult * sizeof(Magma_Scalar) + _BSize * _numMatrices * sizeof(Magma_Scalar);
      std::cout << " - Required memory : " << requiredMemory / 1e9 << std::endl;
      
      std::cout << "Allocaiton ..." << std::endl;
      // Allocate host memory

      // auto now = std::chrono::system_clock::now();
      // auto secs = std::chrono::time_point_cast<std::chrono::seconds>(now);
      // auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - secs).count();

      // std::time_t t = std::chrono::system_clock::to_time_t(now);
      // std::tm tm = *std::localtime(&t);

      // char buf[64];
      // std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);

      // std::cout << "[MARK] " << buf << "." << ns << " AutoBusssse " << std::endl;

      magma_imalloc_cpu(&h_incx, _numMatrices);
      magma_imalloc_cpu(&h_incy, _numMatrices);

      for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
        h_incx[matrix_num] = 1;
        h_incy[matrix_num] = 1;
      }
      
      magma_imalloc(&d_incx, _numMatrices+1);
      magma_imalloc(&d_incy, _numMatrices+1);

      magmaSetvectorSafe(_numMatrices, h_incx, d_incx, _queue);
      magmaSetvectorSafe(_numMatrices, h_incy, d_incy, _queue);

      free(h_incx);
      free(h_incy);

      _rhsMatrices = &rhsMatricesSparsified; // Make sure that the order is correct

      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_Mult, _ABElems *sizeof(Magma_Scalar) );
        _h_Mult_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        _hE_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        magma_malloc( (void**) &_d_Mult_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dE_array,    _numMatrices * sizeof(Magma_Scalar*) );

        _h_Mult = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ABElems); // HMult c'est M21
        //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Magma_Scalar) );
        
        std::cout << "Allocation done" << std::endl;
        // Fill the arrays
        size_t sparseCount = 0;
        size_t currPos = 0;
        
        // _h_Mult receives A^-1 R below, so it stays allocated; only its host fill is skipped.
        for (size_t matrix_num = 0; matrix_num < (useGpuScatter() ? 0 : _numMatrices); matrix_num++){
          auto matrix  = rhsMatricesSparsified.at(_ids[matrix_num]);
          PetscInt m   = _ASizes[matrix_num];
          PetscInt n   = _BSizes[matrix_num];

          Magma_Scalar* dst = _h_Mult + currPos;

          // Get raw CSR arrays — no allocation, no copy
          PetscScalar  *vals;
          const PetscInt *ia, *ja;
          PetscInt nrows;
          PetscBool done;

          MatSeqAIJGetArray(matrix, &vals);
          MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE,&nrows, &ia, &ja, &done);

          // Scatter only the block [0..m) x [0..n) directly into h_Mult
          // col-major layout for MAGMA: dst[col * lda + row]
          for (PetscInt row = 0; row < m; row++) {
            for (PetscInt kk = ia[row]; kk < ia[row+1]; kk++) {
              PetscInt col = ja[kk];
              if (col >= n) break; // cols are sorted; skip outside block
              setMagma(dst[col * _ASizes[matrix_num] + row], vals[kk]);
            }
          }
          currPos += m * n;

          MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrix, &vals);
        }

        std::cout << "Required sparse memory : " << sparseCount * (sizeof(Magma_Scalar) + 2 * sizeof(size_t)) / 1e9 << std::endl;

        // Matrices filled

        // Allocate device memory
        
        //magma_malloc( (magma_ptr*) &_d_B, this->_ldda*_ldb*_numMatrices*sizeof(Magma_Scalar) );
        //magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );

        std::cout << " - padded size :  " << _paddedMatrixSize << std::endl;
        std::cout << " - rhsMat_m :  " << this->_lda << std::endl;
        std::cout << " - rhsMat_n :  " << _ldb << std::endl;
        std::cout << "_ldda : " << this->_ldda << std::endl;
        std::cout << "_lddb : " << _lddb << std::endl;
        std::cout << "_lda : " << this->_lda << std::endl;
        std::cout << "_ldb : " << _ldb << std::endl;
        std::cout << "_ASize : " << _ASize << std::endl;
        std::cout << "_BSize : " << _BSize << std::endl;
        std::cout << "_ABElems : " << _ABElems << std::endl;

        currPos = 0;
        for (size_t i = 0; i < _numMatrices; ++i) {
          _h_Mult_array[i] = _d_Mult + currPos;
          currPos += _ASizes[i] * _BSizes[i];
        }

        // Je vais utiliser B pour stocker "C"
        if (useGpuScatter()) {
          std::vector<size_t> multOff(_numMatrices, 0);
          for (size_t i = 1; i < _numMatrices; ++i) multOff[i] = multOff[i - 1] + (size_t)_ASizes[i - 1] * _BSizes[i - 1];
          scatterSparseToDevice(_numMatrices, [&](size_t m, auto &&emit) {
            scanBlock(rhsMatricesSparsified.at(_ids[m]), 0, _ASizes[m], 0, _BSizes[m], multOff[m], _ASizes[m], emit);
          }, [&](Magma_Scalar &d, const PetscScalar &v) { setMagma(d, v); }, _d_Mult, _ABElems, scalarTypeCodeOf<T_Scalar>(), _queue);
        } else {
          gpumemset(_d_Mult, 0, _ABElems * sizeof(Magma_Scalar));
          magmaSetvectorSafe(_ABElems, _h_Mult, _d_Mult, _queue);
        }
        magmaSetvectorSafe(_numMatrices, _h_Mult_array, _d_Mult_array, _queue);

        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          //magmablas_zlaset(MagmaFull, this->_ldda, _ldb*_numMatrices, MAGMA_Z_MAKE(0.0,0.0), MAGMA_Z_MAKE(0.0,0.0), _d_Mult, this->_ldda, _queue);
          // magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
          // magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_b, _dA_array, _d_lda, _d_Mult_array, _d_lda, _d_info_array, this->_numMatrices, _queue);
          // OK
          //magma_zgetmatrix(this->_lda, (size_t)_ldb*(size_t)_numMatrices, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          // magmablas_claset(MagmaFull, this->_ldda, _ldb*_numMatrices, MAGMA_C_MAKE(0.0,0.0), MAGMA_C_MAKE(0.0,0.0), _d_Mult, this->_ldda, _queue);
          // magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
          // magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_b, _dA_array, _d_lda, _d_Mult_array, _d_lda, _d_info_array, this->_numMatrices, _queue);
          //magma_cgetmatrix(this->_lda, (size_t)_ldb*(size_t)_numMatrices, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }

        magmaGetvectorSafe(_ABElems, _d_Mult, _h_Mult, _queue);
        
        //magma_free(_d_Mult);
        magma_free(_d_A);
        
        magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );
        //magma_malloc( (void**) &_dM21_array, _numMatrices * sizeof(Magma_Scalar*) );

        std::cout << "Allocating : " << ((size_t)_BSize*(size_t)sizeof(magma_int_t) + _BsqrdElems * sizeof(Magma_Scalar) + 2 * _BsqrdElems * sizeof(Magma_Scalar)) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

        magma_malloc( (magma_ptr*) &_d_A, _BsqrdElems * sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_X, _ABElems * sizeof(Magma_Scalar) );

        gpumemset(_d_A, 0, _BsqrdElems * sizeof(Magma_Scalar));
        gpumemset(_d_X, 0, _ABElems * sizeof(Magma_Scalar));

        currPos = 0;
        size_t currPos2 = 0;

        for (size_t i = 0; i < _numMatrices; ++i) {
          _hA_array[i] = _d_A + currPos;
          _hX_array[i] = _d_X + currPos2;
          currPos += _BSizes[i] * _BSizes[i];
          
          currPos2 += _BSizes[i] * _ASizes[i];
        }

        //magma_setvector(_BsqrdElems, sizeof(Magma_Scalar), _h_A, 1, _d_A, 1, _queue);
        uploadM12(_d_X);
        magmaSetvectorSafe(_numMatrices, _hA_array, _dA_array, _queue);
        magmaSetvectorSafe(_numMatrices, _hX_array, _dX_array, _queue);

        //magma_malloc( (magma_ptr*) &_d_M21, _lddb * this->_lda * _numMatrices * sizeof(Magma_Scalar) );;

        // Write to _hMult to save it for final solution !

        // B -> A^-1 * M21
        // A -> A^-1 -> Reutiliser pour T ig ? -> Realloc en BxB
        // Mult -> M21 -> peux désallouer trql
        // X -> 2ikM12

        // Cursed shit to use less VRAM : 
        // I'll split the gemm into two computation to reduce the peak VRAM consumption at the cost of more RAM used -> need to use less RAM because LUMI is not cool >:(
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          // magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
          // magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
          // magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, _numMatrices, _queue );
          // magma_zsetmatrix(_ldb, (size_t)this->_lda * (size_t)_numMatrices, _h_M12, _ldb, _d_X, _lddb, _queue);;
          // magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          
          //magma_zset_pointer( _dM21_array, _d_M21, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );

          magmablas_zgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_b, _d_a, MAGMA_Z_MAKE(1.0,0.0), _dX_array, _d_b, _d_Mult_array, _d_a, MAGMA_Z_MAKE(0.0,0.0),  _dA_array, _d_b, _numMatrices, _queue);
          // OK pour de vrai
          // MatMatMult(ik_test, A_fois_M21, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &ik_A_fois_M21);
          // std::cout << "ik Ammp ?" << std::endl;
          // MatView(ik_test, PETSC_VIEWER_STDOUT_WORLD);
          // magma_zprint_gpu( this->_lddb, this->_lda*_numMatrices, _d_X, this->_lddb, _queue);
          // std::cout << "ik A_fois_M21 mp ?" << std::endl;
          // MatView(A_fois_M21, PETSC_VIEWER_STDOUT_WORLD);
          // magma_zprint_gpu( this->_ldda, _ldb*_numMatrices, _d_B, this->_ldda, _queue);
          // std::cout << "ik A_fois_M21 gpu ?" << std::endl;
          // MatView(ik_A_fois_M21, PETSC_VIEWER_STDOUT_WORLD);
          // magma_zprint_gpu( this->_lddb, _ldb*_numMatrices, _d_A, this->_lddb, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          // magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
          // magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
          // magma_cset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, _numMatrices, _queue );
          // magma_csetmatrix(_ldb, (size_t)this->_lda * (size_t)_numMatrices, _h_M12, _ldb, _d_X, _lddb, _queue);

          //magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*(size_t)this->_lda, _numMatrices, _queue );

          magmablas_cgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_b, _d_a, MAGMA_C_MAKE(1.0,0.0), _dX_array, _d_b, _d_Mult_array, _d_a, MAGMA_C_MAKE(0.0,0.0),  _dA_array, _d_b, _numMatrices, _queue);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }

        magma_free(_d_Mult);
        magma_free(_d_X);

        //magma_malloc( (magma_ptr*) &_d_D_inv, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
        //magma_malloc( (magma_ptr*) &_d_Mult, (size_t)this->_lddb*(size_t)_ldb*(size_t)_numMatrices*(size_t)sizeof(Magma_Scalar) );
        magma_malloc( (void**) &_dD_array, _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dD_inv_array, _numMatrices * sizeof(Magma_Scalar*) );

        //magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_D, 1, _queue);
        
        //magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_D_inv, 1, _queue);
        //magma_setvector(this->_lddb*_ldb*_numMatrices, sizeof(Magma_Scalar), zeroedD, 1, _d_Mult, 1, _queue);
        magma_malloc( (magma_ptr*) &_d_E, _BsqrdElems * sizeof(Magma_Scalar) );

        _hE_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

        _h_E = useGpuScatter() ? nullptr : (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BsqrdElems);

        currPos = 0;

        for (size_t matrix_num = 0; matrix_num < (useGpuScatter() ? 0 : _numMatrices); matrix_num++){
          auto matrix = rhsMatricesSparsified[_ids[matrix_num]]; // Make sure that the order is correct
          //std::cout << "Full matrix:" << std::endl;
          PetscInt aSize  = _ASizes[matrix_num];
          PetscInt bSize  = _BSizes[matrix_num];

          PetscInt m, n; // m = number of rows, n = number of columns

          PetscScalar *vals;
          const PetscInt    *ia, *ja;
          PetscInt nrows;
          PetscBool    done;
          MatSeqAIJGetArray(matrix, &vals);
          MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

          // Block E: rows [aSize, aSize+bSize) x cols [0, bSize)
          for (PetscInt row = aSize; row < aSize + bSize; row++) {
            PetscInt local_row = row - aSize;
            for (PetscInt kk = ia[row]; kk < ia[row+1]; kk++) {
              PetscInt col = ja[kk];
              if (col >= bSize) break; // cols are sorted; nothing further is in-block
              setMagma(_h_E[currPos + col * bSize + local_row], vals[kk]);
            }
          }

          currPos += bSize * bSize;

          MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrix, &vals);
        }

        {
          std::vector<size_t> bOff(_numMatrices, 0);
          for (size_t i = 1; i < _numMatrices; ++i) bOff[i] = bOff[i - 1] + (size_t)_BSizes[i - 1] * _BSizes[i - 1];
          if (useGpuScatter()) {
            scatterSparseToDevice(_numMatrices, [&](size_t m, auto &&emit) {
              const PetscInt a = _ASizes[m], b = _BSizes[m];
              scanBlock(rhsMatricesSparsified.at(_ids[m]), a, a + b, 0, b, bOff[m], b, emit);
            }, [&](Magma_Scalar &d, const PetscScalar &v) { setMagma(d, v); }, _d_E, _BsqrdElems, scalarTypeCodeOf<T_Scalar>(), _queue);
          } else {
            gpumemset(_d_E, 0, _BsqrdElems * sizeof(Magma_Scalar));
            magmaSetvectorSafe(_BsqrdElems, _h_E, _d_E, _queue);
          }
        }
        free(_h_E);
        currPos = 0;
        for (size_t i = 0; i < _numMatrices; ++i) {
          _hE_array[i] = _d_E + currPos;
          currPos += _BSizes[i] * _BSizes[i];
        }
        magmaSetvectorSafe(_numMatrices, _hE_array, _dE_array, _queue);
        // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        //   //magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_E, this->_lddb, _queue);
        //   magma_zsetmatrix( this->_ldb, _ldb*_numMatrices, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
        //   free(_h_E);
        //   magma_zset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, _numMatrices, _queue );
        // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        //   magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_E, this->_lddb, _queue);
        //   magma_csetmatrix( this->_ldb, _ldb*_numMatrices, _h_E, this->_ldb, _d_E, this->_lddb, _queue );
        //   free(_h_E);
        //   magma_cset_pointer( _dE_array, _d_E, this->_lddb, 0, 0, this->_lddb*_ldb, _numMatrices, _queue );
        // }

        _h_D = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BsqrdElems);
        size_t nnz_D = 0;
        std::vector<size_t> positions(_numMatrices, 0);
        currPos = 0;
        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          positions[matrix_num] = currPos;
          currPos += _BSizes[matrix_num] * _BSizes[matrix_num];
        }

        // _h_D receives the LU factors of D below; with the GPU scatter only its host fill is skipped.
        #pragma omp parallel for
        for (size_t matrix_num = 0; matrix_num < (useGpuScatter() ? 0 : _numMatrices); matrix_num++){
          auto id = _ids[matrix_num];
          auto matrix = (*_systemMatricesPetsc)[id];
          PetscInt aSize             = _ASizes[matrix_num];
          PetscInt bSize             = _BSizes[matrix_num];
          
          // if (bSize < this->_ldb) {
          //   for (PetscInt j = bSize; j < this->_ldb; j++) {
          //     setMagmaReal(_h_D[positions[matrix_num] + j * bSize + j], 1.0);
          //   }
          // }

          PetscScalar *vals;
          const PetscInt    *ia, *ja;
          PetscInt           nrows;
          PetscBool          done;

          MatSeqAIJGetArray(matrix, &vals);
          MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE,&nrows, &ia, &ja, &done);

          for (PetscInt row = aSize; row < aSize + bSize; row++) {
            for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
              PetscInt col = ja[kk];
              if (col < aSize)          continue;
              if (col >= aSize + bSize) break;

              setMagma(_h_D[positions[matrix_num] + (col - aSize) * bSize + (row - aSize)], vals[kk]);
            }
          }

          MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
          MatSeqAIJRestoreArray(matrix, &vals);
        }


        std::cout << "Mean fill-in of D : " << (double)nnz_D / (double)(_ldb * _ldb * _numMatrices) * 100 << " %" << std::endl;
        
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          magmablas_zgeadd_vbatched(_d_b, _d_b, MAGMA_Z_MAKE(-1.0,0.0), _dE_array, _d_b, _dA_array, _d_b, _numMatrices, _queue);
          
          magma_free(_dE_array);
          magma_free(_d_E);
          //magma_free(_d_D); // 942
          magma_malloc( (magma_ptr*) &_d_D, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          if (useGpuScatter()) {
            scatterSparseToDevice(_numMatrices, [&](size_t m, auto &&emit) {
              const PetscInt a = _ASizes[m], b = _BSizes[m];
              scanBlock((*_systemMatricesPetsc)[_ids[m]], a, a + b, a, a + b, positions[m], b, emit);
            }, [&](Magma_Scalar &d, const PetscScalar &v) { setMagma(d, v); }, _d_D, _BsqrdElems, scalarTypeCodeOf<T_Scalar>(), _queue);
          } else {
            magmaSetvectorSafe(_BsqrdElems, _h_D, _d_D, _queue);
          }
          _hD_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

          currPos = 0;
          for (size_t i = 0; i < _numMatrices; ++i) {
            _hD_array[i] = _d_D + currPos;
            currPos += _BSizes[i] * _BSizes[i];
          }

          magmaSetvectorSafe(_numMatrices, _hD_array, _dD_array, _queue);

          // magma_zsetmatrix( this->_ldb, this->_ldb*_numMatrices, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
          // magma_zset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );

          magma_zgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, _numMatrices, _queue);

          magmaGetvectorSafe(_BsqrdElems, _d_D, _h_D, _queue);
          //magma_zgetmatrix(this->_ldb, this->_ldb*_numMatrices, _d_D, this->_lddb, _h_D, this->_ldb, _queue); // h_A has Alu
          
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, _dD_array, _d_ldb, _dA_array, _d_ldb, _d_info_array, this->_numMatrices, _queue);
          magmaScalRealSafe(_BsqrdElems, -1.0, _d_A, _queue);
          magma_free(_d_D);
          
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          magmablas_cgeadd_vbatched(_d_b, _d_b, MAGMA_C_MAKE(-1.0,0.0), _dE_array, _d_b, _dA_array, _d_b, _numMatrices, _queue);

          magma_free(_dE_array);
          magma_free(_d_E);
          //magma_free(_d_D); // 942
          magma_malloc( (magma_ptr*) &_d_D, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          if (useGpuScatter()) {
            scatterSparseToDevice(_numMatrices, [&](size_t m, auto &&emit) {
              const PetscInt a = _ASizes[m], b = _BSizes[m];
              scanBlock((*_systemMatricesPetsc)[_ids[m]], a, a + b, a, a + b, positions[m], b, emit);
            }, [&](Magma_Scalar &d, const PetscScalar &v) { setMagma(d, v); }, _d_D, _BsqrdElems, scalarTypeCodeOf<T_Scalar>(), _queue);
          } else {
            magmaSetvectorSafe(_BsqrdElems, _h_D, _d_D, _queue);
          }
          _hD_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

          currPos = 0;
          for (size_t i = 0; i < _numMatrices; ++i) {
            _hD_array[i] = _d_D + currPos;
            currPos += _BSizes[i] * _BSizes[i];
          }

          magmaSetvectorSafe(_numMatrices, _hD_array, _dD_array, _queue);

          // magma_zsetmatrix( this->_ldb, this->_ldb*_numMatrices, _h_D, this->_ldb, _d_D, this->_lddb, _queue );
          // magma_zset_pointer( _dD_array, _d_D, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );

          magma_cgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, _numMatrices, _queue);

          magmaGetvectorSafe(_BsqrdElems, _d_D, _h_D, _queue);
          //magma_zgetmatrix(this->_ldb, this->_ldb*_numMatrices, _d_D, this->_lddb, _h_D, this->_ldb, _queue); // h_A has Alu
          
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, _dD_array, _d_ldb, _dA_array, _d_ldb, _d_info_array, this->_numMatrices, _queue);
          magmaScalRealSafe(_BsqrdElems, -1.0, _d_A, _queue);
          magma_free(_d_D);
          magma_free(_dD_array);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {

        } else {

        }

        // Live-set high-water marks along this path, in order:
        //   _d_A(A^2) + _d_Mult(A*B)                  -> before _d_A is freed
        //   _d_Mult(A*B) + _d_A(B^2) + _d_X(A*B)      -> the Schur gemm
        //   _d_A(B^2) + _d_E(B^2), then + _d_D(B^2)   -> the geadd / factorisation
        //   _d_A(B^2) + _d_A_inv(A^2)                 -> back in factAndSolve
        //   _d_A(B^2) + _d_D_inv(B^2) + _d_M12(A*B)
        peakMem = std::max(std::max(_AsqrdElems + _ABElems, _BsqrdElems + 2 * _ABElems), std::max(_AsqrdElems + _BsqrdElems, 2 * _BsqrdElems + _ABElems));

      } else {
        // Split the computation of the Schur complement into batches sized by a VRAM budget.
        
        auto batchCost = [](size_t a2, size_t b2, size_t ab) {
          return std::max(a2 + ab, b2 + 2 * ab);
        };

        size_t freeMemNow = 0, totalMemNow = 0;
        #ifdef USE_CUDA
        cudaMemGetInfo(&freeMemNow, &totalMemNow);
        #endif
        #ifdef USE_HIP
        hipMemGetInfo(&freeMemNow, &totalMemNow);
        #endif
        // The RHS buffers (_d_gin: a x nrhs, _d_B and _d_X: b x nrhs) are allocated after this split. The safety
        // factor absorbs them for one RHS; the extra RHS have to come out of the free VRAM first (64 RHS ~ 7 GB).
        if (_plannedNumRhs > 1) {
          size_t sumA = 0, sumB = 0;
          for (size_t i = 0; i < _numMatrices; i++) { sumA += _ASizes[i]; sumB += _BSizes[i]; }
          const size_t rhsReserve = (sumA + 2 * sumB) * (size_t)(_plannedNumRhs - 1) * sizeof(Magma_Scalar);
          freeMemNow = (freeMemNow > rhsReserve) ? freeMemNow - rhsReserve : 0;
          std::cout << "Batch split : reserving " << rhsReserve / (1024.0 * 1024.0 * 1024.0) << " GB of VRAM for "
                    << _plannedNumRhs << " right-hand sides" << std::endl;
        }

        // The split is tunable without recompiling, which matters on machines where the
        // scheduler's idea of available memory differs from /proc's (LUMI, packed nodes):
        //   GMSHDDM_SCHUR_VRAM_FRACTION    share of free VRAM one batch may occupy       (default 0.70)
        //   GMSHDDM_SCHUR_HOST_FRACTION    share of host MemAvailable for dense staging  (default 0.50)
        //                                  (_h_Schur, streaming _h_stage, getFinalSolution)
        //   GMSHDDM_SCHUR_MINIMIZE_MEMORY  ignore both fractions and drive VRAM and host RAM down
        //                                  to their common floor instead (see below)
        //   GMSHDDM_SCHUR_MIN_BATCH_TARGET batch count for minimize-memory mode          (default 8)
        //   GMSHDDM_SCHUR_STREAM_COMPLEMENT  keep the complement resident on the GPU instead of
        //                                    accumulating it in host RAM (default off)
        auto envFraction = [](const char* name, double fallback) {
          const char* v = std::getenv(name);
          if (v == NULL) return fallback;
          const double parsed = std::atof(v);
          if (parsed <= 0.0 || parsed > 1.0) {
            std::cout << "WARNING : " << name << "=" << v
                      << " is out of (0,1], keeping the default " << fallback << std::endl;
            return fallback;
          }
          return parsed;
        };
        auto envFlag = [](const char* name) {
          const char* v = std::getenv(name);
          if (v == NULL) return false;
          const std::string s(v);
          return s == "1" || s == "true" || s == "TRUE" || s == "yes" || s == "YES"
              || s == "on" || s == "ON";
        };
        auto envInt = [](const char* name, long fallback) {
          const char* v = std::getenv(name);
          if (v == NULL) return fallback;
          const long parsed = std::atol(v);
          if (parsed <= 0) {
            std::cout << "WARNING : " << name << "=" << v
                      << " is not a positive integer, keeping the default " << fallback << std::endl;
            return fallback;
          }
          return parsed;
        };

        // A batch always holds at least one subdomain, so no split can push the per-batch VRAM
        // below the largest single subdomain's working set. Needed by both budget modes.
        size_t worstSingle = 0;
        for (size_t i = 0; i < _numMatrices; i++) {
          worstSingle = std::max(worstSingle, batchCost(_ASizes[i] * (size_t)_ASizes[i],
                                                       _BSizes[i] * (size_t)_BSizes[i],
                                                       _ASizes[i] * (size_t)_BSizes[i]));
        }

        // Try to get the number of process on this node from the env variables.
        int ranksOnThisNode = 1;
        {
          const char* ompiLocal = std::getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
          const char* slurmPerNode = std::getenv("SLURM_NTASKS_PER_NODE");
          if (ompiLocal != NULL && std::atoi(ompiLocal) > 0) {
            ranksOnThisNode = std::atoi(ompiLocal);
          } else if (slurmPerNode != NULL && std::atoi(slurmPerNode) > 0) {
            ranksOnThisNode = std::atoi(slurmPerNode);
          } else {
            unsigned int worldSize = gmshddm::mpi::getMPISize();
            if (worldSize >= 1) ranksOnThisNode = (int)worldSize;
          }
        }
        if (ranksOnThisNode < 1) ranksOnThisNode = 1;

        // Use SLURM env memory set to get real available host RAM. Fallback to proc/mem if no SLURM
        size_t hostAvailKB = 0;
        // For SLURM jobs, take Slurm targets into account instead of proc/meminfo since it is unreliable on non-full node runs
        bool hostAvailIsStaticBudget = false;
        {
          const char* memPerGpu  = std::getenv("SLURM_MEM_PER_GPU");
          const char* memPerNode = std::getenv("SLURM_MEM_PER_NODE");
          const char* memPerCpu  = std::getenv("SLURM_MEM_PER_CPU");
          const char* cpusPerTask = std::getenv("SLURM_CPUS_PER_TASK");
          if (memPerGpu != NULL && std::atol(memPerGpu) > 0) {
            hostAvailKB = (size_t)std::atol(memPerGpu) * 1024ULL * (size_t)ranksOnThisNode;
            hostAvailIsStaticBudget = true;
          } else if (memPerNode != NULL && std::atol(memPerNode) > 0) {
            hostAvailKB = (size_t)std::atol(memPerNode) * 1024ULL;
            hostAvailIsStaticBudget = true;
          } else if (memPerCpu != NULL && std::atol(memPerCpu) > 0) {
            long cpusPerTaskVal = (cpusPerTask != NULL && std::atol(cpusPerTask) > 0) ? std::atol(cpusPerTask) : 1;
            hostAvailKB = (size_t)std::atol(memPerCpu) * 1024ULL * (size_t)cpusPerTaskVal * (size_t)ranksOnThisNode;
            hostAvailIsStaticBudget = true;
          } else {
            std::ifstream file("/proc/meminfo");
            std::string line;
            while (std::getline(file, line)) {
              if (line.rfind("MemAvailable:", 0) == 0) {
                sscanf(line.c_str(), "MemAvailable: %lu kB", &hostAvailKB);
                break;
              }
            }
          }

          // Consider currently used ram
          if (hostAvailIsStaticBudget) {
            RAMInfo ram = getRAMInfo();
            const size_t alreadyUsedKB = (size_t)(ram.usedGB * 1024.0 * 1024.0) * (size_t)ranksOnThisNode;
            hostAvailKB = (hostAvailKB > alreadyUsedKB) ? (hostAvailKB - alreadyUsedKB) : 0;
          }
        }

        // Sentinel meaning "the host side imposes no constraint": bigger than any prefix + block.
        const size_t hostNoCap = _BsqrdElems + _AsqrdElems + 1;

        const bool minimizeMemory = envFlag("GMSHDDM_SCHUR_MINIMIZE_MEMORY");
        const double vramSafetyFactor = envFraction("GMSHDDM_SCHUR_VRAM_FRACTION", 0.70);
        const double hostSafetyFactor = envFraction("GMSHDDM_SCHUR_HOST_FRACTION", 0.50);

        // With unified memory, only one pool is used (instead of host/device pools)
        const bool unifiedMem = schurDeviceIsUnified();
        size_t unifiedAvailElems = 0;  // pool ceiling per rank, before the safety factor
        size_t unifiedPoolElems  = 0;  // = unifiedAvailElems * vramSafetyFactor : the budget
        int ranksPerDevice = 1;
        if (unifiedMem) {
          int deviceCount = 1;
#if defined(USE_HIP)
          hipGetDeviceCount(&deviceCount);
#elif defined(USE_CUDA)
          cudaGetDeviceCount(&deviceCount);
#endif
          if (deviceCount < 1) deviceCount = 1;
          // Should (? i hope) always be one
          ranksPerDevice = std::max(1, ranksOnThisNode / deviceCount);

          const size_t deviceLive = (totalMemNow > freeMemNow) ? (totalMemNow - freeMemNow) : 0;
          const size_t hostLive   = schurReadHostMemCurrent();
          const size_t used       = deviceLive + hostLive;

          // Ceiling 1: this APU's HBM partition, shared by the ranks on this device.
          const size_t hbmAvail = (totalMemNow > used) ? (totalMemNow - used) : 0;
          size_t avail = (size_t)((double)hbmAvail / (double)ranksPerDevice);

          // Ceiling 2: the cgroup / SLURM limit (the job OOM-kills there first). It usually sits
          // on the job/step cgroup, shared by every rank on the node: split its headroom, measured
          // at that same level, or each rank plans against the whole limit. Device memory is
          // charged on top to stay safe in case it is not counted by the cgroup.
          size_t cgroupCurrent = 0;
          bool cgroupIsOwn = true;
          const size_t cgroupMax = schurReadHostMemMax(&cgroupCurrent, &cgroupIsOwn);
          const int ranksInCgroup = cgroupIsOwn ? 1 : ranksOnThisNode;
          size_t cgroupAvail = 0;
          if (cgroupMax > 0) {
            if (cgroupCurrent == 0) cgroupCurrent = hostLive * (size_t)ranksInCgroup;
            const size_t share = (cgroupMax > cgroupCurrent)
              ? (size_t)((double)(cgroupMax - cgroupCurrent) / (double)ranksInCgroup) : 0;
            cgroupAvail = (share > deviceLive) ? share - deviceLive : 0;
            avail = std::min(avail, cgroupAvail);
          }

          unifiedAvailElems = avail / sizeof(Magma_Scalar);
          unifiedPoolElems  = (size_t)((double)unifiedAvailElems * vramSafetyFactor);

          const double toGiB = 1.0 / (1024.0 * 1024.0 * 1024.0);
          std::cout << "Unified memory : HBM partition " << totalMemNow * toGiB << " GB";
          std::cout << ", live " << used * toGiB << " GB (" << deviceLive * toGiB << " device + "
                    << hostLive * toGiB << " cgroup)";
          if (ranksPerDevice > 1) std::cout << " / " << ranksPerDevice << " ranks/device";
          if (cgroupMax > 0)
            std::cout << " | cgroup limit " << cgroupMax * toGiB << " GB, used " << cgroupCurrent * toGiB
                      << " GB over " << ranksInCgroup << " rank(s) -> share " << cgroupAvail * toGiB << " GB";
          std::cout << " | free " << avail * toGiB << " GB";
          std::cout << " -> pool budget " << unifiedPoolElems * sizeof(Magma_Scalar) * toGiB
                    << " GB (" << vramSafetyFactor << ", working set + staging together)" << std::endl;
        }

        // One host-RAM budget for every transient dense staging buffer, driven by the same
        // GMSHDDM_SCHUR_HOST_FRACTION as _h_Schur -- no per-phase knob. getFinalSolution reads
        // this back. Fall back to ~2 GB when host RAM can't be queried; never below the worst
        // single subdomain so one always fits.
        _hostStageBudgetElems = (hostAvailKB > 0)
          ? (size_t)((double)hostAvailKB * 1024.0 * hostSafetyFactor
                     / (double)ranksOnThisNode) / sizeof(Magma_Scalar)
          : (size_t)(2.0 * 1024.0 * 1024.0 * 1024.0 / sizeof(Magma_Scalar));
        // Unified: the staging rides the same pool as the working set (getFinalSolution
        // reads this back to size its own host staging).
        if (unifiedMem) _hostStageBudgetElems = unifiedPoolElems;
        _hostStageBudgetElems = std::max(_hostStageBudgetElems, worstSingle);

        size_t budgetElems  = 0; // per-batch VRAM cap
        size_t hostCapElems = 0; // cap on _h_Schur, i.e. on prefix + this batch's staging block
        long minBatchTarget = 0; // > 0 in minimize-memory mode: split into exactly this many batches

        // Can't be smaller than all Schur complements or the single largest subdomain
        const size_t theoreticalFloor = std::max(_BsqrdElems, worstSingle);

        if (minimizeMemory) {
          // Use as little memory as possible but never more batches than target
          // (This will always be Schur Min batch since the least batches we have, the less memory is used)
          const long targetBatches = envInt("GMSHDDM_SCHUR_MIN_BATCH_TARGET", 16);
          minBatchTarget = targetBatches;
          std::cout << "GMSHDDM_SCHUR_MINIMIZE_MEMORY is set: splitting into exactly " << targetBatches
                    << " batches (tune with GMSHDDM_SCHUR_MIN_BATCH_TARGET) regardless of free "
                    << "memory -- only the irreducible floor can force more" << std::endl;

          const size_t totalVramCost = batchCost(_AsqrdElems, _BsqrdElems, _ABElems);
          budgetElems = std::max(theoreticalFloor, totalVramCost / (size_t)targetBatches);

          // _h_Schur's room beyond the resident complement stages one batch's A^2 block (see the
          // schurSize formula below); spreading the total A^2 over the same target batch count
          // gives the matching per-batch staging allowance.
          hostCapElems = std::max(theoreticalFloor, _BsqrdElems + _AsqrdElems / (size_t)targetBatches);

          const size_t ceilingElems = unifiedMem ? unifiedAvailElems
                                    : (freeMemNow > 0) ? freeMemNow / sizeof(Magma_Scalar) : 0;
          if (ceilingElems > 0 && budgetElems > ceilingElems) {
            std::cout << "WARNING : GMSHDDM_SCHUR_MIN_BATCH_TARGET=" << targetBatches
                      << " implies a per-batch VRAM footprint of "
                      << budgetElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB, more than the available pool ("
                      << ceilingElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB) : raise the target or it may not fit" << std::endl;
          }
          if (hostAvailKB > 0) {
            const size_t rankHostElems = (size_t)((double)hostAvailKB * 1024.0
                                                  / (double)ranksOnThisNode) / sizeof(Magma_Scalar);
            if (hostCapElems > rankHostElems) {
              std::cout << "WARNING : GMSHDDM_SCHUR_MIN_BATCH_TARGET=" << targetBatches
                        << " implies a host footprint of "
                        << hostCapElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                        << " GB, more than this rank's share of MemAvailable ("
                        << rankHostElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                        << " GB over " << ranksOnThisNode << " rank(s)) : raise the target or it may not fit" << std::endl;
            }
          }
          if (ceilingElems > 0 && theoreticalFloor > ceilingElems) {
            std::cout << "WARNING : the irreducible footprint ("
                      << theoreticalFloor * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB) already exceeds the available pool ("
                      << ceilingElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB) : no batching can make this problem fit on this GPU" << std::endl;
          }
          if (hostAvailKB > 0) {
            const size_t rankHostElems = (size_t)((double)hostAvailKB * 1024.0
                                                  / (double)ranksOnThisNode) / sizeof(Magma_Scalar);
            if (theoreticalFloor > rankHostElems) {
              std::cout << "WARNING : the irreducible host footprint ("
                        << theoreticalFloor * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                        << " GB) exceeds this rank's share of MemAvailable ("
                        << rankHostElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                        << " GB over " << ranksOnThisNode << " rank(s))" << std::endl;
            }
          }
        } else {
          budgetElems = unifiedMem
            ? unifiedPoolElems
            : (size_t)((double)freeMemNow * vramSafetyFactor) / sizeof(Magma_Scalar);

          if (budgetElems == 0) { // driver reported nothing usable, fall back to the old fixed split
            budgetElems = batchCost(_AsqrdElems, _BsqrdElems, _ABElems) / 6 + 1;
            std::cout << "WARNING : could not query free GPU memory, falling back to a 6-way split" << std::endl;
          }

          // A single subdomain must fit, otherwise no split can help; warn rather than loop forever.
          if (worstSingle > budgetElems) {
            std::cout << "WARNING : the largest subdomain alone needs "
                      << worstSingle * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB of VRAM but the budget is only "
                      << budgetElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB : batches will exceed the budget" << std::endl;
            budgetElems = worstSingle;
          }

          // Unified: no separate host pool -- the split loop charges the staging frontier
          // against budgetElems together with the working set, so an independent cap here
          // would only double-count. Discrete: the host RAM is its own pool.
          hostCapElems = unifiedMem
            ? hostNoCap
            : (size_t)((double)hostAvailKB * 1024.0 * hostSafetyFactor
                       / (double)ranksOnThisNode) / sizeof(Magma_Scalar);

          // The complement itself is unavoidable; if it alone busts the budget, apply the safety
          // factor only to what the rank's share leaves beyond it, and never below the smallest
          // staging that still works. Never uncap: with several ranks per node it gets OOM-killed.
          if (hostCapElems <= _BsqrdElems) {
            size_t worstSingleA2 = 0;
            for (size_t i = 0; i < _numMatrices; i++)
              worstSingleA2 = std::max(worstSingleA2, (size_t)_ASizes[i] * (size_t)_ASizes[i]);
            const size_t rankShareElems = (size_t)((double)hostAvailKB * 1024.0
                                                   / (double)ranksOnThisNode) / sizeof(Magma_Scalar);
            const size_t minCap = _BsqrdElems + worstSingleA2;
            std::cout << "WARNING : the Schur complement alone ("
                      << _BsqrdElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB) already exceeds this rank's host budget ("
                      << hostCapElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                      << " GB) : shrinking the staging headroom, expect more tail batches" << std::endl;
            const size_t spare = (rankShareElems > _BsqrdElems) ? rankShareElems - _BsqrdElems : 0;
            hostCapElems = std::max(_BsqrdElems + (size_t)((double)spare * hostSafetyFactor), minCap);
          }
        }

        if (_streamComplement) {
          // _d_Schur (B^2_total) stays resident on the GPU for the whole batch loop instead of
          // being staged on the host, so the per-batch working set has to fit in the VRAM left
          // after it. There is no _h_Schur, so host staging is one small reused buffer that the
          // VRAM budget already bounds -- drop the host cap entirely.
          const size_t freeElems = unifiedMem ? unifiedAvailElems
                                 : (freeMemNow > 0) ? freeMemNow / sizeof(Magma_Scalar) : 0;
          if (freeElems > _BsqrdElems) {
            const size_t streamBudget = (size_t)((double)(freeElems - _BsqrdElems) * vramSafetyFactor);
            budgetElems = std::min(budgetElems, std::max(streamBudget, worstSingle));
          } else {
            budgetElems = worstSingle; // best effort; the complement itself may not fit
          }
          // _h_Schur is gone, but each batch still stages one A^2/B^2/AB block on the host
          // (_h_stage). Keep that within the shared host budget too, so the same
          // GMSHDDM_SCHUR_HOST_FRACTION bounds host RAM in streaming mode.
          budgetElems = std::max(std::min(budgetElems, _hostStageBudgetElems), worstSingle);
          hostCapElems = hostNoCap;
          const double toGiB = sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0);
          std::cout << "Streaming complement : _d_Schur (" << _BsqrdElems * toGiB
                    << " GB) resident on GPU through preprocessing; per-batch working-set budget "
                    << budgetElems * toGiB << " GB (VRAM & host), host _h_Schur eliminated" << std::endl;
        }

        // Balance the batches so that each gets roughly the same share of the total mem cost
        auto partitionBalanced = [&](size_t numBatchesWanted) {
          numBatchesWanted = std::max((size_t)1, std::min(numBatchesWanted, (size_t)_numMatrices));
          const size_t totalVramCost = batchCost(_AsqrdElems, _BsqrdElems, _ABElems);
          std::vector<size_t> sizes;
          size_t cumA2 = 0, cumB2 = 0, cumAB = 0;
          size_t curCount = 0, batchesEmitted = 0;
          for (size_t i = 0; i < _numMatrices; i++) {
            cumA2 += _ASizes[i] * (size_t)_ASizes[i];
            cumB2 += _BSizes[i] * (size_t)_BSizes[i];
            cumAB += _ASizes[i] * (size_t)_BSizes[i];
            curCount++;

            const size_t remainingAfterThis = _numMatrices - 1 - i;
            const size_t batchesStillNeededAfterThis = numBatchesWanted - batchesEmitted - 1;
            const bool moreBatchesLeft = batchesEmitted + 1 < numBatchesWanted;
            const bool mustCutNow = moreBatchesLeft && remainingAfterThis <= batchesStillNeededAfterThis;
            const bool reachedShare = batchCost(cumA2, cumB2, cumAB)
                                     >= totalVramCost * (batchesEmitted + 1) / numBatchesWanted;

            if (curCount > 0 && moreBatchesLeft && (reachedShare || mustCutNow)) {
              sizes.push_back(curCount);
              batchesEmitted++;
              curCount = 0;
            }
          }
          if (curCount > 0) sizes.push_back(curCount);
          return sizes;
        };

        _preproBatchSizes.clear();
        if (minimizeMemory) {
          // Exactly the requested count; free memory never changes it (see the block above).
          _preproBatchSizes = partitionBalanced((size_t)minBatchTarget);
        } else {
          size_t curCount = 0, curA2 = 0, curB2 = 0, curAB = 0;
          size_t prefixB2 = 0; // B^2 already committed to _h_Schur by the emitted batches
          for (size_t i = 0; i < _numMatrices; i++) {
            const size_t a2 = _ASizes[i] * (size_t)_ASizes[i];
            const size_t b2 = _BSizes[i] * (size_t)_BSizes[i];
            const size_t ab = _ASizes[i] * (size_t)_BSizes[i];

            // _h_Schur stages this batch's A block at offset prefixB2, so the array has to reach
            // prefixB2 + A^2_batch. Testing against the running prefix instead of assuming the
            // worst case (prefix == B^2_total, which is what a constant staging allowance
            // amounts to) is what lets the early batches stay large and only the tail batches
            // shrink -- and the tail is exactly where the staging has to give way.
            const size_t work = batchCost(curA2 + a2, curB2 + b2, curAB + ab);

            // Host side live at the same time as the device working set:
            //   accumulating -> _h_Schur, high-water max(B^2_total, prefix + this batch's A^2)
            //   streaming    -> _h_stage, one reused block (largest of A^2 / B^2 / AB this batch)
            const size_t hostSide = _streamComplement
              ? std::max(curA2 + a2, std::max(curB2 + b2, curAB + ab))
              : std::max(_BsqrdElems, prefixB2 + curA2 + a2);

            bool over;
            if (unifiedMem) {
              // One HBM pool: working set and host staging are live together, so the
              // constraint is their SUM against one budget. (In streaming mode the
              // resident _d_Schur was already carved out of budgetElems above.)
              over = (work + hostSide > budgetElems);
            } else {
              // Discrete GPU: VRAM and host RAM are separate pools, tests independent.
              over = (work > budgetElems) || ((prefixB2 + curA2 + a2) > hostCapElems);
            }
            if (curCount > 0 && over) {
              _preproBatchSizes.push_back(curCount);
              prefixB2 += curB2;
              curCount = 0; curA2 = 0; curB2 = 0; curAB = 0;
            }
            curCount++; curA2 += a2; curB2 += b2; curAB += ab;
          }
          if (curCount > 0) _preproBatchSizes.push_back(curCount);
        }

        // A per-batch A^2 / B^2 / AB block may still exceed the 32-bit magma_int_t element count
        // that magma_set/getvector take: magmaSetvectorSafe / magmaGetvectorSafe split any such
        // copy into <2^31-element passes, so the batch split is left to the VRAM / host budgets
        // alone and oversized blocks are moved in multiple transfer passes rather than forcing
        // extra batches here.

        _numberOfPreproBatches = _preproBatchSizes.size();

        _maxBatchSize = 0;
        for (size_t i = 0; i < _numberOfPreproBatches; i++) {
          _maxBatchSize = std::max(_maxBatchSize, _preproBatchSizes[i]);
        }

        // Predict what the split actually costs, with the same formulas the allocations use, so
        // the log can be held against the measured peaks directly.
        // predHost is the host-side peak: _h_Schur's size when accumulating, or the single
        // reused staging buffer when streaming. predVram adds the resident complement to the
        // per-batch working set in streaming mode, since both are live at once there.
        size_t predVram = _BsqrdElems; // the resident complement is a floor on its own
        size_t predHost = _streamComplement ? 0 : _BsqrdElems;
        {
          size_t mat = 0, prefixB2 = 0;
          for (size_t b = 0; b < _numberOfPreproBatches; b++) {
            size_t a2 = 0, b2 = 0, ab = 0;
            for (size_t k = 0; k < _preproBatchSizes[b]; k++, mat++) {
              a2 += _ASizes[mat] * (size_t)_ASizes[mat];
              b2 += _BSizes[mat] * (size_t)_BSizes[mat];
              ab += _ASizes[mat] * (size_t)_BSizes[mat];
            }
            const size_t batchWork = batchCost(a2, b2, ab);
            if (_streamComplement) {
              predVram = std::max(predVram, _BsqrdElems + batchWork);
              predHost = std::max(predHost, std::max(a2, std::max(b2, ab)));
            } else {
              predVram  = std::max(predVram, batchWork);
              predHost  = std::max(predHost, prefixB2 + a2);
            }
            prefixB2 += b2;
          }
        }

        const double toGB = sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0);
        if (minimizeMemory) {
          std::cout << "Batch split [minimize-memory] : floor " << theoreticalFloor * toGB << " GB"
                    << " (resident complement " << _BsqrdElems * toGB
                    << " GB, largest single subdomain " << worstSingle * toGB << " GB)"
                    << " -> VRAM budget " << budgetElems * toGB << " GB"
                    << " | host budget ";
          if (hostCapElems == hostNoCap) std::cout << "uncapped";
          else std::cout << hostCapElems * toGB << " GB";
          std::cout << std::endl;
        } else if (unifiedMem) {
          std::cout << "Batch split [unified] : pool " << unifiedAvailElems * toGB << " GB free";
          if (ranksPerDevice > 1) std::cout << " (per rank, " << ranksPerDevice << "/device)";
          std::cout << " -> budget " << budgetElems * toGB << " GB (" << vramSafetyFactor
                    << ", working set + staging together) | host cap ";
          if (hostCapElems == hostNoCap) std::cout << "uncapped (bounded by the pool)";
          else std::cout << hostCapElems * toGB << " GB";
          std::cout << std::endl;
        } else {
          std::cout << "Batch split : VRAM free " << freeMemNow / (1024.0 * 1024.0 * 1024.0)
                    << " GB -> budget " << budgetElems * toGB << " GB (" << vramSafetyFactor << ")"
                    << " | host available " << hostAvailKB / (1024.0 * 1024.0) << " GB over "
                    << ranksOnThisNode << " rank(s) on this node -> _h_Schur cap ";
          if (hostCapElems == hostNoCap) std::cout << "uncapped";
          else std::cout << hostCapElems * toGB << " GB (" << hostSafetyFactor << ")";
          std::cout << std::endl;
        }
        std::cout << "            -> " << _numberOfPreproBatches << " preprocessing batches"
                  << " (largest holds " << _maxBatchSize << " subdomains)" << std::endl;
        std::cout << "            -> predicted peaks : VRAM " << predVram * toGB
                  << (_streamComplement ? " GB | host staging " : " GB | _h_Schur ")
                  << predHost * toGB << " GB";
        if (unifiedMem) {
          // Both live in the same pool, so the constraint is their sum.
          const size_t combined = _streamComplement ? predVram : (predVram + predHost);
          std::cout << " -> combined " << combined * toGB << " GB of the "
                    << unifiedAvailElems * toGB << " GB pool"
                    << (combined > unifiedAvailElems ? "  ** OVER **" : "");
        } else if (!_streamComplement && predHost > predVram) {
          std::cout << " (host over VRAM by " << (predHost - predVram) * toGB
                    << " GB : the tail batches cannot stage an A block inside the complement)";
        }
        std::cout << std::endl;

        // I will just precompute EVERYTHING because it is simple ig ?

        _ASizesBP.resize(_numberOfPreproBatches);
        _BSizesBP.resize(_numberOfPreproBatches);
        _ABElemsBP.resize(_numberOfPreproBatches);
        _AsqrdElemsBP.resize(_numberOfPreproBatches);
        _BsqrdElemsBP.resize(_numberOfPreproBatches);
        _ASize = 0;
        _BSize = 0;
        _ABSize = 0;
        _AsqrdElems = 0;
        _BsqrdElems = 0;

        size_t currMat = 0;

        mem1 = 0;
        mem2 = 0;
        peakMem = 0;

        for(size_t i = 0; i < _numberOfPreproBatches; i++){
          _ASizesBP[i] = 0;
          _BSizesBP[i] = 0;
          _ABElemsBP[i] = 0;
          _AsqrdElemsBP[i] = 0;
          _BsqrdElemsBP[i] = 0;
          for(size_t j = 0; j < _preproBatchSizes[i]; j++){
            // Totaux
            _ASize += _ASizes[currMat];
            _BSize += _BSizes[currMat];
            _ABSize += _ASizes[currMat] * _BSizes[currMat];
            _AsqrdElems += _ASizes[currMat] * _ASizes[currMat];
            _BsqrdElems += _BSizes[currMat] * _BSizes[currMat];
            // Totaux par batch
            _ASizesBP[i] += _ASizes[currMat];
            _BSizesBP[i] += _BSizes[currMat];
            _ABElemsBP[i] += _ASizes[currMat] * _BSizes[currMat];
            _AsqrdElemsBP[i] += _ASizes[currMat] * _ASizes[currMat];
            _BsqrdElemsBP[i] += _BSizes[currMat] * _BSizes[currMat];

            currMat++;
          }
          if (_AsqrdElemsBP[i] > mem2) {
            mem2 = _AsqrdElemsBP[i];
          }
          if (_BsqrdElemsBP[i] > mem1) {
            mem1 = _BsqrdElemsBP[i];
          }
          std::cout << "For batch " << i + 1 << " / " << _numberOfPreproBatches << " : " << std::endl;
          std::cout << "ASize : " << _ASizesBP[i] << " which is " << _ASizesBP[i] * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;
          std::cout << "BSize : " << _BSizesBP[i] << " which is " << _BSizesBP[i] * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;
          std::cout << "ABElems : " << _ABElemsBP[i] << " which is " << _ABElemsBP[i] * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;
          std::cout << "AsqrdElems : " << _AsqrdElemsBP[i] << " which is " << _AsqrdElemsBP[i] * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;
          std::cout << "BsqrdElems : " << _BsqrdElemsBP[i] << " which is " << _BsqrdElemsBP[i] * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;
        }

        std::cout << "Total ASizes : " << _ASize << std::endl;
        std::cout << "Total BSizes : " << _BSize << std::endl;
        std::cout << "Total ABElems : " << _ABSize << std::endl;
        std::cout << "Total AsqrdElems : " << _AsqrdElems << std::endl;
        std::cout << "Total BsqrdElems : " << _BsqrdElems << std::endl;
        std::cout << "Max AsqrdElems : " << mem2 << std::endl;
        std::cout << "Max BsqrdElems : " << mem1 << std::endl;

        // Same cost model as the batch split above. The old estimate counted only the
        // _d_A(B^2) + _d_Mult + _d_M12 mark and ignored every A^2 block, so it understated the
        // real peak by the whole interior contribution.
        peakMem = 0;
        for (size_t i = 0; i < _numberOfPreproBatches; i++){
          peakMem = std::max(peakMem, batchCost(_AsqrdElemsBP[i], _BsqrdElemsBP[i], _ABElemsBP[i]));
        }
      }

      std::cout << "Peak memory usage : " << peakMem * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

      // pretty sure both _d_A are equal ?
      
      _lddx = _lddb;
      _ldx = _ldb;
      std::cout << "setRHSMatrix end" <<std::endl;

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zprint_gpu( this->_lddb, _ldb * _numMatrices, _d_A, this->_lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu(this->_lddb, _ldb * _numMatrices, _d_A, this->_lddb, _queue);
      // }
      

      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      if (totalMem == 0)
        std::cout << "UploadRHSMatrix : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "UploadRHSMatrix : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      timer.tock();
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)"
      << " [peak: "     << ram.peakGB << " GB]\n";
      gmshfem::msg::info << "uploadRHSMatrix executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::updateFactRHS(Vec& Gread)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // GRead is GIN -> I will link it with _d_B
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::factAndSolve(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();

      size_t freeMem = 0.1, totalMem = 0.1;

      // Start the live peak tracker from whatever is already resident on the GPU (e.g. _d_gin, _d_X
      // allocated earlier in setRHSMatrix) so those persistent buffers are reflected in the peak too.
      _peakGPUMemBytes = getUsedGPUMemBytes();

      // Actually ... we need to compute the first U thanks to A^-1 (only and not A^-1*M21)
      //_d_gin -> has g_in
      // We'll put u in _d_u duh

      magma_imalloc_cpu(&_h_nrhs, _numMatrices);

      for (size_t i = 0; i < _numMatrices; i++) {
        _h_nrhs[i] = _numRhs;
      }

      if(!_batchPreprocessing) {
        magma_imalloc(&_d_nrhs, _numMatrices + 1);
        magmaSetvectorSafe(_numMatrices, _h_nrhs, _d_nrhs, _queue);
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          //magma_free(_d_A_inv); 1076
          magma_malloc( (magma_ptr*) &_d_A_inv, _AsqrdElems * sizeof(T_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          gpumemset(_d_A_inv, 0, _AsqrdElems * sizeof(T_Scalar));
          magmaSetvectorSafe(_AsqrdElems, _h_A, _d_A_inv, _queue);
          //magma_zsetmatrix(this->_lda, this->_lda * _numMatrices, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
          //magma_zprint( this->_lda, this->_lda, _h_A, this->_lda);
          magma_free_cpu(_h_A);
          size_t currPos = 0;
          _hA_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          for (size_t i = 0; i < _numMatrices; i++) {
            _hA_inv_array[i] = _d_A_inv + currPos;
            currPos += _ASizes[i] * _ASizes[i];
          }
          magmaSetvectorSafe(_numMatrices, _hA_inv_array, _dA_inv_array, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_inv_array, _d_lda, _dgin_array, _d_lda, _d_info_array, this->_numMatrices, _queue);
          //magma_zgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, this->_numMatrices,_queue);
          magma_free(_d_A_inv);
          
          magma_malloc( (magma_ptr*) &_d_D_inv, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          gpumemset(_d_D_inv, 0, _BsqrdElems * sizeof(Magma_Scalar));
          magmaSetvectorSafe(_BsqrdElems, _h_D, _d_D_inv, _queue);
          //magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_D_inv, this->_lddb, _queue);
          //magma_zsetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
          //magma_zprint( this->_ldb, this->_ldb, _h_D, this->_ldb);
          magma_free_cpu(_h_D);

          magma_malloc( (magma_ptr*) &_d_M12, _ABElems * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());

          _hD_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          _hM12_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          currPos = 0;
          size_t currPosM12 = 0;
          for (size_t i = 0; i < _numMatrices; i++) {
            _hD_inv_array[i] = _d_D_inv + currPos;
            _hM12_array[i] = _d_M12 + currPosM12;
            currPos += _BSizes[i] * _BSizes[i];
            currPosM12 += _BSizes[i] * _ASizes[i];
          }

          magma_malloc( (void**) &_dD_inv_array, _numMatrices * sizeof(Magma_Scalar*) );
          //magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );

          magmaSetvectorSafe(_numMatrices, _hD_inv_array, _dD_inv_array, _queue);
          magmaSetvectorSafe(_numMatrices, _hM12_array, _dM12_array, _queue);

          //magma_zset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );
          //magma_free(_d_M12); 1113
          
          uploadM12(_d_M12);
          //magma_zsetmatrix(this->_ldb, this->_lda * _numMatrices, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
          free(_h_M12);
          //magma_zset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_a, _dD_inv_array, _d_ldb, _dM12_array, _d_ldb, _d_info_array, this->_numMatrices, _queue);
          magma_free(_d_D_inv);

          magmablas_zgemm_vbatched(
            magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
            _d_b, _d_nrhs, _d_a,
            MAGMA_Z_MAKE(-1.0, 0.0),
            _dM12_array, _d_b, _dgin_array,
            _d_a, MAGMA_Z_MAKE(0.0, 0.0),
            _dX_array, _d_ldBX,
            _numMatrices, _queue
          );

          #ifdef USE_CUDA
          cudaMemGetInfo(&freeMem, &totalMem);
          #endif
          #ifdef USE_HIP
          hipMemGetInfo(&freeMem, &totalMem);
          #endif
          if (totalMem == 0)
            std::cout << "FactAndSolve : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
          else
            std::cout << "FactAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
          RAMInfo ram = getRAMInfo();
          std::cout << std::fixed << std::setprecision(2);
          std::cout << "RAM usage : " << ram.usedGB  << " GB"
          << " / "          << ram.totalGB << " GB"
          << " ("           << ram.percent << "%)"
          << " [peak: "     << ram.peakGB << " GB]\n";
          magma_free(_d_M12);

        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          //magma_free(_d_A_inv); 1076
          magma_malloc( (magma_ptr*) &_d_A_inv, _AsqrdElems*(size_t)sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          gpumemset(_d_A_inv, 0, _AsqrdElems * sizeof(Magma_Scalar));
          magmaSetvectorSafe(_AsqrdElems, _h_A, _d_A_inv, _queue);
          //magma_zsetmatrix(this->_lda, this->_lda * _numMatrices, _h_A, this->_lda, _d_A_inv, this->_ldda, _queue);
          //magma_zprint( this->_lda, this->_lda, _h_A, this->_lda);
          magma_free_cpu(_h_A);
          size_t currPos = 0;
          _hA_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          for (size_t i = 0; i < _numMatrices; i++) {
            _hA_inv_array[i] = _d_A_inv + currPos;
            currPos += _ASizes[i] * _ASizes[i];
          }
          magmaSetvectorSafe(_numMatrices, _hA_inv_array, _dA_inv_array, _queue);
          //magma_zset_pointer( _dA_inv_array, _d_A_inv, this->_ldda, 0, 0, this->_ldda*this->_lda, _numMatrices, _queue );
          
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_inv_array, _d_lda, _dgin_array, _d_lda, _d_info_array, this->_numMatrices, _queue);
          //magma_zgesv_nopiv_batched(_ASize, _numRhs, _dA_inv_array, this->_ldda, _dgin_array, this->_ldda, _d_info_array, this->_numMatrices,_queue);
          magma_free(_d_A_inv);
          
          magma_malloc( (magma_ptr*) &_d_D_inv, _BsqrdElems*(size_t)sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          gpumemset(_d_D_inv, 0, _BsqrdElems * sizeof(Magma_Scalar));
          magmaSetvectorSafe(_BsqrdElems, _h_D, _d_D_inv, _queue);
          //magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)_numMatrices, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_D_inv, this->_lddb, _queue);
          //magma_zsetmatrix(this->_ldb, this->_ldb * _numMatrices, _h_D, this->_ldb, _d_D_inv, this->_lddb, _queue);
          //magma_zprint( this->_ldb, this->_ldb, _h_D, this->_ldb);
          magma_free_cpu(_h_D);

          magma_malloc( (magma_ptr*) &_d_M12, _ABElems * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          
          _hD_inv_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          _hM12_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
          currPos = 0;
          size_t currPosM12 = 0;
          for (size_t i = 0; i < _numMatrices; i++) {
            _hD_inv_array[i] = _d_D_inv + currPos;
            _hM12_array[i] = _d_M12 + currPosM12;
            currPos += _BSizes[i] * _BSizes[i];
            currPosM12 += _BSizes[i] * _ASizes[i];
          }

          magma_malloc( (void**) &_dD_inv_array, _numMatrices * sizeof(Magma_Scalar*) );
          //magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );

          magmaSetvectorSafe(_numMatrices, _hD_inv_array, _dD_inv_array, _queue);
          magmaSetvectorSafe(_numMatrices, _hM12_array, _dM12_array, _queue);
          //magma_zset_pointer( _dD_inv_array, _d_D_inv, this->_lddb, 0, 0, this->_lddb*this->_ldb, _numMatrices, _queue );
          //magma_free(_d_M12); 1113

          uploadM12(_d_M12);
          //magma_zsetmatrix(this->_ldb, this->_lda * _numMatrices, _h_M12, this->_ldb, _d_M12, _lddb, _queue);
          free(_h_M12);
          
          //magma_zset_pointer( _dM12_array, _d_M12, _lddb, 0, 0, _lddb*this->_lda, _numMatrices, _queue );
          magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_a, _dD_inv_array, _d_ldb, _dM12_array, _d_ldb, _d_info_array, this->_numMatrices, _queue);
          magma_free(_d_D_inv);

          magmablas_cgemm_vbatched(
            magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
            _d_b, _d_nrhs, _d_a,
            MAGMA_C_MAKE(-1.0, 0.0),
            _dM12_array, _d_b, _dgin_array,
            _d_a, MAGMA_C_MAKE(0.0, 0.0),
            _dX_array, _d_ldBX,
            _numMatrices, _queue
          );

          
          #ifdef USE_CUDA
          cudaMemGetInfo(&freeMem, &totalMem);
          #endif
          #ifdef USE_HIP
          hipMemGetInfo(&freeMem, &totalMem);
          #endif
          if (totalMem == 0)
            std::cout << "FactAndSolve : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
          else
            std::cout << "FactAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
          RAMInfo ram = getRAMInfo();
          std::cout << std::fixed << std::setprecision(2);
          std::cout << "RAM usage : " << ram.usedGB  << " GB"
          << " / "          << ram.totalGB << " GB"
          << " ("           << ram.percent << "%)"
          << " [peak: "     << ram.peakGB << " GB]\n";
          magma_free(_d_M12);

        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }
      } else {

        // _h_Schur plays two roles at once: [0, currPos) accumulates the Schur blocks already
        // computed, and [currPos, schurSize) is the staging area for the batch in flight. Batch i
        // stages up to _AsqrdElemsBP[i] elements at offset currPos_i = sum_{j<i} _BsqrdElemsBP[j],
        // so the array must satisfy
        //     schurSize >= max_i ( sum_{j<i} B^2BP[j] + A^2BP[i] )
        // as well as holding the finished complement (_BsqrdElems).
        //
        // The previous sizing only reserved room for the *last* batch's A^2 block, which is safe
        // only while every batch has a near-identical A^2 total. Unequal _ASizes, or the remainder
        // handling that used to give the first batches an extra subdomain, can make an earlier
        // batch the largest and overrun the buffer. Take the exact maximum instead: it costs
        // nothing when the batches are balanced and removes the failure mode when they are not.
        size_t schurSize = _BsqrdElems;
        size_t maxStageExtent = 0;
        {
          size_t acc = 0;
          for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
            schurSize = std::max(schurSize, acc + (size_t)_AsqrdElemsBP[batch_num]);
            acc += (size_t)_BsqrdElemsBP[batch_num];
            maxStageExtent = std::max(maxStageExtent,
              std::max((size_t)_AsqrdElemsBP[batch_num],
                std::max((size_t)_BsqrdElemsBP[batch_num], (size_t)_ABElemsBP[batch_num])));
          }
        }

        if (_streamComplement) {
          // The complement lives on the GPU (_d_Schur, B^2_total) and each finished block is
          // streamed straight into it. The host only needs one reused staging buffer big enough
          // for any single batch's largest block.
          magma_malloc( (magma_ptr*) &_d_Schur, _BsqrdElems * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          gpumemset(_d_Schur, 0, _BsqrdElems * sizeof(Magma_Scalar));
          // Opt-in (GMSHDDM_SCHUR_PINNED_STAGE=1): pinned memory speeds the transfers up (-4.8 s at 16 GPUs) but pinning costs
          // ~0.8 s per GB (+12.6 s for 15.6 GB), so it only pays off with many batches. It comes uninitialised: zeroed here, in parallel.
          _h_stage = NULL;
          _hStagePinned = false;
          if (std::getenv("GMSHDDM_SCHUR_PINNED_STAGE")) {
            void *pinned = NULL;
            if (magma_malloc_pinned(&pinned, maxStageExtent * sizeof(Magma_Scalar)) == MAGMA_SUCCESS && pinned != NULL) {
              _h_stage = (Magma_Scalar *)pinned;
              _hStagePinned = true;
              const size_t chunkBytes = (size_t)64 << 20, totalBytes = maxStageExtent * sizeof(Magma_Scalar);
              const long nChunks = (long)((totalBytes + chunkBytes - 1) / chunkBytes);
              #pragma omp parallel for
              for (long c = 0; c < nChunks; ++c)
                memset((char *)pinned + (size_t)c * chunkBytes, 0, std::min(chunkBytes, totalBytes - (size_t)c * chunkBytes));
            } else {
              std::cout << "Could not pin the host staging buffer, falling back to pageable memory" << std::endl;
            }
          }
          if (_h_stage == NULL) _h_stage = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), maxStageExtent);
          if (_h_stage == NULL) {
            throw gmshfem::common::Exception("Could not allocate the host staging buffer ("
              + std::to_string(maxStageExtent * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)) + " GB)");
          }
          std::cout << "Streaming complement : _d_Schur "
                    << _BsqrdElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                    << " GB on GPU + host staging buffer "
                    << maxStageExtent * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                    << " GB (no _h_Schur)" << std::endl;
        } else {
          _h_Schur = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), schurSize);
          if (_h_Schur == NULL) {
            throw gmshfem::common::Exception("Could not allocate the host Schur array ("
              + std::to_string(schurSize * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)) + " GB)");
          }
          std::cout << "Schur array allocated on CPU with size "
                    << schurSize * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0) << " GB"
                    << " (complement itself : " << _BsqrdElems * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                    << " GB, staging headroom : " << (schurSize - _BsqrdElems) * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                    << " GB)" << std::endl;
        }

        size_t currPos = 0;
        size_t batch_start = 0;
        size_t batch_end = 0;
        size_t currBatchSize;
        size_t currPosPrime = 0;
        size_t currPosPPrime = 0;

        // Where this batch's blocks (A, Mult, M12, E, D) are scattered before their H2D copy:
        // the running frontier of _h_Schur when accumulating, or the single reused buffer when
        // streaming (the finished complement lives on the GPU, so there is nothing before it).
        auto stagePtr = [&]() -> Magma_Scalar* {
          return _streamComplement ? _h_stage : _h_Schur + currPos;
        };

        std::unordered_set<void *> pooledPtrs; // batch buffers taken from batchPool(), freed with FreeAsync
        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          currBatchSize = _preproBatchSizes[batch_num];
          batch_end = batch_start + _preproBatchSizes[batch_num];
          std::cout << "Processing batch " << batch_num + 1 << " / " << _numberOfPreproBatches << " (matrices " << batch_start << " to " << batch_end - 1 << ")" << std::endl;
          std::cout << "The current batch size is " << currBatchSize << " and the maximum batch size is " << _maxBatchSize << std::endl;
          std::cout << "Curr pos : " << currPos << std::endl;
          // Per-phase wall times; syncing the queue charges each phase its own GPU work.
          auto phaseT0 = std::chrono::steady_clock::now();
          std::ostringstream phaseLog;
          phaseLog << std::fixed << std::setprecision(2);
          size_t nnzBlk[6] = {0};
          double h2dSec[5] = {0}; double h2dBytes[5] = {0};
          double allocSec = 0, emitSec = 0;
          auto timedH2D = [&](int blk, size_t n, const Magma_Scalar *src, Magma_Scalar *dst) {
            magma_queue_sync(_queue);
            const auto t0 = std::chrono::steady_clock::now();
            magmaSetvectorSafe(n, src, dst, _queue);
            magma_queue_sync(_queue);
            h2dSec[blk] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            h2dBytes[blk] += double(n) * sizeof(Magma_Scalar);
          };
          // GPU scatter (useGpuScatter): ship only the nonzeros (64-bit index + value) of each block and let the
          // device densify them, instead of building the dense block on the host and sending all of it.
          // The fillX lambdas run three ways: dense write (0), count per matrix (1), emit pairs (2).
          const bool gpuSc = useGpuScatter();
          int scMode = 0;
          std::vector<size_t> scCnt, scOff, scPos;
          std::vector<int64_t> scIdx;
          std::vector<Magma_Scalar> scVal;
          auto sinkW = [&](Magma_Scalar *h, size_t mn, size_t i, const PetscScalar &v, bool clear, size_t &nz) {
            if (scMode == 0) { if (clear) h[i] = Magma_Scalar{}; else { setMagma(h[i], v); ++nz; } }
            else if (scMode == 1) ++scCnt[mn];
            else { const size_t k = scOff[mn] + scPos[mn]++; scIdx[k] = (int64_t)i; setMagma(scVal[k], v); }
          };
          auto fillDense = [&](auto &fill) { if (!gpuSc) fill(false); };
          auto clearDense = [&](auto &fill) { if (!gpuSc) fill(true); };
          auto uploadDense = [&](int blk, auto &fill, size_t n, const Magma_Scalar *h, Magma_Scalar *d) {
            if (!gpuSc) { timedH2D(blk, n, h, d); return; }
            const auto tEmit = std::chrono::steady_clock::now();
            scMode = 1; scCnt.assign(currBatchSize, 0); fill(false);
            scOff.assign(currBatchSize + 1, 0);
            for (size_t i = 0; i < currBatchSize; i++) scOff[i + 1] = scOff[i] + scCnt[i];
            const size_t nnz = scOff[currBatchSize];
            scIdx.resize(nnz); scVal.resize(nnz);
            scMode = 2; scPos.assign(currBatchSize, 0); fill(false);
            scMode = 0;
            emitSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tEmit).count();
            nnzBlk[blk] += nnz;
            gpumemset(d, 0, n * sizeof(Magma_Scalar));
            h2dSec[blk] += scatterPairsToDevice(scIdx.data(), scVal.data(), nnz, d, n, scalarTypeCodeOf<T_Scalar>(), _queue);
            h2dBytes[blk] += double(nnz) * (sizeof(int64_t) + sizeof(Magma_Scalar));
          };
          // Driver allocations of the batch buffers (several GB each), timed apart : the queue is synced first so that
          // pending GPU work is not counted (cudaFree would wait for it anyway)
          auto syncedNow = [&]() { magma_queue_sync(_queue); return std::chrono::steady_clock::now(); };
          auto since = [](std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
          auto tMalloc = [&](void **p, size_t bytes) { const auto t0 = syncedNow(); const magma_int_t r = batchMalloc(p, bytes, _queue, pooledPtrs); allocSec += since(t0); return r; };
          auto tIMalloc = [&](magma_int_t **p, size_t n) { const auto t0 = syncedNow(); const magma_int_t r = magma_imalloc(p, n); allocSec += since(t0); return r; };
          auto tFree = [&](void *p) { const auto t0 = syncedNow(); batchFree(p, _queue, pooledPtrs); allocSec += since(t0); };
          auto phase = [&](const char *name) {
            magma_queue_sync(_queue);
            const auto t = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(t - phaseT0).count();
            phaseLog << " " << name << "=" << dt;
            phaseT0 = t;
            return dt;
          };

          // The staging area is reused for A, D, M12, Mult and E in turn. Each is filled by
          // sparse scatter, so it has to be zeroed over the extent the following setvector will
          // read -- but that extent is at most this batch's largest block, never the whole tail
          // of _h_Schur. Zeroing (schurSize - currPos) every time meant re-touching almost the
          // entire array six times per batch for no reason.
          const size_t stageExtent = std::max(_AsqrdElemsBP[batch_num],
                                     std::max(_BsqrdElemsBP[batch_num], _ABElemsBP[batch_num]));
          // Guard the aliasing invariant: staging must not run past the end of its buffer.
          if (_streamComplement) {
            if (stageExtent > maxStageExtent) {
              throw gmshfem::common::Exception("MagmaSchurBackend : staging buffer overflow at batch "
                + std::to_string(batch_num) + " (need " + std::to_string(stageExtent)
                + ", have " + std::to_string(maxStageExtent) + ")");
            }
          } else if (currPos + stageExtent > schurSize) {
            throw gmshfem::common::Exception("MagmaSchurBackend : _h_Schur staging overflow at batch "
              + std::to_string(batch_num) + " (need " + std::to_string(currPos + stageExtent)
              + ", have " + std::to_string(schurSize) + ")");
          }

          tMalloc( (magma_ptr*) &_d_A, (size_t)_AsqrdElemsBP[batch_num]*(size_t)sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          tMalloc( (magma_ptr*) &_d_info_array, currBatchSize*sizeof(magma_int_t) );

          tMalloc( (void**) &_dA_array,    currBatchSize * sizeof(Magma_Scalar*) );
          tMalloc( (void**) &_dX_array,    currBatchSize * sizeof(Magma_Scalar*) );

          _hA_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));

          size_t currPos2 = 0;
          for(size_t i = 0; i < currBatchSize; ++i) {
            _hA_array[i] = _d_A + currPos2;
            currPos2 += _ASizes[batch_start + i] * _ASizes[batch_start + i];
          }

          _h_A = stagePtr();
          // The A-block fill below only scatters nonzeros, so the buffer must already be zero.
          // Accumulate mode gets that for free (currPos moves past every batch's leftovers into
          // clean _h_Schur territory); streaming reuses one fixed buffer, and the previous
          // batch's last act was a D-block fill with no trailing memset -- so clear it here.

          size_t nnz = 0;
          size_t nnz_M21 = 0;
          std::vector<size_t> positions1(currBatchSize, 0);
          currPos2 = 0;
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            positions1[matrix_num] = currPos2;
            currPos2 += _ASizes[batch_start + matrix_num] * _ASizes[batch_start + matrix_num];
          }

          auto fillA = [&](bool clear) {
          size_t nnzLoc_ = 0;
          #pragma omp parallel for reduction(+:nnzLoc_)
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            Mat      matrixPETSC       = (*_systemMatricesPetsc)[id];
            PetscInt aSize             = _ASizes[global_matrix_num];
            PetscInt bSize             = _BSizes[global_matrix_num];

            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < nrows; row++) {
              if (row >= aSize + bSize) break; // nothing below interests us

              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (row < aSize && col < aSize) {
                  sinkW(_h_A, matrix_num, positions1[matrix_num] + col * aSize + row, vals[kk], clear, nnzLoc_);
                }
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
          }
          if (!clear) nnzBlk[0] += nnzLoc_;
          };
          fillDense(fillA);

          // for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
          //   size_t global_matrix_num = batch_start + matrix_num;
          //   size_t id = _ids[global_matrix_num];
          //   auto matrix = (*_systemMatrices)[id]; // Make sure that the order is correct
          //   Mat matrixPETSC = matrix.getPetsc();
          //   IS is_a;
          //   IS is_2ik_row;
          //   ISCreateStride(PETSC_COMM_WORLD, _ASizes[global_matrix_num], 0, 1, &is_a); // 0 -> ASize
          //   ISCreateStride(PETSC_COMM_WORLD, _BSizes[global_matrix_num], _ASizes[global_matrix_num], 1, &is_2ik_row); // ASize -> Max avec length = BSize
          //   MatCreateSubMatrix(matrixPETSC, is_2ik_row, is_2ik_row, MAT_INITIAL_MATRIX, &_Ds[global_matrix_num]);
          // }

          phase("scatterA");
          gpumemset(_d_A, 0, _AsqrdElemsBP[batch_num] * sizeof(Magma_Scalar));
          uploadDense(0, fillA, _AsqrdElemsBP[batch_num], _h_A, _d_A);
          magmaSetvectorSafe(currBatchSize, _hA_array, _dA_array, _queue);

          tIMalloc(&_d_a, currBatchSize + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
          tIMalloc(&_d_lda, currBatchSize + 1);
          tIMalloc(&_d_b, currBatchSize + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
          tIMalloc(&_d_ldb, currBatchSize + 1);
          tIMalloc(&_d_nrhs, currBatchSize + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok

          magmaSetvectorSafe(currBatchSize, _h_a + batch_start, _d_a, _queue);
          magmaSetvectorSafe(currBatchSize, _h_lda + batch_start, _d_lda, _queue);
          magmaSetvectorSafe(currBatchSize, _h_b + batch_start, _d_b, _queue);
          magmaSetvectorSafe(currBatchSize, _h_ldb + batch_start, _d_ldb, _queue);
          magmaSetvectorSafe(currBatchSize, _h_nrhs + batch_start, _d_nrhs, _queue);

          tFree(_dgin_array);
          tMalloc( (void**) &_dgin_array,    currBatchSize * sizeof(Magma_Scalar*) );

          _hgin_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          currPos2 = 0;
          for(size_t i = 0; i < currBatchSize; i++) {
            _hgin_array[i] = _d_gin + currPosPPrime + currPos2;
            currPos2 += _ASizes[batch_start + i] * _numRhs;
          }
          magmaSetvectorSafe(currBatchSize, _hgin_array, _dgin_array, _queue);
          phase("h2dA");

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magma_zgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, currBatchSize, _queue);
            magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, _dgin_array, _d_lda, _d_info_array, currBatchSize, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magma_cgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, currBatchSize, _queue);
            magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, _dgin_array, _d_lda, _d_info_array, currBatchSize, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }

          const double tLuA = phase("luA");
          clearDense(fillA); // zero only what the sparse scatter wrote, not the whole staging buffer
          phase("memsetA");

          // --- A^-1 * M21 -------------------------------------------------------------
          // Done here, while LU(A) is still resident, rather than after the D phase. The
          // batch used to hold _d_A (A^2), _d_D (B^2) and _d_M12 (A*B) at the same time;
          // computing this now lets _d_A be released before the D phase allocates, so the
          // high-water mark drops from (A^2 + B^2 + A*B) to max(A^2 + A*B, B^2 + 2*A*B).
          // _d_Mult stays live until the Schur gemm below, which is where it is consumed.
          tMalloc( (magma_ptr*) &_d_Mult, _ABElemsBP[batch_num] *sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          tMalloc( (void**) &_d_Mult_array,    currBatchSize * sizeof(Magma_Scalar*) );
          _h_Mult = stagePtr();
          //magma_malloc_cpu( (void**) &_h_Mult, _sizeMult*sizeof(Magma_Scalar) );

          // Fill the arrays
          size_t sparseCount = 0;
          currPos2 = 0;
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            positions1[matrix_num] = currPos2;
            currPos2 += _ASizes[batch_start + matrix_num] * _BSizes[batch_start + matrix_num];
          }
          auto fillMult = [&](bool clear) {
          size_t nnzLoc_ = 0;
          #pragma omp parallel for reduction(+:nnzLoc_)
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto matrix = (*_rhsMatrices)[_ids[global_matrix_num]]; // Make sure that the order is correct
            //std::cout << "Full matrix:" << std::endl;
            PetscInt aSize             = _ASizes[global_matrix_num];
            PetscInt bSize             = _BSizes[global_matrix_num];
            
            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;

            MatSeqAIJGetArray(matrix, &vals);
            MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < aSize; row++) {
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (col >= bSize) break; // cols sorted, nothing further in block
                sinkW(_h_Mult, matrix_num, positions1[matrix_num] + col * aSize + row, vals[kk], clear, nnzLoc_);
              }
            }

            MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrix, &vals);
          }
          if (!clear) nnzBlk[1] += nnzLoc_;
          };
          fillDense(fillMult);
          
          //magma_malloc( (magma_ptr*) &_d_B, this->_ldda*_ldb*currBatchSize*sizeof(Magma_Scalar) );
          phase("scatterMult");
          gpumemset(_d_Mult, 0, _ABElemsBP[batch_num] * sizeof(Magma_Scalar));
          uploadDense(1, fillMult, _ABElemsBP[batch_num], _h_Mult, _d_Mult);
          _h_Mult_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          currPos2 = 0;
          for (size_t i = 0; i < currBatchSize; i++) {
            _h_Mult_array[i] = _d_Mult + currPos2;
            currPos2 += _ASizes[batch_start + i] * _BSizes[batch_start + i];
          }

          magmaSetvectorSafe(currBatchSize, _h_Mult_array, _d_Mult_array, _queue);

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            // magmablas_zlaset(MagmaFull, this->_ldda, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue);
            // magma_zsetmatrix( this->_lda, _ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            // magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );
            //magma_zset_pointer( _dB_array, _d_B, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );

            //magmablas_zgemm_batched(MagmaNoTrans, MagmaNoTrans, _ASize, _BSize, _ASize, MAGMA_Z_MAKE(1.0,0.0), _dA_array, this->_ldda, _d_Mult_array, this->_ldda, MAGMA_Z_MAKE(0.0,0.0),  _dB_array, this->_ldda, currBatchSize, _queue);
            magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_b, _dA_array, _d_lda, _d_Mult_array, _d_lda, _d_info_array, currBatchSize, _queue);
            // OK
            // This is A^-1 * P -> I'll have to recompute it at the end ? Bruh
            //magma_zgetmatrix(this->_lda, (size_t)_ldb*(size_t)currBatchSize, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            // magmablas_claset(MagmaFull, this->_ldda, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_Mult, this->_ldda, _queue);
            // magma_csetmatrix( this->_lda, _ldb*currBatchSize, _h_Mult, this->_lda, _d_Mult, this->_ldda, _queue );
            // magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_ldb, currBatchSize, _queue );
            magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_b, _dA_array, _d_lda, _d_Mult_array, _d_lda, _d_info_array, currBatchSize, _queue);
            //magma_cgetmatrix(this->_lda, (size_t)_ldb*(size_t)currBatchSize, _d_Mult, this->_ldda, _h_Mult, this->_lda, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }
          phase("getrsMult");
          clearDense(fillMult);
          phase("memsetMult");
          tFree(_d_A);


          _h_D = stagePtr();

          currPos2 = 0;
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            positions1[matrix_num] = currPos2;
            currPos2 += _BSizes[batch_start + matrix_num] * _BSizes[batch_start + matrix_num];
          }
          auto fillD = [&](bool clear) {
          size_t nnzLoc_ = 0;
          #pragma omp parallel for reduction(+:nnzLoc_)
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            size_t id = _ids[global_matrix_num];
            Mat matrixPETSC = (*_systemMatricesPetsc)[id];
            PetscInt aSize = _ASizes[global_matrix_num];
            PetscInt bSize = _BSizes[global_matrix_num];

            PetscScalar *vals;
            const PetscInt *ia, *ja;
            PetscInt nrows;
            PetscBool done;

            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

            for (PetscInt row = aSize; row < aSize + bSize; row++) {
              PetscInt local_row = row - aSize;
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (col < aSize) continue;
                if (col >= aSize + bSize) break;
                sinkW(_h_D, matrix_num, positions1[matrix_num] + (col - aSize) * bSize + local_row, vals[kk], clear, nnzLoc_);
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
          }
          if (!clear) nnzBlk[2] += nnzLoc_;
          };
          fillDense(fillD);

          phase("scatterD");
          tMalloc( (magma_ptr*) &_d_D, _BsqrdElemsBP[batch_num] * (size_t)sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          tMalloc( (void**) &_dD_array,    currBatchSize * sizeof(Magma_Scalar*) );
          uploadDense(2, fillD, _BsqrdElemsBP[batch_num], _h_D, _d_D);

          _hD_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          currPos2 = 0;
          for (size_t i = 0; i < currBatchSize; i++) {
            _hD_array[i] = _d_D + currPos2;
            currPos2 += _BSizes[batch_start + i] * _BSizes[batch_start + i];
          }
          magmaSetvectorSafe(currBatchSize, _hD_array, _dD_array, _queue);
          
          phase("h2dD");
          clearDense(fillD);
          phase("memsetD");

          _h_M12 = stagePtr();

          std::vector<size_t> positions(currBatchSize);
          currPos2 = 0;
          for (size_t i = 0; i < currBatchSize; i++) {
            positions[i] = currPos2;
            currPos2 += _BSizes[batch_start + i] * _ASizes[batch_start + i];
          }

          auto fillM12 = [&](bool clear) {
          size_t nnzLoc_ = 0;
          #pragma omp parallel for reduction(+:nnzLoc_)
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto id = _ids[global_matrix_num];
            Mat      matrixPETSC       = (*_systemMatricesPetsc)[id];
            PetscInt aSize             = _ASizes[global_matrix_num];
            PetscInt bSize             = _BSizes[global_matrix_num];

            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = 0; row < nrows; row++) {
              if (row >= aSize + bSize) break; // nothing below interests us

              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (row < aSize && col < aSize) {
                  //setMagma(_h_A[matrix_num * this->_lda * this->_lda + col * this->_lda + row], vals[kk]);
                } else if (row >= aSize && col < aSize) {
                  sinkW(_h_M12, matrix_num, positions[matrix_num] + col * bSize + (row - aSize), vals[kk], clear, nnzLoc_);
                }
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
          }
          if (!clear) nnzBlk[3] += nnzLoc_;
          };
          fillDense(fillM12);

          phase("scatterM12");
          tMalloc( (magma_ptr*) &_d_M12, _ABElemsBP[batch_num] * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          uploadDense(3, fillM12, _ABElemsBP[batch_num], _h_M12, _d_M12);
          tMalloc( (void**) &_dM12_array,    currBatchSize * sizeof(Magma_Scalar*) );
          _hM12_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          currPos2 = 0;
          for (size_t i = 0; i < currBatchSize; i++) {
            _hM12_array[i] = _d_M12 + currPos2;
            currPos2 += _BSizes[batch_start + i] * _ASizes[batch_start + i];
          }
          magmaSetvectorSafe(currBatchSize, _hM12_array, _dM12_array, _queue);
          // _dX_array is already allocated at the top of the batch; re-allocating here leaked it.

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {

            magma_zgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, currBatchSize, _queue);
            magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_a, _dD_array, _d_ldb, _dM12_array, _d_ldb, _d_info_array, currBatchSize, _queue);

            tFree(_d_D);
            _hX_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
            currPos2 = 0;
            for (size_t i = 0; i < currBatchSize; i++) {
              _hX_array[i] = _d_X + currPosPrime + currPos2;
              currPos2 += _BSizes[batch_start + i];
            }
            magmaSetvectorSafe(currBatchSize, _hX_array, _dX_array, _queue);

            magmablas_zgemm_vbatched(
              magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
              _d_b, _d_nrhs, _d_a,
              MAGMA_Z_MAKE(-1.0, 0.0),
              _dM12_array, _d_b, _dgin_array,
              _d_a, MAGMA_Z_MAKE(0.0, 0.0),
              _dX_array, _ldBXForSubBatch(),
              currBatchSize, _queue
            );

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            
            magma_cgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, currBatchSize, _queue);
            magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_a, _dD_array, _d_ldb, _dM12_array, _d_ldb, _d_info_array, currBatchSize, _queue);
            
            tFree(_d_D);
            
            _hX_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
            currPos2 = 0;
            for (size_t i = 0; i < currBatchSize; i++) {
              _hX_array[i] = _d_X + currPosPrime + currPos2;
              currPos2 += _BSizes[batch_start + i];
            }
            magmaSetvectorSafe(currBatchSize, _hX_array, _dX_array, _queue);

            magmablas_cgemm_vbatched(
              magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans,
              _d_b, _d_nrhs, _d_a,
              MAGMA_C_MAKE(-1.0, 0.0),
              _dM12_array, _d_b, _dgin_array,
              _d_a, MAGMA_C_MAKE(0.0, 0.0),
              _dX_array, _ldBXForSubBatch(),
              currBatchSize, _queue
            );

          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }
          tFree(_d_M12);
          tFree(_dM12_array);

          tMalloc( (void**) &_dE_array,    currBatchSize * sizeof(Magma_Scalar*) );

          phase("luD+gemmX");
          clearDense(fillM12);
          phase("memsetM12");
          
          //magma_free(_d_Mult);
          
          //magma_malloc( (void**) &_dM21_array, currBatchSize * sizeof(Magma_Scalar*) );

          std::cout << "Allocating : " << (_BSizesBP[batch_num]*(size_t)sizeof(magma_int_t) + _BsqrdElemsBP[batch_num] * sizeof(Magma_Scalar) + 2 * _ABElemsBP[batch_num] * sizeof(Magma_Scalar)) / (1024.0 * 1024.0 * 1024.0) << " GB" << std::endl;

          tMalloc( (magma_ptr*) &_d_A, _BsqrdElemsBP[batch_num] * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          tMalloc( (magma_ptr*) &_d_M12, _ABElemsBP[batch_num] * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());

          _h_M12 = stagePtr();

          currPos2 = 0;
          for (size_t i = 0; i < currBatchSize; i++) {
            positions[i] = currPos2;
            currPos2 += _BSizes[batch_start + i] * _ASizes[batch_start + i];
          }
          
          fillDense(fillM12);
          
          //magma_malloc( (magma_ptr*) &_d_M21, _lddb * this->_lda * currBatchSize * sizeof(Magma_Scalar) );
          phase("scatterM12b");
          gpumemset(_d_A, 0, _BsqrdElemsBP[batch_num] * sizeof(Magma_Scalar));
          gpumemset(_d_M12, 0, _ABElemsBP[batch_num] * sizeof(Magma_Scalar));
          uploadDense(3, fillM12, _ABElemsBP[batch_num], _h_M12, _d_M12);

          free(_hA_array);
          _hA_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          _hM12_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          
          currPos2 = 0;
          size_t currPos3=0;
          
          for(size_t i = 0; i < currBatchSize; i++) {
            _hA_array[i] = _d_A + currPos2;
            _hM12_array[i] = _d_M12 + currPos3;
            currPos2 += _BSizes[batch_start + i] * _BSizes[batch_start + i];
            currPos3 += _ASizes[batch_start + i] * _BSizes[batch_start + i];
          }
          tMalloc( (void**) &_dM12_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magmaSetvectorSafe(currBatchSize, _hA_array, _dA_array, _queue);
          magmaSetvectorSafe(currBatchSize, _hM12_array, _dM12_array, _queue);

          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            // magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
            // magmablas_zlaset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_Z_MAKE(0.0, 0.0), MAGMA_Z_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
            // magma_zset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, currBatchSize, _queue );
            // magma_zsetmatrix(_ldb, (size_t)this->_lda * (size_t)currBatchSize, _h_M12, _ldb, _d_X, _lddb, _queue);;
            // magma_zset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*this->_lda, currBatchSize, _queue );

            magmablas_zgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_b, _d_a, MAGMA_Z_MAKE(1.0,0.0), _dM12_array, _d_b, _d_Mult_array, _d_a, MAGMA_Z_MAKE(0.0,0.0),  _dA_array, _d_b, currBatchSize, _queue);

          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            // magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_ldb * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_A, this->_lddb, _queue);
            // magmablas_claset(MagmaFull, this->_lddb, (size_t)this->_lda * (size_t)currBatchSize, MAGMA_C_MAKE(0.0, 0.0), MAGMA_C_MAKE(0.0, 0.0), _d_X, this->_lddb, _queue);
            // magma_cset_pointer( _dA_array, _d_A, _lddb, 0, 0, _lddb*_ldb, currBatchSize, _queue );
            // magma_csetmatrix(_ldb, (size_t)this->_lda * (size_t)currBatchSize, _h_M12, _ldb, _d_X, _lddb, _queue);
            // magma_cset_pointer( _dX_array, _d_X, _lddb, 0, 0, _lddb*(size_t)this->_lda, currBatchSize, _queue );

            magmablas_cgemm_vbatched(MagmaNoTrans, MagmaNoTrans, _d_b, _d_b, _d_a, MAGMA_C_MAKE(1.0,0.0), _dM12_array, _d_b, _d_Mult_array, _d_a, MAGMA_C_MAKE(0.0,0.0),  _dA_array, _d_b, currBatchSize, _queue);
            
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }

          phase("gemmSchur");
          clearDense(fillM12);
          phase("memsetSchur");
          tFree(_d_Mult);
          tFree(_d_M12);

          // _dD_array is still live from the first D factorisation and is the same size, so it is
          // reused as-is; re-allocating here leaked the original handle.
          //magma_malloc( (void**) &_dD_inv_array, currBatchSize * sizeof(Magma_Scalar*) );

          tMalloc( (magma_ptr*) &_d_E, _BsqrdElemsBP[batch_num] * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());

          //_h_E = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _BSize * _BSize * currBatchSize);
          _h_E = stagePtr(); // reuse the staging area; h_E is not needed after its H2D copy
          
          currPos2 = 0;
           for (size_t i = 0; i < currBatchSize; i++) {
            positions[i] = currPos2;
            currPos2 += _BSizes[batch_start + i] * _BSizes[batch_start + i];
          }
          
          auto fillE = [&](bool clear) {
          size_t nnzLoc_ = 0;
          #pragma omp parallel for reduction(+:nnzLoc_)
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            auto matrix = (*_rhsMatrices)[_ids[global_matrix_num]]; // Make sure that the order is correct
            PetscScalar *vals;
            const PetscInt    *ia, *ja;
            PetscInt nrows;
            PetscBool    done;
            MatSeqAIJGetArray(matrix, &vals);
            MatGetRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            for (PetscInt row = _ASizes[global_matrix_num]; row < nrows; ++row) {
              PetscInt local_row = row - _ASizes[global_matrix_num];
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                PetscInt col = ja[kk];
                if (col >= _BSizes[global_matrix_num]) break; // cols are sorted; nothing further is in-block
                sinkW(_h_E, matrix_num, positions[matrix_num] + col * _BSizes[global_matrix_num] + local_row, vals[kk], clear, nnzLoc_);
              }
            }
            MatRestoreRowIJ(matrix, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrix, &vals);;
          }
          if (!clear) nnzBlk[4] += nnzLoc_;
          };
          fillDense(fillE);

          phase("scatterE");
          gpumemset(_d_E, 0, _BsqrdElemsBP[batch_num] * sizeof(Magma_Scalar));
          uploadDense(4, fillE, _BsqrdElemsBP[batch_num], _h_E, _d_E);
          
          _hE_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          currPos2 = 0;
          for(size_t i = 0; i < currBatchSize; i++) {
            _hE_array[i] = _d_E + currPos2;
            currPos2 += _BSizes[batch_start + i] * _BSizes[batch_start + i];
          }

          magmaSetvectorSafe(currBatchSize, _hE_array, _dE_array, _queue);

          phase("h2dE");
          _h_D = stagePtr();
          clearDense(fillE);
          phase("memsetD2");
          size_t nnz_D = 0;
          
          currPos2 = 0;
          for (size_t i = 0; i < currBatchSize; i++) {
            positions[i] = currPos2;
            currPos2 += _BSizes[batch_start + i] * _BSizes[batch_start + i];
          }

          auto fillD2 = [&](bool clear) {
          size_t nnzLoc_ = 0;
          #pragma omp parallel for reduction(+:nnzLoc_)
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            size_t global_matrix_num = batch_start + matrix_num;
            size_t id = _ids[global_matrix_num];
            Mat matrixPETSC = (*_systemMatricesPetsc)[id];
            PetscInt aSize = _ASizes[global_matrix_num];
            PetscInt bSize = _BSizes[global_matrix_num];

            PetscScalar *vals;
            const PetscInt *ia, *ja;
            PetscInt nrows;
            PetscBool done;

            MatSeqAIJGetArray(matrixPETSC, &vals);
            MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);

            for (PetscInt row = aSize; row < aSize + bSize; row++) {
              PetscInt local_row = row - aSize;
              for (PetscInt kk = ia[row]; kk < ia[row + 1]; kk++) {
                PetscInt col = ja[kk];
                if (col < aSize) continue;
                if (col >= aSize + bSize) break;
                sinkW(_h_D, matrix_num, positions[matrix_num] + (col - aSize) * bSize + local_row, vals[kk], clear, nnzLoc_);
              }
            }

            MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrixPETSC, &vals);
          }
          if (!clear) nnzBlk[5] += nnzLoc_;
          };
          fillDense(fillD2);
          
          phase("scatterD2");
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            magmablas_zgeadd_vbatched(_d_b, _d_b, MAGMA_Z_MAKE(-1.0,0.0), _dE_array, _d_b, _dA_array, _d_b, currBatchSize, _queue);
            
            tFree(_dE_array);
            tFree(_d_E);

            tMalloc( (magma_ptr*) &_d_D, _BsqrdElemsBP[batch_num] * (size_t)sizeof(Magma_Scalar) );
            _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
            uploadDense(2, fillD2, _BsqrdElemsBP[batch_num], _h_D, _d_D);

            _hD_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
            currPos2 = 0;
            for(size_t i = 0; i < currBatchSize; i++) {
              _hD_array[i] = _d_D + currPos2;
              currPos2 += _BSizes[batch_start + i] * _BSizes[batch_start + i];
            }
            magmaSetvectorSafe(currBatchSize, _hD_array, _dD_array, _queue);

            magma_zgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, currBatchSize, _queue);
            //magma_zgetmatrix(this->_ldb, this->_ldb*currBatchSize, _d_D, this->_lddb, _h_D_inv + batch_start * this->_ldb * this->_ldb, this->_ldb, _queue); // h_A has Alu
            magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, _dD_array, _d_ldb, _dA_array, _d_ldb, _d_info_array, currBatchSize, _queue);
            magmaScalRealSafe(_BsqrdElemsBP[batch_num], -1.0, _d_A, _queue);
            tFree(_d_D);
            
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            magmablas_cgeadd_vbatched(_d_b, _d_b, MAGMA_C_MAKE(-1.0,0.0), _dE_array, _d_b, _dA_array, _d_b, currBatchSize, _queue);
            
            tFree(_dE_array);
            tFree(_d_E);

            tMalloc( (magma_ptr*) &_d_D, _BsqrdElemsBP[batch_num] * (size_t)sizeof(Magma_Scalar) );
            _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
            uploadDense(2, fillD2, _BsqrdElemsBP[batch_num], _h_D, _d_D);

            _hD_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
            currPos2 = 0;
            for(size_t i = 0; i < currBatchSize; i++) {
              _hD_array[i] = _d_D + currPos2;
              currPos2 += _BSizes[batch_start + i] * _BSizes[batch_start + i];
            }
            magmaSetvectorSafe(currBatchSize, _hD_array, _dD_array, _queue);

            magma_cgetrf_nopiv_vbatched(_d_b, _d_b, _dD_array, _d_ldb, _d_info_array, currBatchSize, _queue);
            //magma_zgetmatrix(this->_ldb, this->_ldb*currBatchSize, _d_D, this->_lddb, _h_D_inv + batch_start * this->_ldb * this->_ldb, this->_ldb, _queue); // h_A has Alu

            magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, _dD_array, _d_ldb, _dA_array, _d_ldb, _d_info_array, currBatchSize, _queue);
            magmaScalRealSafe(_BsqrdElemsBP[batch_num], -1.0, _d_A, _queue);
            tFree(_d_D);
          } else if constexpr(std::is_same_v<T_Scalar, double>) {
            //
          } else {
            //
          }

          phase("luD2+getrs");
          // Save this batch's finished Schur blocks: D2D straight into the resident _d_Schur
          // when streaming (the complement never touches host RAM), otherwise D2H into the
          // host accumulator at the running frontier.
          if (_streamComplement)
            magmaCopyvectorSafe(_BsqrdElemsBP[batch_num], (const Magma_Scalar*)_d_A, _d_Schur + currPos, _queue);
          else
            magmaGetvectorSafe(_BsqrdElemsBP[batch_num], _d_A, _h_Schur + currPos, _queue);

          magma_queue_sync( _queue );
          phase("d2hSchur");
          if (_streamComplement) fillD2(true); // the streaming buffer is reused by the next batch, which expects it clean
          phase("clearD2");
          batch_start = batch_end;
          { std::ostringstream h2dLog; h2dLog << std::fixed << std::setprecision(2); const char *bn[5]={"A","Mult","D","M12","E"}; for (int i=0;i<5;i++) h2dLog << " " << bn[i] << "=" << h2dSec[i] << "s/" << h2dBytes[i]/1e9 << "GB"; std::cout << "Batch " << batch_num + 1 << " H2D (time/dense volume):" << h2dLog.str() << std::endl;
            std::ostringstream nzLog; const char *nn[6]={"A","Mult","D","M12(x2)","E","D2"}; for (int i=0;i<6;i++) nzLog << " " << nn[i] << "=" << nnzBlk[i]; std::cout << "Batch " << batch_num + 1 << " nonzeros sent (x" << sizeof(Magma_Scalar) << " B):" << nzLog.str() << std::endl; }
          std::cout << "Batch " << batch_num + 1 << " phase times (s):" << phaseLog.str() << std::endl;
          { double h2d = 0; for (double x : h2dSec) h2d += x;
            std::cout << std::fixed << std::setprecision(2) << "Batch " << batch_num + 1 << " overhead (s): emit(CPU)=" << emitSec << " alloc/free=" << allocSec << " h2d+gpuScatter=" << h2d << std::endl; }
          {
            // Actual getrf rate over this batch's real sizes, to hold against MAGMA's testers.
            size_t maxA = 0, maxB = 0;
            double sumA = 0, sumB = 0, getrfFlops = 0;
            for (size_t i = batch_start - currBatchSize; i < batch_start; i++) {
              const double a = _ASizes[i], b = _BSizes[i];
              maxA = std::max(maxA, (size_t)_ASizes[i]);
              maxB = std::max(maxB, (size_t)_BSizes[i]);
              sumA += a; sumB += b;
              getrfFlops += 8.0 / 3.0 * a * a * a;
            }
            std::cout << "Batch " << batch_num + 1 << " sizes : A mean " << sumA / currBatchSize << " max " << maxA
                      << " | B mean " << sumB / currBatchSize << " max " << maxB
                      << " | getrf(A) " << getrfFlops * 1e-12 << " Tflop in luA -> "
                      << getrfFlops * 1e-12 / tLuA << " TFLOP/s" << std::endl;
          }
          // Free everything for the next batch
          tFree(_d_A);
          tFree(_dA_array);
          tFree(_dX_array);
          _dX_array = NULL;   // freed again after the loop otherwise -- double free
          tFree(_d_info_array);
          tFree(_d_Mult_array);
          tFree(_dD_array);
          //magma_free(_dD_inv_array);
          //free(_h_A);
          //free(_h_D);
          //free(_h_M12);

          free(_hA_array);
          tFree(_dM12_array); // allocated again for the Schur gemm, was never released
          tFree(_d_a);
          tFree(_d_lda);
          tFree(_d_b);
          tFree(_d_ldb);
          free(_h_Mult_array);
          free(_hX_array);
          free(_hE_array);
          free(_hD_array);
          currPos += _BsqrdElemsBP[batch_num];
          currPosPPrime += _ASizesBP[batch_num] * _numRhs;
          currPosPrime += _BSizesBP[batch_num];
        }
        batchPoolRelease(_queue, pooledPtrs);
        //magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (magma_ptr*) &_d_info_array, _numMatrices*sizeof(magma_int_t) );
        magma_malloc( (void**) &_d_Mult_array,    _numMatrices * sizeof(Magma_Scalar*) );
        //magma_malloc( (void**) &_dD_array,    _numMatrices * sizeof(Magma_Scalar*) );
        //magma_malloc( (void**) &_dD_inv_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dM12_array, _numMatrices * sizeof(Magma_Scalar*) );
        //magma_free(_dgin_array);
        if(_dX_array != NULL) magma_free(_dX_array);
        magma_malloc( (void**) &_dX_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magma_malloc( (void**) &_dgin_array,    _numMatrices * sizeof(Magma_Scalar*) );
        _hgin_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        _hX_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        currPos = 0;
        size_t currPos2 = 0;
        for (size_t i = 0; i < _numMatrices; i++) {
          _hgin_array[i] = _d_gin + currPos;
          _hX_array[i] = _d_X + currPos2;
          currPos += _ASizes[i] * _numRhs;
          currPos2 += _BSizes[i];
        }
        
        magmaSetvectorSafe(_numMatrices, _hgin_array, _dgin_array, _queue);
        magmaSetvectorSafe(_numMatrices, _hX_array, _dX_array, _queue);
        
        magma_imalloc(&_d_a, _numMatrices + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
        magma_imalloc(&_d_lda, _numMatrices + 1);
        magma_imalloc(&_d_b, _numMatrices + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
        magma_imalloc(&_d_ldb, _numMatrices + 1);
        magma_imalloc(&_d_nrhs, _numMatrices + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
        magmaSetvectorSafe(_numMatrices, _h_a, _d_a, _queue);
        magmaSetvectorSafe(_numMatrices, _h_lda, _d_lda, _queue);
        magmaSetvectorSafe(_numMatrices, _h_b, _d_b, _queue);
        magmaSetvectorSafe(_numMatrices, _h_ldb, _d_ldb, _queue);
        magmaSetvectorSafe(_numMatrices, _h_nrhs, _d_nrhs, _queue);

        if (_streamComplement) {
          // _d_Schur was filled block-by-block through the loop -- it is the complement now.
          _d_A = _d_Schur;
          _d_Schur = NULL;
          if (_hStagePinned) magma_free_pinned(_h_stage); else free(_h_stage);
          _h_stage = NULL;
          _hStagePinned = false;
        } else {
          magma_malloc( (magma_ptr*) &_d_A, _BsqrdElems * sizeof(Magma_Scalar) );
          _peakGPUMemBytes = std::max(_peakGPUMemBytes, getUsedGPUMemBytes());
          gpumemset(_d_A, 0, _BsqrdElems * sizeof(Magma_Scalar));
          magmaSetvectorSafe(_BsqrdElems, _h_Schur, _d_A, _queue);
          free(_h_Schur);
          _h_Schur = NULL;
        }

        currPos = 0;
        _hA_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));
        for(size_t i = 0; i < _numMatrices; i++) {
          _hA_array[i] = _d_A + currPos;
          currPos += _BSizes[i] * _BSizes[i];
        }

        magma_malloc( (void**) &_dA_array,    _numMatrices * sizeof(Magma_Scalar*) );
        magmaSetvectorSafe(_numMatrices, _hA_array, _dA_array, _queue);
      }

      //magma_free(_d_B);

      // magma_free(_d_M12);
      // magma_free(_d_D);
      //magma_free(_d_E);

      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      timer.tock();
      std::cout << "factAndSolve executed in " << timer.time() << " s" << std::endl;
      std::cout << "Peak GPU memory usage (theoretical estimate) : " << peakMem * (size_t)sizeof(T_Scalar) / (1024.0 * 1024.0) << " MiB" << std::endl;
      std::cout << "Peak GPU memory usage (measured)             : " << _peakGPUMemBytes / (1024.0 * 1024.0) << " MiB" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)"
      << " [peak: "     << ram.peakGB << " GB]\n";
      if (totalMem == 0)
        std::cout << "FactAndSolve : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "FactAndSolve : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::solve()
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
        //std::cout << "solveOnly" << std::endl;
      
      // Gread (gin) -> read in place as B
      // X -> Gread (gout) through _fromPaddedToPetsc
      // if (first) {
      //   if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //     magma_zprint_gpu( this->_lddb, _ldb * 10, _d_A + (_numMatrices-10)*this->_lddb*this->_ldb, this->_lddb, _queue);
      //   } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //     magma_cprint_gpu(this->_lddb, _ldb * 10, _d_A + (_numMatrices-10)*this->_lddb*this->_ldb, this->_lddb, _queue);
      //   }
      //   first = false;
      // }

      if (this->_first){
        this->_first = false;
        std::cout << "Iteration memory consumption : ";
        size_t freeMem = 0.1, totalMem = 0.1;
        #ifdef USE_CUDA
        cudaMemGetInfo(&freeMem, &totalMem);
        #endif
        #ifdef USE_HIP
        hipMemGetInfo(&freeMem, &totalMem);
        #endif
        std::cout << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      }
      

      // Vec x;
      // Vec sol;
      // IS temps;
      // ISCreateStride(PETSC_COMM_WORLD, _BSizes[1], _BSizes[0], 1, &temps); // 0 -> BSize
      // VecGetSubVector(*_Gread, temps, &x);
      // VecView(x, PETSC_VIEWER_STDOUT_WORLD);
      // VecDuplicate(x, &sol);
      // VecSet(sol, 0.0);
      // MatMult(temp2, x, sol);
      // VecView(sol, PETSC_VIEWER_STDOUT_WORLD);
      // VecRestoreSubVector(*_Gread, temps, &x);
      
      //std::cout << "Solve Gread" << std::endl;
      //VecView(*_Gread, PETSC_VIEWER_STDOUT_WORLD);

      auto start = std::chrono::high_resolution_clock::now();
      const Magma_Scalar *gArray = _borrowGread();
      if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
        //magma_zprint_gpu(this->_lddb, _ldb*_numMatrices, _d_D, this->_lddb, _queue);
        if (_numRhs == 1) {
          magmablas_zgemv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, d_incx, MAGMA_Z_MAKE(0.0, 0.0), _dX_array, d_incx, _numMatrices, _queue);
        } else {
          magmablas_zgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_b, _d_nrhs, _d_b, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, _d_ldBX, MAGMA_Z_MAKE(0.0, 0.0), _dX_array, _d_ldBX, _numMatrices, _queue);
        }

      } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
        if (_numRhs == 1) {
          magmablas_cgemv_vbatched(magma_trans_t::MagmaNoTrans, _d_b, _d_b, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, d_incx, MAGMA_C_MAKE(0.0, 0.0), _dX_array, d_incx, _numMatrices, _queue);
        } else {
          magmablas_cgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_b, _d_nrhs, _d_b, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, _d_b, _dB_array, _d_ldBX, MAGMA_C_MAKE(0.0, 0.0), _dX_array, _d_ldBX, _numMatrices, _queue);
        }
      } else if constexpr(std::is_same_v<T_Scalar, double>) {
        //
      } else {
        //
      }
      magma_queue_sync(_queue); // Hope it dosn't destroy perfs ... (Shouldn't)
      // Before the scatter below writes Gread
      _returnGread(gArray);
      auto end = std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> elapsed = end - start;
      auto time = elapsed.count();
      if (this->min > time) this->min = time;
      if (this->max < time) this->max = time;
      this->avg += time;
      this->itCount++;

      // if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu(_BSize, 1, _d_B, _BSize, _queue);
      // }
      // VecView(_d_X_Petsc, PETSC_VIEWER_STDOUT_WORLD);
      
      if (_numRhs == 1) {
        VecScatterBegin(_fromPaddedToPetsc, _d_X_Petsc, *_Gread, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(_fromPaddedToPetsc, _d_X_Petsc, *_Gread, INSERT_VALUES, SCATTER_FORWARD);
      } else {
        // A scatter over all the columns at once (VecScatterCreate on nI x nRHS indices) took 5 s
        // to build, and one derived with PetscSFCreateStridedSF was 50 % slower per iteration
        PetscScalar *g;
        #ifdef USE_CUDA
        VecCUDAGetArray(*_Gread, &g);
        #else
        VecHIPGetArray(*_Gread, &g);
        #endif
        for (unsigned c = 0; c < _numRhs; ++c) {
          #ifdef USE_CUDA
          VecCUDAPlaceArray(_xColWrap, (PetscScalar *)_d_X + (size_t)c * _BSize);
          VecCUDAPlaceArray(_gColWrap, g + (size_t)c * _localGsize);
          #else
          VecHIPPlaceArray(_xColWrap, (PetscScalar *)_d_X + (size_t)c * _BSize);
          VecHIPPlaceArray(_gColWrap, g + (size_t)c * _localGsize);
          #endif
          VecScatterBegin(_fromPaddedToPetsc, _xColWrap, _gColWrap, INSERT_VALUES, SCATTER_FORWARD);
          VecScatterEnd(_fromPaddedToPetsc, _xColWrap, _gColWrap, INSERT_VALUES, SCATTER_FORWARD);
          #ifdef USE_CUDA
          VecCUDAResetArray(_xColWrap);
          VecCUDAResetArray(_gColWrap);
          #else
          VecHIPResetArray(_xColWrap);
          VecHIPResetArray(_gColWrap);
          #endif
        }
        #ifdef USE_CUDA
        VecCUDARestoreArray(*_Gread, &g);
        #else
        VecHIPRestoreArray(*_Gread, &g);
        #endif
      }
      
      #endif
    }

    // Allocate the GRead matrix so that I don't do outofbounds access (oups) 
    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize)
    {
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else

      gmshfem::common::Timer timer;
      timer.tick();

      _Gread = &Gread;
      std::cout << " - localGSize :  " << localGSize << std::endl;
      std::cout << " - BSize :  " << _BSize << std::endl;
      // B is read in place from Gread's local block (_borrowGread), so both must hold the same
      // entries. A mismatch means an interface dof is reachable from several neighbours.
      {
        PetscInt inStart, inEnd;
        VecGetOwnershipRange(Gread, &inStart, &inEnd);
        if ((size_t)(inEnd - inStart) != (size_t)_BSize * (size_t)_numRhs) {
          throw gmshfem::common::Exception("MagmaSchurBackend::allocateGread : Gread holds " + std::to_string(inEnd - inStart) +
                                           " entries but the Schur B block holds " + std::to_string((size_t)_BSize * (size_t)_numRhs));
        }
      }
      magma_free(_d_X);
      magma_malloc( (magma_ptr*) &_d_X, _BSize * (size_t)_numRhs * sizeof(Magma_Scalar) );
      // Gread and B hold the same interface unknowns in the same order (_localGsSize and _BSizes
      // agree domain per domain), so the solve reads Gread directly and the B uploaded by
      // uploadLocalSystemRHS is no longer needed. The way back keeps its scatter : _d_X comes
      // out of the batched solve in local volume dof order, which is NOT the Gread order.
      magma_free(_d_B);
      _d_B = nullptr;
      _dBArrayBase = nullptr;
      gpumemset(_d_X, 0, _BSize * (size_t)_numRhs * sizeof(Magma_Scalar));

      _hX_array = (Magma_Scalar **)malloc(_numMatrices * sizeof(Magma_Scalar*));

      size_t currPos = 0;
      for (size_t i = 0; i < this->_numMatrices; ++i) {
        _hX_array[i] = _d_X + currPos;
        currPos += _BSizes[i];
      }

      magmaSetvectorSafe(_numMatrices, _hX_array, _dX_array, _queue);

      if (_d_X_Petsc) VecDestroy(&_d_X_Petsc);
      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1,  _BSize * (size_t)_numRhs, (PetscScalar*)_d_X, &_d_X_Petsc);
      #endif
      #ifdef USE_HIP
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1,  _BSize * (size_t)_numRhs, (PetscScalar*)_d_X, &_d_X_Petsc);
      #endif


      PetscInt rstart, rend;
      VecGetOwnershipRange(Gread, &rstart, &rend);
      PetscInt localSize = rend - rstart;
      // std::cout << " - Gread local size :  " << localSize << std::endl;
      // // for (size_t i = 0; i < this->_numMatrices; ++i) {
      // //   std::cout << " - local size (GRead) " << _ids[i] << " : " << _localGsSize[_ids[i]createOutgoingGVolumes] << std::endl;
      // // }
      // Column c : X rows shifted by c * _BSize, Gread rows by c * localGsize
      if (_localGsize != _BSize) {
        throw gmshfem::common::Exception("MagmaSchurBackend::allocateGread : localGsize (" + std::to_string(_localGsize) + ") differs from the Schur B size (" + std::to_string(_BSize) + ")");
      }
      // Single column scatter, applied column by column in solve() through _xColWrap / _gColWrap
      if (_xColWrap) VecDestroy(&_xColWrap);
      if (_gColWrap) VecDestroy(&_gColWrap);
      #ifdef USE_CUDA
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _BSize, nullptr, &_xColWrap);
      VecCreateSeqCUDAWithArray(PETSC_COMM_SELF, 1, _localGsize, nullptr, &_gColWrap);
      #else
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _BSize, nullptr, &_xColWrap);
      VecCreateSeqHIPWithArray(PETSC_COMM_SELF, 1, _localGsize, nullptr, &_gColWrap);
      #endif
      IS isFrom, isTo;
      ISCreateGeneral(MPI_COMM_SELF, _interfIndices.size(), _interfIndices.data(), PETSC_USE_POINTER, &isFrom);
      ISCreateGeneral(MPI_COMM_SELF, _shiftedIndices.size(), _shiftedIndices.data(), PETSC_USE_POINTER, &isTo);
      if (_fromPaddedToPetsc) VecScatterDestroy(&_fromPaddedToPetsc);
      // Local sizes only (as the former localGout) : with *_Gread the indices would be read as global
      VecScatterCreate(_xColWrap, isFrom, _gColWrap, isTo, &_fromPaddedToPetsc);
      ISDestroy(&isFrom);
      ISDestroy(&isTo);

      size_t freeMem = 0.1, totalMem = 0.1;
      #ifdef USE_CUDA
      cudaMemGetInfo(&freeMem, &totalMem);
      #endif
      #ifdef USE_HIP
      hipMemGetInfo(&freeMem, &totalMem);
      #endif
      if (totalMem == 0)
        std::cout << "AllocateGread : Reported total mem : 0, this is probably a bug in the GPU driver ? freeMem : " << freeMem << " totalMem : " << totalMem << std::endl;
      else
        std::cout << "MagmaSchurBackend::uploadLocalSystemMatrices : Used GPU memory after factorization: " << (totalMem - freeMem) / (1024.0 * 1024.0) << " MiB (" << (totalMem - freeMem) * 100 / totalMem << "%)" << std::endl;
      RAMInfo ram = getRAMInfo();
      std::cout << std::fixed << std::setprecision(2);
      std::cout << "RAM usage : " << ram.usedGB  << " GB"
      << " / "          << ram.totalGB << " GB"
      << " ("           << ram.percent << "%)"
      << " [peak: "     << ram.peakGB << " GB]\n";
      std::cout << " - Gread allocated" << std::endl;
      timer.tock();
      gmshfem::msg::info << "allocateGread executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::freeMagmaCPUArrays(){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      // if (_h_Mult != NULL) {
      //   magma_free_cpu(_h_Mult);
      // }
      #endif
    }

    #ifdef HAVE_MAGMA
    // Shared by both getFinalSolution : interior unknowns -A^-1 M g for every RHS, per subdomain (ld = a_i)
    template< class T_Scalar >
    typename MagmaSchurBackend<T_Scalar>::Magma_Scalar* MagmaSchurBackend<T_Scalar>::_computeFinalInterior(){
      // The caller has scattered the converged g back into Gread
      const Magma_Scalar *gArray = _borrowGread();
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now  
      
      magma_free(_d_A);

      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zprint_gpu(this->_lddb, _numRhs*_numMatrices, _d_X, this->_lddb, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cprint_gpu(this->_lddb, _numRhs*_numMatrices, _d_X, this->_lddb, _queue);
      // }
      size_t currPos = 0;
      size_t currPosMult = 0;

      if (!_batchPreprocessing){
        magma_malloc( (magma_ptr*) &_d_A, _ABElems*sizeof(Magma_Scalar) );
        magma_malloc( (magma_ptr*) &_d_Mult,  _ASize * _numRhs * sizeof(Magma_Scalar));
        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);
        magma_int_t info;

        for (size_t matrix_num = 0; matrix_num < _numMatrices; matrix_num++){
          _hA_array[matrix_num] = _d_A + currPos;
          _h_Mult_array[matrix_num] = _d_Mult + currPosMult;
          currPos += _ASizes[matrix_num] * _BSizes[matrix_num];
          currPosMult += _ASizes[matrix_num] * (size_t)_numRhs;
        }
        magmaSetvectorSafe(_numMatrices, _hA_array, _dA_array, _queue);
        magmaSetvectorSafe(_numMatrices, _h_Mult_array, _d_Mult_array, _queue);
        magmaSetvectorSafe(_ABElems, _h_Mult, _d_A, _queue);
        // d_mult is probably 0 I hope ...
        if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
          // magma_zset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          // magma_zset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          //magma_zsetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_zgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _d_b, MAGMA_Z_MAKE(-1.0, 0.0), _dA_array, _d_a, _dB_array, _d_ldBX, MAGMA_Z_MAKE(0.0, 0.0), _d_Mult_array, _d_a, _numMatrices, _queue);
          //magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
          // magma_cset_pointer( _dA_array, _d_A, this->_ldda, 0, 0, this->_ldda*_ldb, _numMatrices, _queue );
          // magma_cset_pointer( _d_Mult_array, _d_Mult, this->_ldda, 0, 0, this->_ldda*_numRhs, _numMatrices, _queue );
          // magma_csetmatrix( this->_lda, _ldb*_numMatrices, _h_Mult, this->_lda, _d_A, this->_ldda, _queue );
          magmablas_cgemm_vbatched(magma_trans_t::MagmaNoTrans, magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _d_b, MAGMA_C_MAKE(-1.0, 0.0), _dA_array, _d_a, _dB_array, _d_ldBX, MAGMA_C_MAKE(0.0, 0.0), _d_Mult_array, _d_a, _numMatrices, _queue);
          //magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _h_A, this->_lda, _queue);
          // magma_cprint_gpu(this->_ldda, _numRhs*_numMatrices, _d_Mult, this->_ldda, _queue);
        } else if constexpr(std::is_same_v<T_Scalar, double>) {
          //
        } else {
          //
        }
        magmaGetvectorSafe(_ASize * _numRhs, _d_Mult, _h_A, _queue);

        free(_h_Mult);
      } else {
        magma_free(_dA_array);
        magma_free(_d_Mult_array);
        magma_free(_dB_array);
        _dBArrayBase = nullptr;
        // Need to compute A⁻1*M21*g
        size_t batch_start = 0;
        size_t batch_start_A = 0;
        size_t batch_start_B = 0;
        size_t batch_end = 0;
        size_t currBatchSize;

        _h_A = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);

        std::unordered_set<void *> postPooled; // _d_A and d_y of each batch, from batchPool()
        for (size_t batch_num = 0; batch_num < _numberOfPreproBatches; batch_num++){
          currBatchSize = _preproBatchSizes[batch_num];

          magma_imalloc(&_d_a, currBatchSize + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
          magma_imalloc(&_d_lda, currBatchSize + 1);
          magma_imalloc(&_d_b, currBatchSize + 1); // Il faut un + 1 sinon je segfault ? Weird flex magma but ok
          magma_imalloc(&_d_ldb, currBatchSize + 1);

          magmaSetvectorSafe(currBatchSize, _h_a + batch_start, _d_a, _queue);
          magmaSetvectorSafe(currBatchSize, _h_lda + batch_start, _d_lda, _queue);
          magmaSetvectorSafe(currBatchSize, _h_b + batch_start, _d_b, _queue);
          magmaSetvectorSafe(currBatchSize, _h_ldb + batch_start, _d_ldb, _queue);
          
          batch_end = batch_start + _preproBatchSizes[batch_num];
          std::cout << "Processing finalSolution batch " << batch_num + 1 << " / " << _numberOfPreproBatches << " (matrices " << batch_start << " to " << batch_end - 1 << ")" << std::endl;
          std::cout << "The current finalSolution batch size is " << currBatchSize << std::endl;
          
          // The dense A / M12 blocks are staged on the host one sub-group of subdomains at a
          // time so the host buffers stay bounded -- the full-batch _h_A_inv / _h_Mult were
          // _AsqrdElemsBP / _ABElemsBP, tens of GB on large cases and the run's peak-RAM point.
          // The device buffers stay full-batch (the batched getrf/getrs need every block
          // resident); only the host->device staging is chunked. The budget is the shared
          // _hostStageBudgetElems (GMSHDDM_SCHUR_HOST_FRACTION), same as preprocessing.
          const size_t finalHostBudgetElems = _hostStageBudgetElems;
          std::vector<size_t> finalSubGroupEnd; // exclusive batch-relative end of each sub-group
          {
            size_t cur = 0, count = 0;
            for (size_t m = 0; m < currBatchSize; m++) {
              const size_t as = _ASizes[batch_start + m];
              const size_t both = as * as; // a^2: R is applied sparse and never densified
              if (count > 0 && cur + both > finalHostBudgetElems) {
                finalSubGroupEnd.push_back(m);
                cur = 0; count = 0;
              }
              cur += both; count++;
            }
            finalSubGroupEnd.push_back(currBatchSize);
          }
          size_t maxGroupA2 = 1;
          {
            size_t gStart = 0;
            for (size_t g = 0; g < finalSubGroupEnd.size(); g++) {
              size_t a2 = 0;
              for (size_t m = gStart; m < finalSubGroupEnd[g]; m++) {
                const size_t as = _ASizes[batch_start + m];
                a2 += as * as;
              }
              maxGroupA2 = std::max(maxGroupA2, a2);
              gStart = finalSubGroupEnd[g];
            }
          }
          // Same switch as the preprocessing: ship A's nonzeros and densify on the device.
          const bool gpuScFinal = useGpuScatter();
          if (!gpuScFinal)
          std::cout << "  getFinalSolution batch " << batch_num + 1 << " : dense host staging in "
                    << finalSubGroupEnd.size() << " sub-group(s), "
                    << maxGroupA2 * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                    << " GB (full-batch would be "
                    << _AsqrdElemsBP[batch_num] * sizeof(Magma_Scalar) / (1024.0 * 1024.0 * 1024.0)
                    << " GB)" << std::endl;

          auto postT0 = std::chrono::steady_clock::now();
          double postAllocSec = 0; // _d_A and d_y (several GB) from the batch pool, timed like in factAndSolve
          auto pMalloc = [&](void **p, size_t bytes) { magma_queue_sync(_queue); const auto t0 = std::chrono::steady_clock::now(); batchMalloc(p, bytes, _queue, postPooled); postAllocSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
          auto pFree = [&](void *p) { magma_queue_sync(_queue); const auto t0 = std::chrono::steady_clock::now(); batchFree(p, _queue, postPooled); postAllocSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
          std::ostringstream postLog;
          postLog << std::fixed << std::setprecision(2);
          auto postPhase = [&](const char *name) {
            magma_queue_sync(_queue);
            const auto t = std::chrono::steady_clock::now();
            postLog << " " << name << "=" << std::chrono::duration<double>(t - postT0).count();
            postT0 = t;
          };
          _h_A_inv = gpuScFinal ? nullptr : (Magma_Scalar *)calloc(sizeof(Magma_Scalar), maxGroupA2);
          size_t currPosA = 0;
          size_t currPosY = 0;

          //magma_free(_dD_inv_array);
          magma_malloc( (void**) &_dB_array,    currBatchSize * sizeof(Magma_Scalar*) );
          magma_malloc( (void**) &_dA_array,    currBatchSize * sizeof(Magma_Scalar*) );
          Magma_Scalar *d_y; Magma_Scalar **d_y_array;
          magma_malloc( (void**) &d_y_array,    currBatchSize * sizeof(Magma_Scalar*) );
          pMalloc( (void**) &_d_A, _AsqrdElemsBP[batch_num]*sizeof(Magma_Scalar) );
          pMalloc( (void**) &d_y,  _ASizesBP[batch_num] * (size_t)_numRhs * sizeof(Magma_Scalar));
          _hB_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          _hA_array = (Magma_Scalar **)malloc(currBatchSize * sizeof(Magma_Scalar*));
          std::vector<Magma_Scalar*> h_y_array(currBatchSize);
          std::vector<size_t> yOff(currBatchSize), gOff(currBatchSize); // offsets of each subdomain in y (a x nrhs) and g (b x nrhs)

          currPosA = 0;
          currPosY = 0;
          size_t currPosB = 0;
          for (size_t matrix_num = 0; matrix_num < currBatchSize; matrix_num++){
            _hA_array[matrix_num] = _d_A + currPosA;
            h_y_array[matrix_num] = d_y + currPosY;
            yOff[matrix_num] = currPosY;
            gOff[matrix_num] = currPosB;
            _hB_array[matrix_num] = const_cast< Magma_Scalar* >(gArray) + batch_start_B + currPosB;
            currPosA += _ASizes[batch_start + matrix_num] * _ASizes[batch_start + matrix_num];
            currPosY += _ASizes[batch_start + matrix_num] * (size_t)_numRhs;
            currPosB += _BSizes[batch_start + matrix_num];
          }
          magmaSetvectorSafe(currBatchSize, _hA_array, _dA_array, _queue);
          magmaSetvectorSafe(currBatchSize, h_y_array.data(), d_y_array, _queue);
          magmaSetvectorSafe(currBatchSize, _hB_array, _dB_array, _queue);
          gpumemset(_d_A, 0, _AsqrdElemsBP[batch_num]*sizeof(Magma_Scalar));

          // y = -R g computed on the host from the sparse R: no dense a x b block, no gemm
          // g is the batch's rows of Gread (ld = _BSize), packed here with ld = _BSizesBP
          const size_t gLd = _BSizesBP[batch_num];
          std::vector<Magma_Scalar> h_g(gLd * (size_t)_numRhs);
          gpumemcpy2D(h_g.data(), gLd * sizeof(Magma_Scalar), gArray + batch_start_B, (size_t)_BSize * sizeof(Magma_Scalar), gLd * sizeof(Magma_Scalar), _numRhs);
          // Not zero-initialized here (1 GB single-threaded per batch at 32 RHS) : addMinusRg writes
          // every entry of its subdomain's block, in parallel
          const size_t hySize = _ASizesBP[batch_num] * (size_t)_numRhs;
          std::unique_ptr<Magma_Scalar[]> h_y(new Magma_Scalar[hySize]);
          postPhase("stage");

          // y = -R g for batch-relative subdomain m, from the sparse R.
          auto addMinusRg = [&](size_t m) {
            const size_t global_matrix_num = batch_start + m;
            const auto id = _ids[global_matrix_num];
            const PetscInt aSize = _ASizes[global_matrix_num];
            const PetscInt bSize = _BSizes[global_matrix_num];
            PetscScalar *vals; const PetscInt *ia, *ja; PetscInt nrows; PetscBool done;
            Mat matrix_sparse = (*_rhsMatrices)[id];
            MatSeqAIJGetArray(matrix_sparse, &vals);
            MatGetRowIJ(matrix_sparse, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            // Instead of uploading M12 to the GPU and then do a GEMM, we directly compute y = -R g on the host and upload it to the GPU. This avoids a dense a x b block and a gemm, which is more efficient for small b.
            // Then we just do gesv on the GPU to get A^-1 (R g)
            const size_t yo = yOff[m], go = gOff[m];
            const size_t nr = (size_t)_numRhs;
            if (nr == 1) {
              for (PetscInt row = 0; row < aSize; ++row) h_y[yo + row] = Magma_Scalar{0, 0};
              for (PetscInt row = 0; row < aSize; ++row) {
                for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                  const PetscInt col = ja[kk];
                  if (col >= bSize) continue;
                  const auto vr = PetscRealPart(vals[kk]), vi = PetscImaginaryPart(vals[kk]);
                  const Magma_Scalar gv = h_g[go + col];
                  Magma_Scalar &yv = h_y[yo + row];
                  yv.x -= vr * gv.x - vi * gv.y;
                  yv.y -= vr * gv.y + vi * gv.x;
                }
              }
            } else {
              // RHS-contiguous real/imaginary planes : the inner loop over the RHS vectorizes, the
              // strided Magma_Scalar layout (ld gLd / aSize) did not. Same operations in the same order.
              using Real = decltype(Magma_Scalar{}.x);
              std::vector<Real> gRe(bSize * nr), gIm(bSize * nr), yRe(nr), yIm(nr);
              for (size_t r = 0; r < nr; ++r)
                for (PetscInt col = 0; col < bSize; ++col) {
                  const Magma_Scalar gv = h_g[go + col + r * gLd];
                  gRe[col * nr + r] = gv.x;
                  gIm[col * nr + r] = gv.y;
                }
              for (PetscInt row = 0; row < aSize; ++row) {
                std::fill(yRe.begin(), yRe.end(), Real(0));
                std::fill(yIm.begin(), yIm.end(), Real(0));
                for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                  const PetscInt col = ja[kk];
                  if (col >= bSize) continue;
                  const auto vr = PetscRealPart(vals[kk]), vi = PetscImaginaryPart(vals[kk]);
                  const Real *gr = gRe.data() + col * nr, *gi = gIm.data() + col * nr;
                  #pragma omp simd
                  for (size_t r = 0; r < nr; ++r) {
                    yRe[r] -= vr * gr[r] - vi * gi[r];
                    yIm[r] -= vr * gi[r] + vi * gr[r];
                  }
                }
                for (size_t r = 0; r < nr; ++r) {
                  h_y[yo + row + r * aSize].x = yRe[r];
                  h_y[yo + row + r * aSize].y = yIm[r];
                }
              }
            }
            MatRestoreRowIJ(matrix_sparse, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
            MatSeqAIJRestoreArray(matrix_sparse, &vals);
          };

          if (gpuScFinal) {
            // Two passes over A (count, then emit) so the pairs land in one exact-size array.
            std::vector<size_t> cnt(currBatchSize + 1, 0), aOff(currBatchSize, 0);
            for (size_t m = 0, o = 0; m < currBatchSize; m++) { aOff[m] = o; o += _ASizes[batch_start + m] * _ASizes[batch_start + m]; }
            auto scanA = [&](size_t m, auto &&emit) {
              const size_t gm = batch_start + m;
              const PetscInt aSize = _ASizes[gm];
              PetscScalar *vals; const PetscInt *ia, *ja; PetscInt nrows; PetscBool done;
              Mat matrixPETSC = (*_systemMatricesPetsc)[_ids[gm]];
              MatSeqAIJGetArray(matrixPETSC, &vals);
              MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
              for (PetscInt row = 0; row < aSize; ++row)
                for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk)
                  if (ja[kk] < aSize) emit((int64_t)(aOff[m] + (size_t)ja[kk] * aSize + row), vals[kk]);
              MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
              MatSeqAIJRestoreArray(matrixPETSC, &vals);
            };
            #pragma omp parallel for
            for (size_t m = 0; m < currBatchSize; m++) { size_t c = 0; scanA(m, [&](int64_t, const PetscScalar &) { ++c; }); cnt[m + 1] = c; }
            for (size_t m = 0; m < currBatchSize; m++) cnt[m + 1] += cnt[m];
            std::vector<int64_t> pIdx(cnt[currBatchSize]);
            std::vector<Magma_Scalar> pVal(cnt[currBatchSize]);
            #pragma omp parallel for
            for (size_t m = 0; m < currBatchSize; m++) {
              size_t k = cnt[m];
              scanA(m, [&](int64_t i, const PetscScalar &v) { pIdx[k] = i; setMagma(pVal[k], v); ++k; });
              addMinusRg(m);
            }
            postPhase("emit");
            scatterPairsToDevice(pIdx.data(), pVal.data(), pIdx.size(), _d_A, _AsqrdElemsBP[batch_num], scalarTypeCodeOf<T_Scalar>(), _queue);
            postPhase("h2dA");
          } else {
            // Fill + upload the dense A / M12 blocks one sub-group of subdomains at a time. A
            // sub-group's block occupies [devOffA, devOffA + a2) of _d_A, which is exactly the
            // A^2-packed slot of its first subdomain (matches _hA_array below).
            {
              size_t gStart = 0, devOffA = 0;
              for (size_t g = 0; g < finalSubGroupEnd.size(); g++) {
                const size_t gEnd = finalSubGroupEnd[g];
                const size_t gCount = gEnd - gStart;
                std::vector<size_t> posA(gCount);
                size_t a2 = 0;
                for (size_t k = 0; k < gCount; k++) {
                  posA[k] = a2;
                  const size_t as = _ASizes[batch_start + gStart + k];
                  a2 += as * as;
                }
                if (g > 0) memset(_h_A_inv, 0, a2 * sizeof(Magma_Scalar)); // the first sub-group starts from the fresh calloc

                #pragma omp parallel for
                for (size_t k = 0; k < gCount; k++) {
                  const size_t global_matrix_num = batch_start + gStart + k;
                  const auto id = _ids[global_matrix_num];
                  const PetscInt aSize = _ASizes[global_matrix_num];
                  PetscScalar *vals; const PetscInt *ia, *ja; PetscInt nrows; PetscBool done;

                  Mat matrixPETSC = (*_systemMatricesPetsc)[id];
                  MatSeqAIJGetArray(matrixPETSC, &vals);
                  MatGetRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
                  for (PetscInt row = 0; row < aSize; ++row) {
                    for (PetscInt kk = ia[row]; kk < ia[row + 1]; ++kk) {
                      const PetscInt col = ja[kk];
                      if (col < aSize) setMagma(_h_A_inv[posA[k] + (size_t)col * aSize + row], vals[kk]);
                    }
                  }
                  MatRestoreRowIJ(matrixPETSC, 0, PETSC_FALSE, PETSC_FALSE, &nrows, &ia, &ja, &done);
                  MatSeqAIJRestoreArray(matrixPETSC, &vals);

                  addMinusRg(gStart + k);
                }

                postPhase("fill");
                magmaSetvectorSafe(a2, _h_A_inv, _d_A + devOffA, _queue);
                postPhase("h2dA");
                devOffA += a2;
                gStart = gEnd;
              }
            }
          }
          magmaSetvectorSafe(hySize, h_y.get(), d_y, _queue);
          postPhase("h2dY");
          if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
            // A^-1 (R g): R*g is already in d_y, so the solve has nrhs columns instead of b
            magma_zgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, currBatchSize, _queue);
            magma_zgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, d_y_array, _d_lda, _d_info_array, currBatchSize, _queue);
          } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
            // A^-1 (R g): R*g is already in d_y, so the solve has nrhs columns instead of b
            magma_cgetrf_nopiv_vbatched(_d_a, _d_a, _dA_array, _d_lda, _d_info_array, currBatchSize, _queue);
            magma_cgetrs_nopiv_vbatched(magma_trans_t::MagmaNoTrans, _d_a, _d_nrhs, _dA_array, _d_lda, d_y_array, _d_lda, _d_info_array, currBatchSize, _queue);
          }
          postPhase("luA+getrs");
          magmaGetvectorSafe(_ASizesBP[batch_num] * _numRhs, d_y, _h_A + batch_start_A, _queue);
          postPhase("d2h");
          batch_start_A += _ASizesBP[batch_num] * (size_t)_numRhs;
          batch_start_B += _BSizesBP[batch_num];
          batch_start += currBatchSize;
          free(_h_A_inv);
          pFree(_d_A);
          pFree(d_y);
          std::cout << "finalSolution batch " << batch_num + 1 << " phase times (s):" << postLog.str() << " alloc=" << postAllocSec << std::endl;
          magma_free(_dB_array);
          magma_free(_dA_array);
          magma_free(d_y_array);
          magma_free(_d_a);
          magma_free(_d_lda);
          magma_free(_d_b);
          magma_free(_d_ldb);
        }
        batchPoolRelease(_queue, postPooled);
        free(_hB_array);
        _hB_array = NULL;
        magma_malloc( (void**) &_dB_array,    _numMatrices * sizeof(Magma_Scalar*) );
        _setBArray(gArray);

      }
      magma_queue_sync(_queue);
      _returnGread(gArray);
      return _h_A;
    }
    #endif

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Getting final transmission solution Vec" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting final total solution" << std::endl;
      _h_A = _computeFinalInterior();
      size_t currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_A[currPos + j].x, _h_A[currPos + j].y);
        }
        currPos += _ASizes[i] * (size_t)_numRhs;
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      free(_h_A);
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFinalSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      std::cout << "Getting final transmission solution" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting final total solution" << std::endl;
      _h_A = _computeFinalInterior();
      // Interior rows [0, a_i) : one column copy each (ld = a_i in _h_A)
      size_t currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m, n, lda;
        MatGetSize(matrix, &m, &n);
        MatDenseGetLDA(matrix, &lda);
        PetscScalar *array;
        MatDenseGetArray(matrix, &array);
        for (PetscInt j = 0; j < n; ++j) {
          std::memcpy(array + (size_t)j * lda, _h_A + currPos + (size_t)j * _ASizes[i], _ASizes[i] * sizeof(Magma_Scalar));
        }
        MatDenseRestoreArray(matrix, &array);
        currPos += _ASizes[i] * (size_t)_numRhs;
      }
      free(_h_A);

      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Getting first transmission solutiodsdn" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting first total solution" << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)
      // Can desallocate everything but _d_X now

      std::cout << "_numRhs : " << _numRhs << std::endl;
      _h_u = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);

      magma_int_t info;
      // d_mult is probably 0 I hope ...
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   //
      // } else {
      //   //
      // }

      magmaGetvectorSafe(_ASize * _numRhs, _d_gin, _h_u, _queue);
      size_t currPos = 0;
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto vector = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt n;
        PetscScalar *petscArray;
        VecGetSize(vector, &n);
        VecGetArray(vector, &petscArray);
        for (PetscInt j = 0; j < _ASizes[i]; ++j) {
          petscArray[j] = PetscScalar(_h_u[currPos + j].x, _h_u[currPos + j].y);
        }
        currPos += _ASizes[i] * (size_t)_numRhs;
        VecRestoreArray(_whereToPutIt[_ids[i]], &petscArray);
      }
      free(_h_u);
      timer.tock();
      gmshfem::msg::info << "getFirstSolution executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }

    template< class T_Scalar >
    void MagmaSchurBackend<T_Scalar>::getFirstSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt){
      #ifndef HAVE_MAGMA
      throw gmshfem::common::Exception("MAGMA is not available");
      #else
      gmshfem::common::Timer timer;
      timer.tick();
      std::cout << "Getting first transmission solutiondd" << std::endl;
      this->getSolution(_whereToPutIt); // We already have the solution for the interface unkowns
      std::cout << "Getting first total solution" << std::endl;

      std::cout << "_numRhs : " << _numRhs << std::endl;
      // Put G back in the GPU (it's currently in _h_Mult)pea
      // Can desallocate everything but _d_X now
      _h_u = (Magma_Scalar *)calloc(sizeof(Magma_Scalar), _ASize * _numRhs);
      magma_int_t info;
      size_t currPos = 0;
      // d_mult is probably 0 I hope ...
      // if constexpr(std::is_same_v<T_Scalar, std::complex<double>>) {
      //   magma_zgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      //   //magma_zprint_gpu(this->_ldda, _numRhs*_numMatrices, _d_u, this->_ldda, _queue);
      // } else if constexpr(std::is_same_v<T_Scalar, std::complex<float>>) {
      //   magma_cgetmatrix( this->_lda, _numRhs*_numMatrices, _d_gin, this->_ldda, _h_u, this->_lda, _queue );
      // } else if constexpr(std::is_same_v<T_Scalar, double>) {
      //   //
      // } else {
      //   //
      // }

      magmaGetvectorSafe(_ASize * _numRhs, _d_gin, _h_u, _queue);
      magma_free(_d_gin);

      // PETSc accesses serially, the copies threaded
      std::vector< PetscScalar * > arrays(_numMatrices);
      std::vector< PetscInt > cols(_numMatrices), ldas(_numMatrices);
      std::vector< size_t > start(_numMatrices);
      for (size_t i = 0; i < _numMatrices; ++i) {
        auto matrix = _whereToPutIt[_ids[i]]; // Make sure that the order is correct
        PetscInt m;
        MatGetSize(matrix, &m, &cols[i]);
        MatDenseGetLDA(matrix, &ldas[i]);
        // Read-write access : the interface rows [a_i, m) were already filled by getSolution
        MatDenseGetArray(matrix, &arrays[i]);
        start[i] = currPos;
        currPos += _ASizes[i] * (size_t)_numRhs;
      }
      #pragma omp parallel for schedule(dynamic, 16)
      for (size_t i = 0; i < _numMatrices; ++i) {
        const PetscInt a = _ASizes[i];
        for (PetscInt j = 0; j < cols[i]; ++j) {
          PetscScalar *col = arrays[i] + (size_t)j * ldas[i];
          const Magma_Scalar *src = _h_u + start[i] + (size_t)j * a;
          for (PetscInt k = 0; k < a; ++k) {
            col[k] = PetscScalar(src[k].x, src[k].y);
          }
        }
      }
      for (size_t i = 0; i < _numMatrices; ++i) MatDenseRestoreArray(_whereToPutIt[_ids[i]], &arrays[i]);
      free(_h_u);
      timer.tock();
      gmshfem::msg::info << "getFirstSolution executed in " << timer << " s" << gmshfem::msg::endl;
      #endif
    }
    
    template class MagmaSchurBackend<std::complex<double>>;
    template class MagmaSchurBackend<std::complex<float>>;
  } // namespace problem
} // namespace gmshddm
