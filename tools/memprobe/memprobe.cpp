// memprobe -- what do the two memory probes actually report on this machine?
//
// MagmaSchurBackend's adaptive batch planner draws from two sources it assumes are
// independent pools:
//
//   budgetElems   = GMSHDDM_SCHUR_VRAM_FRACTION * free   (hipMemGetInfo)
//   hostCapElems  = GMSHDDM_SCHUR_HOST_FRACTION * avail  (/proc/meminfo or SLURM)
//
// On a unified-memory APU (MI300A) those are the same physical HBM, so the planner
// commits ~120% of one pool. This program measures what the probes actually report,
// so the recalibration is based on observation rather than assumption.
//
// It answers:
//   1. Do hipMemGetInfo() and /proc/meminfo describe the SAME physical pool?
//   2. Does a device allocation show up in host accounting, and vice versa?
//   3. Is a plain malloc'd host pointer dereferenceable from a GPU kernel?
//      (this decides whether the staging copies can be deleted outright)
//
// Build:  ./build.sh
// Run:    ./memprobe [GiB]        (default 8)
//
// Re-run under both HSA_XNACK=0 and HSA_XNACK=1, and in each compute/memory
// partitioning mode you intend to use (SPX/CPX, NPS1/NPS4) -- the answers change.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <fstream>

// ---------------------------------------------------------------------------
// Thin shim so this also builds with nvcc for a local smoke test on a dev box.
// ---------------------------------------------------------------------------
#if defined(PROBE_HIP)
  #include <hip/hip_runtime.h>
  #define gpuError_t                  hipError_t
  #define gpuSuccess                  hipSuccess
  #define gpuGetErrorString           hipGetErrorString
  #define gpuGetLastError             hipGetLastError
  #define gpuSetDevice                hipSetDevice
  #define gpuGetDeviceCount           hipGetDeviceCount
  #define gpuGetDeviceProperties      hipGetDeviceProperties
  #define gpuDeviceProp_t             hipDeviceProp_t
  #define gpuDeviceGetAttribute       hipDeviceGetAttribute
  #define gpuMemGetInfo               hipMemGetInfo
  #define gpuMalloc                   hipMalloc
  #define gpuFree                     hipFree
  #define gpuHostMalloc               hipHostMalloc
  #define gpuHostFree                 hipHostFree
  #define gpuMallocManaged            hipMallocManaged
  #define gpuMemset                   hipMemset
  #define gpuDeviceSynchronize        hipDeviceSynchronize
  #define gpuAttrIntegrated           hipDeviceAttributeIntegrated
  #define gpuAttrManagedMemory        hipDeviceAttributeManagedMemory
  #define gpuAttrConcurrentManaged    hipDeviceAttributeConcurrentManagedAccess
  #define gpuAttrPageableAccess       hipDeviceAttributePageableMemoryAccess
  #define gpuAttrPageableHostTables   hipDeviceAttributePageableMemoryAccessUsesHostPageTables
  #define gpuAttrDirectManagedFromHost hipDeviceAttributeDirectManagedMemAccessFromHost
  #define gpuAttrCanMapHost           hipDeviceAttributeCanMapHostMemory
#elif defined(PROBE_CUDA)
  #include <cuda_runtime.h>
  #define gpuError_t                  cudaError_t
  #define gpuSuccess                  cudaSuccess
  #define gpuGetErrorString           cudaGetErrorString
  #define gpuGetLastError             cudaGetLastError
  #define gpuSetDevice                cudaSetDevice
  #define gpuGetDeviceCount           cudaGetDeviceCount
  #define gpuGetDeviceProperties      cudaGetDeviceProperties
  #define gpuDeviceProp_t             cudaDeviceProp
  #define gpuDeviceGetAttribute       cudaDeviceGetAttribute
  #define gpuMemGetInfo               cudaMemGetInfo
  #define gpuMalloc                   cudaMalloc
  #define gpuFree                     cudaFree
  #define gpuHostFree                 cudaFreeHost
  #define gpuMallocManaged            cudaMallocManaged
  #define gpuMemset                   cudaMemset
  #define gpuDeviceSynchronize        cudaDeviceSynchronize
  #define gpuAttrIntegrated           cudaDevAttrIntegrated
  #define gpuAttrManagedMemory        cudaDevAttrManagedMemory
  #define gpuAttrConcurrentManaged    cudaDevAttrConcurrentManagedAccess
  #define gpuAttrPageableAccess       cudaDevAttrPageableMemoryAccess
  #define gpuAttrPageableHostTables   cudaDevAttrPageableMemoryAccessUsesHostPageTables
  #define gpuAttrDirectManagedFromHost cudaDevAttrDirectManagedMemAccessFromHost
  #define gpuAttrCanMapHost           cudaDevAttrCanMapHostMemory
  static inline cudaError_t gpuHostMalloc(void** p, size_t n) { return cudaHostAlloc(p, n, cudaHostAllocDefault); }
#else
  #error "Define PROBE_HIP or PROBE_CUDA (build.sh does this)."
#endif

static const double GiB = 1024.0 * 1024.0 * 1024.0;

#define CHECK(call)                                                            \
  do {                                                                         \
    gpuError_t _e = (call);                                                    \
    if (_e != gpuSuccess) {                                                    \
      std::printf("  !! %s failed: %s\n", #call, gpuGetErrorString(_e));       \
      return false;                                                            \
    }                                                                          \
  } while (0)

// ---------------------------------------------------------------------------
// Fault every page in, in a way the optimiser cannot elide. A plain memset on a
// buffer that is then freed unread is dead-store-eliminated at -O2, which makes
// the host-side counters report a false "blind".
// ---------------------------------------------------------------------------
static volatile unsigned char g_sink = 0;

static void touchPages(void *p, size_t bytes) {
  volatile unsigned char *q = (volatile unsigned char *)p;
  const size_t page = 4096;
  for (size_t i = 0; i < bytes; i += page) q[i] = (unsigned char)(i >> 12);
  unsigned char acc = 0;
  for (size_t i = 0; i < bytes; i += page * 256) acc = (unsigned char)(acc + q[i]);
  g_sink = acc;   // observable side effect: keeps the whole loop alive
}

// ---------------------------------------------------------------------------
// Snapshots
// ---------------------------------------------------------------------------
struct Snapshot {
  size_t gpuFree = 0, gpuTotal = 0;   // bytes, from gpuMemGetInfo
  long   memTotalKB = 0;              // /proc/meminfo MemTotal
  long   memFreeKB = 0;               // /proc/meminfo MemFree
  long   memAvailKB = 0;              // /proc/meminfo MemAvailable  <- what the planner reads
  long   vmRssKB = 0;                 // /proc/self/status VmRSS     <- what getRAMInfo() reads
  long   vmHwmKB = 0;                 // /proc/self/status VmHWM
};

static long readKeyKB(const char *path, const char *key) {
  std::ifstream f(path);
  std::string line;
  const size_t klen = std::strlen(key);
  while (std::getline(f, line)) {
    if (line.compare(0, klen, key) == 0) {
      long v = 0;
      if (std::sscanf(line.c_str() + klen, " %ld kB", &v) == 1) return v;
    }
  }
  return 0;
}

static Snapshot snap() {
  Snapshot s;
  gpuMemGetInfo(&s.gpuFree, &s.gpuTotal);
  s.memTotalKB = readKeyKB("/proc/meminfo", "MemTotal:");
  s.memFreeKB  = readKeyKB("/proc/meminfo", "MemFree:");
  s.memAvailKB = readKeyKB("/proc/meminfo", "MemAvailable:");
  s.vmRssKB    = readKeyKB("/proc/self/status", "VmRSS:");
  s.vmHwmKB    = readKeyKB("/proc/self/status", "VmHWM:");
  return s;
}

// Did this counter move by at least half the allocation? Then it tracks it.
// "free" counters (GPU free, MemAvailable, MemFree) go DOWN when memory is taken;
// VmRSS goes UP. Same question, opposite sign.
static const char *verdictFree(double deltaGiB, double expectGiB) {
  if (-deltaGiB >= 0.5 * expectGiB) return "TRACKS";
  if (deltaGiB  >= 0.5 * expectGiB) return "grew(?)";
  return "blind";
}
static const char *verdictUsed(double deltaGiB, double expectGiB) {
  if (deltaGiB >= 0.5 * expectGiB) return "TRACKS";
  return "blind";
}

// Results the tests feed into the closing summary.
struct Findings {
  bool ran = false;
  bool memAvailTracksDeviceAlloc = false;  // Test 1: host counter sees a hipMalloc
  bool gpuFreeTracksHostAlloc    = false;  // Test 2: GPU counter sees a malloc
  bool kernelReadsHostPointer    = false;  // Test 5
  int  integrated = -1;
  int  pageableAccess = -1;
};
static Findings g_found;

static void report(const char *what, double expectGiB, const Snapshot &a, const Snapshot &b) {
  const double dGpu   = (double)b.gpuFree / GiB - (double)a.gpuFree / GiB;
  const double dAvail = (b.memAvailKB - a.memAvailKB) / 1048576.0;
  const double dFree  = (b.memFreeKB  - a.memFreeKB)  / 1048576.0;
  const double dRss   = (b.vmRssKB    - a.vmRssKB)    / 1048576.0;

  std::printf("  %-22s %10.2f -> %10.2f GiB   delta %+8.2f   %s\n",
              "GPU free",     (double)a.gpuFree / GiB, (double)b.gpuFree / GiB, dGpu,   verdictFree(dGpu,   expectGiB));
  std::printf("  %-22s %10.2f -> %10.2f GiB   delta %+8.2f   %s\n",
              "MemAvailable", a.memAvailKB / 1048576.0, b.memAvailKB / 1048576.0, dAvail, verdictFree(dAvail, expectGiB));
  std::printf("  %-22s %10.2f -> %10.2f GiB   delta %+8.2f   %s\n",
              "MemFree",      a.memFreeKB / 1048576.0,  b.memFreeKB / 1048576.0,  dFree,  verdictFree(dFree,  expectGiB));
  std::printf("  %-22s %10.2f -> %10.2f GiB   delta %+8.2f   %s\n",
              "VmRSS (grows)", a.vmRssKB / 1048576.0,   b.vmRssKB / 1048576.0,    dRss,   verdictUsed(dRss,   expectGiB));
  std::printf("  --> %s\n\n", what);
}

// ---------------------------------------------------------------------------
// Test 5's kernel: dereference a plain host pointer from the GPU.
// ---------------------------------------------------------------------------
__global__ void touchKernel(double *p, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = p[i] + 1.0;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
static bool testDeviceAlloc(size_t bytes, double gib) {
  std::printf("=== Test 1: gpuMalloc(%.2f GiB) + device memset ===\n", gib);
  Snapshot a = snap();
  void *p = nullptr;
  CHECK(gpuMalloc(&p, bytes));
  CHECK(gpuMemset(p, 0, bytes));
  CHECK(gpuDeviceSynchronize());
  Snapshot b = snap();
  g_found.memAvailTracksDeviceAlloc =
      ((a.memAvailKB - b.memAvailKB) / 1048576.0) >= 0.5 * gib;
  report("if MemAvailable TRACKS a device allocation, the pools are SHARED "
         "-- the planner's two budgets double-count", gib, a, b);
  gpuFree(p);
  return true;
}

static bool testHostAlloc(size_t bytes, double gib) {
  std::printf("=== Test 2: malloc(%.2f GiB) + host touch ===\n", gib);
  Snapshot a = snap();
  void *p = std::malloc(bytes);
  if (!p) { std::printf("  !! malloc failed\n\n"); return false; }
  touchPages(p, bytes);   // fault the pages in, else nothing is charged
  Snapshot b = snap();
  g_found.gpuFreeTracksHostAlloc =
      (((double)a.gpuFree - (double)b.gpuFree) / GiB) >= 0.5 * gib;
  report("if GPU free TRACKS a host allocation, the pools are SHARED "
         "-- host staging (_h_Schur) eats the same HBM as the working set", gib, a, b);
  std::free(p);
  return true;
}

static bool testPinnedAlloc(size_t bytes, double gib) {
  std::printf("=== Test 3: gpuHostMalloc(%.2f GiB) + host touch ===\n", gib);
  Snapshot a = snap();
  void *p = nullptr;
  CHECK(gpuHostMalloc(&p, bytes));
  touchPages(p, bytes);
  Snapshot b = snap();
  report("pinned/coherent host memory -- on an APU this should look identical to Test 1", gib, a, b);
  gpuHostFree(p);
  return true;
}

static bool testManagedAlloc(size_t bytes, double gib) {
  std::printf("=== Test 4: gpuMallocManaged(%.2f GiB) + device memset ===\n", gib);
  Snapshot a = snap();
  void *p = nullptr;
  CHECK(gpuMallocManaged(&p, bytes));
  CHECK(gpuMemset(p, 0, bytes));
  CHECK(gpuDeviceSynchronize());
  Snapshot b = snap();
  report("managed memory -- on an APU this should also be indistinguishable from Test 1", gib, a, b);
  gpuFree(p);
  return true;
}

// Run LAST: without XNACK this faults the process rather than returning an error.
static bool testKernelOnHostPointer() {
  const size_t n = 1024 * 1024;
  const size_t bytes = n * sizeof(double);

  std::printf("=== Test 5: GPU kernel dereferencing a plain malloc'd pointer ===\n");
  std::printf("  This is the test that decides whether the host<->device staging in\n");
  std::printf("  MagmaSchurBackend can be deleted outright (pass MAGMA host pointers\n");
  std::printf("  directly) or whether the copies have to stay.\n");
  std::printf("  If the process dies here with a memory access fault, THAT IS THE ANSWER:\n");
  std::printf("  pageable host memory is not GPU-addressable in this configuration.\n");
  std::fflush(stdout);

  double *p = (double *)std::malloc(bytes);
  if (!p) { std::printf("  !! malloc failed\n"); return false; }
  for (size_t i = 0; i < n; i++) p[i] = 1.0;

  touchKernel<<<(n + 255) / 256, 256>>>(p, n);
  gpuError_t launchErr = gpuGetLastError();
  if (launchErr != gpuSuccess) {
    std::printf("  launch failed: %s\n", gpuGetErrorString(launchErr));
    std::free(p);
    return false;
  }
  gpuError_t syncErr = gpuDeviceSynchronize();
  if (syncErr != gpuSuccess) {
    std::printf("  sync failed: %s\n", gpuGetErrorString(syncErr));
    std::free(p);
    return false;
  }

  bool ok = true;
  for (size_t i = 0; i < n; i++) if (p[i] != 2.0) { ok = false; break; }
  std::printf("  --> %s\n", ok
      ? "SUCCESS: the GPU read and wrote pageable host memory. The staging copies\n"
        "      (_h_Schur, magmaSet/GetvectorSafe) are pure overhead here and can go."
      : "LAUNCHED BUT VALUES ARE WRONG -- do not rely on this path.");
  g_found.kernelReadsHostPointer = ok;
  std::free(p);
  return ok;
}

// ---------------------------------------------------------------------------
static void printEnv() {
  // Exactly the variables MagmaSchurBackend.cpp:1327-1360 reads to size its budgets.
  static const char *keys[] = {
    "HSA_XNACK",
    "OMPI_COMM_WORLD_LOCAL_SIZE", "SLURM_NTASKS_PER_NODE",
    "SLURM_MEM_PER_GPU", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_PER_TASK",
    "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
    "GMSHDDM_SCHUR_VRAM_FRACTION", "GMSHDDM_SCHUR_HOST_FRACTION",
    "GMSHDDM_SCHUR_MINIMIZE_MEMORY", "GMSHDDM_SCHUR_MIN_BATCH_TARGET",
    "GMSHDDM_SCHUR_STREAM_COMPLEMENT",
  };
  std::printf("=== Environment (what the planner reads) ===\n");
  for (const char *k : keys) {
    const char *v = std::getenv(k);
    std::printf("  %-32s %s\n", k, v ? v : "(unset)");
  }
  std::printf("\n");
}

static void printDevice(int dev) {
  gpuDeviceProp_t props;
  gpuGetDeviceProperties(&props, dev);

  int integrated = -1, managed = -1, concurrent = -1, pageable = -1,
      hostTables = -1, directManaged = -1, canMapHost = -1;
  gpuDeviceGetAttribute(&integrated,    gpuAttrIntegrated,            dev);
  gpuDeviceGetAttribute(&managed,       gpuAttrManagedMemory,         dev);
  gpuDeviceGetAttribute(&concurrent,    gpuAttrConcurrentManaged,     dev);
  gpuDeviceGetAttribute(&pageable,      gpuAttrPageableAccess,        dev);
  gpuDeviceGetAttribute(&hostTables,    gpuAttrPageableHostTables,    dev);
  gpuDeviceGetAttribute(&directManaged, gpuAttrDirectManagedFromHost, dev);
  gpuDeviceGetAttribute(&canMapHost,    gpuAttrCanMapHost,            dev);

  std::printf("=== Device %d ===\n", dev);
  std::printf("  %-40s %s\n", "name", props.name);
#if defined(PROBE_HIP)
  std::printf("  %-40s %s\n", "gcnArchName", props.gcnArchName);
#endif
  std::printf("  %-40s %.2f GiB\n", "totalGlobalMem", (double)props.totalGlobalMem / GiB);
  std::printf("  %-40s %d   <== 1 means APU / unified pool\n", "integrated", integrated);
  std::printf("  %-40s %d   <== 1 means malloc'd memory is GPU-addressable (XNACK)\n",
              "pageableMemoryAccess", pageable);
  std::printf("  %-40s %d\n", "pageableMemoryAccessUsesHostPageTables", hostTables);
  std::printf("  %-40s %d\n", "managedMemory", managed);
  std::printf("  %-40s %d\n", "concurrentManagedAccess", concurrent);
  std::printf("  %-40s %d\n", "directManagedMemAccessFromHost", directManaged);
  std::printf("  %-40s %d\n", "canMapHostMemory", canMapHost);
  std::printf("\n");

  g_found.integrated     = integrated;
  g_found.pageableAccess = pageable;
}


// ---------------------------------------------------------------------------
static void printSummary() {
  const bool shared = g_found.memAvailTracksDeviceAlloc || g_found.gpuFreeTracksHostAlloc;

  std::printf("=== SUMMARY ===\n");
  std::printf("  device reports integrated           : %d\n", g_found.integrated);
  std::printf("  device reports pageableMemoryAccess : %d\n", g_found.pageableAccess);
  std::printf("  MemAvailable saw a device alloc     : %s\n", g_found.memAvailTracksDeviceAlloc ? "yes" : "no");
  std::printf("  GPU free saw a host alloc           : %s\n", g_found.gpuFreeTracksHostAlloc ? "yes" : "no");
  std::printf("  GPU kernel read pageable host mem   : %s\n", g_found.kernelReadsHostPointer ? "yes" : "no");
  std::printf("\n");

  if (shared) {
    std::printf("  ONE SHARED POOL.\n");
    std::printf("  MagmaSchurBackend's two budgets draw from the same physical memory:\n");
    std::printf("    GMSHDDM_SCHUR_VRAM_FRACTION (default 0.70, MagmaSchurBackend.cpp:1461)\n");
    std::printf("  + GMSHDDM_SCHUR_HOST_FRACTION (default 0.50, MagmaSchurBackend.cpp:1478)\n");
    std::printf("  = 1.20x oversubscription. Collapse them into a single budget, and charge\n");
    std::printf("  host staging (_h_Schur) against the same number as the working set.\n");
  } else {
    std::printf("  TWO SEPARATE POOLS (discrete GPU).\n");
    std::printf("  The existing split budgeting is sound on this machine; no change needed.\n");
  }
  std::printf("\n");

  if (g_found.kernelReadsHostPointer && shared) {
    std::printf("  STAGING IS REMOVABLE. The GPU addresses pageable host memory directly and\n");
    std::printf("  the pools are one, so _h_Schur (B^2) duplicates _d_A (B^2) in the same HBM.\n");
    std::printf("  Passing MAGMA the host pointer removes both the copies (MagmaSchurBackend\n");
    std::printf("  .cpp:2685, :2754) and a B^2-sized resident buffer. Verify MAGMA's vbatched\n");
    std::printf("  kernels accept such a pointer before committing to the refactor.\n");
  } else if (shared) {
    std::printf("  STAGING MUST STAY. The pools are shared but the GPU cannot address pageable\n");
    std::printf("  host memory here -- try HSA_XNACK=1, or use hipHostMalloc for _h_Schur.\n");
  }
  std::printf("\n");
}

int main(int argc, char **argv) {
  double gib = (argc > 1) ? std::atof(argv[1]) : 8.0;
  if (gib <= 0.0) gib = 8.0;
  const size_t bytes = (size_t)(gib * GiB);

  int nDev = 0;
  if (gpuGetDeviceCount(&nDev) != gpuSuccess || nDev == 0) {
    std::printf("No GPU visible. Nothing to probe.\n");
    return 1;
  }
  gpuSetDevice(0);
  gpuFree(nullptr);   // force context creation before the baseline

  std::printf("\n############ memprobe : %.2f GiB test allocation ############\n\n", gib);
  printDevice(0);
  printEnv();

  Snapshot base = snap();
  std::printf("=== Baseline ===\n");
  std::printf("  %-22s %10.2f GiB free / %.2f GiB total\n", "gpuMemGetInfo",
              (double)base.gpuFree / GiB, (double)base.gpuTotal / GiB);
  std::printf("  %-22s %10.2f GiB avail / %.2f GiB total (MemFree %.2f)\n", "/proc/meminfo",
              base.memAvailKB / 1048576.0, base.memTotalKB / 1048576.0, base.memFreeKB / 1048576.0);
  std::printf("  %-22s %10.2f GiB (peak %.2f)\n", "/proc/self VmRSS",
              base.vmRssKB / 1048576.0, base.vmHwmKB / 1048576.0);
  const double ratio = (base.memTotalKB > 0)
      ? ((double)base.gpuTotal / GiB) / (base.memTotalKB / 1048576.0) : 0.0;
  std::printf("  gpuTotal / MemTotal = %.2f  %s\n\n", ratio,
              (ratio > 0.8 && ratio < 1.25)
                ? "<== suspiciously close: likely ONE pool counted twice"
                : "");

  testDeviceAlloc(bytes, gib);
  testHostAlloc(bytes, gib);
  testPinnedAlloc(bytes, gib);
  testManagedAlloc(bytes, gib);
  testKernelOnHostPointer();   // last: may abort the process, which is itself a result

  std::printf("\n");
  printSummary();
  std::printf("############ done ############\n\n");
  return 0;
}
