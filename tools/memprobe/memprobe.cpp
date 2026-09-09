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
#include <cctype>
#include <cmath>
#include <dirent.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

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
  #define gpuDeviceGetPCIBusId        hipDeviceGetPCIBusId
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
  #define gpuDeviceGetPCIBusId        cudaDeviceGetPCIBusId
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
// Per-NUMA-node memory.
//
// On a 4-APU MI300A node, /proc/meminfo is NODE-WIDE (~501 GiB over four NUMA
// domains) while hipMemGetInfo is PER-APU (128 GiB). The planner mixes the two
// and divides the host figure by rank count. Per-NUMA counters are the probe
// that actually matches one APU's HBM, so measure whether they move.
// ---------------------------------------------------------------------------
static const int MAX_NUMA = 16;

static int g_numNumaNodes = 0;
static int g_gpuNumaNode  = -1;   // NUMA domain the GPU is attached to
static int g_cpuNumaNode  = -1;   // NUMA domain this process is running on

// One NUMA node's memory, in the terms MagmaSchurBackend's numaAvailBytes() uses.
// gpuActive / gpuReclaim are -1 when the kernel does not export them.
struct NodeMem {
  long memTotal = 0, memFree = 0;
  long activeFile = 0, inactiveFile = 0, sReclaim = 0;
  long gpuActive = -1, gpuReclaim = -1;
};

static long readNodeKeyKB(int node, const char *key) {
  char path[128];
  std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);
  std::ifstream f(path);
  std::string line;
  // Lines look like: "Node 0 MemFree:  10859096 kB"
  while (std::getline(f, line)) {
    const size_t at = line.find(key);
    if (at != std::string::npos) {
      long v = 0;
      if (std::sscanf(line.c_str() + at + std::strlen(key), " %ld kB", &v) == 1) return v;
    }
  }
  return 0;
}

static long readNodeKeyKBOpt(int node, const char *key, bool *found) {
  char path[128];
  std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);
  std::ifstream f(path);
  std::string line;
  *found = false;
  while (std::getline(f, line)) {
    const size_t at = line.find(key);
    if (at != std::string::npos) {
      long v = 0;
      if (std::sscanf(line.c_str() + at + std::strlen(key), " %ld kB", &v) == 1) {
        *found = true;
        return v;
      }
    }
  }
  return 0;
}

// HugePages_Total is a COUNT, not a "... kB" line, so it needs its own parse.
static long readNodeCount(int node, const char *key) {
  char path[128];
  std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    const size_t at = line.find(key);
    if (at != std::string::npos) {
      long v = 0;
      if (std::sscanf(line.c_str() + at + std::strlen(key), " %ld", &v) == 1) return v;
    }
  }
  return 0;
}

static long hugepageSizeKB() {
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("Hugepagesize:", 0) == 0) {
      long v = 0;
      if (std::sscanf(line.c_str() + 13, " %ld kB", &v) == 1) return v;
    }
  }
  return 2048;   // the usual default
}


// Hugepages reserved on a node, across ALL page sizes.
//
// node meminfo's HugePages_Total counts only the DEFAULT size, so a machine that
// reserved 1 GB pages (hugepages-1048576kB) shows nothing there. Reserved
// hugepages are counted as USED, belong to no process until something maps them,
// and appear in no LRU or slab category -- i.e. they look exactly like
// unexplained "used" memory. Enumerate every size instead.
static long nodeHugepagesKB(int node, std::string *detail) {
  long total = 0;
  char dirpath[160];
  std::snprintf(dirpath, sizeof(dirpath), "/sys/devices/system/node/node%d/hugepages", node);
  DIR *d = opendir(dirpath);
  if (!d) return 0;
  while (struct dirent *e = readdir(d)) {
    long sizeKB = 0;
    if (std::sscanf(e->d_name, "hugepages-%ldkB", &sizeKB) != 1) continue;
    char f[352];
    std::snprintf(f, sizeof(f), "%s/%s/nr_hugepages", dirpath, e->d_name);
    std::ifstream in(f);
    long n = 0;
    if (!(in >> n) || n <= 0) continue;
    total += n * sizeKB;
    if (detail) {
      char buf[96];
      std::snprintf(buf, sizeof(buf), "%s%ld x %ldkB", detail->empty() ? "" : ", ", n, sizeKB);
      *detail += buf;
    }
  }
  closedir(d);
  return total;
}

// Where a node's memory has actually gone. SLURM's allocation is a cgroup LIMIT,
// not a reservation -- it consumes nothing and never shows up here. So anything
// reported as used is real resident memory, and this says whose kind it is.
// Every node side by side. One node with a large unaccounted figure points at
// something specific to that device; all four pointing the same way means it is
// systemic -- firmware or driver, present before any job started.
// Print the GPU node's meminfo verbatim, plus its hugepage reservations at every
// page size. Category-by-category accounting can only find memory in the fields it
// knows to add up; if a node reports 118 GiB used while every named category is
// near zero, the honest move is to show the whole file and let it speak.
static void dumpNodeMeminfo(int node) {
  std::printf("\n  Raw /sys/devices/system/node/node%d/meminfo (every field, nothing inferred):\n", node);
  char path[128];
  std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    // Skip the zero rows so the interesting ones stand out.
    long v = -1;
    const size_t colon = line.find(':');
    if (colon != std::string::npos) std::sscanf(line.c_str() + colon + 1, " %ld", &v);
    if (v == 0) continue;
    std::printf("      %s\n", line.c_str());
  }
  std::printf("      (zero-valued fields omitted)\n");

  std::printf("\n  Hugepages reserved on node%d, every size:\n", node);
  char dirpath[160];
  std::snprintf(dirpath, sizeof(dirpath), "/sys/devices/system/node/node%d/hugepages", node);
  DIR *d = opendir(dirpath);
  bool any = false;
  if (d) {
    while (struct dirent *e = readdir(d)) {
      long sizeKB = 0;
      if (std::sscanf(e->d_name, "hugepages-%ldkB", &sizeKB) != 1) continue;
      char f2[352];
      std::snprintf(f2, sizeof(f2), "%s/%s/nr_hugepages", dirpath, e->d_name);
      std::ifstream in(f2);
      long n = 0;
      in >> n;
      std::printf("      %-24s nr_hugepages = %-8ld (%.2f GiB)\n",
                  e->d_name, n, n * sizeKB / 1048576.0);
      if (n > 0) any = true;
    }
    closedir(d);
  }
  if (!any)
    std::printf("      none reserved at any size -- hugepages are NOT the explanation\n");
}

// Machine-wide /proc/meminfo. It carries fields the per-node file does not --
// VmallocUsed, Percpu, CmaTotal/CmaFree, HardwareCorrupted, Committed_AS,
// DirectMap* -- and memory held there is invisible to every per-node category.
// When a node reports ~119 GiB used while its own file accounts for ~1 GiB, this
// is the only remaining place the pages can be named.
static void dumpProcMeminfo() {
  std::printf("=== Raw /proc/meminfo (machine-wide, nothing inferred) ===\n");
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    long v = -1;
    const size_t colon = line.find(':');
    if (colon != std::string::npos) std::sscanf(line.c_str() + colon + 1, " %ld", &v);
    if (v == 0) continue;                       // hide the zero rows
    std::printf("    %s\n", line.c_str());
  }
  std::printf("    (zero-valued fields omitted)\n");
  std::printf("  Fields worth checking: VmallocUsed, Percpu, CmaTotal/CmaFree,\n");
  std::printf("  HardwareCorrupted, and whether MemTotal-MemFree here matches the\n");
  std::printf("  sum of the per-node figures above.\n\n");
}

static void printAllNodeOccupancy() {
  std::printf("\n  Unaccounted memory per node (used, minus every category that names an owner):\n");
  std::printf("    %-6s %9s %9s %9s %9s %9s %11s\n",
              "node", "MemTotal", "MemFree", "Anon", "File", "Slab", "unaccounted");
  long totalUnacc = 0;
  for (int i = 0; i < g_numNumaNodes && i < MAX_NUMA; i++) {
    const long total = readNodeKeyKB(i, "MemTotal:");
    const long free_ = readNodeKeyKB(i, "MemFree:");
    const long anon  = readNodeKeyKB(i, "AnonPages:");
    const long file  = readNodeKeyKB(i, "FilePages:");
    const long slab  = readNodeKeyKB(i, "Slab:");
    const long misc  = readNodeKeyKB(i, "Unevictable:") + readNodeKeyKB(i, "KernelStack:")
                     + readNodeKeyKB(i, "PageTables:")
                     + nodeHugepagesKB(i, NULL);
    const long unacc = (total - free_) - (anon + file + slab + misc);
    totalUnacc += unacc;
    std::printf("    node%-2d %9.2f %9.2f %9.2f %9.2f %9.2f %11.2f %s\n", i,
                total / 1048576.0, free_ / 1048576.0, anon / 1048576.0,
                file / 1048576.0, slab / 1048576.0, unacc / 1048576.0,
                (i == g_gpuNumaNode) ? " <== GPU" : "");
  }
  std::printf("    %-6s %9s %9s %9s %9s %9s %11.2f  GiB total\n", "", "", "", "", "", "",
              totalUnacc / 1048576.0);
  std::printf("    All nodes unaccounted in similar proportion => systemic (firmware/driver),\n");
  std::printf("    present before your job started. One node only => specific to that device.\n");
}

static long g_unaccountedKB = 0;

static void printNodeOccupancy(int node) {
  const long total   = readNodeKeyKB(node, "MemTotal:");
  const long free_   = readNodeKeyKB(node, "MemFree:");
  const long anon    = readNodeKeyKB(node, "AnonPages:");
  const long shmem   = readNodeKeyKB(node, "Shmem:");
  const long file    = readNodeKeyKB(node, "FilePages:");
  const long unevict = readNodeKeyKB(node, "Unevictable:");
  const long mlocked = readNodeKeyKB(node, "Mlocked:");
  const long sunrecl = readNodeKeyKB(node, "SUnreclaim:");
  const long srecl   = readNodeKeyKB(node, "SReclaimable:");
  const long kstack  = readNodeKeyKB(node, "KernelStack:");
  const long ptables = readNodeKeyKB(node, "PageTables:");
  std::string hugeDetail;
  const long huge = nodeHugepagesKB(node, &hugeDetail);

  const long used = total - free_;
  // Shmem is a subset of FilePages, so count FilePages once and note the overlap.
  const long accounted = anon + file + unevict + sunrecl + srecl + kstack + ptables + huge;

  std::printf("\n  Where node%d's %.2f GiB of USED memory has gone:\n", node, used / 1048576.0);
  auto row = [&](const char *label, long kb, const char *note) {
    if (kb <= 0) return;
    std::printf("    %-18s %8.2f GiB   %s\n", label, kb / 1048576.0, note);
  };
  row("AnonPages",    anon,    "process heap/stack -- another job, most likely");
  row("  of which Shmem", shmem, "tmpfs / /dev/shm -- SURVIVES job exit");
  row("FilePages",    file,    "page cache (Shmem included) -- reclaimable");
  row("Unevictable",  unevict, "pinned, never reclaimable");
  row("Mlocked",      mlocked, "mlock()ed subset of the above");
  if (huge > 0)
    std::printf("    %-18s %8.2f GiB   reserved (%s) -- no process owns these\n",
                "HugePages", huge / 1048576.0, hugeDetail.c_str());
  row("SUnreclaim",   sunrecl, "kernel structures, not returnable");
  row("SReclaimable", srecl,   "kernel caches, returnable under pressure");
  row("KernelStack",  kstack,  "per-thread kernel stacks");
  row("PageTables",   ptables, "this node's page tables");

  const long residual = used - accounted;
  g_unaccountedKB = residual;
  std::printf("    %-18s %8.2f GiB   %s\n", "unaccounted", residual / 1048576.0,
              (residual > (long)(4L * 1048576))
                ? "<== large: likely a driver/firmware carve-out, not a process"
                : "(rounding and double-counted overlaps)");
  std::printf("    NOTE: SLURM's memory allocation is a cgroup LIMIT, not a reservation.\n");
  std::printf("          It consumes nothing and never appears above.\n");
}

static NodeMem readNodeMem(int node) {
  NodeMem m;
  if (node < 0) return m;
  m.memTotal     = readNodeKeyKB(node, "MemTotal:");
  m.memFree      = readNodeKeyKB(node, "MemFree:");
  m.activeFile   = readNodeKeyKB(node, "Active(file):");
  m.inactiveFile = readNodeKeyKB(node, "Inactive(file):");
  m.sReclaim     = readNodeKeyKB(node, "SReclaimable:");
  bool ok = false;
  const long ga = readNodeKeyKBOpt(node, "GPUActive:", &ok);   m.gpuActive  = ok ? ga : -1;
  const long gr = readNodeKeyKBOpt(node, "GPUReclaim:", &ok);  m.gpuReclaim = ok ? gr : -1;
  return m;
}

// The two candidate availability formulas, so the node can arbitrate between them.
// "kernel" is what MagmaSchurBackend uses now; "inactive-only" is what it used
// first, and what collapsed to 14.9 GB on a 124.7 GB Lucia node.
static double availKernelGiB(const NodeMem &m) {
  return (m.memFree + (m.activeFile + m.inactiveFile) / 2 + m.sReclaim / 2) / 1048576.0;
}
static double availInactiveOnlyGiB(const NodeMem &m) {
  return (m.memFree + m.inactiveFile + m.sReclaim) / 1048576.0;
}

static int countNumaNodes() {
  int n = 0;
  for (int i = 0; i < MAX_NUMA; i++) {
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", i);
    std::ifstream f(path);
    if (f.good()) n = i + 1;
  }
  return n;
}

// Which NUMA domain is the GPU attached to? Via its PCI address in sysfs.
static int findGpuNumaNode(int dev) {
  char busId[80] = {0};
  if (gpuDeviceGetPCIBusId(busId, (int)sizeof(busId), dev) != gpuSuccess) return -1;
  for (char *c = busId; *c; ++c) *c = (char)std::tolower((unsigned char)*c);
  std::string path = std::string("/sys/bus/pci/devices/") + busId + "/numa_node";
  std::ifstream f(path);
  int n = -1;
  if (f >> n) return n;
  return -1;
}

// Which NUMA domain is this process running on? /sys/devices/system/cpu/cpuN/
// carries a nodeX symlink.
static int findCpuNumaNode() {
  int cpu = sched_getcpu();
  if (cpu < 0) return -1;
  char dirpath[128];
  std::snprintf(dirpath, sizeof(dirpath), "/sys/devices/system/cpu/cpu%d", cpu);
  DIR *d = opendir(dirpath);
  if (!d) return -1;
  int node = -1;
  while (struct dirent *e = readdir(d)) {
    int n = -1;
    if (std::sscanf(e->d_name, "node%d", &n) == 1) { node = n; break; }
  }
  closedir(d);
  return node;
}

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
  NodeMem node[MAX_NUMA];             // per-NUMA detail -- the per-APU view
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
  for (int i = 0; i < g_numNumaNodes && i < MAX_NUMA; i++)
    s.node[i] = readNodeMem(i);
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
  bool kernelReadsHostPointer    = false;  // pageable host memory (needs XNACK)
  bool kernelReadsManaged        = false;  // hipMallocManaged
  bool kernelReadsPinned         = false;  // hipHostMalloc
  bool magmaOnManaged            = false;  // MAGMA vbatched on managed pointers
  bool magmaTestBuilt            = false;
  bool gpuFieldsPresent          = false;  // kernel exports GPUActive/GPUReclaim
  bool gpuActiveTracksDevice     = false;  // ...and it moved with hipMalloc
  bool gpuActiveTracksManaged    = false;  // ...and with hipMallocManaged
  bool pinnedLandedRemote        = false;  // hipHostMalloc avoided the GPU's node
  double pinnedLocalFreeGiB      = 0.0;    // ...while this much was free there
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

  // Per-NUMA MemFree. The GPU's own domain is the one that matches its HBM;
  // the others are the neighbouring APUs and should stay flat.
  for (int i = 0; i < g_numNumaNodes && i < MAX_NUMA; i++) {
    const double dN = (b.node[i].memFree - a.node[i].memFree) / 1048576.0;
    const bool isGpu = (i == g_gpuNumaNode);
    if (!isGpu && dN > -0.25 * expectGiB && dN < 0.25 * expectGiB) continue;  // quiet nodes
    char label[48];
    std::snprintf(label, sizeof(label), "node%d MemFree%s", i, isGpu ? " [GPU]" : "");
    std::printf("  %-22s %10.2f -> %10.2f GiB   delta %+8.2f   %s\n",
                label, a.node[i].memFree / 1048576.0, b.node[i].memFree / 1048576.0,
                dN, verdictFree(dN, expectGiB));
  }
  // The GPU's own node in full: these are exactly the fields
  // MagmaSchurBackend::numaAvailBytes() reads, plus the kernel's GPU counters.
  if (g_gpuNumaNode >= 0 && g_gpuNumaNode < MAX_NUMA) {
    const NodeMem &na = a.node[g_gpuNumaNode];
    const NodeMem &nb = b.node[g_gpuNumaNode];
    auto row = [&](const char *label, long av, long bv, bool present) {
      if (!present) { std::printf("    %-20s (not exported by this kernel)\n", label); return; }
      const double d = (bv - av) / 1048576.0;
      std::printf("    %-20s %8.2f -> %8.2f GiB   delta %+8.2f   %s\n",
                  label, av / 1048576.0, bv / 1048576.0, d, verdictFree(d, expectGiB));
    };
    std::printf("    -- node%d detail (what numaAvailBytes reads) --\n", g_gpuNumaNode);
    row("Active(file)",  na.activeFile,   nb.activeFile,   true);
    row("Inactive(file)",na.inactiveFile, nb.inactiveFile, true);
    row("SReclaimable",  na.sReclaim,     nb.sReclaim,     true);
    row("GPUActive",     na.gpuActive,    nb.gpuActive,    na.gpuActive >= 0);
    row("GPUReclaim",    na.gpuReclaim,   nb.gpuReclaim,   na.gpuReclaim >= 0);
    std::printf("    %-20s %8.2f -> %8.2f GiB   delta %+8.2f   (kernel heuristic)\n",
                "avail(kernel)", availKernelGiB(na), availKernelGiB(nb),
                availKernelGiB(nb) - availKernelGiB(na));
    std::printf("    %-20s %8.2f -> %8.2f GiB   delta %+8.2f   (old formula)\n",
                "avail(inactive-only)", availInactiveOnlyGiB(na), availInactiveOnlyGiB(nb),
                availInactiveOnlyGiB(nb) - availInactiveOnlyGiB(na));
  }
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
  if (g_gpuNumaNode >= 0 && a.node[g_gpuNumaNode].gpuActive >= 0) {
    const double d = (b.node[g_gpuNumaNode].gpuActive
                    - a.node[g_gpuNumaNode].gpuActive) / 1048576.0;
    g_found.gpuActiveTracksDevice = d >= 0.5 * gib;
  }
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
  // Did pinned memory avoid the GPU's own node even though it had room? Measured
  // on MI300A it lands on a remote node every time, with 4 GiB or 41 GiB free
  // locally -- so this is placement policy, not pressure.
  if (g_gpuNumaNode >= 0 && g_gpuNumaNode < MAX_NUMA) {
    const double localTaken = (a.node[g_gpuNumaNode].memFree
                             - b.node[g_gpuNumaNode].memFree) / 1048576.0;
    const double localFree = a.node[g_gpuNumaNode].memFree / 1048576.0;
    // Room means "more free than the allocation", not 20% more -- the earlier
    // 1.2x margin silently missed a 40 GiB test on a node holding 41 GiB.
    if (localTaken < 0.5 * gib && localFree > gib) {
      g_found.pinnedLandedRemote = true;
      g_found.pinnedLocalFreeGiB = localFree;
    }
  }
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
  if (g_gpuNumaNode >= 0 && a.node[g_gpuNumaNode].gpuActive >= 0) {
    const double d = (b.node[g_gpuNumaNode].gpuActive
                    - a.node[g_gpuNumaNode].gpuActive) / 1048576.0;
    g_found.gpuActiveTracksManaged = d >= 0.5 * gib;
  }
  report("managed memory -- on an APU this should also be indistinguishable from Test 1", gib, a, b);
  gpuFree(p);
  return true;
}

// Can a GPU kernel read AND write a buffer the CPU also touches directly?
// This is what decides whether MagmaSchurBackend's staging copies can be deleted:
// if yes, the host array and the device array can be ONE allocation.
enum AllocKind { ALLOC_PAGEABLE, ALLOC_PINNED, ALLOC_MANAGED };

static bool testKernelAccess(const char *title, AllocKind kind, const char *note) {
  const size_t n = 1024 * 1024;
  const size_t bytes = n * sizeof(double);

  std::printf("=== %s ===\n", title);
  if (note) std::printf("%s", note);
  std::fflush(stdout);   // flush: ALLOC_PAGEABLE can fault the process outright

  double *p = nullptr;
  switch (kind) {
    case ALLOC_PAGEABLE: p = (double *)std::malloc(bytes); break;
    case ALLOC_PINNED:   if (gpuHostMalloc((void **)&p, bytes)   != gpuSuccess) p = nullptr; break;
    case ALLOC_MANAGED:  if (gpuMallocManaged((void **)&p, bytes) != gpuSuccess) p = nullptr; break;
  }
  if (!p) { std::printf("  !! allocation failed\n\n"); return false; }

  for (size_t i = 0; i < n; i++) p[i] = 1.0;          // written by the CPU

  touchKernel<<<(n + 255) / 256, 256>>>(p, n);         // incremented by the GPU
  gpuError_t err = gpuGetLastError();
  if (err == gpuSuccess) err = gpuDeviceSynchronize();
  if (err != gpuSuccess) {
    std::printf("  --> FAILED: %s\n\n", gpuGetErrorString(err));
    return false;                                      // leak on purpose; we may be dying
  }

  bool ok = true;                                      // read back by the CPU, no copy
  for (size_t i = 0; i < n; i++) if (p[i] != 2.0) { ok = false; break; }
  std::printf("  --> %s\n\n", ok
      ? "SUCCESS: CPU wrote it, GPU incremented it, CPU read the result back with no copy."
      : "LAUNCHED BUT VALUES ARE WRONG -- do not rely on this path.");

  switch (kind) {
    case ALLOC_PAGEABLE: std::free(p);   break;
    case ALLOC_PINNED:   gpuHostFree(p); break;
    case ALLOC_MANAGED:  gpuFree(p);     break;
  }
  return ok;
}

// ---------------------------------------------------------------------------
// The decisive test for the staging refactor: does MAGMA's *vbatched* API work
// when the matrices, the pointer array and the size arrays all live in managed
// memory that the CPU also writes and reads directly?
//
// This mirrors what MagmaSchurBackend actually does:
//   _h_A  filled on the CPU  ->  magmaSetvectorSafe  ->  _d_A  ->  getrf_nopiv_vbatched
//                                                              ->  magmaGetvectorSafe -> _h_A
// If one managed allocation can play both roles, both copies disappear along
// with a duplicate of the array (MagmaSchurBackend.cpp:2685 and :2754).
//
// Verification is exact rather than eyeballed: build A = L*U from a known unit
// lower L and upper U, factor it, and require getrf to hand back exactly L and U.
// ---------------------------------------------------------------------------
#ifdef PROBE_MAGMA
#include <magma_v2.h>

static bool testMagmaOnManaged() {
  std::printf("=== Test 7: MAGMA vbatched on managed memory ===\n");
  std::printf("  Matrices, pointer array and size arrays all in hipMallocManaged memory,\n");
  std::printf("  filled by the CPU, factored by MAGMA, read back by the CPU with no copy.\n");
  std::fflush(stdout);

  const magma_int_t batch = 4;
  const magma_int_t sizes[4] = {16, 24, 32, 20};   // genuinely variable: this is vbatched

  magma_init();
  magma_queue_t queue = NULL;
  int dev = 0;
  magma_getdevice(&dev);
  magma_queue_create(dev, &queue);

  size_t totalElems = 0;
  for (magma_int_t i = 0; i < batch; i++) totalElems += (size_t)sizes[i] * sizes[i];

  magmaDoubleComplex  *A = nullptr;      // all matrices, packed, column-major
  magmaDoubleComplex **Aarray = nullptr; // pointer array MAGMA indexes on device
  magma_int_t *dN = nullptr, *dInfo = nullptr;
  magmaDoubleComplex  *ref = (magmaDoubleComplex *)std::malloc(totalElems * sizeof(magmaDoubleComplex));

  bool allocOk =
      gpuMallocManaged((void **)&A,      totalElems * sizeof(magmaDoubleComplex)) == gpuSuccess &&
      gpuMallocManaged((void **)&Aarray, batch * sizeof(magmaDoubleComplex *))    == gpuSuccess &&
      // +1: MAGMA's vbatched routines read one past the size array
      gpuMallocManaged((void **)&dN,     (batch + 1) * sizeof(magma_int_t))       == gpuSuccess &&
      gpuMallocManaged((void **)&dInfo,  batch * sizeof(magma_int_t))             == gpuSuccess;
  if (!allocOk || !ref) {
    std::printf("  --> FAILED: managed allocation failed\n\n");
    magma_queue_destroy(queue); magma_finalize();
    return false;
  }

  // CPU fills managed memory directly: A = L*U with L unit-lower, U upper.
  size_t off = 0;
  for (magma_int_t m = 0; m < batch; m++) {
    const magma_int_t n = sizes[m];
    for (magma_int_t j = 0; j < n; j++) {
      for (magma_int_t i = 0; i < n; i++) {
        magmaDoubleComplex acc = MAGMA_Z_MAKE(0.0, 0.0);
        for (magma_int_t k = 0; k <= (i < j ? i : j); k++) {
          const double l = (k == i) ? 1.0 : (i > k ? 0.5 / (double)(i - k + 1) : 0.0);
          const double u = (k <= j) ? (1.0 + 0.25 * (double)((k + j) % 5)) : 0.0;
          acc = MAGMA_Z_ADD(acc, MAGMA_Z_MAKE(l * u, 0.0));
        }
        A[off + (size_t)j * n + i] = acc;
        ref[off + (size_t)j * n + i] = acc;
      }
    }
    Aarray[m] = A + off;
    dN[m] = n;
    dInfo[m] = 0;
    off += (size_t)n * n;
  }
  dN[batch] = 0;

  magma_zgetrf_nopiv_vbatched(dN, dN, Aarray, dN, dInfo, batch, queue);
  magma_queue_sync(queue);

  gpuError_t err = gpuGetLastError();
  if (err != gpuSuccess) {
    std::printf("  --> FAILED: %s\n\n", gpuGetErrorString(err));
    magma_queue_destroy(queue); magma_finalize();
    return false;
  }

  // CPU reads the factors straight out of the same allocation -- no getvector.
  bool ok = true;
  int badInfo = 0;
  for (magma_int_t m = 0; m < batch; m++) if (dInfo[m] != 0) { badInfo = (int)dInfo[m]; ok = false; }

  double worst = 0.0;
  off = 0;
  for (magma_int_t m = 0; m < batch && ok; m++) {
    const magma_int_t n = sizes[m];
    for (magma_int_t j = 0; j < n; j++) {
      for (magma_int_t i = 0; i < n; i++) {
        // Reconstruct A from the packed L (unit diag, strictly lower) and U.
        magmaDoubleComplex acc = MAGMA_Z_MAKE(0.0, 0.0);
        for (magma_int_t k = 0; k <= (i < j ? i : j); k++) {
          const magmaDoubleComplex l = (k == i) ? MAGMA_Z_MAKE(1.0, 0.0)
                                                : A[off + (size_t)k * n + i];
          const magmaDoubleComplex u = A[off + (size_t)j * n + k];
          acc = MAGMA_Z_ADD(acc, MAGMA_Z_MUL(l, u));
        }
        const magmaDoubleComplex want = ref[off + (size_t)j * n + i];
        const double d = std::abs(MAGMA_Z_REAL(acc) - MAGMA_Z_REAL(want))
                       + std::abs(MAGMA_Z_IMAG(acc) - MAGMA_Z_IMAG(want));
        if (d > worst) worst = d;
      }
    }
    off += (size_t)n * n;
  }
  if (worst > 1e-9) ok = false;

  if (badInfo != 0)
    std::printf("  --> FAILED: info array reported %d\n\n", badInfo);
  else if (!ok)
    std::printf("  --> FAILED: L*U does not reproduce A (max residual %.3e)\n\n", worst);
  else
    std::printf("  --> SUCCESS: MAGMA factored managed memory in place; CPU read L and U\n"
                "      back directly (max residual %.3e). The staging copies can go.\n\n", worst);

  gpuFree(A); gpuFree(Aarray); gpuFree(dN); gpuFree(dInfo); std::free(ref);
  magma_queue_destroy(queue);
  magma_finalize();
  return ok;
}
#endif // PROBE_MAGMA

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

// Which GPU should this rank use? memprobe hardcoded device 0 in its first
// version, which put every rank of an MPI job on the same device: the ranks then
// saw each other's allocations in hipMemGetInfo and every delta was garbage.
// Pick by local rank, the way a real job does. Override with argv[2].
// Four ranks writing to one stdout interleave mid-line and the log becomes
// unreadable. Under MPI, give each rank its own file. MEMPROBE_STDOUT=1 opts out.
static void redirectPerRank(int dev) {
  const char *keep = std::getenv("MEMPROBE_STDOUT");
  if (keep && *keep && std::strcmp(keep, "0") != 0) return;

  static const char *rankVars[] = {
    "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK",
  };
  const char *rank = nullptr;
  for (const char *v : rankVars) {
    const char *val = std::getenv(v);
    if (val && *val) { rank = val; break; }
  }
  if (!rank) return;   // not under MPI: plain stdout is fine

  char path[256];
  std::snprintf(path, sizeof(path), "memprobe.rank%s.dev%d.txt", rank, dev);
  std::printf("rank %s -> %s\n", rank, path);
  std::fflush(stdout);
  if (!std::freopen(path, "w", stdout))
    std::printf("(could not open %s; staying on stdout)\n", path);
}

static int pickDevice(int nDev, int argc, char **argv) {
  if (argc > 2) {
    const int d = std::atoi(argv[2]);
    if (d >= 0 && d < nDev) return d;
  }
  static const char *rankVars[] = {
    "SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK",
    "MPI_LOCALRANKID", "PMI_LOCAL_RANK",
  };
  for (const char *v : rankVars) {
    const char *val = std::getenv(v);
    if (val && *val) {
      const int r = std::atoi(val);
      if (r >= 0) return r % nDev;
    }
  }
  return 0;
}

// Which NUMA nodes is this rank ALLOWED to allocate from?
//
// This is the mechanism that actually matters on a shared cluster node --
// vm.zone_reclaim_mode has been 0 upstream since ~Linux 3.16, so the kernel will
// always prefer a remote node over local reclaim. The only thing that keeps a
// job's memory on its own APU is a cpuset confining it. If a single-APU
// allocation reports every node here, its memory can land anywhere on the
// machine -- and so can every other job's, including on this APU.
static void printMemsAllowed() {
  std::printf("=== NUMA confinement of this rank ===\n");
  std::ifstream f("/proc/self/status");
  std::string line, mems, cpus;
  while (std::getline(f, line)) {
    if (line.rfind("Mems_allowed_list:", 0) == 0) mems = line.substr(18);
    else if (line.rfind("Cpus_allowed_list:", 0) == 0) cpus = line.substr(18);
  }
  auto trim = [](std::string &v) {
    const size_t a = v.find_first_not_of(" \t");
    if (a == std::string::npos) { v.clear(); return; }
    v = v.substr(a);
  };
  trim(mems); trim(cpus);
  std::printf("  Cpus_allowed_list : %s\n", cpus.empty() ? "?" : cpus.c_str());
  std::printf("  Mems_allowed_list : %s\n", mems.empty() ? "?" : mems.c_str());

  // Mems_allowed_list above is the CPUSET. srun --mem-bind / numactl --membind set
  // the task MEMPOLICY instead, which that field never reflects -- so ask the
  // kernel for the policy directly. This is what actually steered three of the
  // four allocators onto the local node.
  {
    int mode = -1;
    unsigned long mask = 0;
    const long r = syscall(SYS_get_mempolicy, &mode, &mask, sizeof(mask) * 8, (void *)0, 0UL);
    static const char *modeName[] = {"MPOL_DEFAULT", "MPOL_PREFERRED", "MPOL_BIND",
                                     "MPOL_INTERLEAVE", "MPOL_LOCAL"};
    if (r == 0) {
      std::printf("  mempolicy         : %s",
                  (mode >= 0 && mode <= 4) ? modeName[mode] : "?");
      if (mode == 2 || mode == 1 || mode == 3) {   // BIND / PREFERRED / INTERLEAVE
        std::printf("  nodes:");
        for (int i = 0; i < 64; i++) if (mask & (1UL << i)) std::printf(" %d", i);
      }
      std::printf("\n");
      if (mode == 0)
        std::printf("                      (no binding -- allocations may land on any node;\n"
                    "                       try srun --mem-bind=local)\n");
    }
  }

  std::ifstream z("/proc/sys/vm/zone_reclaim_mode");
  int zrm = -1;
  if (z >> zrm)
    std::printf("  zone_reclaim_mode : %d  %s\n", zrm,
                zrm == 0 ? "(upstream default: allocate remotely rather than reclaim locally)"
                         : "(reclaim locally before going remote)");

  // A single-node allowance means confinement; anything wider does not.
  const bool confined = (mems.find(',') == std::string::npos &&
                         mems.find('-') == std::string::npos && !mems.empty());
  int polMode = -1;
  { unsigned long m = 0;
    syscall(SYS_get_mempolicy, &polMode, &m, sizeof(m) * 8, (void *)0, 0UL); }
  const bool bound = (polMode == 1 || polMode == 2 || polMode == 4);  // PREFERRED/BIND/LOCAL
  if (!confined && !bound && g_gpuNumaNode >= 0) {
    std::printf("  --> This rank may allocate from nodes [%s] while its GPU is on node %d.\n",
                mems.c_str(), g_gpuNumaNode);
    std::printf("      Its memory can land on another APU's node, at remote bandwidth --\n");
    std::printf("      and other jobs' memory can land on THIS one. If a single device was\n");
    std::printf("      allocated, ask the site whether cpuset.mems should confine it.\n");
  }
  else if (bound) {
    std::printf("  --> A memory policy is in force, so most allocations follow it.\n");
    std::printf("      NOTE: hipHostMalloc does NOT -- pinned memory is allocated by the\n");
    std::printf("      driver outside the task mempolicy and still lands wherever it likes.\n");
    std::printf("      Watch Test 3 below to confirm on this machine.\n");
  }
  else if (confined) {
    std::printf("  --> Confined to one node by cpuset: allocations cannot leave it.\n");
  }
  std::printf("\n");
}

static void printNuma() {
  std::printf("=== NUMA topology ===\n");
  std::printf("  nodes found                         : %d\n", g_numNumaNodes);
  std::printf("  GPU is attached to NUMA node        : %d\n", g_gpuNumaNode);
  std::printf("  this process is running on node     : %d\n", g_cpuNumaNode);
  if (g_gpuNumaNode >= 0 && g_cpuNumaNode >= 0 && g_gpuNumaNode != g_cpuNumaNode) {
    std::printf("  !! process and GPU are on DIFFERENT domains -- bind this rank\n");
    std::printf("     (numactl/srun) before trusting any per-NUMA number below\n");
  }
  for (int i = 0; i < g_numNumaNodes && i < MAX_NUMA; i++) {
    const NodeMem m = readNodeMem(i);
    std::printf("  node%-2d  MemTotal %8.2f  MemFree %8.2f  MemUsed %8.2f GiB %s\n",
                i, m.memTotal / 1048576.0, m.memFree / 1048576.0,
                (m.memTotal - m.memFree) / 1048576.0,
                (i == g_gpuNumaNode) ? " <== the GPU's HBM" : "");
  }

  if (g_gpuNumaNode >= 0) {
    const NodeMem m = readNodeMem(g_gpuNumaNode);
    std::printf("\n  How MagmaSchurBackend sizes its budget from node%d:\n", g_gpuNumaNode);
    std::printf("    MemFree                %8.2f GiB   (counted in full)\n", m.memFree / 1048576.0);
    std::printf("    Active(file)           %8.2f GiB   (half counted)\n", m.activeFile / 1048576.0);
    std::printf("    Inactive(file)         %8.2f GiB   (half counted)\n", m.inactiveFile / 1048576.0);
    std::printf("    SReclaimable           %8.2f GiB   (half counted)\n", m.sReclaim / 1048576.0);
    std::printf("    = avail(kernel)        %8.2f GiB   <== numaAvailBytes() uses this\n",
                availKernelGiB(m));
    std::printf("      avail(inactive-only) %8.2f GiB   (the first version; collapses when\n",
                availInactiveOnlyGiB(m));
    std::printf("                                        the cache is mostly Active(file))\n");
    if (m.gpuActive >= 0) {
      std::printf("    GPUActive              %8.2f GiB   <== kernel GPU accounting\n",
                  m.gpuActive / 1048576.0);
      std::printf("    GPUReclaim             %8.2f GiB\n", m.gpuReclaim / 1048576.0);
      g_found.gpuFieldsPresent = true;
    }
    else {
      std::printf("    GPUActive/GPUReclaim   not exported by this kernel\n");
    }
    printNodeOccupancy(g_gpuNumaNode);
    printAllNodeOccupancy();
    dumpNodeMeminfo(g_gpuNumaNode);
  }
  std::printf("\n");
}

// amdgpu publishes its own memory accounting in sysfs, next to the PCI device.
// On an APU "VRAM" is carved out of system memory, so a large vram_total explains
// node memory that is used but belongs to no process -- which is exactly the
// shape of the 101.9 GiB that every per-process category missed on Lucia.
static void printAmdGpuMemInfo(int dev) {
  char busId[80] = {0};
  if (gpuDeviceGetPCIBusId(busId, (int)sizeof(busId), dev) != gpuSuccess) return;
  for (char *c = busId; *c; ++c) *c = (char)std::tolower((unsigned char)*c);
  std::string base = std::string("/sys/bus/pci/devices/") + busId + "/";
  {
    std::ifstream probe(base + "mem_info_vram_total");
    if (!probe.good()) {
      // Some setups only expose these under the DRM card node.
      for (int c = 0; c < 16; c++) {
        char alt[160];
        std::snprintf(alt, sizeof(alt), "/sys/class/drm/card%d/device/", c);
        std::ifstream t(std::string(alt) + "mem_info_vram_total");
        if (t.good()) { base = alt; break; }
      }
    }
  }

  auto readBytes = [&](const char *name, bool *ok) -> double {
    std::ifstream f(base + name);
    unsigned long long v = 0;
    *ok = bool(f >> v);
    return (double)v / GiB;
  };

  bool ok = false;
  const double vramTotal = readBytes("mem_info_vram_total", &ok);
  if (!ok) {
    std::printf("=== amdgpu driver memory ===\n");
    std::printf("  not present for %s (not an AMD GPU, or an older driver)\n\n", busId);
    return;
  }
  bool o2 = false;
  const double vramUsed = readBytes("mem_info_vram_used", &o2);
  const double gttTotal = readBytes("mem_info_gtt_total", &o2);
  const double gttUsed  = readBytes("mem_info_gtt_used", &o2);

  std::printf("=== amdgpu driver memory (sysfs, %s) ===\n", busId);
  std::printf("  %-22s %8.2f GiB total, %8.2f GiB used\n", "VRAM (carve-out)", vramTotal, vramUsed);
  std::printf("  %-22s %8.2f GiB total, %8.2f GiB used\n", "GTT (system memory)", gttTotal, gttUsed);

  // Does the carve-out explain the node memory nothing else claimed?
  const double unacc = g_unaccountedKB / 1048576.0;
  if (unacc > 4.0) {
    const double ratio = (unacc > 0.0) ? vramTotal / unacc : 0.0;
    if (ratio > 0.85 && ratio < 1.15) {
      std::printf("  --> VRAM total (%.2f GiB) MATCHES the %.2f GiB unaccounted on node%d.\n",
                  vramTotal, unacc, g_gpuNumaNode);
      std::printf("      That memory is carved out of the node for the GPU at driver load.\n");
      std::printf("      It is not another job and not reclaimable: the node genuinely has\n");
      std::printf("      only what MemFree says. Budgeting from MemFree is correct.\n");
    }
    else {
      std::printf("  --> VRAM total (%.2f GiB) does NOT match the %.2f GiB unaccounted on\n",
                  vramTotal, unacc);
      std::printf("      node%d, so the carve-out is not the whole story.\n", g_gpuNumaNode);
    }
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
  std::printf("  GPU kernel on managed memory        : %s\n", g_found.kernelReadsManaged ? "yes" : "no");
  std::printf("  GPU kernel on pinned memory         : %s\n", g_found.kernelReadsPinned ? "yes" : "no");
  std::printf("  GPU kernel on pageable memory       : %s\n", g_found.kernelReadsHostPointer ? "yes" : "no");
  std::printf("  MAGMA vbatched on managed memory    : %s\n",
              !g_found.magmaTestBuilt ? "not built" : (g_found.magmaOnManaged ? "yes" : "no"));
  std::printf("  kernel exports GPUActive/GPUReclaim : %s\n", g_found.gpuFieldsPresent ? "yes" : "no");
  if (g_found.gpuFieldsPresent) {
    std::printf("  GPUActive tracked hipMalloc         : %s\n", g_found.gpuActiveTracksDevice ? "yes" : "no");
    std::printf("  GPUActive tracked hipMallocManaged  : %s\n", g_found.gpuActiveTracksManaged ? "yes" : "no");
  }
  std::printf("\n");

  if (shared) {
    std::printf("  ONE SHARED POOL.\n");
    std::printf("  MagmaSchurBackend's two budgets draw from the same physical memory:\n");
    std::printf("    GMSHDDM_SCHUR_VRAM_FRACTION (default 0.70, MagmaSchurBackend.cpp:1461)\n");
    std::printf("  + GMSHDDM_SCHUR_HOST_FRACTION (default 0.50, MagmaSchurBackend.cpp:1478)\n");
    std::printf("  Collapse them into a single budget, and charge host staging (_h_Schur)\n");
    std::printf("  against the same number as the working set.\n");

    if (!g_found.gpuFreeTracksHostAlloc) {
      std::printf("\n  AND THE GPU PROBE IS BLIND ONE WAY: a host allocation did NOT move\n");
      std::printf("  hipMemGetInfo's free figure, even though it consumed the same physical\n");
      std::printf("  memory. hipMemGetInfo is an ALLOCATOR LEDGER (total minus what HIP handed\n");
      std::printf("  out), not a reading of free HBM -- it can report the pool nearly empty\n");
      std::printf("  while host staging has already eaten it. Two consequences:\n");
      std::printf("    - the VRAM budget silently overcommits; it cannot see _h_* at all\n");
      std::printf("    - getUsedGPUMemBytes() (MagmaSchurBackend.cpp:60) under-reports the\n");
      std::printf("      peak by however much host staging is live, so _peakGPUMemBytes is low\n");
    }

    if (g_gpuNumaNode >= 0 && g_numNumaNodes > 1) {
      const double nodeTot = readNodeKeyKB(g_gpuNumaNode, "MemTotal:") / 1048576.0;
      std::printf("\n  USE PER-NUMA COUNTERS, NOT /proc/meminfo: this host has %d NUMA nodes and\n",
                  g_numNumaNodes);
      std::printf("  the GPU's own domain (node%d) holds %.2f GiB, while /proc/meminfo reports\n",
                  g_gpuNumaNode, nodeTot);
      std::printf("  the whole machine. The planner divides that node-wide figure by rank count\n");
      std::printf("  (MagmaSchurBackend.cpp:1326), which only approximates one device's share.\n");
      std::printf("  /sys/devices/system/node/node%d/meminfo is the probe that matches this GPU.\n",
                  g_gpuNumaNode);
    }
  } else {
    std::printf("  TWO SEPARATE POOLS (discrete GPU).\n");
    std::printf("  The existing split budgeting is sound on this machine; no change needed.\n");
  }
  std::printf("\n");

  if (!shared) { std::printf("\n"); return; }

  // Which allocator can carry a buffer both sides touch?
  const char *carrier = g_found.kernelReadsManaged ? "hipMallocManaged"
                      : g_found.kernelReadsPinned  ? "hipHostMalloc"
                      : g_found.kernelReadsHostPointer ? "plain malloc (XNACK)"
                      : nullptr;

  if (carrier && g_found.magmaTestBuilt && g_found.magmaOnManaged) {
    std::printf("  STAGING IS REMOVABLE -- CONFIRMED THROUGH MAGMA.\n");
    std::printf("  MAGMA's vbatched API factored managed memory in place and the CPU read the\n");
    std::printf("  result back with no copy. Move the _h_* staging arrays to %s,\n", carrier);
    std::printf("  hand MAGMA the pointer, and delete the round-trips at MagmaSchurBackend\n");
    std::printf("  .cpp:2685 and :2754. That reclaims a B^2-sized duplicate of the complement.\n");
  } else if (carrier && g_found.magmaTestBuilt) {
    std::printf("  STAGING MUST STAY (for now). %s is GPU-addressable, but MAGMA's\n", carrier);
    std::printf("  vbatched call on it did not verify -- see Test 7 above for how it failed.\n");
  } else if (carrier) {
    std::printf("  STAGING LOOKS REMOVABLE via %s, but the MAGMA test was not\n", carrier);
    std::printf("  built. Rerun with MAGMA_DIR set before relying on this.\n");
  } else {
    std::printf("  STAGING MUST STAY. No allocator tested here produced a buffer that both\n");
    std::printf("  the CPU and the GPU can touch, so the copies cannot be removed.\n");
  }

  if (g_found.pinnedLandedRemote) {
    std::printf("\n  hipHostMalloc PLACED ITS MEMORY OFF-NODE while %.2f GiB was free on the\n",
                g_found.pinnedLocalFreeGiB);
    std::printf("  GPU's own node%d. That is placement policy, not memory pressure: measured\n",
                g_gpuNumaNode);
    std::printf("  on MI300A it escapes even MPOL_BIND, which is supposed to be absolute --\n");
    std::printf("  the driver allocates in kernel context, outside the task mempolicy, so no\n");
    std::printf("  --mem-bind or numactl setting steers it. Do NOT use hipHostMalloc for buffers\n");
    std::printf("  the GPU reads hot: hipMallocManaged took its allocation locally in the same\n");
    std::printf("  run and honours binding.\n");
  }

  if (g_found.kernelReadsManaged && !g_found.kernelReadsHostPointer) {
    std::printf("\n  NOTE: managed memory works while pageable memory does not, so the\n");
    std::printf("  refactor does NOT need HSA_XNACK=1 -- no MAGMA rebuild for xnack+,\n");
    std::printf("  and no page-fault overhead. Prefer it over enabling XNACK.\n");
  }

  if (g_found.gpuFieldsPresent && g_found.gpuActiveTracksDevice) {
    std::printf("\n  GPUActive IS A DIRECT PROBE on this kernel: it moved with the device\n");
    std::printf("  allocation. MagmaSchurBackend currently infers device usage from the\n");
    std::printf("  NUMA node's free memory; reading node%d's GPUActive would measure it\n", g_gpuNumaNode);
    std::printf("  outright, and would also catch the hipMalloc that never reaches VmRSS.\n");
  }
  else if (g_found.gpuFieldsPresent) {
    std::printf("\n  NOTE: GPUActive is exported but did not move with the allocation, so it\n");
    std::printf("  does not account this device's memory. Keep inferring from MemFree.\n");
  }

  if (g_gpuNumaNode >= 0 && g_cpuNumaNode >= 0 && g_gpuNumaNode != g_cpuNumaNode) {
    std::printf("\n  WARNING: this rank ran on NUMA node %d but the GPU is on node %d.\n",
                g_cpuNumaNode, g_gpuNumaNode);
    std::printf("  First-touch would put the staging arrays in the wrong HBM. Bind the rank.\n");
  }
  std::printf("\n");
}

int main(int argc, char **argv) {
  double gib = (argc > 1) ? std::atof(argv[1]) : 8.0;
  if (gib <= 0.0) gib = 8.0;
  const size_t bytes = (size_t)(gib * GiB);

  // Before ANY GPU call: the runtime and the amdgpu driver can claim memory the
  // moment a context exists, and on an APU that comes out of a NUMA node. Reading
  // the nodes first is the only way to attribute it.
  g_numNumaNodes = countNumaNodes();
  long preGpuFreeKB[MAX_NUMA] = {0};
  for (int i = 0; i < g_numNumaNodes && i < MAX_NUMA; i++)
    preGpuFreeKB[i] = readNodeKeyKB(i, "MemFree:");

  int nDev = 0;
  if (gpuGetDeviceCount(&nDev) != gpuSuccess || nDev == 0) {
    std::printf("No GPU visible. Nothing to probe.\n");
    return 1;
  }
  const int dev = pickDevice(nDev, argc, argv);
  redirectPerRank(dev);
  gpuSetDevice(dev);
  gpuFree(nullptr);   // force context creation before the baseline

  g_gpuNumaNode  = findGpuNumaNode(dev);
  g_cpuNumaNode  = findCpuNumaNode();
  // Mirror MagmaSchurBackend::unifiedMemory(): sysfs reports numa_node = -1 on
  // single-domain machines, and with only one node there is no ambiguity about
  // which memory backs the device. Applying the same fallback here keeps the
  // probe faithful to what the backend will actually read.
  if (g_gpuNumaNode < 0 && g_numNumaNodes == 1) g_gpuNumaNode = 0;

  std::printf("\n######## memprobe : %.2f GiB test allocation, device %d of %d ########\n\n",
              gib, dev, nDev);
  if (nDev > 1) {
    std::printf("  Device chosen by local rank (override with a second argument).\n");
    std::printf("  If several ranks land on ONE device they see each other's allocations\n");
    std::printf("  through hipMemGetInfo and every delta below is meaningless -- check\n");
    std::printf("  that each rank reports a different device number.\n\n");
  }
  printDevice(dev);

  // What did merely creating the GPU context cost, and on which node?
  {
    std::printf("=== Cost of creating the GPU context ===\n");
    std::printf("  Node MemFree before any GPU call vs. after the context exists.\n");
    bool anyMoved = false;
    for (int i = 0; i < g_numNumaNodes && i < MAX_NUMA; i++) {
      const long now = readNodeKeyKB(i, "MemFree:");
      const double d = (now - preGpuFreeKB[i]) / 1048576.0;
      if (d > -0.05 && d < 0.05) continue;
      anyMoved = true;
      std::printf("  node%-2d %8.2f -> %8.2f GiB   delta %+8.2f %s\n", i,
                  preGpuFreeKB[i] / 1048576.0, now / 1048576.0, d,
                  (i == g_gpuNumaNode) ? " <== the GPU's node" : "");
    }
    if (!anyMoved)
      std::printf("  (no node moved by more than 50 MiB -- the context is cheap)\n");
    std::printf("  A large drop here means the driver reserves node memory up front,\n");
    std::printf("  which would explain \"used\" memory with no process behind it.\n\n");
  }

  printNuma();
  printMemsAllowed();
  dumpProcMeminfo();
  printAmdGpuMemInfo(dev);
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
  // Order matters: everything that can abort the process goes last, so the
  // results above it are already on screen.
  g_found.kernelReadsManaged = testKernelAccess(
      "Test 5: GPU kernel on hipMallocManaged memory", ALLOC_MANAGED,
      "  The candidate replacement for the _h_* staging arrays. Works without XNACK\n"
      "  if the device reports directManagedMemAccessFromHost.\n");

  g_found.kernelReadsPinned = testKernelAccess(
      "Test 6: GPU kernel on hipHostMalloc memory", ALLOC_PINNED,
      "  The fallback if managed memory misbehaves.\n");

#ifdef PROBE_MAGMA
  g_found.magmaTestBuilt = true;
  g_found.magmaOnManaged = testMagmaOnManaged();
#else
  std::printf("=== Test 7: MAGMA vbatched on managed memory ===\n");
  std::printf("  SKIPPED -- not built with MAGMA. Set MAGMA_DIR (or MAGMA_HOME) and\n");
  std::printf("  rerun ./build.sh to enable it. This is the test that unblocks the\n");
  std::printf("  staging refactor, so it is worth building.\n\n");
#endif

  g_found.kernelReadsHostPointer = testKernelAccess(
      "Test 8: GPU kernel on a plain malloc'd pointer", ALLOC_PAGEABLE,
      "  Requires XNACK. Runs LAST because without it this faults the process\n"
      "  rather than returning an error -- if the run dies here, THAT IS THE ANSWER.\n");

  std::printf("\n");
  printSummary();
  std::printf("############ done ############\n\n");
  return 0;
}
